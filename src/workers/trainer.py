import omegaconf, pathlib, re, os, gc, math, pandas as pd, numpy as np
import torch, transformers, peft, ray, sglang, muon_fsdp2
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM
from liger_kernel.transformers import AutoLigerKernelForCausalLM, LigerFusedLinearCrossEntropyLoss  # Efficient kernels
from cut_cross_entropy import linear_cross_entropy  # Efficient calculation of logprobs
import torch.distributed as dist
from sglang.srt.utils import MultiprocessingSerializer
from sglang.srt.model_executor.model_runner import FlattenedTensorBucket
from torch.distributed.checkpoint import FileSystemWriter, FileSystemReader, save as dist_save, load as dist_load
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from loguru import logger as log
from typing import Dict, List, Any, Tuple  # Type hints for better code clarity
from workers.base import RayAwareWorker


def empty_cache_and_collect():
    torch.cuda.empty_cache()  # Clear CUDA cache to free memory
    gc.collect()  # Collect garbage to free memory


def setup_maybe_peft_model(cfg: omegaconf.DictConfig):  # Load HuggingFace model and wrap it with PEFT
    hf_cfg = AutoConfig.from_pretrained(cfg.model.name, dtype=getattr(torch, cfg.model.dtype))
    hf_model = (AutoLigerKernelForCausalLM if cfg.model.use_liger else AutoModelForCausalLM).from_pretrained(
        cfg.model.name, config=hf_cfg, attn_implementation=cfg.model.attn_implementation, low_cpu_mem_usage=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
    assert hf_cfg.tie_word_embeddings, "Model must have tied weights to avoid materializing `lm_head` and logits"
    hf_model = hf_model.model  # to avoid materializing logits, load a CausalLM but use inner model WITHOUT `lm_head`
    if cfg.model.get("lora", None) is None:
        return hf_model.to(getattr(torch, cfg.model.dtype)), tokenizer, {"model_cfg": hf_cfg}
    assert {"r", "lora_alpha", "lora_dropout", "target_modules"}.issubset(set(cfg.model.lora.keys()))
    peft_config = peft.LoraConfig(task_type=peft.TaskType.FEATURE_EXTRACTION, inference_mode=False, **cfg.model.lora)
    peft_model = peft.get_peft_model(hf_model, peft_config).to(getattr(torch, cfg.model.dtype))
    peft_model.print_trainable_parameters()
    return peft_model, tokenizer, {"model_cfg": hf_cfg, "peft_cfg": peft_config}


def shard_model(model: torch.nn.Module, cfg: omegaconf.DictConfig):
    regex_patterns = [re.compile(p) for p in cfg.model.fsdp2.modules_to_shard_regex]
    embed_regex = re.compile(r".*(embed_tokens|lm_head)$")  # Need this to unshard lm_head for optimized logprobs
    fsdp_kwargs = {  # Following https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html
        "offload_policy": dist.fsdp.CPUOffloadPolicy(pin_memory=True) if cfg.model.fsdp2.cpu_offload else None,
        "reshard_after_forward": cfg.model.fsdp2.reshard_after_forward}
    for n, m in reversed(list(model.named_modules())):  # with reversed traversal, child nodes are visited first
        if any(r.fullmatch(n) for r in regex_patterns) or embed_regex.fullmatch(n):
            dist.fsdp.fully_shard(m, **fsdp_kwargs)
    dist.fsdp.fully_shard(model, **fsdp_kwargs)
    return model.to(device=torch.cuda.current_device()) if not cfg.model.fsdp2.cpu_offload else model


def get_optimizer(model: torch.nn.Module, cfg: omegaconf.DictConfig):  # Get the optimizer
    params_to_optimize = [p for p in model.parameters() if p.requires_grad]
    log.info(f"Optimizing {sum(p.numel() for p in params_to_optimize)} parameters out of "
             f"{sum(p.numel() for p in model.parameters())} total parameters.")
    kwargs = {"lr": cfg.trainer.optimizer.learning_rate, "weight_decay": cfg.trainer.optimizer.weight_decay}
    if cfg.trainer.optimizer.name in ["adamw", "fused_adamw"]:
        return torch.optim.AdamW(params_to_optimize, betas=(0.9, 0.95), eps=1e-5,
                                 fused=cfg.trainer.optimizer.name == "fused_adamw", **kwargs)
    elif cfg.trainer.optimizer.name == "muon":  # https://kellerjordan.github.io/posts/muon/
        return muon_fsdp2.Muon([
            dict(params=[p for p in params_to_optimize if p.dim() == 2], use_muon=True, **kwargs),
            dict(params=[p for p in params_to_optimize if p.dim() != 2], use_muon=False, **kwargs)])
    raise ValueError(f"Unsupported optimizer: {cfg.trainer.optimizer.name}")


def get_merged_state_dict(model: torch.nn.Module, hf_configs: Dict, cfg: omegaconf.DictConfig, add_prefix_back: bool):
    full_state_dict = {  # Gather all params to one device (>...<) TODO: sequentially merge & update vllm weights!
        name: (param.full_tensor() if isinstance(param, dist.tensor.DTensor) else param.detach()).to(
            device=torch.cuda.current_device(), dtype=getattr(torch, cfg.model.dtype), non_blocking=True)
        for name, param in model.named_parameters()}
    if cfg.model.get("lora", None):  # If PEFT model, produce merged state dict
        with torch.device("meta"):
            ref_base = transformers.AutoModelForCausalLM.from_config(hf_configs["model_cfg"]).model  # Avoid `lm_head`
            ref_model = peft.get_peft_model(ref_base, hf_configs["peft_cfg"]).to(getattr(torch, cfg.model.dtype))
        missing_keys, unexpected_keys = ref_model.load_state_dict(full_state_dict, strict=False, assign=True)
        assert len(missing_keys) == 0, f"Missing keys when loading PEFT model: {missing_keys}"
        assert len(unexpected_keys) == 0, f"Unexpected keys when loading PEFT model: {unexpected_keys}"
        params_to_update = ref_model.merge_and_unload().state_dict()  # Merge the PEFT weights into the base model
        del ref_model, ref_base, full_state_dict  # Clean up to free memory
        empty_cache_and_collect()  # Clear CUDA cache to free memory
        full_state_dict = params_to_update
    if add_prefix_back: full_state_dict = {"model." + k: v for k, v in full_state_dict.items()}
    return full_state_dict  # Merged state dict, with "model." prefix added to keys if specified for rollout engine


def move_optimizer_to_device(optimizer: torch.optim.Optimizer, device: torch.device):
    for param_group in optimizer.param_groups:
        for k, v in [(k, v) for k, v in param_group.items() if isinstance(v, torch.Tensor)]:
            param_group[k] = v.to(device, non_blocking=True)
        for param in [p for p in param_group["params"] if not p in optimizer.state]:
            for k, v in [(k, v) for k, v in optimizer.state[param].items() if isinstance(v, torch.Tensor)]:
                optimizer.state[param][k] = v.to(device, non_blocking=True)


def pack_input_batch(batch: pd.DataFrame, device: torch.device) -> Dict[str, Any]:
    batch = batch.map(lambda x: x.tolist() if isinstance(x, np.ndarray) else x).to_dict("records")  # -> List[Dict]
    pack = transformers.DataCollatorWithFlattening(  # Prepare packed inputs for the model
        return_position_ids=True, return_flash_attn_kwargs=True, return_seq_idx=True)(batch, return_tensors="pt")
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in pack.items()}


def get_model_logprobs(model: torch.nn.Module, inputs: Dict[str, Any], kernel_name: str) -> torch.Tensor:
    assert isinstance(embeds := model.get_input_embeddings(), dist.fsdp.FSDPModule)
    last_hidden_state = model(**{k: inputs[k] for k in inputs if k != "labels"}).last_hidden_state
    if kernel_name == "cut_cross_entropy":  # TIL that DTensor.full_tensor() is differentiable
        # input_ids = [1, 2, 3, 4, 1, 2, 3], labels = [-100, 2, 3, 4, -100, 2, 3], so we shift by 1
        assert (a := last_hidden_state[:, :-1, :].size()[0:-1]) == (
            b := inputs["labels"][:, 1:].size()), f"{a} != {b} | {last_hidden_state.size()} | {inputs['labels'].size()}"
        return -linear_cross_entropy(  # logprobs = -CE(logits[:-1], logits[1:])
            last_hidden_state[:, :-1, :], embeds.weight.full_tensor(),  # DTensor.full_tensor() is differentiable
            targets=inputs["labels"][:, 1:], reduction="none", impl="torch_compile")
    elif kernel_name == "liger_cross_entropy":
        return -LigerFusedLinearCrossEntropyLoss(reduction="none", ignore_index=-100)(
            embeds.weight.full_tensor(), last_hidden_state[:, :-1, :].view(-1, last_hidden_state.size(-1)),
            inputs["labels"][:, 1:].view(-1))[None, :]  # [1, N-1]
    raise ValueError(f"Unsupported logprob kernel: {kernel_name}")


def grpo_importance_ratio(logps: torch.Tensor, logps_old: torch.Tensor, seq_idx: torch.LongTensor, norm: bool = True,
                          token_mask: torch.Tensor | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    # Inputs: logps[1, N], logps_old[1, N], token_mask[1, N] - packed S sequences with N tokens total
    # Outputs: imp_ratio[N] - importance ratio for each token
    assert logps.device == logps_old.device == seq_idx.device
    assert (a := logps.shape) == (b := logps_old.shape) == (c := seq_idx.shape), f"{a} != {b} != {c}"
    dtype = logps.dtype if dtype is None else dtype
    edlp = torch.exp(logps.reshape(-1).to(dtype) - logps_old.reshape(-1).to(dtype))  # [N]
    token_mask = torch.ones_like(edlp, dtype=dtype) if token_mask is None else token_mask.reshape(-1).to(dtype)  # [N]
    w = torch.where(token_mask > 0, edlp, torch.ones_like(edlp, dtype=dtype))
    if not norm: return w.to(logps.dtype)  # final shape: [N]
    num_seqs = int(seq_idx.max().item()) + 1 if edlp.numel() else 0
    seq_lens = torch.zeros(num_seqs, dtype=dtype, device=edlp.device)
    seq_lens.scatter_add_(0, seq_idx.reshape(-1), token_mask)  # effective |y_i|, respects the mask
    denom = seq_lens.clamp_min(1.0)[seq_idx.reshape(-1)]  # [N], avoid div by 0
    return torch.where(token_mask > 0, w / denom, torch.ones_like(w, dtype=dtype)).to(logps.dtype)  # Final shape: [N]


def gspo_importance_ratio(logps: torch.Tensor, logps_old: torch.Tensor, seq_idx: torch.LongTensor, norm: bool = True,
                          token_mask: torch.Tensor | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    # Inputs: logps[1, N], logps_old[1, N], seq_idx[1, N], token_mask[1, N] - packed S sequences with N tokens total
    # Outputs: imp_ratio[S] - importance ratio for each sequence (1.0 for sequences with empty mask)
    dtype = logps.dtype if dtype is None else dtype
    dlp = logps.reshape(-1).to(dtype) - logps_old.reshape(-1).to(dtype)  # logps[1, N] -> dlp[N]
    token_mask = torch.ones_like(dlp, dtype=dtype) if token_mask is None else token_mask.reshape(-1).to(dtype)
    total_seqs = int(seq_idx.max().item()) + 1
    sum_dlp = torch.zeros(total_seqs, device=dlp.device, dtype=dtype)
    sum_dlp.scatter_add_(0, seq_idx.reshape(-1), torch.where(token_mask > 0, dlp, torch.zeros_like(dlp, dtype=dtype)))
    if not norm: return torch.exp(sum_dlp).to(logps.dtype)  # final shape: [S]
    seq_lens = torch.zeros(total_seqs, device=dlp.device, dtype=dtype)
    seq_lens.scatter_add_(0, seq_idx.reshape(-1), token_mask)  # effective |y_i|, respects the mask
    return torch.exp(sum_dlp / seq_lens.clamp_min(1.0)).to(logps.dtype)  # final shape: [S]


def k3_kl_approx(log_p, log_q):  # KL[q, p]. http://joschu.net/blog/kl-approx.html
    return torch.exp(log_p - log_q) - (log_p - log_q) - 1.0  # K3 (unbiased)


@torch.no_grad()
def calc_grad_norm(model: torch.nn.Module):
    return torch.cat([param.grad.detach().flatten() for param in model.parameters() if param.grad is not None]).norm()


@ray.remote
class TrainerWorker(RayAwareWorker):
    def __init__(self, cfg: omegaconf.DictConfig):
        super().__init__(cfg)
        self.true_gpu_id = int(ray.get_gpu_ids()[0]) # Actual GPU ID on this node, will fail if none (intended)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(self.true_gpu_id)
        os.environ["NCCL_CUMEM_HOST_ENABLE"] = "0"  # Hotfix for P2P NCCL (https://github.com/NVIDIA/nccl/issues/1838)
        os.environ["NCCL_CUMEM_ENABLE"] = "0"  # These two environment variables are very important
        os.environ["NCCL_NVLS_ENABLE"] = "0"   # to avoid unexpected behaviors of CUDA and NCCL.
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"  # Avoid fragmentation for large models

    def get_info(self) -> Dict[str, Any]:
        return dict(dist_rank=dist.get_rank() if dist.is_initialized() else None, **super().get_info())

    def get_addr_freeport(self) -> Tuple[str, int]:
        return f"{ray.util.get_node_ip_address()}", f"{sglang.utils.reserve_port(host='0.0.0.0')[0]}"

    def start(self, master_addr: str, world_size: int, rank: int):
        # Initialize the distributed process group for this trainer
        torch.cuda.set_device(0)  # The only visible GPU on this FSDP worker
        self.master_addr, self.world_size, self.rank, self.rollout_actor_refs = master_addr, world_size, rank, None
        self.default_pg = dist.init_process_group(
            backend="cpu:gloo,cuda:nccl", init_method=f"tcp://{master_addr}", world_size=world_size, rank=rank)
        self.gloo_group = dist.new_group(backend="gloo")
        self.rollout_worker_refs = []  # Will be set later by Trainer.start_training()

        self.model, self.tokenizer, self.hf_configs = setup_maybe_peft_model(self.cfg)  # Load the (peft) model
        if self.cfg.model.get("fsdp2", None):
            self.model = shard_model(self.model, self.cfg)  # Shard the model with FSDP2
        if self.cfg.model.get("grad_checkpointing", None):
            self.model.gradient_checkpointing_enable(  # Use HuggingFace's solution because it's easier
                gradient_checkpointing_kwargs={"use_reentrant": self.cfg.model.grad_checkpointing.use_reentrant})
        self.optimizer = get_optimizer(self.model, self.cfg)
        self.model.train()
        log.info(f"Model is ready on rank {rank} (master: {master_addr}, GPU: {self.true_gpu_id}).\n{self.model}\n")

    def move_everything_to_device_if_offload(self, device_type: str):
        device = torch.device(torch.cuda.current_device() if device_type == "cuda" else "cpu")
        if self.cfg.allocation.colocation and self.cfg.allocation.offload_trainer_rollout:
            self.model.to(device=device)  # Moves DTensors to the given device
            move_optimizer_to_device(self.optimizer, device)

    def train_global_step(self, batch: pd.DataFrame):
        cur_device, loss_dtype = torch.device(torch.cuda.current_device()), getattr(torch, self.cfg.trainer.loss.dtype)
        minibatch_list, is_optim_step, metrics = [], [], []  # Prepare data for each minibatch in this global step
        self.model.eval()  # No grad for logprobs_old
        for substep_id in batch.substep_id.unique().tolist():
            substep_batch = batch[batch.substep_id == substep_id].reset_index(drop=True)
            for minibatch_id in sorted(substep_batch.ga_step.unique().tolist()):
                minibatch = substep_batch[substep_batch.ga_step == minibatch_id].reset_index(drop=True)
                with torch.no_grad():  # No grad for logprobs_old
                    packed = pack_input_batch(batch=minibatch, device=cur_device)  # For FA2/FA3
                    logps_old = get_model_logprobs(
                        self.model, packed, self.cfg.model.logprob_kernel).detach()  # [1, N-1] logps = -CE(model(x))
                    assert (a := logps_old.shape[1]) == (b := packed["input_ids"].shape[1] - 1), f"{a} != {b}"
                logps_rollout = []
                for sample_logps_rollout in minibatch["logprobs"]:
                    logps_rollout += [x if x is not None else float('nan') for x in sample_logps_rollout]
                # Number of nans in logps_rollout should equal to number of sequences in this minibatch
                num_nans = sum(1 for x in logps_rollout if math.isnan(x))
                assert num_nans == len(minibatch), f"Number of NaNs in rollout logprobs ({num_nans}) must equal to " \
                    f"number of sequences in minibatch ({len(minibatch)})!"
                assert math.isnan(logps_rollout[0]), "First token logprob must be NaN (no label to predict)"
                minibatch_list.append({
                    "logps_old": logps_old, "group_sz": torch.tensor(minibatch.group_sz.tolist()),
                    "advantage": torch.tensor(minibatch.advantage.tolist(), dtype=loss_dtype), "packed": packed,
                    "logps_rollout": torch.tensor(logps_rollout, dtype=logps_old.dtype, device=cur_device)[None, 1:]})
                is_optim_step.append(minibatch_id == substep_batch.ga_step.max())
                assert (a := logps_old.shape) == (b := minibatch_list[-1]["logps_rollout"].shape), f"{a} != {b}"
        log.info(f"Prepared {len(minibatch_list)} minibatches for global step with total "
                 f"{sum(mb['packed']['input_ids'].shape[1] for mb in minibatch_list)} tokens.")
        empty_cache_and_collect()

        self.model.train()  # Back to train mode
        self.optimizer.zero_grad()  # Likely not needed, but just as a safeguard for future idiots (aka myself)
        for substep_id, minibatch in enumerate(minibatch_list):  # Train on each minibatch in this global step
            # Get logpprobs of the current model on this minibatch
            logps = get_model_logprobs(self.model, minibatch["packed"], self.cfg.model.logprob_kernel)  # [1, N-1]
            if self.cfg.trainer.loss.recompute_logprobs:
                logps_old, logps_gen = minibatch["logps_old"].to(loss_dtype), minibatch["logps_rollout"].to(loss_dtype)
                assert (a := logps.shape) == (b := logps_gen.shape), f"{a} != {b}"
            else:  # Use rollout logps as old logps, without recomputation
                logps_old = minibatch["logps_rollout"].to(loss_dtype)
            assert (a := logps.shape) == (b := logps_old.shape), f"{a} != {b}"

            loss_mask = (minibatch["packed"]["labels"][:, 1:] != -100)  # [1, N-1], shift by 1 because labels
            loss_mask_sum = loss_mask.sum().clamp_min(1.0)
            # assert there's no NaNs in the loss_masked region
            assert not torch.isnan(logps[loss_mask]).any(), f"NaNs in logps masked region"
            assert not torch.isnan(logps_old[loss_mask]).any(), f"NaNs in logps_old masked region"
            if self.cfg.trainer.loss.recompute_logprobs:
                assert not torch.isnan(logps_gen[loss_mask]).any(), f"NaNs in logps_gen masked region"
            assert (a := logps.shape[1]) == (b := minibatch["packed"]["input_ids"].shape[1] - 1), f"{a} != {b}"
            assert (a := logps.shape[1]) == (b := minibatch["packed"]["seq_idx"].shape[1] - 1), f"{a} != {b}"
            assert (a := logps.shape) == (b := loss_mask.shape), f"{a} != {b}"
            log.info(f"Calculated logprobs for substep {substep_id} with shape {logps.shape}.")

            # Divide advantage by group size so that its inter-group contribution is averaged
            adv_div_g = (minibatch["advantage"] / minibatch["group_sz"]).to(device=cur_device, dtype=loss_dtype)  # [S]

            # DAPO clip-higher (https://arxiv.org/abs/2503.14476)
            clip_lo, clip_hi = 1.0 - self.cfg.trainer.loss.eps_low, 1.0 + self.cfg.trainer.loss.eps_high

            if self.cfg.trainer.loss.type.lower() == "gspo":  # https://arxiv.org/abs/2507.18071
                # Calculate importance ratio s_i(\theta) based on sequence likelihood
                imp_ratio = gspo_importance_ratio(
                    logps, logps_old, minibatch["packed"]["seq_idx"][:, :-1],  # [1, N-1] Shift by 1
                    norm=True, token_mask=loss_mask)  # Mask out -100 labels
                assert (a := imp_ratio.shape) == (b := minibatch["group_sz"].shape), f"{a} != {b}"
                assert (a := imp_ratio.shape) == (b := minibatch["advantage"].shape), f"{a} != {b}"
                log.info(f"Calculated GSPO importance ratio for substep {substep_id} with shape {imp_ratio.shape}.")

                # Apply Flash-RL (https://fengyao.notion.site/flash-rl) to correct for rollout-training mismatch
                if self.cfg.trainer.loss.flash_rl.enabled and self.cfg.trainer.loss.recompute_logprobs:
                    with torch.no_grad(): imp_corr = gspo_importance_ratio( 
                        logps_old, logps_gen, minibatch["packed"]["seq_idx"][:, :-1],
                        norm=True, token_mask=loss_mask, dtype=loss_dtype)  # norm=True unlike GRPO case
                    lo, hi = self.cfg.trainer.loss.flash_rl.clip_low, self.cfg.trainer.loss.flash_rl.clip_high
                    imp_ratio = imp_ratio * (torch.clamp(imp_corr, lo, hi) if (lo or hi) else imp_corr)
                    log.info(f"Applied Flash-RL correction for GSPO substep {substep_id}.")

                # Calculate the GSPO loss (with minus sign, as GSPO maximizes the objective)
                sequence_loss = -torch.minimum(imp_ratio, torch.clip(imp_ratio, clip_lo, clip_hi)) * adv_div_g  # [S]
                loss = sequence_loss.mean()  # Average over all sequences in this minibatch
            elif self.cfg.trainer.loss.type.lower() == "grpo":  # https://arxiv.org/abs/2402.03300
                adv_div_g = adv_div_g[minibatch["packed"]["seq_idx"][:, :-1].reshape(-1)]  # [N-1], shift seq_idx by 1

                # Calculate importance ratio w_i(\theta) based on token likelihood, normalized by 1/|y_i|
                imp_ratio = grpo_importance_ratio(
                    logps, logps_old, minibatch["packed"]["seq_idx"][:, :-1],  # [1, N-1] Shift by 1
                    norm=not self.cfg.trainer.loss.dr_grpo.unbias_grpo_seqlen, token_mask=loss_mask, dtype=loss_dtype)
                assert (a := imp_ratio.shape) == (b := logps.shape[1:]), f"{a} != {b}"
                assert (a := imp_ratio.shape) == (b := adv_div_g.shape), f"{a} != {b}"
                log.info(f"Calculated GRPO importance ratio for substep {substep_id} with shape {imp_ratio.shape}.")

                # Apply Flash-RL (https://fengyao.notion.site/flash-rl) to correct for rollout-training mismatch
                if self.cfg.trainer.loss.flash_rl.enabled and self.cfg.trainer.loss.recompute_logprobs:
                    with torch.no_grad(): imp_corr = grpo_importance_ratio(
                        logps_old, logps_gen, minibatch["packed"]["seq_idx"][:, :-1],
                        norm=False, token_mask=loss_mask, dtype=loss_dtype)  # No norm to avoid 1/|y_i| twice
                    lo, hi = self.cfg.trainer.loss.flash_rl.clip_low, self.cfg.trainer.loss.flash_rl.clip_high
                    imp_ratio = imp_ratio * (torch.clamp(imp_corr, lo, hi) if (lo or hi) else imp_corr)
                    log.info(f"Applied Flash-RL correction for GRPO substep {substep_id}.")

                # Calculate the GRPO loss (with minus sign, as GRPO maximizes the objective)
                per_tok_loss = -torch.minimum(imp_ratio, torch.clip(imp_ratio, clip_lo, clip_hi)) * adv_div_g  # [N-1]
                loss = (per_tok_loss * loss_mask.reshape(-1)).sum() / loss_mask_sum  # Average over tokens
                log.info(f"Calculated loss for substep {substep_id} with value {loss.item():.6f}.")
            elif self.cfg.trainer.loss.type.lower() == "debug":
                inputs = minibatch["packed"]
                imp_ratio = torch.ones(inputs["input_ids"].shape[1] - 1, device=cur_device)  # [N-1]
                last_hidden_state = self.model(**{k: inputs[k] for k in inputs if k != "labels"}).last_hidden_state
                loss = torch.nn.functional.mse_loss(last_hidden_state, torch.zeros_like(last_hidden_state))
            else: raise ValueError(f"Unsupported objective type: {self.cfg.trainer.loss.type}")
            loss.backward()  # Backprop the loss for this substep

            # Optimizer step for this substep
            if is_optim_step[substep_id]:
                if self.cfg.trainer.max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.trainer.max_grad_norm)
                self.optimizer.step()
                self.optimizer.zero_grad()
                log.info(f"Completed substep {substep_id} optim step with loss {loss.item():.6f}.")
            else: log.info(f"Accumulating gradients at substep {substep_id}.")

            # Collect metrics for logging
            empty_cache_and_collect()
            with torch.no_grad():
                metrics_kv = {
                    "entropy": (-((logps * torch.exp(logps)) * loss_mask).sum() / loss_mask_sum),
                    **{f"imp_ratio/{fn}": getattr(imp_ratio, fn)() for fn in ["mean", "min", "max"]},
                    "clip_high_frac": (imp_ratio > clip_hi).to(loss_dtype).mean(),
                    "clip_low_frac": (imp_ratio < clip_lo).to(loss_dtype).mean(),
                    "kl_old2cur": (torch.where(loss_mask, k3_kl_approx(logps_old, logps), 0.0) / loss_mask_sum).sum(),
                    "loss": loss}
                if self.cfg.trainer.loss.recompute_logprobs:
                    metrics_kv.update(dict(kl_gen2old=(torch.where(
                        loss_mask, k3_kl_approx(logps_gen, logps_old), 0.0) / loss_mask_sum).sum()))
                if self.cfg.trainer.loss.flash_rl.enabled and self.cfg.trainer.loss.recompute_logprobs:
                    metrics_kv.update({f"flash_rl/{fn}": getattr(imp_corr, fn)() for fn in ["mean", "min", "max"]})
                metrics.append({f"train/{k}": v.detach().item() for k, v in metrics_kv.items()})

            if self.cfg.debug.run_one_iteration: break  # For debugging only
        return metrics

    def dist_init_weights_update_group(self, rollout_worker_refs: List[ray.actor.ActorHandle], group_name: str):
        self.weight_sync_addr, self.weights_sync_port = self.addr, sglang.utils.reserve_port("0.0.0.0")[0]
        self.rollout_worker_refs, self.weights_sync_group_name = rollout_worker_refs, group_name
        refs, rollout_infos = [], ray.get([a.get_info.remote() for a in rollout_worker_refs])
        offsets = np.cumsum([1] + [len(info["gpus"]) for info in rollout_infos]).tolist()  # to_list otherwise deadlock
        refs = [r.dist_init_weights_update_group.remote(
                    self.weight_sync_addr, self.weights_sync_port, offset, offsets[-1], group_name, "nccl")
                for offset, r in zip(offsets[:-1], rollout_worker_refs)]
        self.weight_update_pg = sglang.srt.utils.init_custom_process_group(
            init_method=f"tcp://{self.weight_sync_addr}:{self.weights_sync_port}", world_size=offsets[-1], rank=0,
            group_name=group_name, backend="nccl")  # If THIS called first, it will wait for rollouts that never come
        log.info(f"Initialized weight update group {group_name} with world size {offsets[-1]} on trainer.")
        ray.get(refs)  # Wait for all rollout workers to initialize their process groups

    def init_ipc_weight_update_group(self, rollout_ref: ray.actor.ActorHandle, ranks: List[int]):
        new_group = dist.new_group(ranks=ranks, backend="nccl")
        if dist.get_rank() in ranks:
            self.rollout_ref, self.ipc_gather_group, self.ipc_gather_src = rollout_ref, new_group, ranks[0]
            log.info(f"Initialized IPC gather group {new_group} with ranks {ranks}, head {ranks[0]} on trainer.")

    @torch.no_grad()
    def dist_sync_weights_to_rollout_engines(self):
        dist.barrier(self.gloo_group)  # Prevent FSDP2 deadlock during state dict gathering
        par_name_val = list(get_merged_state_dict(self.model, self.hf_configs, self.cfg, add_prefix_back=True).items())
        if len(self.rollout_worker_refs) > 0:  # If there are rollout workers, broadcast the weights to them
            refs = [w.update_weights_from_distributed.remote(
                [n for n, _ in par_name_val], [p.dtype for _, p in par_name_val], [p.shape for _, p in par_name_val],
                self.weights_sync_group_name) for w in self.rollout_worker_refs]
            handles = [dist.broadcast(p.data, 0, group=self.weight_update_pg, async_op=True) for _, p in par_name_val]
            _ = [h.wait() for h in handles]  # Wait for all broadcasts to finish
            ray.get(refs)  # Wait for all rollout workers to finish updating their weights
        dist.barrier(self.gloo_group)  # Ensure all rollout workers have updated weights

    @torch.no_grad()
    def ipc_sync_rollout_weights(self):
        sglang.srt.utils.patch_torch.monkey_patch_torch_reductions()
        dist.barrier(self.gloo_group)  # Prevent FSDP2 deadlock during state dict gathering
        par_name_val = list(get_merged_state_dict(self.model, self.hf_configs, self.cfg, add_prefix_back=True).items())
        flat_ts_bucket = FlattenedTensorBucket(named_tensors=par_name_val)
        flattened_tensor_data = {"flattened_tensor": flat_ts_bucket.get_flattened_tensor(),
                                 "metadata": flat_ts_bucket.get_metadata()}
        serialized_ts = MultiprocessingSerializer.serialize(flattened_tensor_data, output_str=True)
        serialized_named_ts = (
            [None] * dist.get_world_size(self.ipc_gather_group) if self.ipc_gather_src == dist.get_rank() else None)
        dist.gather_object(serialized_ts, object_gather_list=serialized_named_ts,
                           dst=self.ipc_gather_src, group=self.ipc_gather_group)
        if dist.get_rank() == self.ipc_gather_src:
            ray.get(self.rollout_ref.update_weights_from_tensor.remote(serialized_named_ts))
        dist.barrier(self.gloo_group)  # Ensure the rollout worker has updated weights

    def save_checkpoint(self, ckpt_dir: str | pathlib.Path):
        (ckpt_dir := pathlib.Path(ckpt_dir)).mkdir(parents=True, exist_ok=True)
        dist.barrier(self.gloo_group)  # Only need barrier at the start to avoid weights mismatch
        model_sd, optim_sd = get_state_dict(self.model, self.optimizer)
        dist_save(state_dict={"model": model_sd, "optim": optim_sd}, storage_writer=FileSystemWriter(str(ckpt_dir)))

    def load_checkpoint(self, ckpt_dir: str | pathlib.Path):
        if not (ckpt_dir := pathlib.Path(ckpt_dir)).exists(): raise FileNotFoundError(f"{ckpt_dir} does not exist!")
        model_sd, optim_sd = get_state_dict(self.model, self.optimizer)
        dist_load(state_dict={"model": model_sd, "optim": optim_sd}, storage_reader=FileSystemReader(str(ckpt_dir)))
        # WARN: `set_state_dict` can only be called before `backward()` or after `step()` is called on the optimizers.
        # Otherwise, the optimizer states won’t be initialized correctly.
        miss, unex = set_state_dict(self.model, self.optimizer, model_state_dict=model_sd, optim_state_dict=optim_sd)
        if len(miss) > 0 or len(unex) > 0: log.warning(f"Loaded checkpoint with missing: {miss}, unexpected: {unex}.")
        dist.barrier(self.gloo_group)

    def shutdown(self):
        dist.barrier(self.gloo_group)
        empty_cache_and_collect()  # Clean up FSDP2 and distributed process group ONLY after barrier
        dist.destroy_process_group()
        log.info(f"TrainerWorker on Node {self.node_id}, Addr {self.addr} is closed.")
