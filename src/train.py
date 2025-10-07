import click, omegaconf, pathlib, re, os, gc, abc, importlib, requests, uuid, time, heapq, math, json
import pandas as pd, numpy as np  # Data handling
import torch, transformers, peft, ray, sglang, muon_fsdp2, wandb  # Core LLM and ML libraries
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM
from liger_kernel.transformers import AutoLigerKernelForCausalLM, LigerFusedLinearCrossEntropyLoss  # Efficient kernels
from cut_cross_entropy import linear_cross_entropy  # Efficient calculation of logprobs
import torch.distributed as dist
from sglang.srt.utils import MultiprocessingSerializer
from sglang.srt.model_executor.model_runner import FlattenedTensorBucket
from torch.distributed.checkpoint import FileSystemWriter, FileSystemReader, save as dist_save, load as dist_load
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from ray.util.placement_group import placement_group, placement_group_table
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy, PlacementGroupSchedulingStrategy
from loguru import logger as log
from typing import Dict, List, Callable, Any, Tuple  # Type hints for better code clarity

#----------------------------------------------------------------------------------------------------------------------
# Base classes and common utilities
#----------------------------------------------------------------------------------------------------------------------

def empty_cache_and_collect():
    torch.cuda.empty_cache()  # Clear CUDA cache to free memory
    gc.collect()  # Collect garbage to free memory

class RayAwareWorker(abc.ABC):  # Base class that contains common utilities for all Ray remote workers
    def __init__(self, cfg: omegaconf.DictConfig):
        self.node_id, self.addr = ray.get_runtime_context().get_node_id(), ray.util.get_node_ip_address()
        self.cfg, self.visible_gpus = cfg.copy(), ray.get_gpu_ids()
        log.debug(f"{self.__class__.__name__}: Node={self.node_id}, Addr={self.addr}, GPUs={self.visible_gpus}")

    def get_info(self) -> Dict[str, Any]: return {"addr": self.addr, "nid": self.node_id, "gpus": self.visible_gpus}
    def shutdown(self): empty_cache_and_collect()

def make_request_or_die(url: str, payload: Dict = {}, fail_msg: str = "Error") -> Dict:
    try: request = requests.post(url, json=payload)
    except Exception as e: raise RuntimeError(f"{fail_msg}: {e}")
    if request.status_code != 200 or not request.ok: raise RuntimeError(f"{fail_msg}: {request.text}")
    return request.json()

#----------------------------------------------------------------------------------------------------------------------
# Trainer (FSDP2) worker and RL objective
#----------------------------------------------------------------------------------------------------------------------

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
    def dist_sync_weights_to_rollout_engines(self, pause_generation: bool = True):
        dist.barrier(self.gloo_group)  # Prevent FSDP2 deadlock during state dict gathering
        par_name_val = list(get_merged_state_dict(self.model, self.hf_configs, self.cfg, add_prefix_back=True).items())
        if len(self.rollout_worker_refs) > 0:  # If there are rollout workers, broadcast the weights to them
            refs = [w.update_weights_from_distributed.remote(
                [n for n, _ in par_name_val], [p.dtype for _, p in par_name_val], [p.shape for _, p in par_name_val],
                self.weights_sync_group_name, pause_generation) for w in self.rollout_worker_refs]
            handles = [dist.broadcast(p.data, 0, group=self.weight_update_pg, async_op=True) for _, p in par_name_val]
            _ = [h.wait() for h in handles]  # Wait for all broadcasts to finish
            ray.get(refs)  # Wait for all rollout workers to finish updating their weights
        dist.barrier(self.gloo_group)  # Ensure all rollout workers have updated weights

    @torch.no_grad()
    def ipc_sync_rollout_weights(self, pause_generation: bool = True):
        sglang.srt.patch_torch.monkey_patch_torch_reductions()  # Patch torch.distributed for IPC, will throw otherwise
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
            ray.get(self.rollout_ref.update_weights_from_tensor.remote(serialized_named_ts, pause_generation))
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
        super().shutdown()  # Clean up FSDP2 and distributed process group ONLY after barrier
        dist.destroy_process_group()
        log.info(f"TrainerWorker on Node {self.node_id}, Addr {self.addr} is closed.")

#----------------------------------------------------------------------------------------------------------------------
# SGLang rollout worker
#----------------------------------------------------------------------------------------------------------------------

@ray.remote
class RolloutWorker(RayAwareWorker):
    def __init__(self, cfg: omegaconf.DictConfig, usable_gpus: List[int]):
        super().__init__(cfg)
        self.usable_gpus, self.usable_gpus_str = usable_gpus, ",".join(map(str, sorted(usable_gpus)))
        self.visible_gpus = usable_gpus  # Override the visible GPUs, because worker is launched on the node
        os.environ["CUDA_VISIBLE_DEVICES"] = self.usable_gpus_str  # This env will be used in Popen subprocesses
        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

    def start(self) -> Tuple[str, List[int]]:  # Start the SGLang server on this rollout worker, return Address & GPUs
        sglcfg = self.cfg.sglang  # Short alias
        self.sgl_process, self.port = sglang.utils.launch_server_cmd(" ".join([
            f"python -m sglang.launch_server --model {self.cfg.model.name} --dtype {sglcfg.dtype} --host 0.0.0.0",
            f"--log-level-http warning --enable-metrics",
            f"--tp {len(self.usable_gpus)} --mem-fraction-static {sglcfg.mem_fraction_static}",
            f"--kv-cache-dtype {sglcfg.kv_cache_dtype}" if sglcfg.get("kv_cache_dtype", "") else "",
            f"--dp {len(self.usable_gpus)} --enable-dp-attention" if sglcfg.enable_dp_attn else "",
            f"--enable-memory-saver" if self.cfg.allocation.colocation else "",
            f"--quantization {sglcfg.quantization}" if sglcfg.get("quantization", "") else "",
            f"--torchao-config {sglcfg.torchao_config}" if sglcfg.get("torchao_config", "") else "",
            f"--kv-cache-dtype {sglcfg.kv_cache_dtype}" if sglcfg.get("kv_cache_dtype", "") else "",
        ]))
        sglang.utils.wait_for_server(f"http://{self.addr}:{self.port}")
        log.info(f"SGLang is ready at address {self.addr}:{self.port}, GPUs: {self.usable_gpus_str}")
        return f"{self.addr}:{self.port}"

    def dist_init_weights_update_group(self, master_addr: str, master_port: int, rank_offset: int, world_size: int,
                                  group_name: str, backend: str = "nccl"):
        req = make_request_or_die(f"http://{self.addr}:{self.port}/init_weights_update_group", payload={
                "master_address": master_addr, "master_port": master_port, "rank_offset": rank_offset,
                "world_size": world_size, "group_name": group_name, "backend": backend},
            fail_msg=f"Failed to init weights update group on {self.addr}:{self.port}")
        log.info(f"Initialized weights update group {group_name} on {self.addr}:{self.port}.")

    def update_weights_from_distributed(self, names: List[str], dtypes: List[str], shapes: List[Tuple[int]],
                                        group_name: str, pause_generation: bool = False):
        if pause_generation: make_request_or_die(f"http://{self.addr}:{self.port}/pause_generation")
        make_request_or_die(f"http://{self.addr}:{self.port}/update_weights_from_distributed", payload={
                "names": names, "dtypes": [str(dtype).replace("torch.", "") for dtype in dtypes], "shapes": shapes,
                "group_name": group_name, "flush_cache": False},
            fail_msg=f"Failed to update weights from distributed on {self.addr}:{self.port}")
        if pause_generation: make_request_or_die(f"http://{self.addr}:{self.port}/continue_generation")

    def update_weights_from_tensor(self, ts_metadata, pause_generation: bool = False):
        if pause_generation: make_request_or_die(f"http://{self.addr}:{self.port}/pause_generation")
        make_request_or_die(f"http://{self.addr}:{self.port}/update_weights_from_tensor", payload={
                "serialized_named_tensors": ts_metadata, "load_format": "flattened_bucket", "flush_cache": False},
            fail_msg=f"Failed to update weights from tensor on {self.addr}:{self.port}")
        if pause_generation: make_request_or_die(f"http://{self.addr}:{self.port}/continue_generation")

    def release_memory_occupation(self, tags: List[str] | None = None):
        make_request_or_die(f"http://{self.addr}:{self.port}/release_memory_occupation", payload={
            "tags": tags}, fail_msg=f"Failed to release memory occupation on {self.addr}:{self.port}")
        log.info(f"Released memory occupation on {self.addr}:{self.port} for tags {tags}.")

    def resume_memory_occupation(self, tags: List[str] | None = None):
        make_request_or_die(f"http://{self.addr}:{self.port}/resume_memory_occupation", payload={
            "tags": tags}, fail_msg=f"Failed to resume memory occupation on {self.addr}:{self.port}")
        log.info(f"Resumed memory occupation on {self.addr}:{self.port} for tags {tags}.")

    def shutdown(self):
        if hasattr(self, "sgl_process"): sglang.utils.terminate_process(self.sgl_process)
        super().shutdown()
        log.info(f"RolloutWorker on Node {self.node_id}, Addr {self.addr}, GPUs {self.usable_gpus_str} is closed.")

def start_sgl_router(rollout_addresses: List[str]):
    process, port = sglang.utils.launch_server_cmd("python -m sglang_router.launch_router --host 0.0.0.0 " +
        f"--worker-urls " + " ".join(["http://" + addr for addr in rollout_addresses]))
    sglang.utils.wait_for_server(f"http://{ray.util.get_node_ip_address()}:{port}")
    log.info(f"SGLang router is ready at address {ray.util.get_node_ip_address()}:{port}")
    return process, f"{ray.util.get_node_ip_address()}:{port}"

#----------------------------------------------------------------------------------------------------------------------
# Data manager worker and Advantage calculation
#----------------------------------------------------------------------------------------------------------------------

def group_advantage(group_df: pd.DataFrame, div_std: bool = True):  # Group advantage as described in GRPO/GSPO papers
    adv = group_df["reward"] - group_df["reward"].mean()
    return adv / (group_df["reward"].std() + 1e-6) if div_std else adv  # Dr. GRPO (https://arxiv.org/pdf/2503.20783)

def karmarkar_karp(numbers: List[int], num_parts: int):
    # Reference: # https://en.wikipedia.org/wiki/Largest_differencing_method
    assert len(numbers) >= num_parts > 0, "Need at least as many numbers as parts, and at least 1 part."
    if num_parts == 1: return [0] * len(numbers), [list(range(len(numbers)))], [sum(numbers)]
    partitions, heap_sz, partition_assignment = [], 0, [-1] * len(numbers)
    for i in range(len(numbers)):
        this_partition, this_sizes = [[] for _ in range(num_parts - 1)] + [[i]], [0] * (num_parts - 1) + [numbers[i]]
        heapq.heappush(partitions, (-numbers[i], heap_sz := heap_sz + 1, this_partition, this_sizes))
    for k in range(len(numbers) - 1):
        (_, _, p1, p1_sum), (_, _, p2, p2_sum) = heapq.heappop(partitions), heapq.heappop(partitions)
        new_sizes = [p1_sum[j] + p2_sum[num_parts - j - 1] for j in range(num_parts)]
        new_partition = [p1[j] + p2[num_parts - j - 1] for j in range(num_parts)]
        indices = sorted(range(len(new_sizes)), key=new_sizes.__getitem__)
        new_sizes, new_partition = [new_sizes[i] for i in indices], [new_partition[i] for i in indices]
        heapq.heappush(partitions, (-(new_sizes[-1] - new_sizes[0]), heap_sz := heap_sz + 1, new_partition, new_sizes))
    for group_id, group in enumerate(final_partition := partitions[0][2]):
        for i in group: partition_assignment[i] = group_id
    return partition_assignment, final_partition, (partition_sums := partitions[0][3])

def first_fit_decreasing(numbers: List[int], bin_capacity: int) -> Tuple[List[int], List[List[int]]]:
    # Reference: https://www.geeksforgeeks.org/dsa/bin-packing-problem-minimize-number-of-used-bins/
    assert all(w <= bin_capacity for w in numbers), "Some item is larger than bin capacity"
    items = sorted(enumerate(numbers), key=lambda x: x[1], reverse=True)
    bin_rem, bins, assignment = [], [], [-1] * len(numbers)
    for idx, w in items:
        j = next((j for j, r in enumerate(bin_rem) if r >= w), None)
        if j is None: bin_rem, bins, assignment[idx] = bin_rem + [bin_capacity - w], bins + [[idx]], len(bins)
        else: bin_rem[j], bins[j], assignment[idx] = bin_rem[j] - w, bins[j] + [idx], j
    return assignment, bins

def assign_to_substeps_and_trainers(batch: pd.DataFrame, n_substeps: int, n_trainers: int) -> pd.DataFrame:
    tasks_info = batch.groupby("task_id", as_index=False)["seq_len"].apply(lambda x: int(sum(sl for sl in x)))
    _, substep_tasks_partition, _ = karmarkar_karp(tasks_info.seq_len.tolist(), n_substeps)
    substep_df = []
    for substep_id, substep_tasks in enumerate(substep_tasks_partition):
        substep_df.append(batch[batch.task_id.isin(tasks_info.iloc[substep_tasks].task_id)].copy())
        substep_df[-1] = substep_df[-1].assign(substep_id=substep_id).reset_index(drop=True)
        substep_df[-1]["trainer_id"], _, _ = karmarkar_karp(substep_df[-1].input_ids.map(len).tolist(), n_trainers)
    return pd.concat(substep_df, ignore_index=True)

def assign_to_grad_accumulation_steps(batch: pd.DataFrame, max_tokens_per_substep: int) -> pd.DataFrame:
    return pd.concat([g.assign(ga_step=first_fit_decreasing(g.seq_len.tolist(), max_tokens_per_substep)[0])
        for _, g in batch.groupby(["substep_id", "trainer_id"], sort=False)], ignore_index=True).reset_index(drop=True)

def rebalance_grad_accumulation_steps(batch: pd.DataFrame) -> pd.DataFrame:
    out = []  # Rebalance GA steps within each substep across trainers using Karmarkar-Karp, to avoid stragglers
    for _, sub in batch.groupby("substep_id", sort=False):
        max_ga, parts = int(sub["ga_step"].max()) + 1 if "ga_step" in sub else 1, []
        for _, g in sub.groupby("trainer_id", sort=False):
            assigns, _, _ = karmarkar_karp(g.seq_len.tolist(), max_ga)
            parts.append(g.assign(ga_step=assigns))
        out.append(pd.concat(parts, ignore_index=False))
    return pd.concat(out, ignore_index=True).reset_index(drop=True)

@ray.remote
class DataManagerWorker(RayAwareWorker):
    def __init__(self, cfg: omegaconf.DictConfig):
        super().__init__(cfg)

    def start(self, output_dir: pathlib.Path, num_trainers: int, current_train_step: int):
        assert self.cfg.data.tasks_selected_per_batch % num_trainers == 0, "Trainers must divide selected batch."
        self.output_dir, _ = output_dir, (output_dir / "data").mkdir(parents=True, exist_ok=True)

        # task_stats holds the metadata of all tasks and usage stats
        if not (output_dir / "data" / "task_stats.parquet").exists():
            self.task_stats = pd.read_parquet(self.cfg.data.data_path).assign(
                visit_count=0, last_visit_step=-1, rollouts_available=0)
        else: self.task_stats = pd.read_parquet(output_dir / "data" / "task_stats.parquet")  # Load cached stats

        # rollouts_store stores completed rollouts from actors
        self.rollouts_store = pd.DataFrame(columns=["task_id", "text", "input_ids", "logprobs", "reward", "start_step",
                                                    "end_step", "start_time", "end_time", "aborted"])
        self.batch = None  # Current batch being prepared for the trainers
        self.actor_requests = dict()  # Map actor_rid -> (task_id, start_step, time)
        self.current_step, self.num_trainers, self.current_step_fresh_rollouts = current_train_step, num_trainers, 0

        # Load existing rollouts from previous run if this is a resumed run
        if self.cfg.data.get("reuse_k_steps", 0) > 0:
            self.last_k_steps_rollout_logs = sorted(
                [f for f in (output_dir / "data").iterdir() if re.match(r"rollout_end_at_(\d+)\.parquet", f.name)],
                key=lambda x: int(re.findall(r"\d+", x.name)[-1]))  # [-self.cfg.data.reuse_k_steps:]
            for f in self.last_k_steps_rollout_logs:
                self.rollouts_store = pd.concat([self.rollouts_store, pd.read_parquet(f)], ignore_index=True)
        log.info(f"DataManager spawned with {len(self.task_stats)} tasks, loaded cache of {len(self.rollouts_store)} "
                 f"rollouts from {self.rollouts_store.task_id.unique()} tasks from previous steps.")

    def actor_get_task(self) -> Tuple[str, Dict[str, Any]]:  # Get a task for the actor to work on (called by actor)
        task = self.task_stats[self.task_stats.visit_count == self.task_stats.visit_count.min()].sample(n=1)
        self.actor_requests[rid := str(uuid.uuid4())] = (task.iloc[0].task_id, self.current_step, pd.Timestamp.now())
        return rid, task.iloc[0].to_dict()

    def actor_return_task_results(self, rid: str, results: List[Dict[str, Any]], task_aborted: bool):
        task_id, start_step, start_time = self.actor_requests.pop(rid, (None, None, None))
        if task_id is None or task_id not in self.task_stats.task_id.values:
            log.warning(f"Received results for unknown or duplicate request ID {rid}. Ignoring.")
            return
        task = self.task_stats[self.task_stats.task_id == task_id].iloc[0].to_dict()
        new_rollouts = pd.DataFrame([{
            "task_id": task["task_id"], "text": r["text"], "logprobs": r["logprobs"], "input_ids": r["input_ids"],
            "seq_len": len(r["input_ids"]), "reward": float(r["reward"]), "aborted": task_aborted,
            "end_time": pd.Timestamp.now(), "start_time": start_time,
            "start_step": start_step, "end_step": self.current_step} for r in results if "reward" in r])
        mask = self.task_stats.task_id.eq(task["task_id"])
        self.task_stats.loc[mask, "visit_count"] = self.task_stats.loc[mask, "visit_count"] + 1
        self.task_stats.loc[mask, "last_visit_step"] = self.current_step
        self.task_stats.loc[mask, "rollouts_available"] = (self.rollouts_store.task_id.eq(task["task_id"]).sum())
        self.rollouts_store = pd.concat([self.rollouts_store, new_rollouts], ignore_index=True)
        if self.current_step_fresh_rollouts == 0 and len(new_rollouts) > 0:
            log.info(f"Step {self.current_step} first rollout from task {task_id}:\n{new_rollouts.iloc[0].text}")
        self.current_step_fresh_rollouts += len(new_rollouts)

    def try_prepare_batch(self) -> Tuple[pd.DataFrame, Dict[str, Any]] | None:  # Prepare next batch if has enough data
        df = self.rollouts_store[self.rollouts_store.aborted == False]  # No aborted
        log.info(f"Trying to prepare batch for step {self.current_step}, have {len(df)} valid rollouts "
                 f"from {len(df.task_id.unique())} tasks, need {self.cfg.data.tasks_selected_per_batch}.")
        df = df[df.end_step <= self.current_step]  # No peek into future rollouts (in case of re-use)
        log.info(f"After filtering future rollouts, have {len(df)} valid rollouts from {len(df.task_id.unique())} "
                 f"tasks for step {self.current_step}.")
        df = df[df.start_step >= self.current_step - self.cfg.data.reuse_k_steps]  # Recent only
        log.info(f"After filtering old rollouts, have {len(df)} valid rollouts from {len(df.task_id.unique())} "
                 f"tasks for step {self.current_step}.")
        df = df.groupby("task_id").filter(lambda x: len(x) >= self.cfg.data.rollouts_per_task)
        if len(df.task_id.unique()) < self.cfg.data.tasks_selected_per_batch:
            log.info(f"Not enough eligible tasks to prepare batch for step {self.current_step}, have "
                     f"{len(df.task_id.unique())} eligible tasks, need "
                     f"{self.cfg.data.tasks_selected_per_batch}.")
            return None  # Not enough eligible tasks

        # Try sample from tasks last end_step (task_id is not the index column)
        task_priority = df.groupby("task_id").agg({"end_step": "max"}).sort_values("end_step", ascending=False)
        selected = task_priority[task_priority.end_step == self.current_step].index.tolist()
        selected = selected[:self.cfg.data.tasks_selected_per_batch]
        if len(selected) < self.cfg.data.tasks_selected_per_batch:
            if len(task_priority) - len(selected) < self.cfg.data.tasks_selected_per_batch - len(selected):
                log.info(f"Not enough tasks to sample {self.cfg.data.tasks_selected_per_batch} for step "
                         f"{self.current_step}, have {len(task_priority)} eligible tasks, "
                         f"{len(selected)} selected from step {self.current_step}.")
                return None  # Not enough tasks to sample from
            selected += task_priority[~task_priority.index.isin(selected)].sample(
                n=self.cfg.data.tasks_selected_per_batch - len(selected), replace=False).index.tolist()
        batch = pd.concat([df[df.task_id == t].sample(n=self.cfg.data.rollouts_per_task) for t in selected])

        # Assert prepared batch is valid in terms of size and trainer divisibility
        assert len(batch) == self.cfg.data.tasks_selected_per_batch * self.cfg.data.rollouts_per_task
        log.info(f"Prepared batch for step {self.current_step} with {len(batch)} rollouts from "
                 f"{len(batch.task_id.unique())} tasks, assigned to {self.num_trainers} trainers.")

        # Assign advantages and other fields for GRPO/GSPO here, not in trainers, because we broke task boundaries
        batch["advantage"] = batch.groupby("task_id", group_keys=False).apply(
            group_advantage, div_std=not self.cfg.trainer.loss.dr_grpo.unbias_advantage)
        batch["group_sz"] = batch.groupby("task_id")["task_id"].transform("size")

        # Solve various bin-packing problems to balance load across substeps, trainers, and grad accumulation steps
        batch = assign_to_substeps_and_trainers(batch, self.cfg.trainer.n_mini_batch_steps, self.num_trainers)
        batch = assign_to_grad_accumulation_steps(batch, self.cfg.trainer.max_tokens_per_gpu)
        batch = rebalance_grad_accumulation_steps(batch)

        # Return the prepared batch and calculate some stats. No need to check division by zero, as len(batch) > 0
        cur_df = self.rollouts_store[self.rollouts_store.end_step == self.current_step]
        return batch, {f"data/{k}": v.item() if hasattr(v, "item") else v for k, v in {
            "batch/size": len(batch), "gen/rollouts": len(cur_df), "gen/aborted_frac": cur_df.aborted.mean(),
            **{f"gen/seq_len/{fn}": cur_df.input_ids.map(len).aggregate(fn) for fn in ["min", "max", "mean", "sum"]},
            **{f"batch/rewards/{fn}": batch.reward.aggregate(fn) for fn in ["min", "max", "mean"]},
            **{f"batch/advantages/{fn}": batch.advantage.aggregate(fn) for fn in ["min", "max", "mean"]}}.items()}

    def increment_training_step(self):
        filename = self.output_dir / "data" / f"rollout_end_at_{self.current_step:06d}.parquet"
        self.rollouts_store[self.rollouts_store.end_step == self.current_step].to_parquet(filename, index=False)
        self.rollouts_store = self.rollouts_store[
            self.rollouts_store.end_step >= self.current_step - self.cfg.data.reuse_k_steps].reset_index(drop=True)
        self.current_step, self.current_step_fresh_rollouts = self.current_step + 1, 0
        log.info(f"Incremented to step {self.current_step}, saved rollouts to {filename}.")

@ray.remote
def collect_one_experience(
        task: Dict[str, Any], sgl_addr: str, control_actor_ref: ray.actor.ActorHandle, cfg: omegaconf.DictConfig
        ) -> Dict[str, Any]:  # Spawn an environment and collect one (possibly multi-turn) experience
    from loguru import logger as log  # Needed for Ray remote functions, otherwise pickle error
    env_mod, env_cls = cfg.actor.environment.class_name.rsplit(".", 1)
    environment = getattr(importlib.import_module(env_mod), env_cls)(task=task, **cfg.actor.environment.kwargs)
    messages = [{"role": "system", "content": cfg.actor.system_prompt}] if cfg.actor.system_prompt else []
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
    env_reward, sglang_failed = environment(messages), False  # Initial call to get the first user message
    text, meta_info = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True), {}
    while env_reward is None and not sglang_failed and \
            len([m for m in messages if m.get("role", "") == "assistant"]) < cfg.actor.max_turns:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        request_id = str(uuid.uuid4())
        control_actor_ref.edit_inflight_rids.remote(request_id, action="add")  # Track the request ID
        try:  # Call SGLang to generate the next assistant message
            response_json = make_request_or_die(url=f"http://{sgl_addr}/generate", payload={
                    "text": text, "rid": request_id, "return_logprob": True, "logprob_start_len": 0,
                    "top_logprobs_num": 1, "sampling_params": {
                        "max_new_tokens": cfg.sglang.sampling.max_new_tokens, # "min_p": cfg.sglang.sampling.min_p,
                        "stop": list(cfg.sglang.sampling.stop_words), "temperature": cfg.sglang.sampling.temperature}},
                fail_msg=f"Failed to get generation from SGLang at {sgl_addr}")
            messages.append({"role": "assistant", "content": response_json.get("text", "")})
            meta_info = response_json.get("meta_info", {})  # Contains token logprobs if requested
            final_text = text + messages[-1]["content"]  # Full text including the latest assistant message
        except Exception as e:
            sglang_failed = True
            log.error(f"Error during SGLang generation or environment step: {e}")
        finally:
            control_actor_ref.edit_inflight_rids.remote(request_id, action="remove")  # Remove the request ID
        if not sglang_failed: env_reward = environment(messages)
    if not sglang_failed:
        final_reward = float(env_reward if env_reward is not None else cfg.actor.max_turns_or_empty_reward)
        in_logps, out_logps = meta_info.get("input_token_logprobs", []), meta_info.get("output_token_logprobs", [])
        logps, tids = [x[0] for x in in_logps + out_logps], [x[1] for x in in_logps + out_logps]
        return {"text": final_text, "reward": final_reward, "logprobs": logps, "input_ids": tids}  # logps[0] == None

#----------------------------------------------------------------------------------------------------------------------
# Actor worker
#----------------------------------------------------------------------------------------------------------------------

@ray.remote
class ActorWorker(RayAwareWorker):
    def __init__(self, cfg: omegaconf.DictConfig, sgl_addr: str):
        super().__init__(cfg)
        self.sgl_addr, self._aborted, self._inflight_rids, self._inflight_refs = sgl_addr, False, set(), set()
        self.actor_handle = ray.get_runtime_context().current_actor  # Handle to pass to remote function

    def edit_inflight_rids(self, rid: str, action: str):
        self._inflight_rids.add(rid) if action == "add" else self._inflight_rids.remove(rid)

    def loop(self, data_manager_handle: ray.actor.ActorHandle):
        while not self._aborted:
            actor_rid, task = ray.get(data_manager_handle.actor_get_task.remote())
            results, task_aborted = [], False
            self._inflight_refs = [
                collect_one_experience.options(num_cpus=self.cfg.actor.environment.cpus_per_env).remote(
                    task, self.sgl_addr, self.actor_handle, self.cfg) for _ in range(self.cfg.data.rollouts_per_task)]
            while len(self._inflight_refs) > 0 and not self._aborted:
                done, self._inflight_refs = ray.wait(list(self._inflight_refs), num_returns=1, timeout=1.0)
                if len(done) > 0:
                    try:  # Collect the result, if not None (in case of SGLang failure)
                        if ray.get(done[0]): results.append(ray.get(done[0]))
                    except Exception as e:  # We don't want to throw here, just continue on failure
                        log.error(f"Error {e} caught when collecting experience for task {task}.")
                    if self.should_abort_task(results) and not self._aborted:
                        task_aborted, _ = True, self.abort_inflight_requests()
            data_manager_handle.actor_return_task_results.remote(actor_rid, results, task_aborted)

    def should_abort_task(self, results: List[Dict[str, Any]]) -> bool:
        if self.cfg.actor.get("filter", None) is not None and len(results) > 0:
            all_easy = all([r["reward"] >= self.cfg.actor.filter.easy.reward_threshold for r in results])
            all_hard = all([r["reward"] <= self.cfg.actor.filter.hard.reward_threshold for r in results])
            return (all_easy and len(results) >= self.cfg.actor.filter.easy.drop_after_rollouts) or \
                   (all_hard and len(results) >= self.cfg.actor.filter.hard.drop_after_rollouts)
        return False  # No dropout, or not enough results yet

    def abort_inflight_requests(self):
        [requests.post(f"http://{self.sgl_addr}/abort_request", data={"rid": r}) for r in self._inflight_rids]
        [ray.cancel(ref, force=False) for ref in self._inflight_refs]  # Cancel Ray tasks with KeyboardInterrupt
        self._inflight_rids, self._inflight_refs = set(), set()  # Clear the tracked sets

    def shutdown(self):  # Halt all ongoing tasks and stop the actor loop (somewhat) gracefully
        self._aborted, _ = True, self.abort_inflight_requests()
        super().shutdown()

#----------------------------------------------------------------------------------------------------------------------
# Main program (controller)
#----------------------------------------------------------------------------------------------------------------------

def wait_for_batch(data_manager: ray.actor.ActorHandle) -> pd.DataFrame:
    wait_time_in_secs = 0
    while (batch_and_metrics := ray.get(data_manager.try_prepare_batch.remote())) is None:
        time.sleep(1)  # Wait a bit before trying again if not enough data yet
        if (wait_time_in_secs := wait_time_in_secs + 1) % 30 == 0:
            log.warning(f"Waiting for batch to be ready... {wait_time_in_secs}s elapsed.")
    return batch_and_metrics

def get_train_infer_workers(trainer: ray.actor.ActorClass, rollout: ray.actor.ActorClass, cfg: omegaconf.DictConfig):
    # Leverage `placement_group` to allocate GPUs on each node (PACK ensures least nodes used)
    sgl_pg = train_pg = placement_group([{"GPU": 1, "CPU": 1}] * cfg.allocation.trainer_gpus, strategy="PACK")
    if not cfg.allocation.colocation:
        sgl_pg = placement_group([{"GPU": 1, "CPU": 1}] * cfg.allocation.rollout_gpus, strategy="PACK")
    if cfg.allocation.colocation: ray.get(train_pg.ready()), ray.get(sgl_pg.ready())

    # Discover the node IDs and GPU IDs of all nodes in the cluster.
    discover = ray.remote(num_gpus=1)(lambda: (ray.get_runtime_context().get_node_id(), int(ray.get_gpu_ids()[0])))
    node_gpus, nids_gids = {}, ray.get([discover.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
        placement_group=sgl_pg, placement_group_bundle_index=i)).remote() for i in range(sgl_pg.bundle_count)])
    [node_gpus.setdefault(tr[0], []).append(tr[1]) for tr in nids_gids]

    # Assign one rollout actor per node, and one trainer per GPU (just like torchrun).
    trainer_ranks = [trainer.options(num_cpus=0, num_gpus=1, scheduling_strategy=PlacementGroupSchedulingStrategy(
        placement_group=train_pg, placement_group_bundle_index=i)).remote(cfg) for i in range(train_pg.bundle_count)]
    rollout_ranks = [rollout.options(num_cpus=1, num_gpus=0, scheduling_strategy=NodeAffinitySchedulingStrategy(
        node_id=node_id, soft=False)).remote(cfg, usable_gpus=gpu_ids) for node_id, gpu_ids in node_gpus.items()]
    log.info(f"Node GPUs: {node_gpus}\nPlacement group table:\n{placement_group_table(train_pg)}")
    return trainer_ranks, rollout_ranks  # Returns the actor handles

def weight_sync_init(trainers: List[ray.actor.ActorHandle], rollouts: List[ray.actor.ActorHandle], colocation: bool):
    if colocation:  # Use IPC for weight sync between trainers and rollouts
        trainer_infos = ray.get([t.get_info.remote() for t in trainers])
        rollout_infos = ray.get([r.get_info.remote() for r in rollouts])
        rollout_nid_gpus = [(r, i["nid"], i["gpus"]) for i, r in zip(rollout_infos, rollouts)]
        dist_rank_groups = [  # Discover and group dist ranks that matches rollout GPUs
            (r, [ti["dist_rank"] for ti in trainer_infos if (ti["nid"] == r_nid and ti["gpus"][0] in r_gpus)])
            for r, r_nid, r_gpus in rollout_nid_gpus]
        trainer_rollout_ranks = [  # Map each trainer to its dist rank group for IPC
            [(r, g) for r, g in dist_rank_groups if ti["dist_rank"] in g] for ti in trainer_infos]
        assert all(len(g) == 1 for g in trainer_rollout_ranks), "Each trainer must map to exactly one group."
        ray.get([t.init_ipc_weight_update_group.remote(rollout_ref=g[0][0], ranks=g[0][1])
             for g, t in zip(trainer_rollout_ranks, trainers)])
    else:  # Use NCCL for weight sync between trainers and rollouts, without having to map GPU IDs
        ray.get([trainers[0].dist_init_weights_update_group.remote(rollouts, "weight_sync_group")])

def sync_weights(trainers: List[ray.actor.ActorHandle], colocate: bool, pause_generation: bool = True):
    if colocate:  # Colocation mode, use IPC handles to sync
        ray.get([t.ipc_sync_rollout_weights.remote(pause_generation) for t in trainers])
    else: ray.get([t.dist_sync_weights_to_rollout_engines.remote(pause_generation) for t in trainers])

@click.command()
@click.option('-c', '--config_file', type=click.Path(exists=True, file_okay=True, dir_okay=False, resolve_path=True))
@click.option('-o', '--output_dir', type=click.Path(file_okay=False, dir_okay=True, resolve_path=True),
              help="Should be on a shared FS if using multiple nodes")
@click.option('-a', '--ray_address', type=str, default='local', help='Ray cluster address, default to local')
def train(config_file: str, output_dir: str, ray_address: str):
    cfg, output_dir = omegaconf.OmegaConf.load(config_file), pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.get("wandb", None): wandb_run = wandb.init(project=cfg.wandb.project, dir=output_dir)
    ray.init(address=ray_address, log_to_driver=True, include_dashboard=True, dashboard_host="0.0.0.0")
    log.info(f"Ray cluster resources: {ray.cluster_resources()}")

    # Allocate resources for rollout and trainer workers
    trainer_workers, sgl_workers = get_train_infer_workers(TrainerWorker, RolloutWorker, cfg=cfg)
    log.info(f"Trainer workers: {trainer_workers}\nRollout workers: {sgl_workers}")
    if not cfg.get("debug", {}).get("trainer_only", False):  # SGLang is disabled in trainer debug mode
        sglang_addrs_refs = [rollout.start.remote() for rollout in sgl_workers]

    # Start the trainers ONLY after the rollout workers are ready
    train_master_addr, train_master_port = ray.get(trainer_workers[0].get_addr_freeport.remote())
    master_addr = f"{train_master_addr}:{train_master_port}"
    ray.get([trainer.start.remote(master_addr, len(trainer_workers), r) for r, trainer in enumerate(trainer_workers)])

    # Load latest checkpoint if exists
    if (latest_ckpt := output_dir / "latest_checkpoint").exists():
        ckpt_path = pathlib.Path(latest_ckpt.read_text().strip())
        start_global_step = json.loads((ckpt_path / "meta.json").read_text())["global_step"] + 1
        ray.get([trainer.load_checkpoint.remote(ckpt_path) for trainer in trainer_workers])
        log.info(f"Resumed from checkpoint {ckpt_path} at step {start_global_step}.")
    else: start_global_step = 0

    if not cfg.get("debug", {}).get("trainer_only", False):
        # Wait for SGLang rollout workers to be ready, then start weight sync groups
        sglang_addrs = ray.get(sglang_addrs_refs)
        router_proc, sgl_addr = start_sgl_router(sglang_addrs) if len(sglang_addrs) > 1 else (None, sglang_addrs[0])
        log.info(f"SGLang rollout workers: {sglang_addrs}, router: {sgl_addr}, coloc: {cfg.allocation.colocation}")
        weight_sync_init(trainer_workers, sgl_workers, cfg.allocation.colocation)
        log.info("Weight sync groups initialized.")

    # Create the actor workers (for rollouts) and the data manager (for tasks and rollouts) to begin rollouts ASAP
    data_manager = DataManagerWorker.options(num_cpus=1).remote(cfg)
    ray.get(data_manager.start.remote(output_dir, len(trainer_workers), current_train_step=start_global_step))
    if not cfg.get("debug", {}).get("trainer_only", False):  # Actors are not needed in trainer debug mode
        actor_workers = [ActorWorker.options(num_cpus=0).remote(cfg, sgl_addr) for _ in range(cfg.actor.num_actors)]

    # Main training loop
    for global_step in range(start_global_step, cfg.trainer.n_global_steps):
        if not cfg.get("debug", {}).get("trainer_only", False):
            # Update SGLang engines with new weights before each training step
            wsync_start_time = time.perf_counter()
            sync_weights(trainer_workers, cfg.allocation.colocation, pause_generation=True)
            wsync_time = time.perf_counter() - wsync_start_time
            log.info(f"Weight synchronization completed in {wsync_time:.2f}s.")
            if global_step == start_global_step:  # Start the actors only after the first weight sync is done
                log.info("Starting all actor workers to begin rollouts.")
                [actor.loop.remote(data_manager) for actor in actor_workers]  # Start the actor loops without waiting
        else: wsync_time = 0.0

        # Wait for a new batch to be ready
        data_wait_start_time = time.perf_counter()
        global_batch, data_metrics = wait_for_batch(data_manager)  # Wait until a new batch is ready
        data_wait_time = time.perf_counter() - data_wait_start_time
        log.info(f"Waited for {data_wait_time:.2f}s. Train step {global_step} with {len(global_batch)} rollouts.")
        ray.get(data_manager.increment_training_step.remote())  # Prepare to move to the next training step
        show_cols = ['task_id', 'trainer_id', 'substep_id', 'ga_step', 'reward', 'group_sz', 'advantage', 'seq_len']
        log.info(f"Training batch:\n{global_batch[show_cols]}\n")

        # Distribute the batch to trainers and perform training steps, then log metrics to WandB
        train_start_time = time.perf_counter()
        train_metrics = ray.get([
            trainer.train_global_step.remote(global_batch[global_batch.trainer_id == i].reset_index(drop=True))
            for i, trainer in enumerate(trainer_workers)])
        train_time = time.perf_counter() - train_start_time
        stuff_to_log = {"train/global_step": global_step, "train/data_wait_time": data_wait_time,
                        "train/weight_sync_time": wsync_time, }
        stuff_to_log.update(data_metrics)
        stuff_to_log.update(pd.concat([pd.DataFrame(m) for m in train_metrics], ignore_index=True).mean().to_dict())
        stuff_to_log["rollout/sample"] = wandb.Table(
            columns=["task_id", "reward", "advantage", "text"],
            data=global_batch.sample(n=1)[["task_id", "reward", "advantage", "text"]].values.tolist())
        if cfg.get("wandb", None): wandb.log(stuff_to_log)
        log.info(f"Completed training step {global_step} in {train_time:.2f}s. Metrics: {stuff_to_log}")

        # Save checkpoints every cfg.trainer.save_freq steps, including step 0
        if (global_step + 1) % cfg.trainer.save_freq == 0:
            ckpt_dir, ckpt_time_start = output_dir / "checkpoints" / f"step_{global_step:06d}", time.perf_counter()
            ray.get([trainer.save_checkpoint.remote(ckpt_dir) for trainer in trainer_workers])
            (ckpt_dir / "meta.json").write_text(json.dumps({"global_step": global_step}))
            (output_dir / "latest_checkpoint").write_text(str(ckpt_dir))
            ckpt_time = time.perf_counter() - ckpt_time_start
            log.info(f"Saved checkpoint at step {global_step} to {ckpt_dir} in {ckpt_time:.2f}s.")

    # Cleanup and shutdown
    if not cfg.get("debug", {}).get("trainer_only", False):
        [actor.shutdown.remote() for actor in actor_workers]  # Abort all actors first to stop new rollouts
        if router_proc is not None: sglang.utils.terminate_process(router_proc)
        ray.get([rollout.shutdown.remote() for rollout in sgl_workers])
    ray.get([trainer.shutdown.remote() for trainer in trainer_workers])
    empty_cache_and_collect()
    if cfg.get("wandb", None): wandb_run.finish()
    ray.shutdown()

if __name__ == "__main__": train()  # Run the main training function, if this script is executed directly
