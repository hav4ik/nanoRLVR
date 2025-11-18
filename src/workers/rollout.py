import sglang, ray, omegaconf, os, requests
from loguru import logger as log
from typing import Dict, List, Callable, Any, Tuple  # Type hints for better code clarity
from workers.base import RayAwareWorker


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
            f"--log-level-http warning --enable-metrics --enable-priority-scheduling",
            f"--tp {len(self.usable_gpus)} --mem-fraction-static {sglcfg.mem_fraction_static}",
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
        requests.post(f"http://{self.addr}:{self.port}/init_weights_update_group", json={
            "master_address": master_addr, "master_port": master_port, "rank_offset": rank_offset,
            "world_size": world_size, "group_name": group_name, "backend": backend})

    def update_weights_from_distributed(
            self, names: List[str], dtypes: List[str], shapes: List[Tuple[int]], group_name: str):
        requests.post(f"http://{self.addr}:{self.port}/pause_generation")
        requests.post(f"http://{self.addr}:{self.port}/update_weights_from_distributed", json={
                "names": names, "dtypes": [str(dtype).replace("torch.", "") for dtype in dtypes], "shapes": shapes,
                "group_name": group_name, "flush_cache": False})
        requests.post(f"http://{self.addr}:{self.port}/continue_generation")

    def update_weights_from_tensor(self, ts_metadata):
        requests.post(f"http://{self.addr}:{self.port}/pause_generation")
        requests.post(f"http://{self.addr}:{self.port}/update_weights_from_tensor", json={
                "serialized_named_tensors": ts_metadata, "load_format": "flattened_bucket", "flush_cache": False})
        requests.post(f"http://{self.addr}:{self.port}/continue_generation")

    def release_memory_occupation(self, tags: List[str] | None = None):
        requests.post(f"http://{self.addr}:{self.port}/release_memory_occupation", json={"tags": tags})
        log.info(f"Released memory occupation on {self.addr}:{self.port} for tags {tags}.")

    def resume_memory_occupation(self, tags: List[str] | None = None):
        requests.post(f"http://{self.addr}:{self.port}/resume_memory_occupation", json={"tags": tags})
        log.info(f"Resumed memory occupation on {self.addr}:{self.port} for tags {tags}.")

    def shutdown(self):
        if hasattr(self, "sgl_process"): sglang.utils.terminate_process(self.sgl_process)
        log.info(f"RolloutWorker on Node {self.node_id}, Addr {self.addr}, GPUs {self.usable_gpus_str} is closed.")

def start_sgl_router(rollout_addresses: List[str]):
    process, port = sglang.utils.launch_server_cmd("python -m sglang_router.launch_router --host 0.0.0.0 " +
        f"--worker-urls " + " ".join(["http://" + addr for addr in rollout_addresses]))
    sglang.utils.wait_for_server(f"http://{ray.util.get_node_ip_address()}:{port}")
    log.info(f"SGLang router is ready at address {ray.util.get_node_ip_address()}:{port}")
    return process, f"{ray.util.get_node_ip_address()}:{port}"