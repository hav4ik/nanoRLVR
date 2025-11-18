import abc, omegaconf, ray
from typing import Any, Dict
from loguru import logger as log


class RayAwareWorker(abc.ABC):  # Base class that contains common utilities for all Ray remote workers
    def __init__(self, cfg: omegaconf.DictConfig):
        self.node_id, self.addr = ray.get_runtime_context().get_node_id(), ray.util.get_node_ip_address()
        self.cfg, self.visible_gpus = cfg.copy(), ray.get_gpu_ids()
        log.debug(f"{self.__class__.__name__}: Node={self.node_id}, Addr={self.addr}, GPUs={self.visible_gpus}")

    def get_info(self) -> Dict[str, Any]: return {"addr": self.addr, "nid": self.node_id, "gpus": self.visible_gpus}
    def shutdown(self): raise NotImplementedError("shutdown() must be implemented by subclasses!")
