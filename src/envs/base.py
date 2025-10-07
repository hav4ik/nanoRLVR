import abc
from typing import Any, Dict, List


class BaseEnvironment(abc.ABC):  # Base environment class for RL tasks
    def __init__(self, task: Dict[str, Any], required_keys: List[str] = []):
        assert all(k in task for k in required_keys), f"Task must contain keys: {required_keys}"
        self.task = task

    @abc.abstractmethod
    def __call__(self, messages: List[Dict[str, str]]) -> float | None:
        return NotImplemented
