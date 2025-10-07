from envs.base import BaseEnvironment
from typing import Any, Dict, List
from loguru import logger as log


class MathCotEnvironment(BaseEnvironment):
    def __init__(self, task: Dict[str, Any], correct: float = 1.0, incorrect: float = -1.0):
        super().__init__(task, required_keys=["task_id", "question", "answer"])
        self.correct, self.incorrect = correct, incorrect

    def __call__(self, messages: List[Dict[str, str]]) -> float | None:
        from math_verify.metric import math_metric
        from math_verify.parser import LatexExtractionConfig, ExprExtractionConfig
        if not any(m.get("role", "") == "user" for m in messages) and len(messages) <= 1:
            messages.append({"role": "user", "content": str(self.task["question"])})  # Initial user message
            return None  # Send messages back for the actor to generate response
        if messages[-1].get("role", "") == "assistant":
            response = messages[-1].get("content", "")[-300:]  # Use only the last 300 chars for verification
            verify_func = math_metric(
                gold_extraction_target=(LatexExtractionConfig(), ),
                pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()))
            answer_boxed = "\\boxed{" + self.task["answer"] + "}"  # Wrap the ground truth in \boxed{} format
            try:
                ret_score, _ = verify_func([answer_boxed], [response])
                ret_score = {1: self.correct, 0: self.incorrect}.get(int(ret_score), self.incorrect)
            except Exception as e:
                # Import logger locally to avoid global logger with file handles
                ret_score = self.incorrect  # Parsing or other error, treat as incorrect
                log.error(f"Error in math verification: {e}")
            return float(ret_score)
        raise ValueError(f"The last message must be from the assistant!\n{messages}")
