import re
from envs.base import BaseEnvironment
from typing import Any, Dict, List
from loguru import logger as log
from math_verify.metric import math_metric
from math_verify.parser import LatexExtractionConfig, ExprExtractionConfig


class MathCotEnvironment(BaseEnvironment):
    INSTRUCTIONS = {"boxed": " Please reason step by step, and put your final answer within \\boxed{}.",
                    "gsm8k": " Let's think step by step and output the final answer after \"####\"."}

    def __init__(self, task: Dict[str, Any], correct: float = 1.0, incorrect: float = -1.0, mode: str = "boxed"):
        super().__init__(task, required_keys=["task_id", "question", "answer"])
        assert mode in ["boxed", "gsm8k"], f"Unsupported mode: {mode}"
        self.correct, self.incorrect, self.mode = correct, incorrect, mode

    def __call__(self, messages: List[Dict[str, str]]) -> float | None:
        # Add the initial user message if not present
        if not any(m.get("role", "") == "user" for m in messages) and len(messages) <= 1:
            messages.append({"role": "user", "content": str(self.task["question"]) + self.INSTRUCTIONS[self.mode]})
            return messages, None  # Send messages back for the actor to generate response

        # Verify the final answer from the assistant's last message and return the reward
        if messages[-1].get("role", "") == "assistant":
            response = messages[-1].get("content", "")[-300:]  # Use only the last 300 chars for verification
            if self.mode == "boxed":  # Use math_verify for LaTeX boxed answer verification
                verify_func = math_metric(
                    gold_extraction_target=(LatexExtractionConfig(), ),
                    pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()))
                answer_boxed = "\\boxed{" + self.task["answer"] + "}"  # Wrap the ground truth in \boxed{} format
                try:
                    ret_score, _ = verify_func([answer_boxed], [response])
                    ret_score = {1: self.correct, 0: self.incorrect}.get(int(ret_score), self.incorrect)
                except Exception as e:
                    ret_score = self.incorrect  # Parsing or other error, treat as incorrect
                    log.error(f"Error in math verification: {e}")
                return float(ret_score)
            elif self.mode == "gsm8k":  # Use regex to extract final answer after '####'
                solutions = re.findall("#### (\\-?[0-9\\.\\,]+)", response)
                final_answer = None if len(solutions) == 0 else solutions[-1].replace(",", "").replace("$", "")
                score = float(self.correct) if str(final_answer) == str(self.task["answer"]) else float(self.incorrect)
                return messages, score
        else:  # The last message is not from assistant
            raise ValueError(f"The last message must be from the assistant!\n{messages}")