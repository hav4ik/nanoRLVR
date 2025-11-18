import importlib, ray, omegaconf, uuid, asyncio, httpx
from workers.base import RayAwareWorker
from typing import Any, Dict, List
from transformers import AutoTokenizer
from loguru import logger as log
from collections import defaultdict


async def post_or_die(url: str, payload: Dict[str, Any] = {}, timeout=None) -> Dict[str, Any]:
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            raise RuntimeError(f"{url} failed: {e}") from e


@ray.remote
class AsyncActorWorker(RayAwareWorker):
    def __init__(self, cfg: omegaconf.DictConfig, sgl_addr: str):
        super().__init__(cfg)
        self.sgl_addr, self._terminated = sgl_addr, False
        self._inflight_rids, self._inflight_refs = defaultdict(set), defaultdict(set)
        env_module, env_class_name = cfg.actor.environment.class_name.rsplit(".", 1)
        self.env_class = getattr(importlib.import_module(env_module), env_class_name)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)  # Warning: call it too much, may rate limit

    def edit_inflight_rids(self, task_id: str, sgl_request_id: str, action: str):
        if action == "add": self._inflight_rids[task_id].add(sgl_request_id)
        else: self._inflight_rids[task_id].remove(sgl_request_id)

    async def loop(self, data_manager_handle: ray.actor.ActorHandle):
        while not self._terminated:
            tasks = await data_manager_handle.actor_get_tasks.remote()
            task_ids = set([task["task_id"] for task in tasks])
            log.info(f"Actor received {len(tasks)} tasks to process: {task_ids}")
            results, task_aborted = defaultdict(list), defaultdict(bool)
            assert len(self._inflight_refs) == 0 and len(self._inflight_rids) == 0, "Inflight requests not cleared!"
            train_n, eval_n = self.cfg.data.rollouts_per_task, self.cfg.data.eval_rollouts_per_task
            self._inflight_refs = {  # Dict of {task_id: set[asyncio.Task]}
                task["task_id"]: set([asyncio.create_task(self.collect_one_experience(task))
                for _ in range(train_n if task["mode"] == "train" else eval_n)]) for task in tasks}
            returned_tasks = set()

            for fut in asyncio.as_completed([f for futures in self._inflight_refs.values() for f in futures]):
                try:
                    # result = await fut
                    if (result := await fut) is not None: results[result["task_id"]].append(result)
                except asyncio.CancelledError:
                    log.info(f"Rollout task was cancelled.")
                except Exception as e:
                    log.error(f"Error {e} caught when collecting experience.")
                for task_id in task_ids - returned_tasks:
                    if len(results[task_id]) == 0: continue  # No point in checking for tasks with no results yet
                    if self.should_abort_task(results, task_id):
                        await self.abort_inflight_requests([task_id])
                        task_aborted[task_id] = True
                    if self.is_task_finished(task_id):
                        for r in results[task_id]: r.update({"aborted": task_aborted[task_id]})
                        await data_manager_handle.actor_return_task_results.remote(results[task_id])
                        returned_tasks.add(task_id)
            self._inflight_rids, self._inflight_refs = defaultdict(set), defaultdict(set)  # Clear the tracked sets

    def should_abort_task(self, results: Dict[str, List[Dict[str, Any]]], task_id: str) -> bool:
        if self.cfg.actor.get("filter", None) is not None and len(results[task_id]) > 0:
            all_easy = all([r["reward"] >= self.cfg.actor.filter.easy.reward_threshold for r in results[task_id]])
            all_hard = all([r["reward"] <= self.cfg.actor.filter.hard.reward_threshold for r in results[task_id]])
            return (all_easy and len(results[task_id]) >= self.cfg.actor.filter.easy.drop_after_rollouts) or \
                   (all_hard and len(results[task_id]) >= self.cfg.actor.filter.hard.drop_after_rollouts)
        return False  # No dropout, or not enough results yet

    def is_task_finished(self, task_id: str) -> bool:
        refs = set(self._inflight_refs.get(task_id, []))
        return len(refs) > 0 and all([r.done() for r in refs])

    async def abort_inflight_requests(self, task_ids: List[str] | None = None):  # If `task_ids` is None, abort all
        task_ids = set(task_ids) if task_ids is not None else set(tid for tid in self._inflight_rids)
        for task_id in task_ids:
            rids, refs = self._inflight_rids[task_id], self._inflight_refs[task_id]
            await asyncio.gather(*[post_or_die(f"http://{self.sgl_addr}/abort_request", {"rid": r}) for r in rids])
            for t in self._inflight_refs[task_id]: t.cancel()
            await asyncio.gather(*refs, return_exceptions=True)

    async def shutdown(self):  # Halt all ongoing tasks and stop the actor loop (somewhat) gracefully
        self._terminated, _ = True, await self.abort_inflight_requests()

    async def collect_one_experience(self, task: Dict[str, Any]) -> Dict[str, Any]:
        environment = await asyncio.to_thread(lambda: self.env_class(task=task, **self.cfg.actor.environment.kwargs))
        msgs = [{"role": "system", "content": self.cfg.actor.system_prompt}] if self.cfg.actor.system_prompt else []
        (msgs, env_reward), sglang_failed = await asyncio.to_thread(environment, msgs), False  # Initial call
        text, meta_info = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), {}
        while env_reward is None and not sglang_failed and \
                len([m for m in msgs if m.get("role", "") == "assistant"]) < self.cfg.actor.max_turns:
            text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            request_id = str(uuid.uuid4())
            self.edit_inflight_rids(task["task_id"], request_id, action="add")  # Track the request ID
            try:  # Call SGLang to generate the next assistant message
                sampling_cfg = self.cfg.sglang.sampling if task["mode"] == "train" else self.cfg.sglang.eval_sampling
                response_json = await post_or_die(url=f"http://{self.sgl_addr}/generate", payload={
                        "text": text, "rid": request_id, "return_logprob": True, "logprob_start_len": 0,
                        "top_logprobs_num": 1, "sampling_params": {
                            "max_new_tokens": sampling_cfg.max_new_tokens,
                            "min_p": sampling_cfg.min_p,
                            "stop": list(sampling_cfg.stop_words),
                            "temperature": sampling_cfg.temperature},
                        "priority": task["priority"]})
                msgs.append({"role": "assistant", "content": response_json.get("text", "")})
                meta_info = response_json.get("meta_info", {})  # Contains token logprobs if requested
                final_text = text + msgs[-1]["content"]  # Full text including the latest assistant message
            except Exception as e:
                sglang_failed = True
                log.error(f"Error during SGLang generation or environment step: {e}")
            finally:
                self.edit_inflight_rids(task["task_id"], request_id, action="remove")  # Remove the request ID
            if not sglang_failed: (msgs, env_reward) = await asyncio.to_thread(environment, msgs)  # One env step
        if not sglang_failed:
            final_reward = float(env_reward if env_reward is not None else self.cfg.actor.max_turns_or_empty_reward)
            in_logps, out_logps = meta_info.get("input_token_logprobs", []), meta_info.get("output_token_logprobs", [])
            logps, tids = [x[0] for x in in_logps + out_logps], [x[1] for x in in_logps + out_logps]
            return {"text": final_text, "reward": final_reward, "logprobs": logps, "input_ids": tids, **task}
