import omegaconf, pathlib, re, os, uuid, time, heapq, ray, pandas as pd, numpy as np
from loguru import logger as log
from typing import Dict, List, Callable, Any, Tuple  # Type hints for better code clarity
from collections import deque
from workers.base import RayAwareWorker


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
            self.task_stats = pd.read_parquet(self.cfg.data.data_path).assign(last_accuracy=0.0, last_start_step=-1)
        else: self.task_stats = pd.read_parquet(output_dir / "data" / "task_stats.parquet")  # Load cached stats

        if self.cfg.data.eval_data_path:  # Evaluation tasks
            if not (output_dir / "data" / "eval_task_stats.parquet").exists():
                self.eval_task_stats = pd.read_parquet(self.cfg.data.eval_data_path).assign(
                    last_accuracy=0.0, last_start_step=-1)
            else: self.eval_task_stats = pd.read_parquet(output_dir / "data" / "eval_task_stats.parquet")
        self.eval_tasks_list = []

        # rollouts_store stores completed rollouts from actors
        self.rollouts_store = pd.DataFrame(columns=[
            "task_id", "text", "input_ids", "logprobs", "seq_len", "reward", "trained_on_count",
            "start_step", "end_step", "start_time", "end_time", "aborted", "mode"])
        self.actor_requests = dict()  # Map actor_rid -> (start_step, time)
        self.current_step, self.num_trainers, self.current_step_fresh_rollouts = current_train_step, num_trainers, 0

        # Load existing rollouts from previous run if this is a resumed run
        load_from_step = min(-1, self.cfg.data.checks.max_policy_staleness)  # avoid "-0"
        self.last_k_steps_rollout_logs = sorted(  # Load a bit more than max staleness just in case
            [f for f in (output_dir / "data").iterdir() if re.match(r"rollout_end_at_(\d+)\.parquet", f.name)],
            key=lambda x: int(re.findall(r"\d+", x.name)[-1]))[-load_from_step:]
        for f in self.last_k_steps_rollout_logs:
            self.rollouts_store = pd.concat([self.rollouts_store, pd.read_parquet(f)], ignore_index=True)
        log.info(f"DataManager spawned with {len(self.task_stats)} tasks, loaded cache of {len(self.rollouts_store)} "
                 f"rollouts from {self.rollouts_store.task_id.unique()} tasks from previous steps.")

        # Preapare task order
        self.tasks_queue = deque()
        for _ in range(self.cfg.data.task_queue.repeat_n):
            if self.cfg.data.task_queue.order == "static":
                self.tasks_queue.extend(self.task_stats.task_id.tolist())
            elif self.cfg.data.task_queue.order == "random":
                self.tasks_queue.extend(np.random.permutation(self.task_stats.task_id.tolist()))
            else: raise ValueError(f"Unknown task queue order: {self.cfg.data.task_queue.order}")

    def actor_get_tasks(self) -> Tuple[str, List[Dict[str, Any]]]:  # Get tasks to work on (called by the ActorWorker)
        meta_info = {"start_step": self.current_step, "start_time": pd.Timestamp.now()}
        if len(self.eval_tasks_list) > 0:
            test_tasks = self.eval_tasks_list[-self.cfg.data.eval_concurrent_tasks_per_actor:]
            self.eval_tasks_list = self.eval_tasks_list[:-self.cfg.data.eval_concurrent_tasks_per_actor]
            return [{"priority": 10, "mode": "test", **t, **meta_info} for t in test_tasks]

        train_task_ids = [self.tasks_queue.popleft() for _ in range(self.cfg.data.concurrent_tasks_per_actor)]
        train_tasks = self.task_stats[self.task_stats.task_id.isin(train_task_ids)].to_dict(orient="records")
        return [{"priority": 1, "mode": "train", **t, **meta_info} for t in train_tasks]

    def actor_return_task_results(self, results: List[Dict[str, Any]]):  # Receive rollouts from ActorWorker
        assert len(results) > 0, "No results returned from actor!"
        assert all(results[0]["task_id"] == r["task_id"] for r in results), "All results must be from the same task!"
        assert all(results[0]["mode"] == r["mode"] for r in results), "All results must be from the same mode!"
        new_rollouts = pd.DataFrame([{
            "task_id": r["task_id"], "text": r["text"], "logprobs": r["logprobs"], "input_ids": r["input_ids"],
            "seq_len": len(r["input_ids"]), "reward": float(r["reward"]), "aborted": r["aborted"],
            "trained_on_count": 0, "end_time": pd.Timestamp.now(), "start_time": r["start_time"],
            "start_step": r["start_step"], "end_step": self.current_step, "mode": r["mode"]} for r in results])

        tasks_stats_df = self.task_stats if results[0]["mode"] == "train" else self.eval_task_stats
        mask = tasks_stats_df.task_id.eq(task_id := results[0]["task_id"])
        tasks_stats_df.loc[mask, "last_accuracy"] = float(np.mean([r["reward"] for r in results]))
        tasks_stats_df.loc[mask, "last_start_step"] = results[0]["start_step"]

        self.rollouts_store = pd.concat([self.rollouts_store, new_rollouts], ignore_index=True)
        if self.current_step_fresh_rollouts == 0 and len(new_rollouts) > 0:
            log.info(f"Step {self.current_step} first rollout from task {task_id}:\n{new_rollouts.iloc[0].text}")
        self.current_step_fresh_rollouts += len(new_rollouts)

    def try_prepare_batch(self) -> Tuple[pd.DataFrame, Dict[str, Any]] | None:  # Prepare next batch if has enough data
        df = self.rollouts_store[(self.rollouts_store.aborted == False) & (self.rollouts_store.seq_len > 0)]

        # WARNING: do NOT, under any circumstances, modify the index of the samples!
        df = df[df.trained_on_count < max(self.cfg.data.checks.max_sample_reuse, 1)]  # Within reuse limit
        df = df[df.end_step <= self.current_step]  # No peek into future rollouts (in case of re-use)
        df = df[df.start_step >= self.current_step - max(self.cfg.data.checks.max_policy_staleness, 0)]
        df = df.groupby("task_id").filter(lambda x: len(x) >= self.cfg.data.rollouts_per_task)
        if len(df.task_id.unique()) < self.cfg.data.tasks_selected_per_batch:
            log.info(f"[step {self.current_step}] Not enough recently sampled tasks to prepare batch: have "
                     f"{len(df.task_id.unique())} tasks, need {self.cfg.data.tasks_selected_per_batch}.")
            return None  # Not enough eligible tasks

        # Create a `reward_stds` dataframe with columns ["task_id", "reward_std", "end_step"] for constraints checking
        reward_stds = df.groupby("task_id").agg({"reward": "std", "end_step": "max"}).reset_index()
        reward_stds = reward_stds.rename(columns={"reward": "reward_std_01"})
        reward_stds["reward_std_01"] = reward_stds["reward_std_01"].apply(lambda x: 1.0 if float(x) > 1e-6 else 0.0)

        # Additional constraint 1: at least N tasks must have non-zero reward stddev at this step
        if reward_stds[(reward_stds.end_step == self.current_step) & (reward_stds.reward_std_01 > 0)].shape[0] < \
               self.cfg.data.checks.min_nonzero_reward_std_per_step:
            log.info(f"[step {self.current_step}] Not enough tasks with non-zero reward stddev at this step.")
            return None  # Not enough tasks with non-zero reward stddev at this step

        # Additional constraint 2: at least N tasks must have non-zero reward stddev overall
        if len(reward_stds[reward_stds.reward_std_01 > 0]) < self.cfg.data.checks.min_nonzero_reward_std_per_batch:
            log.info(f"[step {self.current_step}] Not enough tasks with non-zero reward stddev overall.")
            return None  # Not enough tasks with non-zero reward stddev overall

        # Try sample from tasks last end_step (task_id is not the index column). WARNING: do NOT change index!
        task_priority = df.groupby("task_id").agg({"end_step": "max", "reward": "std"}) \
            .sort_values(by=["reward", "end_step"], ascending=[False, False])
        # selected = task_priority[task_priority.end_step == self.current_step].index.tolist()
        # selected = selected[:self.cfg.data.tasks_selected_per_batch]
        selected = task_priority.index.tolist()[:self.cfg.data.tasks_selected_per_batch]
        if len(selected) < self.cfg.data.tasks_selected_per_batch:
            if len(task_priority) - len(selected) < self.cfg.data.tasks_selected_per_batch - len(selected):
                log.info(f"[step {self.current_step}] Not enough tasks: have {len(task_priority)} eligible tasks, "
                         f"{len(selected)} selected from step {self.current_step}, "
                         f"need {self.cfg.data.tasks_selected_per_batch}.")
                return None  # Not enough tasks to sample from
            selected += task_priority[~task_priority.index.isin(selected)].sample(
                n=self.cfg.data.tasks_selected_per_batch - len(selected), replace=False).index.tolist()
        batch = pd.concat([df[df.task_id == t].sample(n=self.cfg.data.rollouts_per_task) for t in selected])

        # Mark selected samples as used for training (this is why we should not change index!!!)
        self.rollouts_store.loc[batch.index, "trained_on_count"] += 1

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
            # "batch/end_at_curr": len(batch[batch.end_step == self.current_step]),
            **{f"gen/seq_len/{fn}": cur_df.input_ids.map(len).aggregate(fn) for fn in ["min", "max", "mean", "sum"]},
            **{f"batch/seq_len/{fn}": batch.input_ids.map(len).aggregate(fn) for fn in ["min", "max", "mean", "sum"]},
            **{f"batch/rewards/{fn}": batch.reward.aggregate(fn) for fn in ["min", "max", "mean"]},
            **{f"gen/rewards/{fn}": cur_df.reward.aggregate(fn) for fn in ["min", "max", "mean"]},
            **{f"batch/advantages/{fn}": batch.advantage.aggregate(fn) for fn in ["min", "max", "mean"]}}.items()}

    def increment_training_step(self):
        # Backup rollouts and task stats to disk
        filename = self.output_dir / "data" / f"rollout_end_at_{self.current_step:06d}.parquet"
        self.rollouts_store[self.rollouts_store.end_step == self.current_step].to_parquet(filename, index=False)
        self.task_stats.to_parquet(self.output_dir / "data" / "task_stats.parquet", index=False)

        # Remove stale rollouts beyond max_policy_staleness
        cutoff = self.current_step - self.cfg.data.checks.max_policy_staleness
        self.rollouts_store = self.rollouts_store[self.rollouts_store.start_step >= cutoff].reset_index(drop=True)
        self.current_step, self.current_step_fresh_rollouts = self.current_step + 1, 0
        log.info(f"Incremented to step {self.current_step}, saved rollouts to {filename}.")

    def request_test(self):
        if not hasattr(self, "eval_task_stats"): return  # No eval tasks configured
        self.eval_tasks_list = self.eval_task_stats.sample(frac=1).to_dict(orient="records")

    def eval_accuracy(self):
        return self.eval_task_stats["last_accuracy"].mean() if hasattr(self, "eval_task_stats") else None