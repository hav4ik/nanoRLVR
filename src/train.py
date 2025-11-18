import click, omegaconf, pathlib, time, json, shutil, pandas as pd, ray, sglang, wandb
from ray.util.placement_group import placement_group, placement_group_table
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy, PlacementGroupSchedulingStrategy
from loguru import logger as log
from typing import Dict, List, Callable, Any, Tuple  # Type hints for better code clarity

from workers.actor import AsyncActorWorker
from workers.rollout import RolloutWorker, start_sgl_router
from workers.data import DataManagerWorker
from workers.trainer import TrainerWorker


def wait_for_batch(data_manager: ray.actor.ActorHandle) -> pd.DataFrame:
    wait_time_in_secs = 0
    while (batch_and_metrics := ray.get(data_manager.try_prepare_batch.remote())) is None:
        time.sleep(1)  # Wait a bit before trying again if not enough data yet
        if (wait_time_in_secs := wait_time_in_secs + 1) % 30 == 0:
            log.warning(f"Waiting for batch to be ready... {wait_time_in_secs}s elapsed.")
    return batch_and_metrics


# This ugly function is the sole reason why I want to move to Torch Monarch!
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


def sync_weights(trainers: List[ray.actor.ActorHandle], colocate: bool):
    if colocate:  # Colocation mode, use IPC handles to sync
        ray.get([t.ipc_sync_rollout_weights.remote() for t in trainers])
    else: ray.get([t.dist_sync_weights_to_rollout_engines.remote() for t in trainers])


@click.command()
@click.option('-c', '--config_file', type=click.Path(exists=True, file_okay=True, dir_okay=False, resolve_path=True))
@click.option('-o', '--output_dir', type=click.Path(file_okay=False, dir_okay=True, resolve_path=True),
              help="Should be on a shared FS if using multiple nodes")
@click.option('-a', '--ray_address', type=str, default='local', help='Ray cluster address, default to local')
def train(config_file: str, output_dir: str, ray_address: str):
    cfg, output_dir = omegaconf.OmegaConf.load(config_file), pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_file, output_dir / "config.yaml")  # Save a copy of the used config

    if cfg.get("wandb", None): wandb_run = wandb.init(project=cfg.wandb.project, dir=output_dir)
    ray.init(address=ray_address, log_to_driver=True, include_dashboard=True, dashboard_host="0.0.0.0",
             runtime_env={"excludes": [".git/", "__pycache__/"]})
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
        actor_workers = [AsyncActorWorker.options(num_cpus=0).remote(cfg, sgl_addr)
                         for _ in range(cfg.actor.num_actors)]

    # Main training loop
    for global_step in range(start_global_step, cfg.trainer.n_global_steps):
        if not cfg.get("debug", {}).get("trainer_only", False):
            # Update SGLang engines with new weights before each training step
            wsync_start_time = time.perf_counter()
            sync_weights(trainer_workers, cfg.allocation.colocation)
            wsync_time = time.perf_counter() - wsync_start_time
            log.info(f"Weight synchronization completed in {wsync_time:.2f}s.")
            if global_step == start_global_step:  # Start the actors only after the first weight sync is done
                log.info("Starting all actor workers to begin rollouts.")
                [actor.loop.remote(data_manager) for actor in actor_workers]  # Start the actor loops without waiting
        else: wsync_time = 0.0

        # Request test tasks if needed
        if global_step % cfg.data.eval_every_n_steps == 0:
            ray.get(data_manager.request_test.remote())

        # Wait for a new batch to be ready
        data_wait_start_time = time.perf_counter()
        global_batch, data_metrics = wait_for_batch(data_manager)  # Wait until a new batch is ready
        data_wait_time = time.perf_counter() - data_wait_start_time
        log.info(f"Waited for {data_wait_time:.2f}s. Train step {global_step} with {len(global_batch)} rollouts.")
        ray.get(data_manager.increment_training_step.remote())  # Prepare to move to the next training step
        show_cols = ['task_id', 'trainer_id', 'substep_id', 'ga_step', 'reward', 'group_sz', 'advantage', 'seq_len']
        log.info(f"Training batch:\n{global_batch[show_cols]}\n")

        # Distribute the batch to trainers and perform training steps
        train_start_time = time.perf_counter()
        train_metrics = ray.get([
            trainer.train_global_step.remote(global_batch[global_batch.trainer_id == i].reset_index(drop=True))
            for i, trainer in enumerate(trainer_workers)])
        train_time = time.perf_counter() - train_start_time

        # Log metrics to WandB
        stuff_to_log = {"train/global_step": global_step, "train/data_wait_time": data_wait_time,
                        "train/weight_sync_time": wsync_time}
        stuff_to_log.update(data_metrics)
        stuff_to_log.update(pd.concat([pd.DataFrame(m) for m in train_metrics], ignore_index=True).mean().to_dict())
        stuff_to_log["rollout/sample"] = wandb.Table(
            columns=["task_id", "reward", "advantage", "text"],
            data=global_batch.sample(n=1)[["task_id", "reward", "advantage", "text"]].values.tolist())
        if global_step % cfg.data.eval_every_n_steps == 0:
            stuff_to_log["eval/accuracy"] = ray.get(data_manager.eval_accuracy.remote())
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
    if cfg.get("wandb", None): wandb_run.finish()
    ray.shutdown()

if __name__ == "__main__": train()  # Run the main training function, if this script is executed directly
