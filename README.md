# nanoRLVR

nanoRLVR is a small, fast, hackable, and scaleable LLM trainer for **R**einforcement **L**earning with **V**erifiable **R**ewards.

![NanoRLVR](docs/nanorlvr.png)

## :sparkles: Key Features
- Multi-turn agent training with [GSPO][gspo] or [GRPO][grpo] and tricks from [DAPO][dapo], [Dr. GRPO][drgrpo], and [Flash-RL][flashrl].
- Scalable multi-GPU and multi-node Reinforcement Learning with [Ray][ray], [FSDP2][fsdp2], and [SGLang][sglang] with router.
- Parameter-Efficient Reinforcement Learning with LoRA/DoRA (weights merged during rollout for speed).
- Zero compute redundancy in Async RL mode (no waiting for slowest rollout) following [AReaL][areal].
- Zero memory redundancy in colocated sync mode &mdash; SGLang and the trainer uses the same VRAM space.
- Long-context training with Flash Attention and Sample Packing.
- Efficient training with [Liger Kernels][liger], [Cut Cross-Entropy][cut-cross-entropy], and [Muon][muon].
- Better sample efficiency by mixing older traces to each training step and filtering out low-information tasks.

## :rocket: Quick Start

### Requirements
- NVIDIA GPU with compute capability larger than 8.0 (Ampere or newer) for bf16 and Flash Attention.
- PyTorch >= 2.8.0

### Installation:
It is recommended to use [uv](https://docs.astral.sh/uv/) to manage the environment and dependencies:

```bash
git clone https://github.com/hav4ik/nanorlvr.git
cd nanorlvr
uv sync
```

Or, you can manually create a Python virtual environment and install the dependencies:
```bash
pip install -r pyproject.toml
```

### Training
On a single node, run:
```bash
uv run src/train.py --config config.yaml --output_dir output/
```

If you have multiple nodes, start a Ray cluster on the head node, ensure your data and output directories are on a
shared filesystem (like NFS or Cloud Bucket), then run:
```bash
uv run src/train.py --config config.yaml --output_dir output/ --address <head_addrp>:<port>
```

### Convert FSDP Checkpoint to HuggingFace format
After training, you can convert the FSDP checkpoint to HuggingFace format using:
```bash
uv run src/convert.py \
    --config_file <experiment_dir>/config.yaml \
    --input_fsdp_model_dir <experiment_dir>/checkpoints/step_<step_number> \
    --output_hf_model_dir <hf_output_dir>
```

### Evaluation
To evaluate the trained model on GSM8K dataset, run:
```bash
uv run src/eval.py \
    --model_path <hf_output_dir> \
    --tp_size 2 \
    --data_path hf://datasets/chankhavu/nanorlvr-examples/gsm8k_test.parquet \
    --task_format gsm8k \
    --max_gen_tokens 1024
```

### Troubleshooting
If you encounter any issues, please refer to the [Troubleshooting](docs/troubleshooting.md) guide.

## :construction: Next Steps

- Accelerate training with FP8 support for training and KV cache, and speculative decoding (Eagle-3) for rollouts.
- Reach DeepScaleR performance (40% AIME'24 with DeepSeek-R1-Distill-1.5B) on a single node with 8xH100. Cut the cost by at least 10 times, compared to the reported $4500 by Agentica AI team.


[sglang]: https://github.com/sgl-project/sglang
[cut-cross-entropy]: https://github.com/apple/ml-cross-entropy
[liger]: https://github.com/linkedin/Liger-Kernel
[ray]: https://github.com/ray-project/ray
[areal]: https://arxiv.org/pdf/2505.24298
[fsdp2]: https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html
[gspo]: https://arxiv.org/abs/2507.18071
[grpo]: https://arxiv.org/abs/2402.03300
[dapo]: https://arxiv.org/abs/2503.14476
[drgrpo]: https://arxiv.org/abs/2503.20783
[flashrl]: https://fengyao.notion.site/flash-rl
[muon]: https://kellerjordan.github.io/posts/muon/