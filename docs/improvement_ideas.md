# Improvement Ideas

There are a lot of rooms for improvement in this project. Here are some ideas:

## Inference
* FP8 weight loading, so that we can have true FP8 inference (not just with quantized KV cache). We already have FlashRL to fix logprobs mismatches.
* Speculative decoding (Eagle 3). However, it's not clear how much overhead it will add and what is the real accept rate of speculative tokens after, say, 10 train steps. We might need another worker (on 1 GPU) just to train Eagle 3.

## Distributed Training
* TP and CP parallelism (on top of FSDP2). CP will allow larger context as well.
* Fast weight transfer with https://le.qun.ch/en/blog/2025/09/07/rl-weight-transfer/ or https://github.com/MoonshotAI/checkpoint-engine