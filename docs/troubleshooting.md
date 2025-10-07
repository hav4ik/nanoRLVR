# :sob: Troubleshooting

- If your SGLang router fails to stop, although all other processes has stopped, you can manually kill it with:
  ```bash
  pkill -f sglang_router.launch_router
  ```

- Sometimes, you may encounter the following error:
  ```
  (RolloutWorker pid=993022) huggingface_hub.errors.HfHubHTTPError: 429 Client Error: Too Many Requests for url: https://huggingface.co/api/models/Qwen/Qwen2-0.5B-Instruct (Request ID: Root=1-68df1721-3904ba590fe2cd0f0b203594;282ea484-1322-46aa-b90d-e496d26a2009)
  (RolloutWorker pid=993022)
  (RolloutWorker pid=993022) We had to rate limit you, you hit the quota of 1000 api requests per 5 minutes period. Upgrade to a PRO user or Team/Enterprise organization account (https://hf.co/pricing) to get higher limits. See https://huggingface.co/docs/hub/rate-limits
  ```
  Not fully sure, but seems like under the hood SGLang is making too many requests to HuggingFace. You can try to download
  the model and data manually with `huggingface-cli` and then set the `model.name` in your config to the local path
  instead of the HuggingFace repo name.