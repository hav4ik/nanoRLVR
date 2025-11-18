import click, pandas as pd, numpy as np, sglang as sgl, datetime
import sglang as sgl
import sglang.test.doc_patch
from sglang.utils import async_stream_and_merge, stream_and_merge
from transformers import AutoTokenizer


@click.command()
@click.option("-m", "--model_path", type=str, required=True, help="Path to the HuggingFace model directory.")
@click.option("-t", "--tp_size", type=int, default=1, help="Tensor parallelism size.")
@click.option("-d", "--data_path", type=str, required=True, help="Path to the input CSV data file.")
@click.option("-f", "--task_format", type=str, default="gsm8k", help="Type of evaluation task (e.g., gsm8k, aime).")
@click.option("-g", "--max_gen_tokens", type=int, default=1024, help="max_new_tokens for LLM inference")
def main(model_path, tp_size, data_path, task_format, max_gen_tokens):
    llm = sgl.Engine(model_path=model_path, tp_size=tp_size)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    sampling_params = {"temperature": 0.0, "min_p": 0.01, "max_new_tokens": max_gen_tokens}
    df = pd.read_parquet(data_path)

    start = datetime.datetime.now()
    if task_format in ["gsm8k", "boxed"]:
        from envs.math import MathCotEnvironment
        env_instances = [MathCotEnvironment(task=row.to_dict(), correct=1.0, incorrect=0.0, mode=task_format)
                         for _, row in df.iterrows()]
        msgs_score = [env_instance([]) for env_instance in env_instances]  # Initial call to get messages
        msgs_list = [ms for ms, _ in msgs_score]
        prompts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs_list]
        print(f"Evaluating {task_format} with {len(env_instances)} samples...\nExample prompt:\n{prompts[0]}")

        outputs = llm.generate(prompts, sampling_params)
        output_texts = [output["text"] for output in outputs]
        msgs_scores = [env_instance(msgs + [{"role": "assistant", "content": out_text}])
                       for env_instance, msgs, out_text in zip(env_instances, msgs_list, output_texts)]
        scores = np.array([score for _, score in msgs_scores])
    else:
        raise ValueError(f"Unsupported task type: {task_format}")
    print(f"Generation completed in {datetime.datetime.now() - start}.")

    accuracy = float(np.mean(scores))
    print(f"Final accuracy on {task_format} dataset: {accuracy * 100:.2f}% ({int(np.sum(scores))}/{len(scores)})")

if __name__ == "__main__": main()
