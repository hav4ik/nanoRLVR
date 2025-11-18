import click, pathlib, omegaconf, huggingface_hub
from torch.distributed.checkpoint import FileSystemReader, save as dist_save, load as dist_load
from workers.trainer import setup_maybe_peft_model
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict


@click.command()
@click.option("-c", "--config_file", type=click.Path(exists=True, dir_okay=False, file_okay=True))
@click.option("-i", "--input_fsdp_model_dir", type=click.Path(exists=True, dir_okay=True, file_okay=False))
@click.option("-o", "--output_hf_model_dir", type=click.Path(dir_okay=True, file_okay=False))
def main(config_file: str, input_fsdp_model_dir: str, output_hf_model_dir: str):
    """Convert a FSDP-saved model checkpoint to HuggingFace format for easy sharing and inference."""
    config, output_dir = omegaconf.OmegaConf.load(config_file), pathlib.Path(output_hf_model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer, cfgs = setup_maybe_peft_model(config)
    model_sd, optimizer_sd = get_state_dict(model, optimizers=[])
    dist_load(state_dict={"model": model_sd}, storage_reader=FileSystemReader(str(input_fsdp_model_dir)), no_dist=True)
    miss, unex = set_state_dict(model, optimizers=[], model_state_dict=model_sd, optim_state_dict={})
    assert len(miss) == 0 and len(unex) == 0, f"Missing keys: {miss}, Unexpected keys: {unex}"
    if "peft_cfg" in cfgs: merged_model = model.merge_and_unload()
    else: merged_model = model

    merged_state_dict = merged_model.state_dict()
    for k in merged_state_dict.keys(): print("[merged]", k, merged_state_dict[k].shape)
    orig_state_dict = {f"model.{k}": v for k, v in merged_state_dict.items()}
    for k in orig_state_dict.keys(): print("[orig]", k, orig_state_dict[k].shape)

    huggingface_hub.save_torch_state_dict(orig_state_dict, save_directory=str(output_dir), safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    cfgs["model_cfg"].save_pretrained(output_dir)

if __name__ == "__main__": main()