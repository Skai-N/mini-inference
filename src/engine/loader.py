import json
from dataclasses import fields
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from engine.config import Qwen2Config
from engine.model import Qwen2ForCausalLM

def load_tokenizer(model_id: str) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(model_id)

def load_config(model_path: Path) -> Qwen2Config:
    with open(model_path / "config.json") as f:
        config_dict = json.load(f)

    with open(model_path / "tokenizer_config.json") as f:
        tokenizer_config_dict = json.load(f)
        config_dict.update({"pad_token_id": tokenizer_config_dict["pad_token"]})

    valid_fields = {field.name for field in fields(Qwen2Config)}

    return Qwen2Config(**{
        key: value
        for key, value in config_dict.items()
        if key in valid_fields
    })

def load_weights(model_path: Path) -> dict[str, torch.Tensor]:
    index_path = model_path / "model.safetensors.index.json"

    if index_path.exists():
        with open(index_path) as f:
            index = json.load(f)

        filenames = sorted(set(index["weight_map"].values()))
    else:
        filenames = ["model.safetensors"]

    state_dict = {}

    for filename in filenames:
        state_dict.update(
            load_file(str(model_path / filename), device="cpu")
        )

    return state_dict

def load_model(
    model_id: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
) -> tuple[Qwen2ForCausalLM, Qwen2Config]:
    model_path = Path(snapshot_download(
        repo_id=model_id,
        allow_patterns=[
            "config.json",
            "model*.safetensors",
            "model.safetensors.index.json",
        ],
    ))

    config = load_config(model_path)

    with torch.device("meta"):
        model = Qwen2ForCausalLM(config)

    state_dict = load_weights(model_path)

    if config.tie_word_embeddings:
        embedding_key = "model.embed_tokens.weight"
        lm_head_key = "lm_head.weight"

        if embedding_key in state_dict:
            state_dict.setdefault(lm_head_key, state_dict[embedding_key])
        elif lm_head_key in state_dict:
            state_dict[embedding_key] = state_dict[lm_head_key]

    model.load_state_dict(state_dict, strict=True, assign=True)

    del state_dict

    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight

    model = model.to(device=device, dtype=dtype)

    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight

    model.eval()
    model.requires_grad_(False)

    return model, config