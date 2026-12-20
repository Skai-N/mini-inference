import json
from dataclasses import fields
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from engine.config import Qwen2Config
from engine.model import Qwen2ForCausalLM

class ModelLoader:
    def __init__(self, model_id: str, model_path: str = None, device: str = "cuda"):
        self.model_id = model_id
        self.device = device
        self.model_path = model_path if model_path else Path(snapshot_download(
                    repo_id=self.model_id,
                    allow_patterns=[
                        "config.json",
                        "model*.safetensors",
                        "model.safetensors.index.json",
                    ],
                ))

        self.config = None
        self.model = None
        self.tokenizer = None

    def load_config(self) -> Qwen2Config:
        with open(self.model_path / "config.json") as f:
            config_dict = json.load(f)

        valid_fields = {field.name for field in fields(Qwen2Config)}

        config = Qwen2Config(**{
            key: value
            for key, value in config_dict.items()
            if key in valid_fields
        })

        if isinstance(config.torch_dtype, str):
            config.torch_dtype = getattr(torch, config.torch_dtype)

        return config

    def load_weights(self) -> dict[str, torch.Tensor]:
        index_path = self.model_path / "model.safetensors.index.json"

        if index_path.exists():
            with open(index_path) as f:
                index = json.load(f)

            filenames = sorted(set(index["weight_map"].values()))
        else:
            filenames = ["model.safetensors"]

        state_dict = {}

        for filename in filenames:
            state_dict.update(
                load_file(str(self.model_path / filename), device="cpu")
            )

        return state_dict

    def load_model(self) -> Qwen2ForCausalLM:
        with torch.device("meta"):
            model = Qwen2ForCausalLM(self.config)

        state_dict = self.load_weights()

        if self.config.tie_word_embeddings:
            embedding_key = "model.embed_tokens.weight"
            lm_head_key = "lm_head.weight"

            if embedding_key in state_dict:
                state_dict.setdefault(lm_head_key, state_dict[embedding_key])
            elif lm_head_key in state_dict:
                state_dict[embedding_key] = state_dict[lm_head_key]

        model.load_state_dict(state_dict, strict=True, assign=True)

        del state_dict

        if self.config.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight

        model = model.to(device=self.device, dtype=self.config.torch_dtype)

        if self.config.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight

        model.eval()
        model.requires_grad_(False)

        return model

    def load_tokenizer(self) -> PreTrainedTokenizerBase:
        return AutoTokenizer.from_pretrained(self.model_id)

    def load(self) -> tuple[Qwen2Config, Qwen2ForCausalLM, PreTrainedTokenizerBase]:
        if not self.config:
            self.config = self.load_config()

        if not self.model:
            self.model = self.load_model()

        if not self.tokenizer:
            self.tokenizer = self.load_tokenizer()

        return self.config, self.model, self.tokenizer
