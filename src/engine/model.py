import torch
import torch.nn as nn

from engine.config import Qwen2Config
from engine.kernels.torch_ops import GroupedQueryAttention, RMSNorm, SwiGLU

class Qwen2ForCausalLM(nn.Module):
    def __init__(self, config: Qwen2Config):
        super().__init__()
        self.model = Qwen2Model(config)
        self.lm_head = ...

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.foward(input_ids)

class Qwen2Model(nn.Module):
    def __init__(self, config):
        super().__init__()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return input_ids

class Qwen2DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.self_attn = GroupedQueryAttention(config)
        self.mlp = SwiGLU(config)
        self.input_layernorm = RMSNorm(config)
        self.post_attention_layernorm = RMSNorm(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.self_attn(self.input_layernorm(x)) + x
        x = self.mlp(self.post_attention_layernorm(x)) + x

        return x