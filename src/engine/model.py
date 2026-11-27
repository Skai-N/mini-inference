import torch
import torch.nn as nn

from engine.config import Qwen2Config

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