import torch
import torch.nn as nn

from engine.config import Qwen2Config
from engine.scheduler import SchedulerRequest

class ModelRunner:
    def __init__(self, model: nn.Module, config: Qwen2Config, device: str = "cuda"):
        self.model = model
        self.pad_token_id = config.pad_token_id
        self.device = device

    def _get_token_ids(self, request: SchedulerRequest, max_len: int) -> list[int]:
        prompt_token_ids = request.request.prompt_token_ids
        generated_token_ids = request.generated_token_ids

        pad_len = max_len - (len(prompt_token_ids) + len(generated_token_ids))

        return prompt_token_ids + generated_token_ids + [self.pad_token_id] * pad_len

    def run(self, requests: list[SchedulerRequest]) -> torch.Tensor:
        max_len = max(len(request.request.prompt_token_ids)
                      + len(request.generated_token_ids)
                      for request in requests)
        
        batch = [self._get_token_ids(request, max_len) for request in requests]

        batch = torch.tensor(batch, dtype=torch.int, device=self.device)

        return self.model(batch, logits_to_keep=1)