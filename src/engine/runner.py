import torch
import torch.nn as nn

from engine.cache_manager import CacheMetadata
from engine.config import Qwen2Config
from engine.scheduler import SchedulerRequest

class ModelRunner:
    def __init__(self, model: nn.Module, config: Qwen2Config, device: str = "cuda"):
        self.model = model
        self.device = device

        self.pad_token_id = config.eos_token_id

    def _get_positions(self, seq_lens: list[int], max_len: int) -> torch.Tensor:
        positions = [list(range(seq_len)) + [0] * (max_len - seq_len)
                     for seq_len in seq_lens]

        return torch.tensor(positions, dtype=torch.float, device=self.device)

    def _get_token_ids(self, request: SchedulerRequest, max_len: int) -> list[int]:
        prompt_token_ids = request.request.prompt_token_ids
        generated_token_ids = request.generated_token_ids

        pad_len = max_len - (len(prompt_token_ids) + len(generated_token_ids))

        return prompt_token_ids + generated_token_ids + [self.pad_token_id] * pad_len

    @torch.inference_mode()
    def run(self, requests: list[SchedulerRequest]) -> torch.Tensor:
        seq_lens = [len(request.request.prompt_token_ids)
                      + len(request.generated_token_ids)
                      for request in requests]
        
        max_len = max(seq_lens)
        
        batch = [self._get_token_ids(request, max_len) for request in requests]
        batch = torch.tensor(batch, dtype=torch.int, device=self.device)

        positions = self._get_positions(seq_lens, max_len)

        all_logits = self.model(batch, positions)

        batch_indices = torch.arange(len(requests), device=self.device)
        last_logit_indices = torch.tensor(seq_lens, device=self.device) - 1

        return all_logits[batch_indices, last_logit_indices, :]