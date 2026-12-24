import torch
import torch.nn as nn

from engine.cache_manager import CacheMetadata, CacheManager
from engine.config import Qwen2Config
from engine.scheduler import SchedulerRequest

class ModelRunner:
    def __init__(self, model: nn.Module, config: Qwen2Config, cache_manager: CacheManager, device: str = "cuda"):
        self.model = model
        self.device = device

        self.model.set_cache_manager(cache_manager)

        self.pad_token_id = config.eos_token_id

    def _get_attention_mask(self, query_positions: torch.Tensor, max_seq_len: int) -> torch.Tensor:
        key_positions = torch.arange(max_seq_len, dtype=torch.float, device=self.device)
        
        attention_mask = key_positions[None, None, :] > query_positions[:, :, None]
        return attention_mask[:, None, None, :, :] # unsqueeze attention head and query group dimensions

    def _get_batch_token_info(self, requests: list[SchedulerRequest]) \
    -> tuple[list[list[int]], list[int], list[int], int, int]:
        batch_token_ids = []
        token_idxs = []
        num_tokens_to_compute = []
        max_tokens_to_compute = 0
        max_seq_len = 0
        
        for request in requests:
            token_ids = self._get_token_ids(request)
            token_idx = request.num_cached_tokens
            num_tokens = len(token_ids)

            batch_token_ids.append(token_ids)
            token_idxs.append(token_idx)
            num_tokens_to_compute.append(num_tokens)

            max_tokens_to_compute = max(max_tokens_to_compute, num_tokens)
            max_seq_len = max(max_seq_len, token_idx + num_tokens)

        return batch_token_ids, token_idxs, num_tokens_to_compute, max_tokens_to_compute, max_seq_len

    def _get_cache_metadata(self, requests: list[SchedulerRequest], token_idxs_to_cache: list[int], num_tokens_to_cache: list[int], max_seq_len: int) -> CacheMetadata:
        slot_idxs = [request.cache_slot_idx for request in requests]

        return CacheMetadata(
            slot_idxs,
            token_idxs_to_cache,
            num_tokens_to_cache,
            max_seq_len,
            self.device
        )

    def _get_positions(self, token_idxs_to_compute: list[int], num_tokens_to_compute: list[int], max_tokens_to_compute: int) -> torch.Tensor:
        positions = [list(range(token_idx, token_idx + num_tokens)) 
                     + [0] * (max_tokens_to_compute - num_tokens)
                     for (token_idx, num_tokens) in zip(token_idxs_to_compute, num_tokens_to_compute)]

        return torch.tensor(positions, dtype=torch.float, device=self.device)

    def _get_token_ids(self, request: SchedulerRequest) -> list[int]:
        prompt_token_ids = request.request.prompt_token_ids
        generated_token_ids = request.generated_token_ids

        token_ids = prompt_token_ids

        if len(generated_token_ids) > 0: # decode
            token_ids = [generated_token_ids[-1]]

        return token_ids

    def _pad_batch(self, batch_token_ids: list[list[int]], max_tokens_to_compute: list[int]) -> torch.Tensor:
        batch = [token_ids + [0] * (max_tokens_to_compute - len(token_ids)) for token_ids in batch_token_ids]

        return torch.tensor(batch, dtype=torch.int, device=self.device)

    @torch.inference_mode()
    def run(self, requests: list[SchedulerRequest]) -> torch.Tensor:
        (batch_token_ids,
         token_idxs,
         num_tokens_to_compute,
         max_tokens_to_compute,
         max_seq_len) = self._get_batch_token_info(requests)

        batch = self._pad_batch(batch_token_ids, max_tokens_to_compute)

        positions = self._get_positions(token_idxs, num_tokens_to_compute, max_tokens_to_compute)
        attention_mask = self._get_attention_mask(positions, max_seq_len)
        cache_metadata = self._get_cache_metadata(requests, token_idxs, num_tokens_to_compute, max_seq_len)

        all_logits = self.model(batch, positions, attention_mask, cache_metadata)

        batch_indices = torch.arange(len(requests), device=self.device)
        last_logit_indices = torch.tensor(num_tokens_to_compute, device=self.device) - 1

        return all_logits[batch_indices, last_logit_indices, :]