import torch
import torch.nn as nn

from engine.cache_manager import CacheMetadata, CacheManager
from engine.config import Qwen2Config
from engine.scheduler import SchedulerRequest

class ModelRunner:
    def __init__(
        self,
        model: nn.Module,
        config: Qwen2Config,
        cache_manager: CacheManager | None,
        device: str = "cuda"
    ):
        self.cache_manager = cache_manager
        self.model = model
        self.device = device

        if self.cache_manager is not None:
            self.model.set_cache_manager(cache_manager)

        self.pad_token_id = config.eos_token_id

    @staticmethod
    def get_attention_mask(query_positions: torch.Tensor, max_seq_len: int, device: str = "cuda") -> torch.Tensor:
        key_positions = torch.arange(max_seq_len, dtype=torch.float, device=device)
        
        attention_mask = key_positions[None, None, :] > query_positions[:, :, None]
        return attention_mask[:, None, None, :, :] # unsqueeze attention head and query group dimensions

    @staticmethod
    def get_batch_token_info(requests: list[SchedulerRequest], use_cache: bool = True) \
    -> tuple[list[list[int]], list[int], list[int], int, int]:
        batch_token_ids = []
        token_idxs = []
        num_tokens_to_compute = []
        max_tokens_to_compute = 0
        max_seq_len = 0
        
        for request in requests:
            token_ids = ModelRunner.get_token_ids(request, use_cache)
            token_idx = request.num_cached_tokens
            num_tokens = len(token_ids)

            batch_token_ids.append(token_ids)
            token_idxs.append(token_idx)
            num_tokens_to_compute.append(num_tokens)

            max_tokens_to_compute = max(max_tokens_to_compute, num_tokens)
            max_seq_len = max(max_seq_len, token_idx + num_tokens)

        return batch_token_ids, token_idxs, num_tokens_to_compute, max_tokens_to_compute, max_seq_len

    @staticmethod
    def get_cache_metadata(
        requests: list[SchedulerRequest],
        token_idxs_to_cache: list[int],
        num_tokens_to_cache: list[int],
        max_seq_len: int,
        device: str = "cuda"
    ) -> CacheMetadata:
        slot_idxs = [request.cache_slot_idx for request in requests]

        return CacheMetadata(
            slot_idxs,
            token_idxs_to_cache,
            num_tokens_to_cache,
            max_seq_len,
            device
        )

    @staticmethod
    def get_positions(
        token_idxs_to_compute: list[int],
        num_tokens_to_compute: list[int],
        max_tokens_to_compute: int,
        device: str = "cuda"
    ) -> torch.Tensor:
        positions = [list(range(token_idx, token_idx + num_tokens)) 
                     + [0] * (max_tokens_to_compute - num_tokens)
                     for (token_idx, num_tokens) in zip(token_idxs_to_compute, num_tokens_to_compute)]

        return torch.tensor(positions, dtype=torch.float, device=device)

    @staticmethod
    def get_token_ids(request: SchedulerRequest, use_cache: bool = True) -> list[int]:
        prompt_token_ids = request.request.prompt_token_ids
        generated_token_ids = request.generated_token_ids

        token_ids = prompt_token_ids

        if not use_cache:
            token_ids = prompt_token_ids + generated_token_ids
        elif request.num_cached_tokens > 0: # cached decode
            token_ids = [generated_token_ids[-1]]

        return token_ids

    @staticmethod
    def pad_batch(
        batch_token_ids: list[list[int]],
        max_tokens_to_compute: list[int],
        device: str = "cuda"
    ) -> torch.Tensor:
        batch = [token_ids + [0] * (max_tokens_to_compute - len(token_ids)) for token_ids in batch_token_ids]

        return torch.tensor(batch, dtype=torch.int, device=device)

    @torch.inference_mode()
    def run(self, requests: list[SchedulerRequest]) -> torch.Tensor:
        use_cache = self.cache_manager is not None

        (batch_token_ids,
         token_idxs,
         num_tokens_to_compute,
         max_tokens_to_compute,
         max_seq_len) = ModelRunner.get_batch_token_info(requests, use_cache)

        batch = ModelRunner.pad_batch(batch_token_ids, max_tokens_to_compute, device=self.device)

        positions = ModelRunner.get_positions(
            token_idxs, num_tokens_to_compute, max_tokens_to_compute, device=self.device
        )
        attention_mask = ModelRunner.get_attention_mask(positions, max_seq_len, device=self.device)

        cache_metadata = None
        if use_cache:
            cache_metadata = ModelRunner.get_cache_metadata(
                requests, token_idxs, num_tokens_to_compute, max_seq_len, device=self.device
            )

        all_logits = self.model(batch, positions, attention_mask, cache_metadata)

        batch_indices = torch.arange(len(requests), device=self.device)
        last_logit_indices = torch.tensor(num_tokens_to_compute, device=self.device) - 1

        return all_logits[batch_indices, last_logit_indices, :]
