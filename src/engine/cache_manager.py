import torch
from collections import deque

from engine.config import Qwen2Config

class CacheManager:
    def __init__(
        self, 
        config: Qwen2Config, 
        max_batch_size: int, 
        max_cached_tokens: int, 
        device: str = "cuda"
    ):
        self.config = config
        self.max_batch_size = max_batch_size
        self.device = device

        self.max_cached_tokens = max_cached_tokens
        head_dim = self.config.hidden_size // self.config.num_attention_heads

        cache_shape = (
            self.config.num_hidden_layers,
            self.max_batch_size,
            self.config.num_key_value_heads,
            self.max_cached_tokens,
            head_dim)

        self.key_cache = torch.empty(
            shape=cache_shape,
            dtype=self.config.torch_dtype,
            device=self.device)
        
        self.value_cache = torch.empty(
            shape=cache_shape,
            dtype=self.config.torch_dtype,
            device=self.device)

        self.free_slots = deque([slot_idx for slot_idx in range(self.max_batch_size)])

    def can_allocate(self) -> bool:
        return len(self.free_slots) > 0

    def allocate(self) -> int | None:
        if not self.can_allocate():
            return None

        return self.free_slots.popleft()

    def free(self, slot_idx: int) -> None:
        self.free_slots.append(slot_idx)
        return

    def cache(
        self,
        layer_idx: int,
        slot_idx: int,
        start_token_idx: int,
        new_keys: torch.Tensor,
        new_values: torch.Tensor
    ) -> None:
        end_token_idx = start_token_idx + new_keys.shape[0] + 1
        self.key_cache[layer_idx, slot_idx, :, start_token_idx:end_token_idx] = new_keys
        self.value_cache[layer_idx, slot_idx, :, start_token_idx:end_token_idx] = new_values

        self.cache_to_size[slot_idx][layer_idx] = end_token_idx
        return

    def get_cache(self, layer_idx: int, slot_idx: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.key_cache[layer_idx, slot_idx, :size], self.value_cache[layer_idx, slot_idx, :size]