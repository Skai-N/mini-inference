import torch
from collections import deque
from dataclasses import dataclass, field

from engine.config import Qwen2Config

@dataclass
class CacheMetadata:
    slot_idxs: list[int]
    start_token_idxs_to_cache: list[int]
    num_tokens_to_cache: list[int]
    max_seq_len: int
    device: str = "cuda"

    advanced_slot_idxs: torch.Tensor = field(init=False)
    advanced_token_idxs: torch.Tensor = field(init=False)

    source_batch_idxs: torch.Tensor = field(init=False)
    source_token_idxs: torch.Tensor = field(init=False)

    def __post_init__(self):
        advanced_slot_idxs = []
        advanced_token_idxs = []

        source_batch_idxs = []
        source_token_idxs = []

        for i, slot_idx in enumerate(self.slot_idxs):
            token_idx = self.start_token_idxs_to_cache[i]
            num_tokens = self.num_tokens_to_cache[i]

            advanced_slot_idxs.extend([slot_idx] * num_tokens)
            advanced_token_idxs.extend(range(token_idx, token_idx + num_tokens))

            source_batch_idxs.extend([i] * num_tokens)
            source_token_idxs.extend(range(num_tokens))

        self.advanced_slot_idxs = torch.tensor(advanced_slot_idxs, dtype=torch.long, device=self.device)
        self.advanced_token_idxs = torch.tensor(advanced_token_idxs, dtype=torch.long, device=self.device)
        self.source_batch_idxs = torch.tensor(source_batch_idxs, dtype=torch.long, device=self.device)
        self.source_token_idxs = torch.tensor(source_token_idxs, dtype=torch.long, device=self.device)

        return

class CacheManager:
    def __init__(
        self, 
        config: Qwen2Config, 
        num_slots: int, 
        max_cached_tokens: int, 
        device: str = "cuda"
    ):
        self.config = config
        self.num_slots = num_slots
        self.device = device

        self.max_cached_tokens = max_cached_tokens
        head_dim = self.config.hidden_size // self.config.num_attention_heads

        cache_shape = (
            self.config.num_hidden_layers,
            self.num_slots,
            self.config.num_key_value_heads,
            self.max_cached_tokens,
            head_dim)

        self.key_cache = torch.zeros(
            size=cache_shape,
            dtype=self.config.torch_dtype,
            device=self.device)

        self.value_cache = torch.zeros(
            size=cache_shape,
            dtype=self.config.torch_dtype,
            device=self.device)

        self.free_slots = deque([slot_idx for slot_idx in range(self.num_slots)])

    def allocate_viable(self, size: int) -> bool:
        return 0 < size <= self.max_cached_tokens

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
        new_keys: torch.Tensor,
        new_values: torch.Tensor,
        layer_idx: int,
        metadata: CacheMetadata,
    ) -> None:
        advanced_slot_idxs = metadata.advanced_slot_idxs
        advanced_token_idxs = metadata.advanced_token_idxs
        source_batch_idxs = metadata.source_batch_idxs
        source_token_idxs = metadata.source_token_idxs
            
        self.key_cache[layer_idx, advanced_slot_idxs, :, advanced_token_idxs, :] \
            = new_keys[source_batch_idxs, :, source_token_idxs, :]
        self.value_cache[layer_idx, advanced_slot_idxs, :, advanced_token_idxs, :] \
            = new_values[source_batch_idxs, :, source_token_idxs, :]
        
        return

    def get_cache(self, layer_idx: int, metadata: CacheMetadata) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.key_cache[layer_idx, metadata.slot_idxs, :, :metadata.max_seq_len, :],
            self.value_cache[layer_idx, metadata.slot_idxs, :, :metadata.max_seq_len, :]
        )

    def update(
        self,
        new_keys: torch.Tensor,
        new_values: torch.Tensor,
        layer_idx: int,
        metadata: CacheMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.cache(new_keys, new_values, layer_idx, metadata)

        return self.get_cache(layer_idx, metadata)