import torch
from collections import deque
from dataclasses import dataclass, field

from engine.config import Qwen2Config

@dataclass
class CacheMetadata:
    slot_idxs: list[int]
    tokens_to_cache: list[tuple[int, int]]
    device: str = "cuda"

    advanced_slot_idxs: torch.Tensor = field(init=False)
    advanced_token_idxs: torch.Tensor = field(init=False)

    source_batch_idxs: torch.Tensor = field(init=False)
    source_token_idxs: torch.Tensor = field(init=False)

    seq_lens: torch.Tensor = field(init=False)
    max_seq_len: int = field(init=False)

    def __post_init__(self):
        advanced_slot_idxs = []
        advanced_token_idxs = []

        source_batch_idxs = []
        source_token_idxs = []

        seq_lens = []

        for i, (token_idx, num_tokens) in enumerate(self.tokens_to_cache):
            slot_idx = self.slot_idxs[i]
            advanced_slot_idxs.extend([slot_idx] * num_tokens)
            advanced_token_idxs.extend(range(token_idx, token_idx + num_tokens))

            source_batch_idxs.extend([i] * num_tokens)
            source_token_idxs.extend(range(num_tokens))

            seq_lens.append(token_idx + num_tokens)

        self.advanced_slot_idxs = torch.tensor(advanced_slot_idxs, dtype=torch.long, device=self.device)
        self.advanced_token_idxs = torch.tensor(advanced_token_idxs, dtype=torch.long, device=self.device)
        self.source_batch_idxs = torch.tensor(source_batch_idxs, dtype=torch.long, device=self.device)
        self.source_token_idxs = torch.tensor(source_token_idxs, dtype=torch.long, device=self.device)

        self.seq_lens = torch.tensor(seq_lens, dtype=torch.long, device=self.device)
        self.max_seq_len = max(self.seq_lens, default=0)
        return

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

        self.key_cache = torch.zeros(
            size=cache_shape,
            dtype=self.config.torch_dtype,
            device=self.device)

        self.value_cache = torch.zeros(
            size=cache_shape,
            dtype=self.config.torch_dtype,
            device=self.device)

        self.free_slots = deque([slot_idx for slot_idx in range(self.max_batch_size)])

    def can_allocate(self, size: int) -> bool:
        return len(self.free_slots) > 0 and size <= self.max_cached_tokens

    def allocate(self, size: int) -> int | None:
        if not self.can_allocate(size):
            return None

        return self.free_slots.popleft()

    def free(self, slot_idx: int) -> None:
        self.free_slots.append(slot_idx)
        return

    def cache(
        self,
        layer_idx: int,
        metadata: CacheMetadata,
        new_keys: torch.Tensor,
        new_values: torch.Tensor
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