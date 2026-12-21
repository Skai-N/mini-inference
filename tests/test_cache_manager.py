import pytest
import torch

from engine.cache_manager import CacheManager, CacheMetadata
from engine.config import Qwen2Config


@pytest.fixture
def cache_manager() -> CacheManager:
    config = Qwen2Config(
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=2,
        torch_dtype=torch.float32,
    )
    return CacheManager(
        config,
        max_batch_size=3,
        max_cached_tokens=6,
        device="cpu",
    )


def test_metadata_builds_scatter_indices_and_sequence_lengths() -> None:
    metadata = CacheMetadata(
        slot_idxs=[2, 0],
        tokens_to_cache=[(2, 1), (4, 1)],
        device="cpu",
    )

    assert metadata.advanced_slot_idxs.tolist() == [2, 0]
    assert metadata.advanced_token_idxs.tolist() == [2, 4]
    assert metadata.source_batch_idxs.tolist() == [0, 1]
    assert metadata.source_token_idxs.tolist() == [0, 0]
    assert metadata.seq_lens.tolist() == [3, 5]
    assert metadata.max_seq_len == 5


def test_cache_reads_batched_sequences_from_their_slots(cache_manager: CacheManager) -> None:
    metadata = CacheMetadata(
        slot_idxs=[2, 0],
        tokens_to_cache=[(2, 1), (4, 1)],
        device="cpu",
    )
    keys = torch.arange(8, dtype=torch.float32).reshape(2, 1, 1, 4)
    values = keys + 10

    cache_manager.cache(1, metadata, keys, values)
    actual_keys, actual_values = cache_manager.get_cache(1, metadata)

    expected_keys = torch.zeros(2, 1, 5, 4)
    expected_keys[0, :, 2:3, :] = keys[0]
    expected_keys[1, :, 4:5, :] = keys[1]
    expected_values = torch.zeros_like(expected_keys)
    expected_values[0, :, 2:3, :] = values[0]
    expected_values[1, :, 4:5, :] = values[1]
    torch.testing.assert_close(actual_keys, expected_keys)
    torch.testing.assert_close(actual_values, expected_values)

    # A different layer and an unused slot must remain untouched.
    assert torch.count_nonzero(cache_manager.key_cache[0]) == 0
    assert torch.count_nonzero(cache_manager.key_cache[1, 1]) == 0


def test_cache_appends_tokens_without_overwriting_prefix(cache_manager: CacheManager) -> None:
    slot = 1
    first = CacheMetadata([slot], [(0, 2)], device="cpu")
    first_keys = torch.arange(8, dtype=torch.float32).reshape(1, 1, 2, 4)
    first_values = first_keys + 20
    cache_manager.cache(0, first, first_keys, first_values)

    append = CacheMetadata([slot], [(2, 1)], device="cpu")
    append_keys = torch.arange(100, 104, dtype=torch.float32).reshape(1, 1, 1, 4)
    append_values = append_keys + 20
    cache_manager.cache(0, append, append_keys, append_values)

    second_decode = CacheMetadata([slot], [(3, 1)], device="cpu")
    second_keys = torch.arange(200, 204, dtype=torch.float32).reshape(1, 1, 1, 4)
    second_values = second_keys + 20
    cache_manager.cache(0, second_decode, second_keys, second_values)

    read = CacheMetadata([slot], [(0, 4)], device="cpu")
    actual_keys, actual_values = cache_manager.get_cache(0, read)
    torch.testing.assert_close(
        actual_keys, torch.cat((first_keys, append_keys, second_keys), dim=2)
    )
    torch.testing.assert_close(
        actual_values, torch.cat((first_values, append_values, second_values), dim=2)
    )


def test_allocate_respects_capacity_and_reuses_freed_slots(cache_manager: CacheManager) -> None:
    assert cache_manager.can_allocate(6)
    assert not cache_manager.can_allocate(7)
    assert cache_manager.allocate(7) is None

    allocated = [cache_manager.allocate(1) for _ in range(3)]
    assert allocated == [0, 1, 2]
    assert cache_manager.allocate(1) is None
    assert not cache_manager.can_allocate(1)

    cache_manager.free(1)
    assert cache_manager.can_allocate(6)
    assert cache_manager.allocate(6) == 1


@pytest.mark.parametrize("size", [0, 1, 6])
def test_allocate_accepts_sizes_within_cache_limit(
    cache_manager: CacheManager, size: int
) -> None:
    assert cache_manager.allocate(size) == 0
