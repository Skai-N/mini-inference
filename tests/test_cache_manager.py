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
    return CacheManager(config, num_slots=3, max_cached_tokens=6, device="cpu")


def make_metadata(
    slot_idxs: list[int],
    starts: list[int],
    counts: list[int],
    max_seq_len: int,
) -> CacheMetadata:
    return CacheMetadata(
        slot_idxs,
        starts,
        counts,
        max_seq_len,
        "cpu",
    )


def test_metadata_builds_scatter_indices_from_explicit_cache_ranges() -> None:
    metadata = make_metadata([2, 0], [1, 3], [2, 2], 5)

    assert metadata.advanced_slot_idxs.tolist() == [2, 2, 0, 0]
    assert metadata.advanced_token_idxs.tolist() == [1, 2, 3, 4]
    assert metadata.source_batch_idxs.tolist() == [0, 0, 1, 1]
    assert metadata.source_token_idxs.tolist() == [0, 1, 0, 1]
    assert metadata.max_seq_len == 5


def test_update_writes_and_returns_batched_sequences(cache_manager: CacheManager) -> None:
    metadata = make_metadata([2, 0], [2, 4], [1, 1], 5)
    keys = torch.arange(8, dtype=torch.float32).reshape(2, 1, 1, 4)
    values = keys + 10

    actual_keys, actual_values = cache_manager.update(keys, values, 1, metadata)

    expected_keys = torch.zeros(2, 1, 5, 4)
    expected_keys[0, :, 2:3, :] = keys[0]
    expected_keys[1, :, 4:5, :] = keys[1]
    expected_values = torch.zeros_like(expected_keys)
    expected_values[0, :, 2:3, :] = values[0]
    expected_values[1, :, 4:5, :] = values[1]
    torch.testing.assert_close(actual_keys, expected_keys)
    torch.testing.assert_close(actual_values, expected_values)

    assert torch.count_nonzero(cache_manager.key_cache[0]) == 0
    assert torch.count_nonzero(cache_manager.key_cache[1, 1]) == 0


def test_update_appends_tokens_without_overwriting_prefix(cache_manager: CacheManager) -> None:
    slot = 1
    writes = [
        (make_metadata([slot], [0], [2], 2), 0, 8),
        (make_metadata([slot], [2], [1], 3), 100, 4),
        (make_metadata([slot], [3], [1], 4), 200, 4),
    ]
    all_keys = []
    all_values = []
    for metadata, start, count in writes:
        keys = torch.arange(start, start + count, dtype=torch.float32).reshape(1, 1, count // 4, 4)
        values = keys + 20
        cache_manager.update(keys, values, 0, metadata)
        all_keys.append(keys)
        all_values.append(values)

    read = make_metadata([slot], [0], [4], 4)
    actual_keys, actual_values = cache_manager.get_cache(0, read)
    torch.testing.assert_close(actual_keys, torch.cat(all_keys, dim=2))
    torch.testing.assert_close(actual_values, torch.cat(all_values, dim=2))


def test_allocation_separates_size_viability_from_slot_availability(
    cache_manager: CacheManager,
) -> None:
    assert cache_manager.allocate_viable(1)
    assert cache_manager.allocate_viable(6)
    assert not cache_manager.allocate_viable(0)
    assert not cache_manager.allocate_viable(7)

    assert cache_manager.can_allocate()
    assert [cache_manager.allocate() for _ in range(3)] == [0, 1, 2]
    assert not cache_manager.can_allocate()
    assert cache_manager.allocate() is None

    cache_manager.free(1)
    assert cache_manager.can_allocate()
    assert cache_manager.allocate() == 1


@pytest.mark.parametrize("size", [1, 6])
def test_allocate_viable_accepts_sizes_within_cache_limit(
    cache_manager: CacheManager, size: int
) -> None:
    assert cache_manager.allocate_viable(size)
