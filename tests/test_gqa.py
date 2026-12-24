import pytest
import torch
from types import SimpleNamespace
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config as HfQwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention, Qwen2RotaryEmbedding

from engine.cache_manager import CacheMetadata
from engine.config import Qwen2Config
from engine.kernels.torch_ops import GroupedQueryAttention
from engine.runner import ModelRunner


HIDDEN_SIZE = 32
NUM_QUERY_HEADS = 4
NUM_KEY_VALUE_HEADS = 2
ROPE_THETA = 1_000_000.0


@pytest.mark.parametrize("seed", [0, 42, 1234])
@pytest.mark.parametrize("batch_size,seq_len", [(1, 1), (2, 7), (3, 16)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_grouped_query_attention_matches_qwen2(
    batch_size: int,
    seq_len: int,
    seed: int,
    dtype: torch.dtype,
) -> None:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(
        batch_size, seq_len, HIDDEN_SIZE, generator=generator, dtype=torch.float32
    ).to(dtype)

    config = Qwen2Config(
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=NUM_QUERY_HEADS,
        num_key_value_heads=NUM_KEY_VALUE_HEADS,
        rope_theta=ROPE_THETA,
    )
    actual_attention = GroupedQueryAttention(config, layer_idx=0).to(dtype=dtype)

    hf_config = HfQwen2Config(
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=NUM_QUERY_HEADS,
        num_key_value_heads=NUM_KEY_VALUE_HEADS,
        intermediate_size=HIDDEN_SIZE * 2,
        max_position_embeddings=seq_len,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA},
        _attn_implementation="eager",
    )
    reference_attention = Qwen2Attention(hf_config, layer_idx=0).to(dtype=dtype)
    rotary_embedding = Qwen2RotaryEmbedding(hf_config)

    with torch.no_grad():
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            actual_projection = getattr(actual_attention, name)
            reference_projection = getattr(reference_attention, name)
            reference_projection.weight.copy_(actual_projection.weight)
            if actual_projection.bias is not None:
                reference_projection.bias.copy_(actual_projection.bias)

    position_ids = torch.arange(seq_len).expand(batch_size, -1)
    position_embeddings = rotary_embedding(x, position_ids)
    runner = SimpleNamespace(device="cpu")
    causal_mask = ModelRunner._get_attention_mask(runner, position_ids, seq_len)
    reference_causal_mask = torch.zeros((seq_len, seq_len), dtype=dtype).masked_fill(
        causal_mask[0, 0, 0], float("-inf")
    )[None, None, :, :]
    cache_metadata = CacheMetadata(
        list(range(batch_size)),
        [0] * batch_size,
        [seq_len] * batch_size,
        seq_len,
        "cpu",
    )

    actual = actual_attention(x, position_embeddings, causal_mask, cache_metadata)
    expected, _ = reference_attention(
        x,
        position_embeddings=position_embeddings,
        attention_mask=reference_causal_mask,
    )

    tolerance = 1e-5 if dtype == torch.float32 else 1e-3
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
