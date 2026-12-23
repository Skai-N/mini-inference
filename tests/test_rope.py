import pytest
import torch
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2RotaryEmbedding,
    apply_rotary_pos_emb,
)

from engine.kernels.torch_ops import apply_rope, get_position_embeddings


ROPE_THETA = 1_000_000.0  # Qwen2.5 default RoPE base
HEAD_DIM = 64  # Qwen2.5-0.5B: 896 hidden size / 14 attention heads


@pytest.fixture(scope="module")
def qwen2_rope() -> Qwen2RotaryEmbedding:
    config = Qwen2Config(
        hidden_size=HEAD_DIM,
        intermediate_size=HEAD_DIM * 2,
        num_attention_heads=1,
        num_key_value_heads=1,
        max_position_embeddings=32,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA},
    )
    return Qwen2RotaryEmbedding(config)

@pytest.mark.parametrize("seed", [0, 42, 1234])
@pytest.mark.parametrize(
    ("batch_size", "seq_len"),
    [(1, 1), (2, 7), (3, 32)]
)
def test_apply_rope_matches_qwen2(
    batch_size: int,
    seq_len: int,
    seed: int,
    qwen2_rope: Qwen2RotaryEmbedding,
) -> None:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(
        batch_size, 2, seq_len, HEAD_DIM, dtype=torch.float32, generator=generator
    )
    position_ids = torch.arange(seq_len).expand(batch_size, -1)

    cos, sin = qwen2_rope(x, position_ids)
    expected, _ = apply_rotary_pos_emb(
        x, x, cos, sin, unsqueeze_dim=1
    )

    inv_frequencies = 1.0 / (
        ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
    )
    position_embeddings = get_position_embeddings(position_ids, inv_frequencies, x.dtype)
    actual = apply_rope(x, position_embeddings)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
