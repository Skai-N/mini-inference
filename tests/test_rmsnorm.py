import pytest
import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

from engine.config import Qwen2Config
from engine.kernels.torch_ops import RMSNorm


HIDDEN_SIZE = 64
RMS_NORM_EPS = 1e-6


@pytest.mark.parametrize("seed", [0, 42, 1234])
@pytest.mark.parametrize("input_shape", [(HIDDEN_SIZE,), (2, HIDDEN_SIZE), (3, 7, HIDDEN_SIZE)])
def test_rmsnorm_matches_qwen2(
    input_shape: tuple[int, ...],
    seed: int,
) -> None:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(*input_shape, dtype=torch.float32, generator=generator)
    weight = torch.randn(HIDDEN_SIZE, dtype=torch.float32, generator=generator)

    config = Qwen2Config(hidden_size=HIDDEN_SIZE, rms_norm_eps=RMS_NORM_EPS)
    actual_norm = RMSNorm(config)
    reference_norm = Qwen2RMSNorm(HIDDEN_SIZE, eps=RMS_NORM_EPS)
    with torch.no_grad():
        actual_norm.weight.copy_(weight)
        reference_norm.weight.copy_(weight)

    actual = actual_norm(x)
    expected = reference_norm(x)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
