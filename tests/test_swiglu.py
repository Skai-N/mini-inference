import pytest
import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP

from engine.config import Qwen2Config
from engine.kernels.torch_ops import SwiGLU


HIDDEN_SIZE = 64
INTERMEDIATE_SIZE = 128


@pytest.mark.parametrize("seed", [0, 42, 1234])
@pytest.mark.parametrize("input_shape", [(HIDDEN_SIZE,), (2, HIDDEN_SIZE), (3, 7, HIDDEN_SIZE)])
def test_swiglu_matches_qwen2(
    input_shape: tuple[int, ...],
    seed: int,
) -> None:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(*input_shape, dtype=torch.float32, generator=generator)

    config = Qwen2Config(
        hidden_size=HIDDEN_SIZE,
        intermediate_size=INTERMEDIATE_SIZE,
        hidden_act="silu",
    )
    actual_mlp = SwiGLU(config)
    reference_mlp = Qwen2MLP(config)

    with torch.no_grad():
        for name in ("gate_proj", "up_proj", "down_proj"):
            reference_projection = getattr(reference_mlp, name)
            actual_projection = getattr(actual_mlp, name)
            actual_projection.weight.copy_(reference_projection.weight)

    actual = actual_mlp(x)
    expected = reference_mlp(x)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
