import torch
import torch.nn as nn

from engine.config import Qwen2Config

def apply_rope(x_projection: torch.Tensor, rope_theta: float) -> torch.Tensor:
    def get_angles(x_projection: torch.Tensor, rope_theta: float) -> torch.Tensor:
        *_, seq_len, d_head = x_projection.shape

        positions = torch.arange(seq_len).float()
        frequencies = 1.0 / (rope_theta ** (torch.arange(0, d_head, 2).float() / d_head))

        angles = positions[:, None] * frequencies[None, :]

        angles = torch.cat([angles, angles], dim=-1)

        return angles

    def get_rotation_half(x_projection: torch.Tensor) -> torch.Tensor:
        *_, d_head = x_projection.shape
        x_lower = x_projection[..., :d_head // 2]
        x_upper = x_projection[..., d_head // 2:]

        return torch.cat([-x_upper, x_lower], dim=-1)

    angles = get_angles(x_projection, rope_theta)

    cos = angles.cos()
    sin = angles.sin()

    rotation_half = get_rotation_half(x_projection)

    return cos * x_projection + sin * rotation_half

class RMSNorm(nn.Module):
    def __init__(self, config: Qwen2Config):
        super().__init__()

        self.eps = config.rms_norm_eps
        self.hidden_size = config.hidden_size

        self.weight = nn.Parameter(torch.ones(self.hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.float()
        inv_rms = (x.square().mean(dim=-1, keepdim=True) + self.eps).rsqrt()

        x = inv_rms * x
        return self.weight* x.to(input_dtype)

class SwiGLU(nn.Module):
    def __init__(self, config: Qwen2Config):
        super().__init__()

        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size

        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def _silu(x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_projection = SwiGLU._silu(self.gate_proj(x))
        up_projection = self.up_proj(x)

        return self.down_proj(gate_projection * up_projection)

# gqa