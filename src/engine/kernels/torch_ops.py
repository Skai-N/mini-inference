import torch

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