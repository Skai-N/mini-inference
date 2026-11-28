import torch
import torch.nn as nn

from engine.config import Qwen2Config

def apply_rope(x: torch.Tensor, rope_theta: float) -> torch.Tensor:
    def get_angles(x: torch.Tensor, rope_theta: float) -> torch.Tensor:
        *_, seq_len, d_head = x.shape

        positions = torch.arange(seq_len, dtype=torch.float, device=x.device).float()
        frequencies = 1.0 / (rope_theta ** (torch.arange(0, d_head, 2, dtype=torch.float, device=x.device) / d_head))

        angles = positions[:, None] * frequencies[None, :]

        angles = torch.cat([angles, angles], dim=-1)

        return angles

    def get_rotation_half(x: torch.Tensor) -> torch.Tensor:
        *_, d_head = x.shape
        x_lower = x[..., :d_head // 2]
        x_upper = x[..., d_head // 2:]

        return torch.cat([-x_upper, x_lower], dim=-1)

    angles = get_angles(x, rope_theta)

    cos = angles.cos().to(x.dtype)
    sin = angles.sin().to(x.dtype)

    rotation_half = get_rotation_half(x)

    return cos * x + sin * rotation_half

class RMSNorm(nn.Module):
    def __init__(self, config: Qwen2Config):
        super().__init__()

        self.eps = config.rms_norm_eps
        self.hidden_dim = config.hidden_size

        self.weight = nn.Parameter(torch.ones(self.hidden_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.float()
        inv_rms = (x.square().mean(dim=-1, keepdim=True) + self.eps).rsqrt()

        x = inv_rms * x
        return self.weight* x.to(input_dtype)

class SwiGLU(nn.Module):
    def __init__(self, config: Qwen2Config):
        super().__init__()

        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.intermediate_size

        self.gate_proj = nn.Linear(self.hidden_dim, self.intermediate_dim, bias=False)
        self.up_proj = nn.Linear(self.hidden_dim, self.intermediate_dim, bias=False)
        self.down_proj = nn.Linear(self.intermediate_dim, self.hidden_dim, bias=False)

    @staticmethod
    def _silu(x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_projection = SwiGLU._silu(self.gate_proj(x))
        up_projection = self.up_proj(x)

        return self.down_proj(gate_projection * up_projection)

class GroupedQueryAttention(nn.Module):
    def __init__(self, config: Qwen2Config):
        super().__init__()

        self.rope_theta = config.rope_theta

        self.num_query_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        
        self.hidden_dim = config.hidden_size
        self.head_dim = self.hidden_dim // self.num_query_heads
        self.num_key_value_groups = self.num_query_heads // self.num_key_value_heads

        self.attn_scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(self.hidden_dim, self.num_query_heads * self.head_dim)
        self.k_proj = nn.Linear(self.hidden_dim, self.num_key_value_heads * self.head_dim)
        self.v_proj = nn.Linear(self.hidden_dim, self.num_key_value_heads * self.head_dim)
        self.o_proj = nn.Linear(self.num_query_heads * self.head_dim, self.hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape

        queries = self.q_proj(x)
        keys = self.k_proj(x)
        values = self.v_proj(x)

        queries = queries.reshape((batch, seq_len, self.num_query_heads, self.head_dim)).transpose(1, 2)
        keys = keys.reshape((batch, seq_len, self.num_key_value_heads, self.head_dim)).transpose(1, 2)
        values = values.reshape((batch, seq_len, self.num_key_value_heads, self.head_dim)).transpose(1, 2)

        queries = apply_rope(queries, self.rope_theta)
        keys = apply_rope(keys, self.rope_theta)

        queries = queries.reshape((batch, self.num_key_value_heads, self.num_key_value_groups, seq_len, self.head_dim))
        keys = keys.unsqueeze(2)
        values = values.unsqueeze(2)
        
        scores = queries @ keys.transpose(-2, -1) * self.attn_scale
        
        mask = scores.new_full((seq_len, seq_len), float("-inf")).triu(diagonal=1)
        weights = torch.softmax(scores + mask, dim=-1, dtype=torch.float).to(scores.dtype)

        output = weights @ values
        output = output.reshape((batch, self.num_query_heads, seq_len, self.head_dim)).transpose(1, 2)
        output = output.reshape((batch, seq_len, self.num_query_heads * self.head_dim))
        
        return self.o_proj(output)