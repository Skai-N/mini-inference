import torch
import torch.nn as nn

from engine.cache_manager import CacheMetadata
from engine.config import Qwen2Config

def get_position_embeddings(
    positions: torch.Tensor,
    inv_frequencies: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    angles = positions[..., None] * inv_frequencies[None, :]
    angles = torch.cat([angles, angles], dim=-1)

    cos = angles.cos().to(dtype)
    sin = angles.sin().to(dtype)

    return (cos, sin)

def apply_rope(x: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    *_, d_head = x.shape
    x_lower = x[..., :d_head // 2]
    x_upper = x[..., d_head // 2:]

    rotation_half = torch.cat([-x_upper, x_lower], dim=-1)

    cos, sin = position_embeddings

    # unsqueeze attention head dim
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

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
        return self.weight * x.to(input_dtype)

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
    def __init__(self, config: Qwen2Config, layer_idx):
        super().__init__()

        self.layer_idx = layer_idx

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

        self.cache_manager = None

    def forward(
        self,
        x: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
        cache_metadata: CacheMetadata | None = None
    ) -> torch.Tensor:
        batch, seq_len, _ = x.shape

        queries = self.q_proj(x)
        keys = self.k_proj(x)
        values = self.v_proj(x)

        queries = queries.reshape((batch, seq_len, self.num_query_heads, self.head_dim)).transpose(1, 2)
        keys = keys.reshape((batch, seq_len, self.num_key_value_heads, self.head_dim)).transpose(1, 2)
        values = values.reshape((batch, seq_len, self.num_key_value_heads, self.head_dim)).transpose(1, 2)

        queries = apply_rope(queries, position_embeddings)
        keys = apply_rope(keys, position_embeddings)

        if self.cache_manager is not None:
            keys, values = self.cache_manager.update(keys, values, self.layer_idx, cache_metadata)

        queries = queries.reshape((batch, self.num_key_value_heads, self.num_key_value_groups, seq_len, self.head_dim))
        keys = keys.unsqueeze(2)
        values = values.unsqueeze(2)
        
        scores = queries @ keys.transpose(-2, -1) * self.attn_scale
        scores.masked_fill_(attention_mask, float("-inf"))
        
        weights = torch.softmax(scores, dim=-1, dtype=torch.float).to(scores.dtype)

        output = weights @ values
        output = output.reshape((batch, self.num_query_heads, seq_len, self.head_dim)).transpose(1, 2)
        output = output.reshape((batch, seq_len, self.num_query_heads * self.head_dim))
        
        return self.o_proj(output)
