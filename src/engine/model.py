import torch
import torch.nn as nn

from engine.cache_manager import CacheManager, CacheMetadata
from engine.config import Qwen2Config
from engine.kernels.torch_ops import get_position_embeddings, GroupedQueryAttention, RMSNorm, SwiGLU

class Qwen2ForCausalLM(nn.Module):
    def __init__(self, config: Qwen2Config):
        super().__init__()
        self.model = Qwen2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def set_cache_manager(self, cache_manager: CacheManager) -> None:
        self.model.set_cache_manager(cache_manager)
        return

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attention_mask: torch.Tensor,
        cache_metadata: CacheMetadata | None = None,
        logits_to_keep: int = 0
    ) -> torch.Tensor:
        hidden_states = self.model(input_ids, positions, attention_mask, cache_metadata)

        hidden_states = hidden_states[:, -logits_to_keep:, :]

        return self.lm_head(hidden_states)

class Qwen2Model(nn.Module):
    def __init__(self, config: Qwen2Config):
        super().__init__()

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen2DecoderLayer(config, layer_idx)
                                     for layer_idx in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config)

        self.d_head = config.hidden_size // config.num_attention_heads
        self.rope_theta = config.rope_theta
        self.inv_frequencies = None

    def set_cache_manager(self, cache_manager: CacheManager) -> None:
        for layer in self.layers:
            layer.self_attn.cache_manager = cache_manager

        return
                
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attention_mask: torch.Tensor,
        cache_metadata: CacheMetadata | None = None
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)

        if self.inv_frequencies is None:
            self.inv_frequencies = 1.0 / (self.rope_theta ** (
                torch.arange(0, self.d_head, 2, dtype=torch.float, device=input_ids.device) / self.d_head
            ))
        
        position_embeddings = get_position_embeddings(
            positions,
            self.inv_frequencies,
            hidden_states.dtype
        )

        for layer in self.layers:
            hidden_states = layer(hidden_states, position_embeddings, attention_mask, cache_metadata)

        return self.norm(hidden_states)

class Qwen2DecoderLayer(nn.Module):
    def __init__(self, config: Qwen2Config, layer_idx):
        super().__init__()

        self.self_attn = GroupedQueryAttention(config, layer_idx)
        self.mlp = SwiGLU(config)
        self.input_layernorm = RMSNorm(config)
        self.post_attention_layernorm = RMSNorm(config)

    def forward(
        self,
        x: torch.Tensor,
        position_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
        cache_metadata: CacheMetadata | None = None
    ) -> torch.Tensor:
        x = self.self_attn(self.input_layernorm(x), position_embeddings, attention_mask, cache_metadata) + x
        x = self.mlp(self.post_attention_layernorm(x)) + x

        return x