from dataclasses import dataclass, field

@dataclass
class Qwen2Config:
    architectures: list[str] = field(
        default_factory=lambda: ["Qwen2ForCausalLM"]
    )
    attention_dropout: float = 0.0
    bos_token_id: int = 151643
    eos_token_id: int = 151643
    pad_token_id: int = 151643
    hidden_act: str = "silu"
    hidden_size: int = 896
    initializer_range: float = 0.02
    intermediate_size: int = 4864
    max_position_embeddings: int = 32768
    max_window_layers: int = 24
    model_type: str = "qwen2"
    num_attention_heads: int = 14
    num_hidden_layers: int = 24
    num_key_value_heads: int = 2
    rms_norm_eps: float = 1e-06
    rope_theta: float = 1000000.0
    sliding_window: int = 32768
    tie_word_embeddings: bool = True
    torch_dtype: str = "bfloat16"
    transformers_version: str = "4.40.1"
    use_cache: bool = True
    use_mrope: bool = False
    use_sliding_window: bool = False
    vocab_size: int = 151936