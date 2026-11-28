import copy

import pytest
import torch
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config as HfQwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM as HfQwen2ForCausalLM

from engine import loader


VOCAB_SIZE = 41
HIDDEN_SIZE = 32
INTERMEDIATE_SIZE = 64
NUM_QUERY_HEADS = 4
NUM_KEY_VALUE_HEADS = 2
NUM_HIDDEN_LAYERS = 2
SEQ_LEN = 16
ROPE_THETA = 1_000_000.0
RMS_NORM_EPS = 1e-6


@pytest.fixture(scope="module")
def qwen2_checkpoint(tmp_path_factory: pytest.TempPathFactory):
    checkpoint_path = tmp_path_factory.mktemp("qwen2-checkpoint")
    config = HfQwen2Config(
        vocab_size=VOCAB_SIZE,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=INTERMEDIATE_SIZE,
        num_attention_heads=NUM_QUERY_HEADS,
        num_key_value_heads=NUM_KEY_VALUE_HEADS,
        num_hidden_layers=NUM_HIDDEN_LAYERS,
        max_position_embeddings=SEQ_LEN,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA},
        rms_norm_eps=RMS_NORM_EPS,
        tie_word_embeddings=True,
        _attn_implementation="eager",
    )
    torch.manual_seed(1234)
    reference_model = HfQwen2ForCausalLM(config).eval()
    reference_model.save_pretrained(checkpoint_path, safe_serialization=True)
    return checkpoint_path, reference_model


@pytest.mark.parametrize("seed", [0, 42, 1234])
@pytest.mark.parametrize(("batch_size", "seq_len"), [(1, 1), (2, 7), (3, SEQ_LEN)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("logits_to_keep", [1, 0])
def test_qwen2_for_causal_lm_loaded_from_checkpoint_matches_huggingface(
    batch_size: int,
    seq_len: int,
    seed: int,
    dtype: torch.dtype,
    logits_to_keep: int,
    qwen2_checkpoint,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_path, reference_model = qwen2_checkpoint
    monkeypatch.setattr(
        loader,
        "snapshot_download",
        lambda repo_id, allow_patterns: str(checkpoint_path),
    )

    actual_model, _ = loader.load_model(
        "local-test-checkpoint", device="cpu", dtype=dtype
    )
    reference_model = copy.deepcopy(reference_model).to(dtype=dtype).eval()

    generator = torch.Generator(device="cpu").manual_seed(seed)
    input_ids = torch.randint(
        VOCAB_SIZE, (batch_size, seq_len), generator=generator
    )

    with torch.inference_mode():
        actual = actual_model(input_ids, logits_to_keep=logits_to_keep)
        expected = reference_model(
            input_ids,
            logits_to_keep=logits_to_keep,
            use_cache=False,
        ).logits

    tolerance = 1e-5 if dtype == torch.float32 else 1e-3
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
