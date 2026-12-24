from concurrent.futures import Future
from copy import deepcopy
from unittest.mock import Mock

import pytest
import torch

from engine.config import Qwen2Config
from engine.engine import InferenceEngine
from engine.model import Qwen2ForCausalLM
from engine.request import Request


def test_kv_cache_matches_uncached_logits_and_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Qwen2Config(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        torch_dtype=torch.bfloat16,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1234)
        model = Qwen2ForCausalLM(config).to(dtype=config.torch_dtype).eval()

    model_loader = Mock()
    model_loader.load.side_effect = lambda: (config, deepcopy(model), None)
    monkeypatch.setattr("engine.engine.ModelLoader", Mock(return_value=model_loader))
    # Drive the engine's scheduler and runner synchronously to inspect each step.
    monkeypatch.setattr("engine.engine.Thread", Mock())
    cached = InferenceEngine("test-model", device="cpu", enable_kv_cache=True)
    uncached = InferenceEngine("test-model", device="cpu", enable_kv_cache=False)

    cached_attention = Mock(return_value=None)
    uncached_attention = Mock(return_value=None)
    prompts = [[2, 5, 7], [3, 11, 13, 17, 19]]
    max_new_tokens = 5
    for engine, attention_hook in ((cached, cached_attention), (uncached, uncached_attention)):
        for layer in engine.model.model.layers:
            layer.self_attn.register_forward_hook(attention_hook)
        for prompt in prompts:
            engine.scheduler.add_request(Request("", prompt, max_new_tokens, Future(), None))
        engine.scheduler.update_from_output([], [])

    max_prompt_len = max(map(len, prompts))
    for step in range(max_new_tokens):
        cached_requests = cached.scheduler.get_schedule()
        uncached_requests = uncached.scheduler.get_schedule()
        cached_logits = cached.runner.run(cached_requests)
        uncached_logits = uncached.runner.run(uncached_requests)
        assert cached_logits.shape == (len(prompts), config.vocab_size)
        assert cached_logits.dtype == uncached_logits.dtype == torch.bfloat16
        torch.testing.assert_close(cached_logits, uncached_logits)

        assert cached_attention.call_count == uncached_attention.call_count == config.num_hidden_layers
        for cached_call, uncached_call in zip(
            cached_attention.call_args_list, uncached_attention.call_args_list
        ):
            cached_output = cached_call.args[2]
            uncached_output = uncached_call.args[2]
            assert cached_output.dtype == uncached_output.dtype == torch.bfloat16
            assert cached_output.shape[1] == (1 if step else max_prompt_len)
            assert uncached_output.shape[1] == max_prompt_len + step
            for batch_idx, prompt in enumerate(prompts):
                prefix_len = len(prompt) + step
                query_len = 1 if step else len(prompt)
                torch.testing.assert_close(
                    cached_output[batch_idx, :query_len],
                    uncached_output[batch_idx, prefix_len - query_len:prefix_len],
                )
        cached_attention.reset_mock()
        uncached_attention.reset_mock()

        cached_tokens = cached.sampler.sample(cached_logits)
        uncached_tokens = uncached.sampler.sample(uncached_logits)
        assert cached_tokens == uncached_tokens, f"Greedy tokens diverged at generation step {step + 1}"
        cached.scheduler.update_from_output(cached_requests, cached_tokens)
        uncached.scheduler.update_from_output(uncached_requests, uncached_tokens)
