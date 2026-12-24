from asyncio import run

from engine.engine import InferenceEngine

async def main():
    inference_engine = InferenceEngine(
        model_id="Qwen/Qwen2.5-0.5B",
        enable_kv_cache=True,
        enable_eos_termination=True,
        enable_metrics=True)

    prompt = "Hello world"

    result = await inference_engine.generate(prompt=prompt, max_new_tokens=100)

    print(f"Prompt: {result.prompt}")
    print(f"Response: {result.generated_text}")
    print(f"Length: {result.num_generated_tokens}")

    if result.metrics:
        print(f"Latency: {result.metrics.complete_time - result.metrics.submit_time}s")

if __name__ == "__main__":
    run(main())