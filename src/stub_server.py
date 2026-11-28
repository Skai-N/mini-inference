from asyncio import run

from engine.engine import InferenceEngine

async def main():
    inference_engine = InferenceEngine(model_id="Qwen/Qwen2.5-0.5B")

    prompt = "Hello world"
    print(f"Prompt: {prompt}")

    result = await inference_engine.generate(prompt=prompt, max_new_tokens=100)

    print(f"Response: {result}\nLength: {len(result)}")

if __name__ == "__main__":
    run(main())