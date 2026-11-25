from engine.engine import InferenceEngine

def main():
    inference_engine = InferenceEngine(model="Qwen/Qwen2.5-0.5B")

    prompt = "Hello world"
    print(prompt)

    result = inference_engine.generate(prompt=prompt, max_new_tokens=100)

    print(result)

if __name__ == "__main__":
    main()