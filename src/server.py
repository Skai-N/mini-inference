from fastapi import FastAPI

from engine.engine import InferenceEngine

app = FastAPI()

inference_engine = InferenceEngine(model_id="Qwen/Qwen2.5-0.5B")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/generate")
async def generate(prompt: str, max_new_tokens: int):
    result = await inference_engine.generate(prompt, max_new_tokens)

    return {"result": result}