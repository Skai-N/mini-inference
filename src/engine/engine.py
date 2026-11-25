class InferenceEngine:
    def __init__(self, model: str):
        self.model = model

    def generate(self, prompt: str, max_new_tokens: int) -> str:
        raise NotImplementedError("InferenceEngine.generate is not yet implemented")