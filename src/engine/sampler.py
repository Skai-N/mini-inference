import torch

class Top1Sampler:
    def sample(self, logits: torch.Tensor) -> list[int]:
        return torch.argmax(logits, dim=-1).flatten().tolist()