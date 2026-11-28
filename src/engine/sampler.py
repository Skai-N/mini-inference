import torch

class Top1Sampler:
    def sample(self, logits: torch.Tensor) -> int:
        return torch.argmax(logits, dim=-1)[0]