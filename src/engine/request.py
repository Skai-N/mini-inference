from concurrent.futures import Future
from dataclasses import dataclass
from engine.metrics import RequestMetrics

@dataclass
class RequestOutput:
    prompt: str
    generated_text: str
    num_generated_tokens: int
    metrics: RequestMetrics | None

@dataclass
class Request:
    prompt: str
    prompt_token_ids: list[int]
    max_new_tokens: int
    result: Future[RequestOutput]
    metrics: RequestMetrics    