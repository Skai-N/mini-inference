from concurrent.futures import Future
from dataclasses import dataclass

@dataclass
class Request:
    prompt_token_ids: list[int]
    max_new_tokens: int
    result: Future[str]