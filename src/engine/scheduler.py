from collections import deque
from dataclasses import dataclass, field

from engine.config import Qwen2Config
from engine.request import Request

@dataclass
class SchedulerRequest:
    request: Request
    generated_token_ids: list[int] = field(default_factory=list)

class Scheduler:
    def __init__(self, config: Qwen2Config, enable_eos_termination: bool = True):
        self.eos_token_id = config.eos_token_id
        self.enable_eos_termination = enable_eos_termination

        self.waiting_queue = deque()
        self.running_queue = []
        self.completed_requests = []
        
        self.max_batch_size = 2

    def add_request(self, request: Request) -> None:
        self.waiting_queue.append(SchedulerRequest(request))
        return

    def get_completed_requests(self) -> list[SchedulerRequest]:
        completed_requests = self.completed_requests
        self.completed_requests = []

        return completed_requests

    def get_schedule(self) -> list[SchedulerRequest]:
        return self.running_queue.copy()

    def update_from_output(self, requests: list[SchedulerRequest], \
                           generated_token_ids: list[int]) -> None:
        self.running_queue = []

        for request, token_id in zip(requests, generated_token_ids):
            request.generated_token_ids.append(token_id)

            if len(request.generated_token_ids) == request.request.max_new_tokens \
                or (self.enable_eos_termination and token_id == self.eos_token_id):
                self.completed_requests.append(request)
            else:
                self.running_queue.append(request)

        while self.waiting_queue and len(self.running_queue) < self.max_batch_size:
            self.running_queue.append(self.waiting_queue.popleft())