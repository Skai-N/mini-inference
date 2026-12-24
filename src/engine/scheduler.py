from collections import deque
from dataclasses import dataclass, field

from engine.cache_manager import CacheManager
from engine.config import Qwen2Config
from engine.request import Request

@dataclass
class SchedulerRequest:
    request: Request
    generated_token_ids: list[int] = field(default_factory=list)
    cache_slot_idx: int | None = None
    num_cached_tokens: int = 0

class Scheduler:
    def __init__(
        self,
        config: Qwen2Config,
        max_batch_size: int,
        cache_manager: CacheManager | None,
        enable_eos_termination: bool = True
    ):
        self.cache_manager = cache_manager

        self.eos_token_id = config.eos_token_id
        self.enable_eos_termination = enable_eos_termination

        self.waiting_queue = deque()
        self.running_queue = []
        self.completed_requests = []
        
        self.max_batch_size = max_batch_size

    def add_request(self, request: Request) -> None:
        max_request_size = len(request.prompt_token_ids) + request.max_new_tokens - 1
        scheduler_request = SchedulerRequest(request)

        if self.cache_manager is not None and not self.cache_manager.allocate_viable(max_request_size):
            self.completed_requests.append(scheduler_request)
            return

        self.waiting_queue.append(scheduler_request)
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

            if self.cache_manager is not None:
                request.num_cached_tokens = len(request.request.prompt_token_ids) + len(request.generated_token_ids) - 1

            if len(request.generated_token_ids) == request.request.max_new_tokens \
                or (self.enable_eos_termination and token_id == self.eos_token_id):
                self.completed_requests.append(request)

                if self.cache_manager is not None:
                    self.cache_manager.free(request.cache_slot_idx)
            else:
                self.running_queue.append(request)

        while self.waiting_queue and len(self.running_queue) < self.max_batch_size and \
            (self.cache_manager is None or self.cache_manager.can_allocate()):
            request = self.waiting_queue.popleft()

            if self.cache_manager is not None:
                request.cache_slot_idx = self.cache_manager.allocate()
            
            self.running_queue.append(request)

        return