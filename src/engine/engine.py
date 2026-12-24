from asyncio import wrap_future
from concurrent.futures import Future
from threading import Thread
from queue import Queue
from time import perf_counter

from engine.cache_manager import CacheManager
from engine.metrics import RequestMetrics
from engine.request import Request, RequestOutput
from engine.runner import ModelRunner
from engine.sampler import Top1Sampler
from engine.scheduler import Scheduler
from engine.loader import ModelLoader

class InferenceEngine:
    def __init__(
            self,
            model_id: str,
            device: str = "cuda",
            enable_kv_cache: bool = True,
            enable_eos_termination: bool = True,
            enable_metrics: bool = False):
        self.device = device
        self.enable_kv_cache = enable_kv_cache
        self.enable_metrics = enable_metrics
        self.enable_eos_termination = enable_eos_termination
        
        self.loader = ModelLoader(model_id, device=self.device)
        self.config, self.model, self.tokenizer = self.loader.load()

        max_batch_size = 2
        max_cached_tokens = 200

        self.cache_manager = None

        if self.enable_kv_cache:
            self.cache_manager = CacheManager(self.config, max_batch_size, max_cached_tokens, self.device)

        self.scheduler = Scheduler(self.config, max_batch_size, self.cache_manager, self.enable_eos_termination)
        self.incoming_request_queue = Queue()

        self.sampler = Top1Sampler()
        self.runner = ModelRunner(self.model, self.config, self.cache_manager, self.device)

        # start daemon thread run loop
        worker = Thread(target=self._run, daemon=True)
        worker.start()

    async def generate(self, prompt: str, max_new_tokens: int) -> RequestOutput:
        result = Future()

        metrics = None
        if self.enable_metrics:
            metrics = RequestMetrics(perf_counter())

        # add new request to queue
        prompt_token_ids = self.tokenizer.encode(prompt)
        request = Request(prompt, prompt_token_ids, max_new_tokens, result, metrics)
        self.incoming_request_queue.put(request)

        # async wait for request to complete
        return await wrap_future(result)

    def _run(self):
        # continuously loop and perform scheduled work
        while True:
            for _ in range(self.incoming_request_queue.qsize()):
                try:
                    request = self.incoming_request_queue.get_nowait()
                except:
                    break

                self.scheduler.add_request(request)

            requests = self.scheduler.get_schedule()
            generated_token_ids = []

            if requests:
                if self.enable_metrics:
                    start_time = perf_counter()
                    for scheduled_request in requests:
                        if scheduled_request.request.metrics.start_time is None:
                            scheduled_request.request.metrics.start_time = start_time

                logits = self.runner.run(requests)
                generated_token_ids = self.sampler.sample(logits)

                if self.enable_metrics:
                    token_time = perf_counter()
                    for scheduled_request in requests:
                        scheduled_request.request.metrics.token_timestamps.append(token_time)

            self.scheduler.update_from_output(requests, generated_token_ids)

            completed_requests = self.scheduler.get_completed_requests()

            for request in completed_requests:
                generated_tokens = self.tokenizer.decode(request.generated_token_ids, skip_special_tokens=True)
                generated_text = "".join(generated_tokens)
                
                if self.enable_metrics:
                    request.request.metrics.complete_time = perf_counter()

                output = RequestOutput(
                    request.request.prompt,
                    generated_text,
                    len(request.generated_token_ids),
                    request.request.metrics
                    )
                
                request.request.result.set_result(output)