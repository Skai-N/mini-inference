from asyncio import wrap_future
from concurrent.futures import Future
from threading import Thread
from queue import Queue

from engine.request import Request
from engine.sampler import Top1Sampler
from engine.scheduler import Scheduler
from engine.loader import load_model, load_tokenizer

import torch

class InferenceEngine:
    def __init__(self, model_id: str):
        self.device = "cuda"
        self.model, self.config = load_model(model_id, device=self.device)
        self.tokenizer = load_tokenizer(model_id)

        self.scheduler = Scheduler(self.config)
        self.incoming_request_queue = Queue()

        self.sampler = Top1Sampler()
        # initialize runner

        # start daemon thread run loop
        worker = Thread(target=self._run, daemon=True)
        worker.start()

    async def generate(self, prompt: str, max_new_tokens: int) -> str:
        result = Future()

        # add new request to queue
        prompt_token_ids = self.tokenizer.encode(prompt)
        self.incoming_request_queue.put(Request(prompt_token_ids, max_new_tokens, result))

        # async wait for request to complete
        return await wrap_future(result)

    def _mock_runner(self, token_ids: list[int]) -> torch.Tensor:
        return self.model(torch.tensor(token_ids, dtype=torch.int, device=self.device).unsqueeze(0), logits_to_keep=1)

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

            for request in requests:
                tokens = request.request.prompt_token_ids + request.generated_token_ids

                # execute runner
                logits = self._mock_runner(tokens)

                # execute sampler
                new_token_id = self.sampler.sample(logits)

                generated_token_ids.append(new_token_id)

            self.scheduler.update_from_output(requests, generated_token_ids)

            completed_requests = self.scheduler.get_completed_requests()
            if completed_requests:
                for request in completed_requests:
                    generated_tokens = self.tokenizer.decode(request.generated_token_ids, skip_special_tokens=True)
                    generated_text = "".join(generated_tokens)
                    request.request.result.set_result(generated_text)