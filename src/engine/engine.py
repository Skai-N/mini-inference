from asyncio import wrap_future
from concurrent.futures import Future
from threading import Thread
from queue import Queue

from engine.request import Request
from engine.scheduler import Scheduler

from random import randint

class InferenceEngine:
    def __init__(self, model: str):
        self.model = model

        # load model
        # initialize scheduler
        self.scheduler = Scheduler()
        self.incoming_request_queue = Queue()
        # initialize runner

        # start daemon process run loop
        worker = Thread(target=self._run, daemon=True)
        worker.start()

    async def generate(self, prompt: str, max_new_tokens: int) -> str:
        result = Future()

        # add new request to queue
        prompt_token_ids = mock_tokenizer(prompt)
        self.incoming_request_queue.put(Request(prompt_token_ids, max_new_tokens, result))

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

            for request in requests:
                tokens = request.request.prompt_token_ids + request.generated_token_ids

                # execute runner
                logits = mock_runner(tokens)

                # execute sampler
                new_token_id = mock_sampler(logits)

                generated_token_ids.append(new_token_id)

            self.scheduler.update_from_output(requests, generated_token_ids)

            completed_requests = self.scheduler.get_completed_requests()
            if completed_requests:
                for request in completed_requests:
                    generated_text = mock_decoder(request.generated_token_ids)
                    request.request.result.set_result(generated_text)


def mock_tokenizer(prompt: str) -> list[int]:
    return [ord(char) for char in prompt]

def mock_decoder(token_ids: list[int]) -> str:
    return "".join([chr(token_id) for token_id in token_ids])

def mock_runner(token_ids: list[int]) -> list[float]:
    return [ord("a") + i for i in range(26)] + [0]

def mock_sampler(logits: list[float]) -> int:
    return logits[randint(0, len(logits) - 1)]