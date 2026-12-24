# mini-inference
Mini inference engine built using Python and Triton.

## Set up the environment

From the project root, sync the project dependencies into the uv virtual environment and start the venv:

```bash
uv sync
source .venv/bin/activate
```

## Start the FastAPI server

With the environment activated, start the development server from the project root:

```bash
fastapi dev src/server.py
```

Check the health endpoint:

```bash
curl http://127.0.0.1:8000/health
```

Send a prompt to the generation endpoint:

```bash
curl -X POST "http://127.0.0.1:8000/generate?prompt=Hello&max_new_tokens=50"
```

## Run the stub server

The stub server runs a single generation request from the terminal and prints the prompt and response:

```bash
python src/stub_server.py
```

## Run correctness checks

Run the validation suite from the project root with:

```bash
pytest
```


## Unexpected Learnings

### Numerical Differences Between Cached and Uncached Attention

12/24/26

### Observation:

When running the cached and uncached versions of the engine on the same prompt `"Hello world"`, the generated text differed slightly: the uncached version produced a program that reverses a string, whereas the cached version produced a program that found the max in a list. Both responses had very similar style and prefixes before divergence.

### Root Cause:

In the uncached engine, the softmax probability for a previously generated token differed slightly between the first time that token was generated and a later generation step. This difference was caused by the length of the token's softmax row growing due to masking of  future tokens in a later generation step. This produced a slightly different float32 softmax probability, which crossed a bfloat16 rounding bound, changing one attention weight.

On the other hand, the cached engine reused the key and value tensors for this token when it was first computed, leaving the score unchanged throughout all of later generation. The Top-1 sampler is sensitive to these minuscule variations in logit scores, so it picked a different output token, leading the cached and uncached engines to diverge in completions.

### Takeaway:

Since caching affects the number of query tokens passed through the model at each generation step, caching can cause downstream differences in results for any operation that reduces over the sequence dimension. In this case, that difference was due to recomputing the softmax score for an earlier token that now had a longer attention row.

More generally, differing tensor shapes can also affect backend kernel selection, which could lead to a variance in operation outputs.