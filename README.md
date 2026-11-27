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