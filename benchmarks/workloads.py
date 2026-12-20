import json
from pathlib import Path

_DATASETS_DIR = Path(__file__).parent / "datasets"

def _load_prompts(dataset_name: str, size: int | None = None) -> list[str]:
    dataset_path = _DATASETS_DIR / dataset_name
    with dataset_path.open(encoding="utf-8") as dataset_file:
        entries = json.load(dataset_file)

    if size is not None:
        entries = entries[:size]

    return [entry["prompt"] for entry in entries]

def load_short_prompts(size: int | None = None) -> list[str]:
    return _load_prompts("short_prompts.json", size)

def load_long_prompts(size: int | None = None) -> list[str]:
    return _load_prompts("long_prompts.json", size)
