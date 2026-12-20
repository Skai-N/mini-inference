import json
from enum import IntEnum
from pathlib import Path

class WorkloadType(IntEnum):
    SHORT = 0
    LONG = 1

_DATASETS_DIR = Path(__file__).parent / "datasets"

def _load_prompts(dataset_name: str, size: int | None = None) -> list[str]:
    dataset_path = _DATASETS_DIR / dataset_name
    with dataset_path.open(encoding="utf-8") as dataset_file:
        entries = json.load(dataset_file)

    if size is not None:
        entries = entries[:size]

    return [entry["prompt"] for entry in entries]

def load_prompts(workload_type: WorkloadType, workload_size: int) -> list[str]:
    if workload_type == WorkloadType.SHORT:
        return _load_prompts("short_prompts.json", workload_size)
    
    if workload_type == WorkloadType.LONG:
        return _load_prompts("long_prompts.json", workload_size)