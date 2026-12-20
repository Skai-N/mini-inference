import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from plots import plot_inter_token_latencies, plot_time_to_first_token, plot_time_per_output_token
from workloads import load_prompts, WorkloadType

from engine.engine import InferenceEngine


@dataclass
class BenchmarkConfig:
    benchmark_name: str
    workload_type: WorkloadType
    max_new_tokens: int
    workload_size: int | None = None
    plot_itl: bool = True
    plot_tpot: bool = True
    plot_ttft: bool = True
    save_raw_results: bool = False


class Benchmarker:
    def __init__(self, engine: InferenceEngine):
        self.engine = engine

        self.config = None
        self.result_metrics = None

        self.generated_throughput = None

    def _clear(self) -> None:
        self.config = None
        self.result_metrics = None
        return

    def save_results(self) -> None:
        results_path = self.save_dir / "raw_results.json"
        with results_path.open("w", encoding="utf-8") as results_file:
            json.dump(
                [asdict(metrics) for metrics in self.result_metrics],
                results_file,
                indent=2,
            )
        
        return

    def save_config(self) -> None:
        config_path = self.save_dir / "config.json"
        config_data = asdict(self.config)
        config_data["workload_type"] = self.config.workload_type.name.lower()

        with config_path.open("w", encoding="utf-8") as config_file:
            json.dump(config_data, config_file, indent=2)
        
        return

    def save_plots(self) -> None:
        if self.config.plot_itl:
            plot_inter_token_latencies(self.result_metrics, self.save_dir)

        if self.config.plot_tpot:
            plot_time_per_output_token(self.result_metrics, self.save_dir)

        if self.config.plot_ttft:
            plot_time_to_first_token(self.result_metrics, self.save_dir)
        
        return

    async def benchmark(self, config: BenchmarkConfig) -> None:
        self._clear()
        
        self.config = config

        benchmark_name = self.config.benchmark_name
        
        if (
            not benchmark_name
            or benchmark_name in {".", ".."}
            or Path(benchmark_name).name != benchmark_name
        ):
            raise ValueError("benchmark_name must be a single directory name")

        results_root = Path(__file__).parent / "results"

        self.save_dir = results_root / benchmark_name

        if self.save_dir.exists():
            shutil.rmtree(self.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        prompts = load_prompts(self.config.workload_type, self.config.workload_size)

        benchmark_start = perf_counter()
        results = [
            await self.engine.generate(prompt, self.config.max_new_tokens)
            for prompt in prompts
        ]
        benchmark_end = perf_counter()

        num_generated_tokens = sum(result.num_generated_tokens for result in results)

        self.generated_throughput = num_generated_tokens / (benchmark_end - benchmark_start)

        print(f"Generated throughput: {self.generated_throughput} tok/s")

        self.result_metrics = [result.metrics for result in results]

        self.save_plots()
        self.save_config()

        if self.config.save_raw_results:
            self.save_results()

        return