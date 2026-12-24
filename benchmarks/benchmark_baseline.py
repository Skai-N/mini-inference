from asyncio import run

from benchmarker import Benchmarker, BenchmarkConfig
from workloads import WorkloadType

from engine.engine import InferenceEngine

async def main():
    engine = InferenceEngine(
                model_id="Qwen/Qwen2.5-0.5B",
                enable_kv_cache=False,
                enable_eos_termination=False,
                enable_metrics=True)
    
    benchmarker = Benchmarker(engine)

    config = BenchmarkConfig(
            benchmark_name="uncached",
            workload_type=WorkloadType.SHORT,
            max_new_tokens=100,
            workload_size=10,
            plot_itl=True,
            plot_tpot=True,
            plot_ttft=True,
            save_raw_results=False
        )
    
    return await benchmarker.benchmark(config)

if __name__ == "__main__":
    run(main())