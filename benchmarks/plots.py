from pathlib import Path

import matplotlib.pyplot as plt

from engine.metrics import RequestMetrics

def _save_histogram(
    values: list[float],
    *,
    title: str,
    xlabel: str,
    save_path: Path,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots()
    if values:
        axis.hist(values, bins="auto")
    else:
        axis.text(0.5, 0.5, "No metric values available", ha="center", va="center")
        axis.set_yticks([])
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Count")
    figure.tight_layout()
    figure.savefig(save_path)
    plt.close(figure)
    return

def plot_inter_token_latencies(request_metrics: list[RequestMetrics], output_dir: Path) -> None:
    values = [
        latency
        for metrics in request_metrics
        for latency in metrics.inter_token_latencies
    ]
    
    _save_histogram(
        values,
        title="Inter-token latency distribution",
        xlabel="Latency (seconds)",
        save_path=output_dir / "inter_token_latencies.png"
    )
    return

def plot_time_to_first_token(request_metrics: list[RequestMetrics], output_dir: Path) -> None:
    values = [
        metrics.time_to_first_token
        for metrics in request_metrics
        if metrics.time_to_first_token is not None
    ]
    
    _save_histogram(
        values,
        title="Time to first token distribution",
        xlabel="Time to first token (seconds)",
        save_path=output_dir / "time_to_first_token.png"
    )
    return

def plot_time_per_output_token(request_metrics: list[RequestMetrics], output_dir: Path) -> None:
    values = [
        metrics.time_per_output_token
        for metrics in request_metrics
        if metrics.time_per_output_token is not None
    ]
    
    _save_histogram(
        values,
        title="Time per output token distribution",
        xlabel="Time per output token (seconds)",
        save_path=output_dir / "time_per_output_token.png"
    )
    return