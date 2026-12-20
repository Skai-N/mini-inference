from dataclasses import dataclass, field

@dataclass
class RequestMetrics:
    submit_time: float
    start_time: float | None = None
    complete_time: float | None = None
    token_timestamps: list[float] = field(default_factory=list)

    @property
    def time_to_first_token(self) -> float | None:
        if not self.token_timestamps:
            return None
        
        return self.token_timestamps[0] - self.start_time

    @property
    def time_per_output_token(self) -> float | None:
        timestamps = self.token_timestamps

        if len(timestamps) < 2:
            return None
        
        return (timestamps[-1] - timestamps[0]) / (len(timestamps) - 1)

    @property
    def inter_token_latencies(self) -> list[float] | None:
        timestamps = self.token_timestamps

        if len(timestamps) < 2:
            return None

        latencies = [timestamps[i] - timestamps[i - 1] for i in range(1, len(timestamps))]
        
        return latencies