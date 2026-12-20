from dataclasses import dataclass, field

@dataclass
class RequestMetrics:
    submit_time: float = -1.0
    start_time: float = -1.0
    complete_time: float = -1.0
    token_timestamps: list[float] = field(default_factory=list)