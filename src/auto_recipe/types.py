from dataclasses import dataclass, field
from typing import Optional


@dataclass
class VLLMRecipe:
    provider: str
    model: str
    flags: dict[str, str | bool]
    source_url: str

    def to_serve_command(self) -> str:
        parts = [f"vllm serve {self.provider}/{self.model}"]
        for k, v in self.flags.items():
            parts.append(f"--{k}" if v is True else f"--{k} {v}")
        return " \\\n  ".join(parts)


@dataclass
class BenchmarkMetrics:
    context_length: int
    throughput_req_per_s: float
    ttft_ms: float
    tpot_ms: float


@dataclass
class BenchmarkResult:
    config_name: str
    flags: dict[str, str | bool]
    metrics: list[BenchmarkMetrics]


@dataclass
class EvalResult:
    config_name: str
    score: float
    task: str


@dataclass
class Candidate:
    name: str
    flags: dict[str, str | bool]
    seed_config_name: str  # which prior config this was derived from
    reasoning: str
    benchmarks: list[BenchmarkMetrics] = field(default_factory=list)
    evals: list[EvalResult] = field(default_factory=list)
