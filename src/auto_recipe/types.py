from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RecipeVariant:
    name: str
    precision: str
    vram_minimum_gb: int
    description: str
    model_id: str | None = None
    extra_args: list[str] | None = None
    extra_env: dict[str, str] | None = None


@dataclass
class VLLMRecipe:
    provider: str
    model: str
    title: str = ""
    description: str = ""
    date_updated: str = ""
    difficulty: str = "beginner"
    tasks: list[str] | None = None
    hardware_status: dict[str, str] | None = None
    min_vllm_version: str = "0.6.0"
    architecture: str = "dense"
    parameter_count: str = ""
    active_parameters: str = ""
    context_length: int = 4096
    base_args: list[str] | None = None
    base_env: dict[str, str] | None = None
    variants: list[RecipeVariant] | None = None
    compatible_strategies: list[str] | None = None
    hardware_overrides: dict[str, dict] | None = None
    features: dict | None = None
    opt_in_features: list[str] | None = None
    dependencies: list[dict] | None = None
    flags: dict[str, str | bool] = field(default_factory=dict)
    source_url: str = ""

    def to_serve_command(self) -> str:
        parts = [f"vllm serve {self.provider}/{self.model}"]
        for k, v in self.flags.items():
            parts.append(f"--{k}" if v is True else f"--{k} {v}")
        if self.base_args:
            i = 0
            while i < len(self.base_args):
                k = self.base_args[i]
                if i + 1 < len(self.base_args) and not self.base_args[i + 1].startswith("--"):
                    parts.append(f"{k} {self.base_args[i + 1]}")
                    i += 2
                else:
                    parts.append(k)
                    i += 1
        return " \\\n  ".join(parts)


@dataclass
class BenchmarkMetrics:
    context_length: int
    throughput_tok_per_s: float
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
    seed_config_name: str
    reasoning: str
    benchmarks: list[BenchmarkMetrics] = field(default_factory=list)
    evals: list[EvalResult] = field(default_factory=list)
    guide_rules_applied: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
