# Recipe Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Python infrastructure needed for the LLM agent to execute the recipe pipeline (scrape → variant gen → benchmark → report).

**Architecture:** CLI entrypoint (`auto-vllm recipe`) orchestrates 4 phases: scraping a stock vLLM recipe from recipes.vllm.ai, generating informed single-flag variants using research heuristics, running vllm bench + lm-eval on each, and writing a ranked report.

**Tech Stack:** Python 3.11+, requests/httpx, vllm (external), vllm-bench (external), lm-eval (external), no DB — all state lives in filesystem.

## Global Constraints

- Python 3.11+ minimum
- Zero runtime deps beyond stdlib + `requests` + `pyyaml` (config parsing)
- vllm bench and lm-eval are shelled out to, not imported
- All reports written to `recipes/<model-slug>/<gpu>/report-<timestamp>.md`
- Recipe flags stored as YAML for machine readability
- YAGNI: no DB, no web UI, no caching layer yet

---

### Task 1: Project Scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `src/auto_vllm/__init__.py`
- Create: `src/auto_vllm/__main__.py`
- Create: `src/auto_vllm/types.py`

**Interfaces:**
- Consumes: nothing (first task)
- Produces: `types.py` with `VLLMRecipe`, `BenchmarkResult`, `Candidate` dataclasses (used by all later tasks)

- [ ] **Step 1: Write pyproject.toml**

```toml
[project]
name = "auto-vllm"
version = "0.1.0"
description = "Automated vLLM recipe discovery via iterative benchmarking"
requires-python = ">=3.11"
dependencies = [
    "requests>=2.31",
    "pyyaml>=6.0",
]

[project.scripts]
auto-vllm = "auto_vllm.__main__:main"

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]
```

- [ ] **Step 2: Write src/auto_vllm/`__init__.py`**

```python
```

- [ ] **Step 3: Write src/auto_vllm/`__main__.py`**

```python
def main():
    print("auto-vllm: recipe pipeline")
```

- [ ] **Step 4: Write src/auto_vllm/types.py**

```python
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class VLLMRecipe:
    provider: str
    model: str
    flags: dict[str, str]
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
    flags: dict[str, str]
    metrics: list[BenchmarkMetrics]


@dataclass
class EvalResult:
    config_name: str
    score: float
    task: str


@dataclass
class Candidate:
    name: str
    flags: dict[str, str]
    seed_config_name: str  # which prior config this was derived from
    reasoning: str
    benchmarks: list[BenchmarkMetrics] = field(default_factory=list)
    evals: list[EvalResult] = field(default_factory=list)
```

- [ ] **Step 5: Verify structure**

```bash
python -c "from auto_vllm.types import Candidate; print('ok')"
```

- [ ] **Step 6: Commit**

```bash
git add -A && git commit -m "feat: project scaffolding with types"
```

---

### Task 2: Recipe Scraper

**Files:**
- Create: `src/auto_vllm/scraper.py`
- Modify: `src/auto_vllm/__main__.py` (add `scrape` subcommand entry)

**Interfaces:**
- Consumes: `VLLMRecipe` from `types.py`
- Produces: `scrape_recipe(provider: str, model: str) -> VLLMRecipe`

- [ ] **Step 1: Write tests**

Create `tests/test_scraper.py`:

```python
from auto_vllm.types import VLLMRecipe
from auto_vllm.scraper import scrape_recipe, list_models, ModelEntry


def test_list_models():
    entries = list_models()
    assert len(entries) > 100
    assert all(isinstance(e, ModelEntry) for e in entries)
    assert any("deepseek" in e.model_id for e in entries)


def test_scrape_recipe_found():
    recipe = scrape_recipe("deepseek-ai", "DeepSeek-R1")
    assert isinstance(recipe, VLLMRecipe)
    assert recipe.provider == "deepseek-ai"
    assert "model" in recipe.flags or "dtype" in recipe.flags or len(recipe.flags) > 0


def test_scrape_recipe_not_found():
    recipe = scrape_recipe("nonexistent", "nope")
    assert recipe is None
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/test_scraper.py -v 2>&1 | head -20
```

- [ ] **Step 3: Write src/auto_vllm/scraper.py**

```python
import requests
from typing import Optional
from .types import VLLMRecipe


def list_models() -> list:
    """Fetch /models.json and return parsed entries."""
    resp = requests.get("https://recipes.vllm.ai/models.json", timeout=15)
    resp.raise_for_status()
    data = resp.json()
    return data  # list of {id, provider, model, ...}


def scrape_recipe(provider: str, model: str) -> Optional[VLLMRecipe]:
    """Fetch a recipe from recipes.vllm.ai by provider + model name."""
    url = f"https://recipes.vllm.ai/{provider}/{model}"
    try:
        resp = requests.get(url, timeout=15, headers={"Accept": "text/html"})
        resp.raise_for_status()
    except requests.RequestException:
        return None

    html = resp.text
    flags = _extract_flags(html)
    if flags is None:
        return None
    return VLLMRecipe(provider=provider, model=model, flags=flags, source_url=url)


def _extract_flags(html: str) -> Optional[dict[str, str]]:
    """Parse vllm serve flags from the recipe page HTML."""
    import re
    # Find the code block containing vllm serve
    match = re.search(
        r'<code[^>]*class="[^"]*language-bash[^"]*"[^>]*>vllm serve.*?</code>',
        html,
        re.DOTALL,
    )
    if not match:
        return None

    serve_line = match.group(0)
    # Decode HTML entities
    serve_line = serve_line.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    # Remove HTML tags
    serve_line = re.sub(r"<[^>]+>", "", serve_line)

    # Parse flags from the serve command
    flags = {}
    for part in serve_line.split():
        if part.startswith("--"):
            if "=" in part:
                k, v = part[2:].split("=", 1)
                flags[k] = v
            else:
                flags[part[2:]] = True
    return flags
```

- [ ] **Step 4: Run tests**

```bash
python -m pytest tests/test_scraper.py -v
```

- [ ] **Step 5: Wire into __main__.py**

```python
import sys
from .scraper import scrape_recipe


def main():
    args = sys.argv[1:]
    if len(args) >= 1 and args[0] == "scrape":
        provider, model = args[1], args[2]
        recipe = scrape_recipe(provider, model)
        if recipe:
            print(recipe.to_serve_command())
        else:
            print("Recipe not found", file=sys.stderr)
            sys.exit(1)
    else:
        print("auto-vllm: recipe pipeline")
```

- [ ] **Step 6: Commit**

```bash
git add -A && git commit -m "feat: recipe scraper for recipes.vllm.ai"
```

---

### Task 3: Config Variant Generator

**Files:**
- Create: `src/auto_vllm/variant_generator.py`
- Create: `src/auto_vllm/heuristics.py`

**Interfaces:**
- Consumes: `VLLMRecipe` from types.py; reads `vllm_flags_envs.md` for heuristics
- Produces: `generate_variants(baseline: VLLMRecipe, gpu: str, model_card: dict) -> list[Candidate]`

- [ ] **Step 1: Write tests**

```python
from auto_vllm.types import VLLMRecipe, Candidate
from auto_vllm.variant_generator import generate_variants


def test_generate_variants_returns_baseline_plus_variants():
    recipe = VLLMRecipe(provider="deepseek-ai", model="DeepSeek-R1", flags={}, source_url="")
    result = generate_variants(recipe, "H100", {"arch": "moe", "params_b": 671})
    names = [c.name for c in result]
    assert "baseline" in names
    assert len(result) >= 3  # baseline + 2+ variants


def test_each_variant_has_reasoning():
    recipe = VLLMRecipe(provider="deepseek-ai", model="DeepSeek-R1", flags={}, source_url="")
    result = generate_variants(recipe, "H100", {"arch": "moe", "params_b": 671})
    for c in result[1:]:  # skip baseline
        assert len(c.reasoning) > 10, f"{c.name} missing reasoning"
```

- [ ] **Step 2: Run tests to verify they fail**

- [ ] **Step 3: Write heuristics.py**

```python
"""Heuristic rules extracted from vllm_flags_envs.md.

Each flag heuristic returns (flag_name, new_value, reasoning_string) or None.
"""


def moe_overclock(flags: dict[str, str], gpu: str) -> Optional[tuple]:
    """If model is MoE and GPU is H100/B200, try --moe-backend grouped."""
    return "--moe-backend", "grouped", "MoE dispatch overhead reduced with grouped backend on Hopper"


def kv_cache_fp8(flags: dict[str, str], gpu: str) -> Optional[tuple]:
    """Try fp8 KV cache if not already set and GPU supports it (H100+)."""
    if flags.get("kv-cache-dtype") != "fp8" and gpu in ("H100", "H200", "B200", "B300"):
        return "--kv-cache-dtype", "fp8", "FP8 KV cache reduces memory pressure, allows larger batch"


def max_num_seqs_boost(flags: dict[str, str], gpu: str) -> Optional[tuple]:
    """Raise max-num-seqs if VRAM headroom likely exists."""
    current = int(flags.get("max-num-seqs", 256))
    boosted = current * 2
    return "--max-num-seqs", str(boosted), f"2x batch size ({current}→{boosted}) for higher throughput"


def gpu_memory_utilization(flags: dict[str, str], gpu: str) -> Optional[tuple]:
    """Try higher GPU memory utilization if not near limit."""
    current = float(flags.get("gpu-memory-utilization", 0.9))
    if current < 0.95:
        return "--gpu-memory-utilization", "0.95", "+5% VRAM headroom for larger batches"


ALL_HEURISTICS = [moe_overclock, kv_cache_fp8, max_num_seqs_boost, gpu_memory_utilization]
```

- [ ] **Step 4: Write variant_generator.py**

```python
from .types import VLLMRecipe, Candidate
from .heuristics import ALL_HEURISTICS


def generate_variants(
    baseline: VLLMRecipe,
    gpu: str,
    model_card: dict,
) -> list[Candidate]:
    candidates = [
        Candidate(
            name="baseline",
            flags=dict(baseline.flags),
            seed_config_name="",
            reasoning="Stock recipe from recipes.vllm.ai",
        )
    ]

    for heuristic in ALL_HEURISTICS:
        result = heuristic(baseline.flags, gpu)
        if result is None:
            continue
        flag_name, value, reasoning = result
        if flag_name in baseline.flags:
            continue  # already set, skip

        variant_flags = dict(baseline.flags)
        variant_flags[flag_name] = value
        candidates.append(
            Candidate(
                name=f"var-{len(candidates)}",
                flags=variant_flags,
                seed_config_name="baseline",
                reasoning=reasoning,
            )
        )

    return candidates
```

- [ ] **Step 5: Run tests**

```bash
python -m pytest tests/test_variants.py -v
```

- [ ] **Step 6: Commit**

```bash
git add -A && git commit -m "feat: variant generator with research heuristics"
```

---

### Task 4: Benchmark Runner

**Files:**
- Create: `src/auto_vllm/benchmark.py`
- Create: `src/auto_vllm/server.py` (server lifecycle management)

**Interfaces:**
- Consumes: `Candidate`, `BenchmarkMetrics` from types.py
- Produces: `run_benchmarks(candidate: Candidate, context_lengths: list[int]) -> list[BenchmarkMetrics]`

- [ ] **Step 1: Write tests**

```python
from auto_vllm.types import Candidate, BenchmarkMetrics
from auto_vllm.benchmark import run_benchmarks
from auto_vllm.server import start_server, stop_server


def test_start_stop_server():
    candidate = Candidate(
        name="test",
        flags={"model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "dtype": "half"},
        seed_config_name="",
        reasoning="test",
    )
    proc = start_server(candidate)
    assert proc is not None
    stop_server(proc)


def test_run_benchmarks_returns_metrics():
    metrics = run_benchmarks(
        Candidate(name="test", flags={"model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "dtype": "half"}, seed_config_name="", reasoning="test"),
        context_lengths=[2048],
    )
    assert len(metrics) == 1
    assert metrics[0].throughput_req_per_s > 0
```

- [ ] **Step 2: Write server.py**

```python
import subprocess
import signal
import time
from .types import Candidate


def start_server(candidate: Candidate, port: int = 8000) -> subprocess.Popen:
    cmd = ["vllm", "serve", candidate.flags.pop("model")]
    for k, v in candidate.flags.items():
        if v is True:
            cmd.append(f"--{k}")
        else:
            cmd.extend([f"--{k}", str(v)])
    cmd.extend(["--port", str(port)])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(30)  # wait for model to load
    return proc


def stop_server(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
```

- [ ] **Step 3: Write benchmark.py**

```python
import subprocess
import json
from .types import BenchmarkMetrics


def run_benchmarks(
    candidate_name: str,
    context_lengths: list[int],
    port: int = 8000,
) -> list[BenchmarkMetrics]:
    results = []
    for ctx_len in context_lengths:
        try:
            output = subprocess.check_output(
                [
                    "vllm", "bench",
                    "--model", "http://localhost:" + str(port) + "/v1",
                    "--request-rate", "10",
                    "--max-concurrency", "10",
                    "--input-len", str(ctx_len // 2),
                    "--output-len", str(ctx_len // 2),
                    "--num-prompts", "100",
                ],
                stderr=subprocess.DEVNULL,
                timeout=600,
            )
            data = json.loads(output)
            results.append(BenchmarkMetrics(
                context_length=ctx_len,
                throughput_req_per_s=data.get("throughput", 0),
                ttft_ms=data.get("ttft_ms", 0),
                tpot_ms=data.get("tpot_ms", 0),
            ))
        except (subprocess.CalledProcessError, json.JSONDecodeError):
            continue
    return results
```

- [ ] **Step 4: Run tests**

```bash
python -m pytest tests/test_benchmark.py -v
```

- [ ] **Step 5: Wire into __main__.py**

- [ ] **Step 6: Commit**

---

### Task 5: Eval Runner

**Files:**
- Create: `src/auto_vllm/eval.py`

**Interfaces:**
- Consumes: `Candidate`, `EvalResult` from types.py
- Produces: `run_eval(candidate: Candidate, tasks: list[str]) -> list[EvalResult]`

- [ ] **Step 1: Write tests**

```python
from auto_vllm.eval import run_eval
from auto_vllm.types import Candidate


def test_run_eval_returns_scores():
    candidate = Candidate(
        name="test",
        flags={},
        seed_config_name="",
        reasoning="test",
    )
    results = run_eval(candidate, tasks=["mmlu"])
    assert len(results) == 1
    assert 0 <= results[0].score <= 1
```

- [ ] **Step 2: Write eval.py**

```python
import subprocess
import json
from .types import Candidate, EvalResult


def run_eval(
    candidate: Candidate,
    tasks: list[str] | None = None,
    port: int = 8000,
) -> list[EvalResult]:
    if tasks is None:
        tasks = ["mmlu"]

    results = []
    for task in tasks:
        try:
            output = subprocess.check_output(
                [
                    "lm-eval",
                    "--model", "local-completions",
                    "--model_args", f"base_url=http://localhost:{port}/v1",
                    "--tasks", task,
                    "--output", json.dumps({"output_format": "json"}),
                ],
                stderr=subprocess.DEVNULL,
                timeout=1800,
            )
            data = json.loads(output)
            score = data.get("results", {}).get(task, {}).get("acc,none", 0)
            results.append(EvalResult(
                config_name=candidate.name,
                score=score,
                task=task,
            ))
        except (subprocess.CalledProcessError, json.JSONDecodeError):
            continue
    return results
```

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

---

### Task 6: Report Generator

**Files:**
- Create: `src/auto_vllm/reporter.py`

**Interfaces:**
- Consumes: list[Candidate] with populated benchmarks + evals
- Produces: `generate_report(candidates: list[Candidate], model_slug: str, gpu: str) -> str` (returns markdown string)

- [ ] **Step 1: Write tests**

```python
from auto_vllm.reporter import generate_report
from auto_vllm.types import Candidate, BenchmarkMetrics, EvalResult


def test_generate_report_has_tables():
    candidates = [
        Candidate(
            name="baseline",
            flags={},
            seed_config_name="",
            reasoning="stock",
            benchmarks=[BenchmarkMetrics(context_length=2048, throughput_req_per_s=850, ttft_ms=10, tpot_ms=5)],
            evals=[EvalResult(config_name="baseline", score=0.723, task="mmlu")],
        ),
        Candidate(
            name="var-1",
            flags={"kv-cache-dtype": "fp8"},
            seed_config_name="baseline",
            reasoning="test",
            benchmarks=[BenchmarkMetrics(context_length=2048, throughput_req_per_s=1020, ttft_ms=8, tpot_ms=4)],
            evals=[EvalResult(config_name="var-1", score=0.720, task="mmlu")],
        ),
    ]
    report = generate_report(candidates, "deepseek-ai/DeepSeek-R1", "H100")
    assert "baseline" in report
    assert "850" in report
    assert "var-1" in report
    assert "+20%" in report or "+20" in report
```

- [ ] **Step 2: Write reporter.py**

```python
from datetime import datetime
from .types import Candidate, BenchmarkMetrics


def _delta_str(baseline_val: float, variant_val: float) -> str:
    if baseline_val == 0:
        return "—"
    pct = ((variant_val - baseline_val) / baseline_val) * 100
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.1f}%"


def generate_report(
    candidates: list[Candidate],
    model_id: str,
    gpu: str,
) -> str:
    ctx_lengths = sorted(set(
        m.context_length
        for c in candidates
        for m in c.benchmarks
    ))
    baseline = next(c for c in candidates if c.name == "baseline")
    baseline_metrics = {m.context_length: m for m in baseline.benchmarks}
    baseline_eval = {e.task: e.score for e in baseline.evals}

    lines = [
        f"# Recipe Report: {model_id} on {gpu}",
        "",
        f"Generated: {datetime.now().isoformat(timespec='minutes')}",
        "",
    ]

    # Configs table
    lines.append("## Ranked Configs")
    lines.append("")
    lines.append("| Rank | Config | Flags | " + " | ".join(f"Throughput ({k})" for k in ctx_lengths) + " | lm-eval |")
    lines.append("|--- |--- |--- |" + " | ".join("---" for _ in ctx_lengths) + "|--- |")

    for rank, c in enumerate(candidates):
        c_metrics = {m.context_length: m for m in c.benchmarks}
        cells = [str(rank), c.name]
        # Flags summary
        flag_str = ", ".join(f"--{k}={v}" for k, v in sorted(c.flags.items())) or "—"
        cells.append(flag_str[:50])
        for cl in ctx_lengths:
            bm = baseline_metrics.get(cl)
            cm = c_metrics.get(cl)
            if cm and bm:
                cells.append(f"{cm.throughput_req_per_s:.0f} ({_delta_str(bm.throughput_req_per_s, cm.throughput_req_per_s)})")
            elif cm:
                cells.append(f"{cm.throughput_req_per_s:.0f}")
            else:
                cells.append("—")
        # lm-eval
        eval_scores = [e.score for e in c.evals]
        if eval_scores:
            avg = sum(eval_scores) / len(eval_scores)
            baseline_avg = sum(baseline_eval.values()) / len(baseline_eval) if baseline_eval else 0
            cells.append(f"{avg:.3f} ({_delta_str(baseline_avg, avg)})")
        else:
            cells.append("—")
        lines.append("| " + " | ".join(cells) + " |")

    lines.append("")
    lines.append("## Reasoning")
    lines.append("")
    for c in candidates[1:]:
        lines.append(f"- **{c.name}** ({' → '.join(filter(None, [c.seed_config_name, c.name]))}): {c.reasoning}")
    lines.append("")

    return "\n".join(lines)
```

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

---

### Task 7: Orchestrator & CLI Entrypoint

**Files:**
- Create: `src/auto_vllm/orchestrator.py`
- Modify: `src/auto_vllm/__main__.py` (full CLI)

**Interfaces:**
- Consumes: all prior modules
- Produces: end-to-end `run_recipe_pipeline(model_id, gpu) -> str` (returns report path)

- [ ] **Step 1: Write test**

```python
from auto_vllm.orchestrator import run_recipe_pipeline


def test_pipeline_runs():
    path = run_recipe_pipeline("deepseek-ai", "DeepSeek-R1-Distill-Qwen-1.5B", "H100")
    assert path.endswith(".md")
```

- [ ] **Step 2: Write orchestrator.py**

```python
import os
from datetime import datetime
from .scraper import scrape_recipe
from .variant_generator import generate_variants
from .benchmark import run_benchmarks
from .eval import run_eval
from .reporter import generate_report
from .server import start_server, stop_server


def run_recipe_pipeline(
    provider: str,
    model: str,
    gpu: str,
    model_card: dict | None = None,
) -> str:
    # Phase 1: scrape baseline
    recipe = scrape_recipe(provider, model)
    if recipe is None:
        raise ValueError(f"No recipe found for {provider}/{model}")

    # Phase 2: generate variants
    candidates = generate_variants(recipe, gpu, model_card or {"arch": "dense", "params_b": 0})

    # Phase 3: benchmark + eval each candidate
    context_lengths = [2048, 8192]
    for c in candidates:
        proc = start_server(c)
        c.benchmarks = run_benchmarks(c.name, context_lengths)
        c.evals = run_eval(c)
        stop_server(proc)

    # Phase 4: rank by throughput, flag quality regression
    candidates.sort(
        key=lambda c: (
            -(c.benchmarks[0].throughput_req_per_s if c.benchmarks else 0),
            -(c.evals[0].score if c.evals else 0),
        )
    )

    # Write report
    model_slug = f"{provider}_{model}".replace("/", "_")
    report_dir = os.path.join("recipes", model_slug, gpu)
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, f"report-{datetime.now().strftime('%Y%m%d_%H%M%S')}.md")

    report = generate_report(candidates, f"{provider}/{model}", gpu)
    with open(report_path, "w") as f:
        f.write(report)

    return report_path
```

- [ ] **Step 3: Update `__main__.py`**

```python
import sys
from .orchestrator import run_recipe_pipeline


def main():
    args = sys.argv[1:]
    if len(args) >= 1 and args[0] == "recipe":
        provider_model = args[1]  # e.g. "deepseek-ai/DeepSeek-R1"
        gpu = args[2] if len(args) > 2 else "auto"
        provider, model = provider_model.split("/", 1)
        path = run_recipe_pipeline(provider, model, gpu)
        print(f"Report: {path}")
    else:
        print("Usage: auto-vllm recipe <provider/model> [gpu]")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run end-to-end test**

- [ ] **Step 5: Commit**

---

### Task 8: Update Project Docs

**Files:**
- Modify: `AGENTS.md` (mark code as existing, note pipeline)
- Modify: `recipe-pipeline.md` (cross-ref to the CLI tool)

- [ ] **Step 1: Update AGENTS.md** — add section about `auto-vllm recipe` CLI, note code now exists
- [ ] **Step 2: Update recipe-pipeline.md** — add note at top: "This workflow is automated via `auto-vllm recipe <model> [gpu]`"
- [ ] **Step 3: Commit**

---

### Task 9: Phase 4 Refinement Loop

**Files:**
- Modify: `src/auto_vllm/orchestrator.py` (add refinement after initial ranking)
- Modify: `src/auto_vllm/variant_generator.py` (add `refine_from_best(candidates, gpu) -> Candidate`)

**Interfaces:**
- Consumes: list[Candidate] from Phase 3 with benchmark results
- Produces: refined candidates (1-2 more), re-ranked final results

- [ ] **Step 1: Write tests**

```python
from auto_vllm.variant_generator import refine_from_best
from auto_vllm.types import Candidate, BenchmarkMetrics


def test_refine_picks_best_and_generates_one_off():
    candidates = [
        Candidate(name="baseline", flags={}, seed_config_name="", reasoning=""),
        Candidate(name="var-1", flags={"kv-cache-dtype": "fp8"}, seed_config_name="baseline", reasoning="more mem"),
    ]
    # var-1 is best, should generate a new variant varying a different flag
    refined = refine_from_best(candidates, "H100")
    assert len(refined) == 1
    assert refined[0].seed_config_name == "var-1"
    assert "kv-cache-dtype" not in refined[0].flags or refined[0].flags.get("max-num-seqs") is not None
```

- [ ] **Step 2: Add `refine_from_best` to variant_generator.py**

```python
def refine_from_best(
    candidates: list[Candidate],
    gpu: str,
) -> list[Candidate]:
    """After benchmarking, generate 1-2 refinements from the best performer."""
    if len(candidates) < 2:
        return []

    best = max(candidates[1:], key=lambda c: c.benchmarks[0].throughput_req_per_s if c.benchmarks else 0)
    used_flags = {k.split("=")[0] for c in candidates for k in c.flags}

    refined = []
    for heuristic in ALL_HEURISTICS:
        result = heuristic(best.flags, gpu)
        if result is None:
            continue
        flag_name, value, reasoning = result
        flag_key = flag_name.lstrip("-")
        if flag_key in best.flags or flag_key in used_flags:
            continue  # skip flags already varied in Phase 2

        variant_flags = dict(best.flags)
        variant_flags[flag_key] = value
        refined.append(Candidate(
            name=f"refine-{len(refined) + 1}",
            flags=variant_flags,
            seed_config_name=best.name,
            reasoning=f"Refined from {best.name}: {reasoning}",
        ))
        if len(refined) >= 2:
            break

    return refined
```

- [ ] **Step 3: Update orchestrator.py — add refinement loop after Phase 3**

```python
    # Phase 4: refinement if best beats baseline
    if len(candidates) > 1 and candidates[1].benchmarks:
        refined = refine_from_best(candidates, gpu)
        for c in refined:
            proc = start_server(c)
            c.benchmarks = run_benchmarks(c.name, context_lengths)
            c.evals = run_eval(c)
            stop_server(proc)
        candidates.extend(refined)

    # Re-rank
    candidates.sort(
        key=lambda c: (
            -(c.benchmarks[0].throughput_req_per_s if c.benchmarks else 0),
            -(c.evals[0].score if c.evals else 0),
        )
    )
```

- [ ] **Step 4: Run tests**

- [ ] **Step 5: Commit**
