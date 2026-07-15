import os
import sys
from datetime import datetime
from .scraper import scrape_recipe
from .variant_generator import generate_variants, refine_from_best
from .benchmark import run_benchmarks
from .eval import run_eval
from .reporter import generate_report
from .server import start_server, stop_server
from .memory import check_fit, get_model_card
from .types import Candidate


def _avg_throughput(c: Candidate) -> float:
    if not c.benchmarks:
        return 0.0
    return sum(m.throughput_req_per_s for m in c.benchmarks) / len(c.benchmarks)


def _avg_ttft(c: Candidate) -> float:
    if not c.benchmarks:
        return float("inf")
    return sum(m.ttft_ms for m in c.benchmarks) / len(c.benchmarks)


def run_recipe_pipeline(
    provider: str,
    model: str,
    gpu: str,
    model_card: dict | None = None,
    context_lengths: list[int] | None = None,
    eval_tasks: list[str] | None = None,
    port: int = 8000,
    optimize: str = "throughput",
) -> str:
    if context_lengths is None:
        context_lengths = [2048, 8192]
    if eval_tasks is None:
        eval_tasks = ["mmlu"]

    model_id = f"{provider}/{model}"
    try:
        result = check_fit(model_id, gpu, ctx_len=max(context_lengths))
        if not result.fits:
            print(f"Pre-flight check: {result.message}", file=sys.stderr)
            return ""
        print(f"Pre-flight check: {result.message}", file=sys.stderr)
    except Exception as e:
        print(f"Pre-flight check: could not determine fit ({e}), proceeding", file=sys.stderr)

    recipe = scrape_recipe(provider, model)
    if recipe is None:
        raise ValueError(f"No recipe found for {provider}/{model}")

    candidates = generate_variants(
        recipe, gpu, model_card or {"arch": "dense", "params_b": 0}
    )

    for c in candidates:
        proc = start_server(c, port=port)
        if proc is None:
            print(f"Warning: server failed to start for {c.name}, skipping", file=sys.stderr)
            continue
        try:
            c.benchmarks = run_benchmarks(c, context_lengths, port=port)
            c.evals = run_eval(c, tasks=eval_tasks, port=port)
        finally:
            stop_server(proc)

    # Phase 4: refinement if best variant beats baseline
    baseline = next((c for c in candidates if c.name == "baseline"), None)
    variants = [c for c in candidates if c.name != "baseline" and c.benchmarks]
    best_variant = max(variants, key=_avg_throughput, default=None)
    if baseline and best_variant and _avg_throughput(best_variant) > _avg_throughput(baseline):
        refined = refine_from_best(candidates, gpu)
        for c in refined:
            proc = start_server(c, port=port)
            if proc is None:
                print(f"Warning: server failed to start for {c.name}, skipping", file=sys.stderr)
                continue
            try:
                c.benchmarks = run_benchmarks(c, context_lengths, port=port)
                c.evals = run_eval(c, tasks=eval_tasks, port=port)
            finally:
                stop_server(proc)
        # Diminishing returns: skip if best refinement improves <5%
        if refined:
            best_phase3_tp = _avg_throughput(best_variant)
            best_refined = max(refined, key=_avg_throughput)
            if _avg_throughput(best_refined) >= best_phase3_tp * 1.05:
                candidates.extend(refined)

    # Re-rank by chosen metric
    if optimize == "latency":
        candidates.sort(
            key=lambda c: (
                _avg_ttft(c) if c.benchmarks else float("inf"),
                -(_avg_throughput(c)),
            )
        )
    else:
        candidates.sort(
            key=lambda c: (
                -(_avg_throughput(c)),
                -(c.evals[0].score if c.evals else 0),
            )
        )

    model_slug = f"{provider}_{model}".replace("/", "_").replace(" ", "_")
    report_dir = os.path.join("recipes", model_slug, gpu)
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(
        report_dir, f"report-{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    )

    report = generate_report(candidates, f"{provider}/{model}", gpu)
    with open(report_path, "w") as f:
        f.write(report)

    return report_path
