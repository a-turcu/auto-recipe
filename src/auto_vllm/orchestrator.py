import os
from datetime import datetime
from .scraper import scrape_recipe
from .variant_generator import generate_variants, refine_from_best
from .benchmark import run_benchmarks
from .eval import run_eval
from .reporter import generate_report
from .server import start_server, stop_server


def run_recipe_pipeline(
    provider: str,
    model: str,
    gpu: str,
    model_card: dict | None = None,
    context_lengths: list[int] | None = None,
    eval_tasks: list[str] | None = None,
    port: int = 8000,
) -> str:
    if context_lengths is None:
        context_lengths = [2048, 8192]
    if eval_tasks is None:
        eval_tasks = ["mmlu"]

    recipe = scrape_recipe(provider, model)
    if recipe is None:
        raise ValueError(f"No recipe found for {provider}/{model}")

    candidates = generate_variants(
        recipe, gpu, model_card or {"arch": "dense", "params_b": 0}
    )

    for c in candidates:
        proc = start_server(c, port=port)
        try:
            c.benchmarks = run_benchmarks(c, context_lengths, port=port)
            c.evals = run_eval(c, tasks=eval_tasks, port=port)
        finally:
            stop_server(proc)

    # Phase 4: refinement if best beats baseline
    if len(candidates) > 1 and candidates[1].benchmarks:
        refined = refine_from_best(candidates, gpu)
        for c in refined:
            proc = start_server(c, port=port)
            try:
                c.benchmarks = run_benchmarks(c, context_lengths, port=port)
                c.evals = run_eval(c, tasks=eval_tasks, port=port)
            finally:
                stop_server(proc)
        candidates.extend(refined)

    # Re-rank
    candidates.sort(
        key=lambda c: (
            -(c.benchmarks[0].throughput_req_per_s if c.benchmarks else 0),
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
