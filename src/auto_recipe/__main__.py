import sys
from .orchestrator import run_recipe_pipeline
from .scraper import scrape_recipe
from .types import Candidate
from .server import start_server, stop_server
from .benchmark import run_benchmarks


def _parse_optimize(args: list[str]) -> tuple[str, list[str]]:
    optimize = "throughput"
    if "--optimize" in args:
        idx = args.index("--optimize")
        if idx + 1 < len(args) and args[idx + 1] in ("throughput", "latency"):
            optimize = args[idx + 1]
            args = args[:idx] + args[idx + 2:]
        else:
            args.pop(idx)
    return optimize, args


def main():
    args = sys.argv[1:]
    optimize, args = _parse_optimize(args)
    if len(args) >= 2 and args[0] == "recipe":
        provider_model = args[1]
        gpu = args[2] if len(args) > 2 else "auto"
        provider, model = provider_model.split("/", 1)
        path = run_recipe_pipeline(provider, model, gpu, optimize=optimize)
        print(f"Report: {path}")
    elif len(args) >= 3 and args[0] == "scrape":
        provider, model = args[1], args[2]
        recipe = scrape_recipe(provider, model)
        if recipe:
            print(recipe.to_serve_command())
        else:
            print("Recipe not found", file=sys.stderr)
            sys.exit(1)
    elif len(args) >= 3 and args[0] == "bench":
        model_id = args[1]
        ctx_lengths = [int(x) for x in args[2].split(",")]
        candidate = Candidate(
            name="manual",
            flags={"model": model_id},
            seed_config_name="",
            reasoning="manual bench",
        )
        proc = start_server(candidate)
        try:
            metrics = run_benchmarks(candidate, ctx_lengths)
            for m in metrics:
                print(f"ctx={m.context_length}: {m.throughput_tok_per_s:.0f} tok/s, "
                      f"TTFT={m.ttft_ms:.1f}ms, TPOT={m.tpot_ms:.1f}ms")
        finally:
            stop_server(proc)
    else:
        print("auto-recipe: recipe pipeline")
        print("Subcommands:")
        print("  recipe <provider/model> [gpu]  - run full pipeline")
        print("  scrape <provider> <model>      - fetch recipe from recipes.vllm.ai")
        print("  bench <model> <ctx_lens>       - benchmark (e.g. 2048,8192)")
        print("")
        print("Global options:")
        print("  --optimize throughput|latency  - optimize for metric (default: throughput)")
