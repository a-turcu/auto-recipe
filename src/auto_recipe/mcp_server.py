"""MCP server for auto-recipe — exposes recipe discovery tools via stdio JSON-RPC.

Usage: python -m auto_recipe.mcp_server
Reads JSON-RPC messages from stdin until EOF, writing responses to stdout.
"""

import json
import sys
import traceback
from typing import Any, Callable

from .scraper import scrape_recipe as _scrape_recipe
from .variant_generator import generate_variants as _generate_variants
from .types import Candidate
from .server import start_server, stop_server
from .benchmark import run_benchmarks
from .eval import run_eval
from .reporter import generate_report

# ── Tool definitions ──────────────────────────────────────────────────

TOOLS = [
    {
        "name": "scrape_recipe",
        "description": "Fetch a vLLM recipe from recipes.vllm.ai for a given provider/model",
        "inputSchema": {
            "type": "object",
            "properties": {
                "provider": {"type": "string", "description": "HF provider/org (e.g. meta)"},
                "model": {"type": "string", "description": "Model name (e.g. Llama-3.1-8B)"},
            },
            "required": ["provider", "model"],
        },
    },
    {
        "name": "generate_variants",
        "description": "Generate tuned config variants from a baseline recipe and GPU type",
        "inputSchema": {
            "type": "object",
            "properties": {
                "provider": {"type": "string", "description": "HF provider/org"},
                "model": {"type": "string", "description": "Model name"},
                "baseline_flags": {
                    "type": "object",
                    "description": "Baseline flags from scrape_recipe (key-value pairs)",
                },
                "gpu": {
                    "type": "string",
                    "description": "GPU type (default: auto-detect)",
                },
            },
            "required": ["provider", "model", "baseline_flags"],
        },
    },
    {
        "name": "benchmark_config",
        "description": "Start a vLLM server with given flags, run benchmarks and optional quality eval",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "description": "Full model ID (e.g. Qwen/Qwen3.6-35B-A3B-FP8)"},
                "config_name": {"type": "string", "description": "Name for this config (e.g. baseline, var-1)"},
                "flags": {"type": "object", "description": "vLLM serve flags as key-value pairs"},
                "context_lengths": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Context lengths to benchmark (default [2048, 8192])",
                },
                "eval_tasks": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "lm-eval tasks to run (default: none)",
                },
                "port": {
                    "type": "integer",
                    "description": "Port for the vLLM server (default: 8000)",
                },
            },
            "required": ["model", "config_name", "flags"],
        },
    },
    {
        "name": "report_results",
        "description": "Produce a ranked report from collected benchmark and eval data",
        "inputSchema": {
            "type": "object",
            "properties": {
                "candidates": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "List of candidate configs with their metrics and evals",
                },
                "model_id": {"type": "string", "description": "Full model ID"},
                "gpu": {"type": "string", "description": "GPU type"},
                "optimize": {
                    "type": "string",
                    "enum": ["throughput", "latency"],
                    "description": "Optimization objective (default: throughput)",
                },
            },
            "required": ["candidates", "model_id", "gpu"],
        },
    },
]

TOOL_HANDLERS: dict[str, Callable] = {}


def register(name: str):
    def decorator(fn):
        TOOL_HANDLERS[name] = fn
        return fn
    return decorator


# ── JSON-RPC helpers ──────────────────────────────────────────────────

def make_response(request_id: Any, result: Any = None, error: dict | None = None) -> dict:
    resp: dict = {"jsonrpc": "2.0", "id": request_id}
    if error:
        resp["error"] = error
    else:
        resp["result"] = result
    return resp


def make_error(code: int, message: str) -> dict:
    return {"code": code, "message": message}


def write_message(msg: dict):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


# ── Tool handlers ─────────────────────────────────────────────────────

@register("scrape_recipe")
def handle_scrape_recipe(args: dict) -> dict:
    """Fetch a vLLM recipe from the local YAML catalog."""
    provider = args["provider"]
    model = args["model"]
    recipe = _scrape_recipe(provider, model)
    if recipe is None:
        raise ValueError(f"No recipe found for {provider}/{model}")
    result = {
        "provider": recipe.provider,
        "model": recipe.model,
        "title": recipe.title,
        "description": recipe.description,
        "architecture": recipe.architecture,
        "parameter_count": recipe.parameter_count,
        "active_parameters": recipe.active_parameters,
        "context_length": recipe.context_length,
        "min_vllm_version": recipe.min_vllm_version,
        "flags": {k: str(v) if not isinstance(v, str) else v for k, v in recipe.flags.items()},
        "serve_command": recipe.to_serve_command(),
        "compatible_strategies": recipe.compatible_strategies,
        "source_url": recipe.source_url,
    }
    if recipe.variants:
        result["variants"] = [
            {
                "name": v.name,
                "precision": v.precision,
                "vram_minimum_gb": v.vram_minimum_gb,
                "description": v.description,
                "model_id": v.model_id,
            }
            for v in recipe.variants
        ]
    return result


@register("generate_variants")
def handle_generate_variants(args: dict) -> dict:
    """Generate tuned config variants from baseline recipe + GPU heuristics."""
    provider = args["provider"]
    model = args["model"]
    gpu = args.get("gpu", "auto")

    recipe = _scrape_recipe(provider, model)
    if recipe is None:
        raise ValueError(f"No recipe found for {provider}/{model}")

    model_card = {"arch": recipe.architecture, "params_b": 0}
    candidates = _generate_variants(recipe, gpu, model_card=model_card)

    model_id = f"{provider}/{model}"
    return {
        "candidates": [
            {
                "name": c.name,
                "flags": {k: str(v) if not isinstance(v, str) else v for k, v in c.flags.items() if k != "model"},
                "model": c.flags.get("model", model_id),
                "reasoning": c.reasoning,
            }
            for c in candidates
        ],
    }


@register("benchmark_config")
def handle_benchmark_config(args: dict) -> dict:
    """Start a vLLM server, run benchmarks and optional eval, return results."""
    model = args["model"]
    config_name = args["config_name"]
    flags = args.get("flags", {})
    context_lengths = args.get("context_lengths", [2048, 8192])
    eval_tasks = args.get("eval_tasks")
    port = args.get("port", 8000)

    candidate = Candidate(
        name=config_name,
        flags={"model": model, **flags},
        seed_config_name="",
        reasoning="MCP benchmark_config call",
    )

    container_name = f"auto-recipe-{port}"

    proc = start_server(candidate, port=port, name=container_name)
    if proc is None:
        raise RuntimeError("Server failed to start")

    try:
        metrics = run_benchmarks(candidate, context_lengths, port=port)
        metrics_data = [
            {
                "context_length": m.context_length,
                "throughput_tok_per_s": m.throughput_tok_per_s,
                "ttft_ms": m.ttft_ms,
                "tpot_ms": m.tpot_ms,
            }
            for m in metrics
        ]

        evals_data = []
        if eval_tasks:
            evals = run_eval(candidate, tasks=eval_tasks, port=port)
            evals_data = [
                {"task": e.task, "score": e.score}
                for e in evals
            ]

        return {
            "config_name": config_name,
            "model": model,
            "metrics": metrics_data,
            "evals": evals_data,
        }
    finally:
        stop_server(proc, name=container_name)


@register("report_results")
def handle_report_results(args: dict) -> dict:
    """Produce a ranked report from collected benchmark/eval data."""
    candidates_data = args["candidates"]
    model_id = args["model_id"]
    gpu = args["gpu"]
    optimize = args.get("optimize", "throughput")

    from .types import BenchmarkMetrics, EvalResult

    candidates = []
    for cd in candidates_data:
        c = Candidate(
            name=cd.get("name", "unknown"),
            flags={"model": model_id, **cd.get("flags", {})},
            seed_config_name=cd.get("seed_config_name", ""),
            reasoning=cd.get("reasoning", ""),
        )
        for bm in cd.get("benchmarks", []):
            c.benchmarks.append(BenchmarkMetrics(
                context_length=bm["context_length"],
                throughput_tok_per_s=bm.get("throughput_tok_per_s", 0),
                ttft_ms=bm.get("ttft_ms", 0),
                tpot_ms=bm.get("tpot_ms", 0),
            ))
        for ev in cd.get("evals", []):
            c.evals.append(EvalResult(
                config_name=c.name,
                score=ev["score"],
                task=ev["task"],
            ))
        candidates.append(c)

    # Sort by chosen metric
    def avg_throughput(c):
        if not c.benchmarks:
            return 0.0
        return sum(m.throughput_tok_per_s for m in c.benchmarks) / len(c.benchmarks)

    def avg_ttft(c):
        if not c.benchmarks:
            return float("inf")
        return sum(m.ttft_ms for m in c.benchmarks) / len(c.benchmarks)

    if optimize == "latency":
        candidates.sort(key=lambda c: (avg_ttft(c), -avg_throughput(c)))
    else:
        candidates.sort(key=lambda c: -avg_throughput(c))

    report = generate_report(candidates, model_id, gpu)
    return {"report": report}


# ── Request dispatcher ────────────────────────────────────────────────

def handle_request(request: dict) -> dict | None:
    req_id = request.get("id")
    method = request.get("method")
    params = request.get("params", {})

    if request.get("jsonrpc") != "2.0":
        return make_response(req_id, error=make_error(-32600, "Invalid Request: must be JSON-RPC 2.0"))

    if method == "initialize":
        return make_response(req_id, result={
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "auto-recipe", "version": "0.1.0"},
        })

    if method == "notifications/initialized":
        return None

    if method == "tools/list":
        return make_response(req_id, result={"tools": TOOLS})

    if method == "tools/call":
        tool_name = params.get("name", "")
        arguments = params.get("arguments", {})
        handler = TOOL_HANDLERS.get(tool_name)
        if handler is None:
            return make_response(req_id, error=make_error(-32601, f"Tool not found: {tool_name}"))
        try:
            result = handler(arguments)
            return make_response(req_id, result={"content": [{"type": "text", "text": json.dumps(result, indent=2)}]})
        except Exception as e:
            return make_response(req_id, error=make_error(-32000, f"Tool error: {e}\n{traceback.format_exc()}"))

    return make_response(req_id, error=make_error(-32601, f"Method not found: {method}"))


# ── Entry point ───────────────────────────────────────────────────────

def main():
    """Read JSON-RPC messages from stdin until EOF."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            write_message(make_response(None, error=make_error(-32700, "Parse error")))
            continue
        response = handle_request(request)
        if response is not None:
            write_message(response)


if __name__ == "__main__":
    main()
