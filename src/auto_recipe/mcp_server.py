"""MCP server for auto-recipe — exposes recipe discovery tools via stdio JSON-RPC.

Usage: python -m auto_recipe.mcp_server
Reads JSON-RPC messages from stdin until EOF, writing responses to stdout.
"""

import json
import sys
import traceback
from typing import Any, Callable

from .scraper import scrape_recipe as _scrape_recipe
from .orchestrator import run_recipe_pipeline
from .types import Candidate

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
        "name": "benchmark_config",
        "description": "Start a vLLM server with given flags and run benchmarks",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "description": "Full model ID (e.g. meta/Llama-3.1-8B)"},
                "flags": {"type": "object", "description": "vLLM serve flags as key-value pairs"},
                "context_lengths": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Context lengths to benchmark (default [2048, 8192])",
                },
            },
            "required": ["model", "flags"],
        },
    },
    {
        "name": "find_best_recipe",
        "description": "Run full pipeline: scrape recipe, generate variants, benchmark, eval, produce ranked report",
        "inputSchema": {
            "type": "object",
            "properties": {
                "provider": {"type": "string", "description": "HF provider/org"},
                "model": {"type": "string", "description": "Model name"},
                "gpu": {"type": "string", "description": "GPU type (default: auto-detect)"},
                "optimize": {
                    "type": "string",
                    "enum": ["throughput", "latency"],
                    "description": "Optimization objective (default: throughput)",
                },
                "context_lengths": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Context lengths to benchmark",
                },
            },
            "required": ["provider", "model"],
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
    """Fetch a vLLM recipe from recipes.vllm.ai.

    Example:
        {"provider": "meta", "model": "Llama-3.1-8B"}
    """
    provider = args["provider"]
    model = args["model"]
    recipe = _scrape_recipe(provider, model)
    if recipe is None:
        raise ValueError(f"No recipe found for {provider}/{model}")
    return {
        "provider": recipe.provider,
        "model": recipe.model,
        "flags": {k: str(v) if not isinstance(v, str) else v for k, v in recipe.flags.items()},
        "serve_command": recipe.to_serve_command(),
        "source_url": recipe.source_url,
    }


@register("benchmark_config")
def handle_benchmark_config(args: dict) -> dict:
    """Start a vLLM server with given flags and run benchmarks.

    Example:
        {"model": "meta/Llama-3.1-8B", "flags": {"kv-cache-dtype": "fp8"}, "context_lengths": [2048, 8192]}
    """
    from .server import start_server, stop_server
    from .benchmark import run_benchmarks
    model = args["model"]
    flags = args.get("flags", {})
    context_lengths = args.get("context_lengths", [2048, 8192])
    candidate = Candidate(
        name="mcp-bench",
        flags={"model": model, **flags},
        seed_config_name="",
        reasoning="MCP benchmark_config call",
    )
    proc = start_server(candidate)
    if proc is None:
        raise RuntimeError("Server failed to start")
    try:
        metrics = run_benchmarks(candidate, context_lengths)
        return {
            "model": model,
            "metrics": [
                {
                    "context_length": m.context_length,
                    "throughput_req_per_s": m.throughput_req_per_s,
                    "ttft_ms": m.ttft_ms,
                    "tpot_ms": m.tpot_ms,
                }
                for m in metrics
            ],
        }
    finally:
        stop_server(proc)


@register("find_best_recipe")
def handle_find_best_recipe(args: dict) -> dict:
    """Run full pipeline: scrape recipe, generate variants, benchmark, eval, produce ranked report.

    Example:
        {"provider": "meta", "model": "Llama-3.1-8B", "gpu": "H100", "optimize": "throughput"}
    """
    provider = args["provider"]
    model = args["model"]
    gpu = args.get("gpu", "auto")
    optimize = args.get("optimize", "throughput")
    context_lengths = args.get("context_lengths")
    report_path = run_recipe_pipeline(
        provider, model, gpu,
        context_lengths=context_lengths,
        optimize=optimize,
    )
    if not report_path:
        raise RuntimeError("Pipeline produced no report")
    return {"report_path": report_path, "model": f"{provider}/{model}", "gpu": gpu, "optimize": optimize}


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
        return None  # no response needed for notifications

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
