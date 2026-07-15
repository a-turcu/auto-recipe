import subprocess
import json
import sys
from .types import Candidate, BenchmarkMetrics


def build_bench_command(
    port: int,
    ctx_len: int,
    request_rate: int = 10,
    max_concurrency: int = 10,
    num_prompts: int = 100,
) -> list[str]:
    return [
        "vllm", "bench",
        "--model", f"http://localhost:{port}/v1",
        "--request-rate", str(request_rate),
        "--max-concurrency", str(max_concurrency),
        "--input-len", str(ctx_len // 2),
        "--output-len", str(ctx_len // 2),
        "--num-prompts", str(num_prompts),
    ]


def run_benchmarks(
    candidate: Candidate,
    context_lengths: list[int],
    port: int = 8000,
) -> list[BenchmarkMetrics]:
    results: list[BenchmarkMetrics] = []
    for ctx_len in context_lengths:
        cmd = build_bench_command(port, ctx_len)
        try:
            output = subprocess.check_output(
                cmd,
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
        except (subprocess.CalledProcessError, json.JSONDecodeError) as e:
            print(f"Warning: benchmark failed for ctx_len {ctx_len}: {e}", file=sys.stderr)
            continue
    return results
