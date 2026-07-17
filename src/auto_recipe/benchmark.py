import re
import subprocess
import sys
from .types import Candidate, BenchmarkMetrics
from .server import get_container_name


def build_bench_command(
    container_id: str,
    model: str,
    port: int,
    ctx_len: int,
    request_rate: int = 10,
    max_concurrency: int = 10,
    num_prompts: int = 20,
) -> list[str]:
    return [
        "docker", "exec",
        container_id,
        "vllm", "bench", "serve",
        "--backend", "openai-chat",
        "--model", model,
        "--base-url", f"http://localhost:{port}",
        "--endpoint", "/v1/chat/completions",
        "--request-rate", str(request_rate),
        "--max-concurrency", str(max_concurrency),
        "--dataset-name", "random",
        "--random-input-len", str(ctx_len // 2),
        "--random-output-len", str(ctx_len // 2),
        "--num-prompts", str(num_prompts),
        "--disable-tqdm",
    ]


_PATTERNS = {
    "throughput_req_per_s": re.compile(r"Request throughput \(req/s\):\s+([\d.]+)"),
    "throughput_tok_per_s": re.compile(r"Output token throughput \(tok/s\):\s+([\d.]+)"),
    "ttft_ms": re.compile(r"Mean TTFT \(ms\):\s+([\d.]+)"),
    "tpot_ms": re.compile(r"Mean TPOT \(ms\):\s+([\d.]+)"),
    "itl_ms": re.compile(r"Mean ITL \(ms\):\s+([\d.]+)"),
}


def run_benchmarks(
    candidate: Candidate,
    context_lengths: list[int],
    port: int = 8000,
) -> list[BenchmarkMetrics]:
    model = candidate.flags.get("model", "")
    container_id = get_container_name(port)
    if not container_id:
        raise RuntimeError(f"No container found on port {port}")

    results: list[BenchmarkMetrics] = []
    for ctx_len in context_lengths:
        cmd = build_bench_command(container_id, model, port, ctx_len)
        try:
            output = subprocess.check_output(
                cmd,
                stderr=subprocess.STDOUT,
                timeout=600,
                text=True,
            )
        except subprocess.CalledProcessError as e:
            print(f"Warning: benchmark failed for ctx_len {ctx_len}: {e.output}", file=sys.stderr)
            continue

        data = {}
        for key, pattern in _PATTERNS.items():
            m = pattern.search(output)
            if m:
                data[key] = float(m.group(1))

        results.append(BenchmarkMetrics(
            context_length=ctx_len,
            throughput_req_per_s=data.get("throughput_req_per_s", 0),
            ttft_ms=data.get("ttft_ms", 0),
            tpot_ms=data.get("tpot_ms", 0),
        ))
    return results
