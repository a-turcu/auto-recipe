from .types import Candidate


def _fmt(v: float) -> str:
    if v >= 1000:
        return f"{v:,.0f}"
    return f"{v:.1f}"


def _delta_str(baseline_v: float, candidate_v: float) -> str:
    if baseline_v == 0 or baseline_v == float("inf"):
        return ""
    delta = (candidate_v - baseline_v) / baseline_v * 100
    sign = "+" if delta > 0 else ""
    return f" ({sign}{delta:.0f}%)"


def generate_report(
    candidates: list[Candidate],
    model_id: str,
    gpu: str,
    optimize: str = "throughput",
) -> str:
    lines = []
    lines.append(f"# auto-recipe Report: {model_id} on {gpu}")
    lines.append("")

    baseline = next((c for c in candidates if c.name == "baseline"), None)
    heuristic = next((c for c in candidates if c.name == "heuristic"), None)

    lines.append("## Comparison")
    lines.append("")
    lines.append("| Config | Throughput (tok/s) | TTFT (ms) | TPOT (ms) | Guide Rules Applied |")
    lines.append("|--------|-------------------|-----------|-----------|---------------------|")

    for c in candidates:
        if not c.benchmarks:
            lines.append(f"| {c.name} | FAILED | — | — | — |")
            continue
        avg_tp = sum(m.throughput_tok_per_s for m in c.benchmarks) / len(c.benchmarks)
        avg_ttft = sum(m.ttft_ms for m in c.benchmarks) / len(c.benchmarks)
        avg_tpot = sum(m.tpot_ms for m in c.benchmarks) / len(c.benchmarks)
        rules = "; ".join(c.guide_rules_applied) if c.guide_rules_applied else "—"
        lines.append(f"| {c.name} | {_fmt(avg_tp)} | {_fmt(avg_ttft)} | {_fmt(avg_tpot)} | {rules}")

    lines.append("")

    if baseline and heuristic and baseline.benchmarks and heuristic.benchmarks:
        if optimize == "latency":
            winner = candidates[0].name
            lines.append(f"**Winner: `{winner}`** (sorted by {optimize})")
        else:
            b_tp = sum(m.throughput_tok_per_s for m in baseline.benchmarks) / len(baseline.benchmarks)
            h_tp = sum(m.throughput_tok_per_s for m in heuristic.benchmarks) / len(heuristic.benchmarks)
            b_ttft = sum(m.ttft_ms for m in baseline.benchmarks) / len(baseline.benchmarks)
            h_ttft = sum(m.ttft_ms for m in heuristic.benchmarks) / len(heuristic.benchmarks)

            winner = "heuristic" if h_tp > b_tp else "baseline"
            tp_delta = _delta_str(b_tp, h_tp)
            ttft_delta = _delta_str(b_ttft, h_ttft)
            lines.append(f"**Winner: `{winner}`** (throughput: {_fmt(max(b_tp, h_tp))} tok/s{tp_delta}, TTFT: {_fmt(min(b_ttft, h_ttft))} ms{ttft_delta})")
        lines.append("")

    if heuristic and heuristic.guide_rules_applied:
        lines.append("## Guide Rules Applied to Heuristic Config")
        lines.append("")
        for i, rule in enumerate(heuristic.guide_rules_applied, 1):
            lines.append(f"{i}. {rule}")
        lines.append("")

    lines.append("## Next Runs to Try")
    lines.append("")
    lines.append("The following high-impact flags were NOT applied to the heuristic config. Consider trying them in subsequent runs:")
    lines.append("")
    lines.append("1. `--tensor-parallel-size 2` — splits model across 2 GPUs, frees KV cache memory per GPU")
    lines.append("2. `--quantization fp8` — 2\u00d7 model compression, requires FP8-compatible GPU and model support")
    lines.append("3. `--kv-cache-dtype fp8` — halves KV cache memory, enables larger batch sizes (if not already set)")
    lines.append("4. `--max-model-len <longer>` — increase context length if it fits in available VRAM")
    lines.append("5. `--enable-chunked-prefill --max-num-batched-tokens 16384` — improve ITL/TTFT tradeoff")
    lines.append("6. `--enable-expert-parallel` — for MoE models, shard experts across GPUs")
    lines.append("7. `--enforce-eager` — disable CUDA graph for faster startup (dev/debug only)")

    return "\n".join(lines) + "\n"
