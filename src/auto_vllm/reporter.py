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
