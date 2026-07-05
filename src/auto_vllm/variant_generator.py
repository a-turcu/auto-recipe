from .types import VLLMRecipe, Candidate
from .heuristics import ALL_HEURISTICS


def generate_variants(
    baseline: VLLMRecipe,
    gpu: str,
    model_card: dict,
) -> list[Candidate]:
    model_id = f"{baseline.provider}/{baseline.model}"
    candidates = [
        Candidate(
            name="baseline",
            flags={"model": model_id, **baseline.flags},
            seed_config_name="",
            reasoning="Stock recipe from recipes.vllm.ai",
        )
    ]

    for heuristic in ALL_HEURISTICS:
        result = heuristic(baseline.flags, gpu, model_card=model_card)
        if result is None:
            continue
        flag_name, value, reasoning = result
        if flag_name in baseline.flags:
            continue  # already set, skip

        variant_flags = {"model": model_id, **baseline.flags}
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


def _avg_throughput(c: Candidate) -> float:
    if not c.benchmarks:
        return 0.0
    return sum(m.throughput_req_per_s for m in c.benchmarks) / len(c.benchmarks)


def refine_from_best(
    candidates: list[Candidate],
    gpu: str,
) -> list[Candidate]:
    """After benchmarking, generate 1-2 refinements from the best performer."""
    if len(candidates) < 2:
        return []

    best = max(
        [c for c in candidates if c.benchmarks],
        key=_avg_throughput,
        default=None,
    )
    if best is None:
        return []

    used_flags = set()
    for c in candidates:
        used_flags.update(c.flags.keys())

    refined = []
    for heuristic in ALL_HEURISTICS:
        result = heuristic(best.flags, gpu)
        if result is None:
            continue
        flag_name, value, reasoning = result
        if flag_name in best.flags or flag_name in used_flags:
            continue

        variant_flags = dict(best.flags)
        variant_flags[flag_name] = value
        refined.append(Candidate(
            name=f"refine-{len(refined) + 1}",
            flags=variant_flags,
            seed_config_name=best.name,
            reasoning=f"Refined from {best.name}: {reasoning}",
        ))
        if len(refined) >= 2:
            break

    return refined
