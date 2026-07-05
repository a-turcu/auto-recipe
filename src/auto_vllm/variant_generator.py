from .types import VLLMRecipe, Candidate
from .heuristics import ALL_HEURISTICS


def generate_variants(
    baseline: VLLMRecipe,
    gpu: str,
    model_card: dict,
) -> list[Candidate]:
    candidates = [
        Candidate(
            name="baseline",
            flags=dict(baseline.flags),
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

        variant_flags = dict(baseline.flags)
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


def refine_from_best(
    candidates: list[Candidate],
    gpu: str,
) -> list[Candidate]:
    """After benchmarking, generate 1-2 refinements from the best performer."""
    if len(candidates) < 2:
        return []

    best = max(
        [c for c in candidates if c.benchmarks],
        key=lambda c: c.benchmarks[0].throughput_req_per_s,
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
