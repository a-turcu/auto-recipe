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
