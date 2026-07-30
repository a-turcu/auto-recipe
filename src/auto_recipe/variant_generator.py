from .types import VLLMRecipe, Candidate, RecipeVariant
from .heuristics import ALL_HEURISTICS

GPU_GENERATIONS = {
    "hopper": ("H100", "H200", "H800"),
    "blackwell": ("B100", "B200", "B300", "GB200", "GB300"),
    "amd": ("MI250", "MI300X", "MI350X"),
}
_GEN_MAP = {}
for gen, gpus in GPU_GENERATIONS.items():
    for g in gpus:
        _GEN_MAP[g] = gen


def _gpu_generation(gpu: str) -> str:
    return _GEN_MAP.get(gpu, "")


def _build_model_id(recipe: VLLMRecipe) -> str:
    return f"{recipe.provider}/{recipe.model}"


def _variant_to_flags(recipe: VLLMRecipe, variant: RecipeVariant, gpu: str) -> dict[str, str | bool]:
    model_id = variant.model_id or _build_model_id(recipe)
    flags = {"model": model_id, **recipe.flags}

    if variant.extra_args:
        i = 0
        while i < len(variant.extra_args):
            k = variant.extra_args[i]
            if k.startswith("--"):
                k = k[2:]
            if i + 1 < len(variant.extra_args) and not variant.extra_args[i + 1].startswith("--"):
                i += 1
                flags[k] = variant.extra_args[i]
            else:
                flags[k] = True
            i += 1

    gen = _gpu_generation(gpu)
    if gen and recipe.hardware_overrides:
        ho = recipe.hardware_overrides.get(gen)
        if ho:
            ho_args = ho.get("extra_args") or []
            i = 0
            while i < len(ho_args):
                k = ho_args[i]
                if k.startswith("--"):
                    k = k[2:]
                if i + 1 < len(ho_args) and not ho_args[i + 1].startswith("--"):
                    i += 1
                    flags[k] = ho_args[i]
                else:
                    flags[k] = True
                i += 1

    if variant.extra_env:
        flags.update(variant.extra_env)

    return flags


def generate_variants(
    recipe: VLLMRecipe,
    gpu: str,
    model_card: dict,
) -> list[Candidate]:
    candidates = []

    variant_map = {}
    if recipe.variants:
        for v in recipe.variants:
            variant_map[v.name] = v

    default_v = variant_map.get("default")
    if default_v:
        baseline_flags = _variant_to_flags(recipe, default_v, gpu)
    else:
        baseline_flags = {"model": _build_model_id(recipe), **recipe.flags}

    baseline = Candidate(
        name="baseline",
        flags=baseline_flags,
        seed_config_name="",
        reasoning=f"Stock recipe ({default_v.precision if default_v else 'default'}) from recipe catalog",
    )
    candidates.append(baseline)

    heuristic_flags = dict(baseline_flags)
    heuristic_env: dict[str, str] = {}
    applied_rules = []
    for heuristic in ALL_HEURISTICS:
        result = heuristic(recipe, gpu, model_card=model_card)
        if result is None:
            continue
        flag_name, value, reasoning = result
        if flag_name.startswith("VLLM_"):
            heuristic_env[flag_name] = value
        else:
            heuristic_flags[flag_name] = value
        applied_rules.append(reasoning)

    heuristic = Candidate(
        name="heuristic",
        flags=heuristic_flags,
        env=heuristic_env,
        seed_config_name="baseline",
        reasoning="; ".join(applied_rules) if applied_rules else "No heuristic rules applicable",
        guide_rules_applied=applied_rules,
    )
    candidates.append(heuristic)

    return candidates
