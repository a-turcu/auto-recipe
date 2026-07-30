import pytest
from src.auto_recipe.types import VLLMRecipe, RecipeVariant
from src.auto_recipe.variant_generator import generate_variants


def _make_recipe(flags=None, variants=None):
    return VLLMRecipe(
        provider="meta",
        model="Llama-3.1-8B",
        architecture="dense",
        context_length=8192,
        flags=flags or {"gpu-memory-utilization": "0.90", "max-num-seqs": "256"},
        variants=variants or [RecipeVariant(name="default", precision="bf16", vram_minimum_gb=16, description="")],
    )


def test_generates_exactly_2_candidates():
    recipe = _make_recipe()
    candidates = generate_variants(recipe, "H100", {"arch": "dense", "params_b": 8})
    assert len(candidates) == 2
    assert candidates[0].name == "baseline"
    assert candidates[1].name == "heuristic"


def test_baseline_has_vendor_flags():
    recipe = _make_recipe(flags={"gpu-memory-utilization": "0.90", "max-num-seqs": "256"})
    candidates = generate_variants(recipe, "H100", {"arch": "dense", "params_b": 8})
    baseline = candidates[0]
    assert baseline.flags.get("gpu-memory-utilization") == "0.90"


def test_heuristic_applies_rules():
    recipe = _make_recipe(flags={"gpu-memory-utilization": "0.90"})
    candidates = generate_variants(recipe, "H100", {"arch": "dense", "params_b": 8})
    heuristic = candidates[1]
    assert len(heuristic.guide_rules_applied) > 0
    assert heuristic.flags.get("gpu-memory-utilization") != "0.90"


def test_heuristic_does_not_duplicate_flags():
    recipe = _make_recipe(flags={"gpu-memory-utilization": "0.95", "optimization-level": "3"})
    candidates = generate_variants(recipe, "H100", {"arch": "dense", "params_b": 8})
    heuristic = candidates[1]
    assert heuristic.flags.get("gpu-memory-utilization") == "0.95"
    assert heuristic.flags.get("optimization-level") == "3"


def test_heuristic_routes_env_vars():
    recipe = _make_recipe(flags={"model": "meta/Llama-3.1-8B"})
    candidates = generate_variants(recipe, "H100", {"arch": "dense", "params_b": 8})
    heuristic = candidates[1]
    for key in heuristic.env:
        assert key.startswith("VLLM_"), f"env key {key} should start with VLLM_"
    for key in heuristic.flags:
        assert not key.startswith("VLLM_"), f"flag key {key} should not start with VLLM_"
