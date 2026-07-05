from auto_vllm.types import VLLMRecipe, Candidate
from auto_vllm.variant_generator import generate_variants


def test_generate_variants_returns_baseline_plus_variants():
    recipe = VLLMRecipe(provider="deepseek-ai", model="DeepSeek-R1", flags={}, source_url="")
    result = generate_variants(recipe, "H100", {"arch": "moe", "params_b": 671})
    names = [c.name for c in result]
    assert "baseline" in names
    assert len(result) >= 3  # baseline + 2+ variants


def test_each_variant_has_reasoning():
    recipe = VLLMRecipe(provider="deepseek-ai", model="DeepSeek-R1", flags={}, source_url="")
    result = generate_variants(recipe, "H100", {"arch": "moe", "params_b": 671})
    for c in result[1:]:  # skip baseline
        assert len(c.reasoning) > 10, f"{c.name} missing reasoning"
