from auto_recipe.heuristics import (
    gpu_memory_utilization,
    max_num_seqs_boost,
    moe_overclock,
)
from auto_recipe.types import VLLMRecipe, Candidate
from auto_recipe.variant_generator import generate_variants, refine_from_best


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


# --- moe_overclock tests ---


def test_moe_overclock_skips_dense_model():
    result = moe_overclock({}, "H100", model_card={"arch": "dense", "params_b": 70})
    assert result is None, "moe_overclock should return None for dense models"


def test_moe_overclock_skips_non_hopper_gpu():
    result = moe_overclock({}, "A100", model_card={"arch": "moe", "params_b": 671})
    assert result is None, "moe_overclock should return None for non-Hopper GPUs"


def test_moe_overclock_returns_for_moe_on_hopper():
    result = moe_overclock({}, "H100", model_card={"arch": "moe", "params_b": 671})
    assert result is not None
    assert result[0] == "moe-backend"


def test_moe_overclock_skips_none_model_card():
    result = moe_overclock({}, "H100", model_card=None)
    assert result is None, "moe_overclock should return None when model_card is None"


# --- max_num_seqs_boost type-safety tests ---


def test_max_num_seqs_boost_handles_bad_value():
    result = max_num_seqs_boost({"max-num-seqs": "abc"}, "H100")
    assert result is None


def test_max_num_seqs_boost_handles_missing_key():
    result = max_num_seqs_boost({}, "H100")
    assert result is not None


# --- gpu_memory_utilization type-safety tests ---


def test_gpu_memory_utilization_handles_bad_value():
    result = gpu_memory_utilization({"gpu-memory-utilization": "xyz"}, "H100")
    assert result is None


def test_gpu_memory_utilization_handles_missing_key():
    result = gpu_memory_utilization({}, "H100")
    assert result is not None


def test_refine_from_best_generates_refinements():
    from auto_recipe.types import BenchmarkMetrics

    candidates = [
        Candidate(name="baseline", flags={}, seed_config_name="", reasoning=""),
        Candidate(
            name="var-1",
            flags={"kv-cache-dtype": "fp8"},
            seed_config_name="baseline",
            reasoning="test",
            benchmarks=[BenchmarkMetrics(context_length=2048, throughput_req_per_s=100, ttft_ms=0, tpot_ms=0)],
        ),
        Candidate(
            name="var-2",
            flags={"max-num-seqs": "512"},
            seed_config_name="baseline",
            reasoning="test",
            benchmarks=[BenchmarkMetrics(context_length=2048, throughput_req_per_s=200, ttft_ms=0, tpot_ms=0)],
        ),
    ]
    refined = refine_from_best(candidates, "H100")
    assert len(refined) >= 1
    assert refined[0].name.startswith("refine-")
    assert refined[0].seed_config_name == "var-2"  # best throughput
