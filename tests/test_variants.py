from auto_recipe.heuristics import (
    gpu_memory_utilization,
    max_num_seqs_boost,
    moe_backend,
    enable_prefix_caching,
)
from auto_recipe.types import VLLMRecipe, Candidate, RecipeVariant
from auto_recipe.variant_generator import generate_variants, refine_from_best


def _recipe(provider="deepseek-ai", model="DeepSeek-R1", arch="moe", flags=None, variants=None, ctx=4096):
    return VLLMRecipe(
        provider=provider,
        model=model,
        architecture=arch,
        parameter_count="671B",
        active_parameters="37B",
        context_length=ctx,
        flags=flags or {},
        variants=variants or [RecipeVariant(name="default", precision="bf16", vram_minimum_gb=200, description="Full precision")],
        compatible_strategies=["single_node_tp", "single_node_tep", "single_node_dep"],
        source_url="test",
    )


def _dense_recipe(flags=None):
    return _recipe(provider="meta-llama", model="Llama-3.1-8B-Instruct", arch="dense", flags=flags, ctx=131072)


def test_generate_variants_returns_baseline_plus_variants():
    recipe = _recipe()
    result = generate_variants(recipe, "H100", {"arch": "moe", "params_b": 671})
    names = [c.name for c in result]
    assert "baseline" in names
    assert len(result) >= 1


def test_each_variant_has_reasoning():
    recipe = _recipe()
    result = generate_variants(recipe, "H100", {"arch": "moe", "params_b": 671})
    for c in result:
        assert len(c.reasoning) > 5, f"{c.name} missing reasoning"


def test_generate_variants_includes_recipe_variants():
    recipe = _recipe(variants=[
        RecipeVariant(name="default", precision="bf16", vram_minimum_gb=200, description="Full precision"),
        RecipeVariant(name="fp8", precision="fp8", vram_minimum_gb=100, description="FP8 quantized", extra_args=["--kv-cache-dtype", "fp8"]),
    ])
    result = generate_variants(recipe, "H100", {"arch": "moe", "params_b": 671})
    names = [c.name for c in result]
    assert "baseline" in names
    assert "var-fp8" in names


# --- moe_backend tests ---

def test_moe_backend_skips_dense_model():
    r = _dense_recipe()
    result = moe_backend(r, "H100")
    assert result is None, "moe_backend should return None for dense models"


def test_moe_backend_skips_non_hopper_gpu():
    r = _recipe()
    result = moe_backend(r, "A100")
    assert result is None, "moe_backend should return None for non-Hopper GPUs"


def test_moe_backend_returns_for_moe_on_hopper():
    r = _recipe()
    result = moe_backend(r, "H100")
    assert result is not None
    assert result[0] == "moe-backend"


# --- max_num_seqs_boost type-safety tests ---

def test_max_num_seqs_boost_handles_bad_value():
    r = _dense_recipe(flags={"max-num-seqs": "abc"})
    result = max_num_seqs_boost(r, "H100")
    assert result is None


def test_max_num_seqs_boost_handles_missing_key():
    r = _dense_recipe()
    result = max_num_seqs_boost(r, "H100")
    assert result is not None


# --- gpu_memory_utilization type-safety tests ---

def test_gpu_memory_utilization_handles_bad_value():
    r = _dense_recipe(flags={"gpu-memory-utilization": "xyz"})
    result = gpu_memory_utilization(r, "H100")
    assert result is None


def test_gpu_memory_utilization_handles_missing_key():
    r = _dense_recipe()
    result = gpu_memory_utilization(r, "H100")
    assert result is not None


def test_gpu_memory_utilization_skips_at_max():
    r = _dense_recipe(flags={"gpu-memory-utilization": "0.95"})
    result = gpu_memory_utilization(r, "H100")
    assert result is None


# --- enable_prefix_caching tests ---

def test_enable_prefix_caching_skips_long_context():
    r = _recipe(ctx=65536)
    result = enable_prefix_caching(r, "H100")
    assert result is None


def test_enable_prefix_caching_returns_for_short_context():
    r = _recipe(provider="test", model="small", arch="dense", ctx=8192)
    result = enable_prefix_caching(r, "H100")
    assert result is not None


# --- refine_from_best ---

def test_refine_from_best_generates_refinements():
    from auto_recipe.types import BenchmarkMetrics

    recipe = _recipe()
    candidates = [
        Candidate(name="baseline", flags={}, seed_config_name="", reasoning=""),
        Candidate(
            name="var-1",
            flags={"kv-cache-dtype": "fp8"},
            seed_config_name="baseline",
            reasoning="test",
            benchmarks=[BenchmarkMetrics(context_length=2048, throughput_tok_per_s=100, ttft_ms=0, tpot_ms=0)],
        ),
        Candidate(
            name="var-2",
            flags={"max-num-seqs": "512"},
            seed_config_name="baseline",
            reasoning="test",
            benchmarks=[BenchmarkMetrics(context_length=2048, throughput_tok_per_s=200, ttft_ms=0, tpot_ms=0)],
        ),
    ]
    refined = refine_from_best(candidates, recipe, "H100")
    assert len(refined) >= 1
    assert refined[0].name.startswith("refine-")
