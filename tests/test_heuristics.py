import pytest
from src.auto_recipe.types import VLLMRecipe, RecipeVariant
from src.auto_recipe.heuristics import (
    optimization_level_3,
    flashinfer_autotune,
    chunked_prefill_tune,
    moe_backend_deep_gemm,
    fastokens_enable,
    float32_matmul_high,
    watermark_kv,
)


def _make_recipe(arch="dense", ctx=4096, flags=None, variants=None, base_args=None, provider="test", model="test-model"):
    return VLLMRecipe(
        provider=provider,
        model=model,
        architecture=arch,
        context_length=ctx,
        flags=flags or {},
        variants=variants or [],
        base_args=base_args or [],
    )


def test_optimization_level_3_applies_when_not_set():
    recipe = _make_recipe(flags={"max-num-seqs": "256"})
    result = optimization_level_3(recipe, "H100")
    assert result is not None
    assert result[0] == "optimization-level"
    assert result[1] == "3"


def test_optimization_level_3_skips_when_already_3():
    recipe = _make_recipe(flags={"optimization-level": "3"})
    result = optimization_level_3(recipe, "H100")
    assert result is None


def test_flashinfer_autotune_skips_non_hopper():
    recipe = _make_recipe()
    result = flashinfer_autotune(recipe, "A100")
    assert result is None


def test_flashinfer_autotune_applies_on_hopper():
    recipe = _make_recipe()
    result = flashinfer_autotune(recipe, "H100")
    assert result is not None
    assert result[0] == "enable-flashinfer-autotune"
    assert result[1] is True


def test_chunked_prefill_tune_applies():
    recipe = _make_recipe()
    result = chunked_prefill_tune(recipe, "H100")
    assert result is not None
    assert result[1] == "8192"


def test_chunked_prefill_tune_skips_when_high():
    recipe = _make_recipe(flags={"max-num-batched-tokens": "16384"})
    result = chunked_prefill_tune(recipe, "H100")
    assert result is None


def test_fastokens_applies_for_bpe_models():
    recipe = _make_recipe(provider="meta", model="Llama-3.1-8B")
    result = fastokens_enable(recipe, "H100")
    assert result is not None
    assert result[0] == "VLLM_USE_FASTOKENS"


def test_fastokens_skips_non_bpe():
    recipe = _make_recipe(provider="google", model="gemma-7b")
    result = fastokens_enable(recipe, "H100")
    assert result is None


def test_float32_matmul_on_hopper():
    recipe = _make_recipe()
    result = float32_matmul_high(recipe, "H100")
    assert result is not None
    assert result[1] == "high"


def test_float32_matmul_skips_non_fp8_gpu():
    recipe = _make_recipe()
    result = float32_matmul_high(recipe, "A100")
    assert result is None


def test_watermark_applies_when_zero():
    recipe = _make_recipe()
    result = watermark_kv(recipe, "H100")
    assert result is not None
    assert result[1] == "0.02"


def test_watermark_skips_when_set():
    recipe = _make_recipe(flags={"watermark": "0.05"})
    result = watermark_kv(recipe, "H100")
    assert result is None


def test_moe_backend_deep_gemm_applies_on_blackwell_moe():
    recipe = _make_recipe(arch="moe")
    result = moe_backend_deep_gemm(recipe, "B200")
    assert result is not None
    assert result[0] == "moe-backend"
    assert result[1] == "deep_gemm"


def test_moe_backend_deep_gemm_skips_non_blackwell():
    recipe = _make_recipe(arch="moe")
    result = moe_backend_deep_gemm(recipe, "H100")
    assert result is None


def test_moe_backend_deep_gemm_skips_dense():
    recipe = _make_recipe(arch="dense")
    result = moe_backend_deep_gemm(recipe, "B200")
    assert result is None
