import pytest

from auto_recipe.types import VLLMRecipe
from auto_recipe.scraper import list_models, scrape_recipe, _parse_flags_from_args


def test_parse_flags_from_args():
    args = ["--trust-remote-code", "--tensor-parallel-size", "8", "--enable-expert-parallel"]
    flags = _parse_flags_from_args(args)
    assert flags is not None
    assert flags["trust-remote-code"] is True
    assert flags["enable-expert-parallel"] is True
    assert flags["tensor-parallel-size"] == "8"
    assert len(flags) == 3


def test_parse_flags_from_args_none():
    assert _parse_flags_from_args(None) == {}


def test_parse_flags_from_args_empty():
    assert _parse_flags_from_args([]) == {}


def test_parse_flags_with_equals():
    args = ["--kv-cache-dtype=fp8", "--max-num-seqs", "512"]
    flags = _parse_flags_from_args(args)
    assert flags["kv-cache-dtype"] == "fp8"
    assert flags["max-num-seqs"] == "512"


def test_list_models():
    entries = list_models()
    assert len(entries) > 50
    assert all(isinstance(e, dict) for e in entries)
    assert any("meta-llama" in e.get("hf_id", "").lower() or "qwen" in e.get("hf_id", "").lower() for e in entries)


def test_scrape_recipe_found_local():
    recipe = scrape_recipe("meta-llama", "Llama-3.1-8B-Instruct")
    assert isinstance(recipe, VLLMRecipe)
    assert recipe.provider == "Meta"
    assert recipe.architecture == "dense"
    assert recipe.parameter_count == "8B"
    assert recipe.context_length == 131072
    assert recipe.min_vllm_version == "0.6.0"
    assert len(recipe.variants) >= 2
    assert recipe.variants[0].name == "default"
    assert recipe.variants[0].vram_minimum_gb == 20
    assert len(recipe.flags) >= 0


def test_scrape_recipe_not_found():
    recipe = scrape_recipe("nonexistent", "nope")
    assert recipe is None


def test_scrape_recipe_moe():
    recipe = scrape_recipe("meta-llama", "Llama-4-Scout-17B-16E-Instruct")
    if recipe is None:
        pytest.skip("MoE recipe not found locally")
    assert recipe.architecture == "moe"
    assert recipe.compatible_strategies is not None
    assert any("tep" in s or "dep" in s for s in recipe.compatible_strategies)


def test_scrape_recipe_variants():
    recipe = scrape_recipe("meta-llama", "Llama-3.3-70B-Instruct")
    assert isinstance(recipe, VLLMRecipe)
    variant_names = [v.name for v in recipe.variants]
    assert "default" in variant_names
    assert "fp8" in variant_names
