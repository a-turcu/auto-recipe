import pytest
import requests

from auto_recipe.types import VLLMRecipe
from auto_recipe.scraper import list_models, scrape_recipe, _extract_flags

SAMPLE_HTML = """<pre><code class="language-bash">vllm serve deepseek-ai/DeepSeek-R1-0528 \\
  --trust-remote-code \\
  --tensor-parallel-size 8 \\
  --enable-expert-parallel
</code></pre>"""


def test_extract_flags():
    flags = _extract_flags(SAMPLE_HTML)
    assert flags is not None
    assert flags["trust-remote-code"] is True
    assert flags["enable-expert-parallel"] is True
    assert len(flags) >= 3


def test_extract_flags_no_match():
    assert _extract_flags("<html><body>no code here</body></html>") is None


def test_list_models():
    try:
        entries = list_models()
    except requests.ConnectionError:
        pytest.skip("cannot reach recipes.vllm.ai")
    assert len(entries) > 100
    assert all(isinstance(e, dict) for e in entries)
    assert any("deepseek" in e.get("hf_id", "").lower() for e in entries)


def test_scrape_recipe_found():
    try:
        recipe = scrape_recipe("deepseek-ai", "DeepSeek-R1")
    except requests.ConnectionError:
        pytest.skip("cannot reach recipes.vllm.ai")
    assert isinstance(recipe, VLLMRecipe)
    assert recipe.provider == "deepseek-ai"
    assert len(recipe.flags) > 0


def test_scrape_recipe_not_found():
    recipe = scrape_recipe("nonexistent", "nope")
    assert recipe is None
