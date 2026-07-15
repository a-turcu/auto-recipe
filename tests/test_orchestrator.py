import os
from unittest.mock import patch, MagicMock
from auto_recipe.types import VLLMRecipe, Candidate, BenchmarkMetrics, EvalResult
from auto_recipe.orchestrator import run_recipe_pipeline


def _bench_side_effect(c, *a, **kw):
    if not c.benchmarks:
        c.benchmarks = [BenchmarkMetrics(
            context_length=2048, throughput_req_per_s=250,
            ttft_ms=10, tpot_ms=5,
        )]
    return c.benchmarks


def make_candidate(name: str, throughput: float, score: float = 0.7) -> Candidate:
    return Candidate(
        name=name,
        flags={"model": "test-model"},
        seed_config_name="baseline" if name != "baseline" else "",
        reasoning="test",
        benchmarks=[BenchmarkMetrics(
            context_length=2048, throughput_req_per_s=throughput,
            ttft_ms=10, tpot_ms=5,
        )],
        evals=[EvalResult(config_name=name, score=score, task="mmlu")],
    )


def test_pipeline_runs_successfully(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recipe = VLLMRecipe(provider="p", model="m", flags={"model": "m"}, source_url="")
    candidates = [make_candidate("baseline", 100), make_candidate("var-1", 120)]

    with (
        patch("auto_recipe.orchestrator.scrape_recipe", return_value=recipe),
        patch("auto_recipe.orchestrator.generate_variants", return_value=candidates),
        patch("auto_recipe.orchestrator.start_server", return_value=MagicMock()),
        patch("auto_recipe.orchestrator.stop_server"),
        patch("auto_recipe.orchestrator.run_benchmarks",
              side_effect=_bench_side_effect),
        patch("auto_recipe.orchestrator.run_eval",
              side_effect=lambda c, *a, **kw: c.evals),
    ):
        path = run_recipe_pipeline("p", "m", "H100")

    assert path.endswith(".md")
    assert os.path.exists(path)


def test_pipeline_no_recipe_raises():
    with patch("auto_recipe.orchestrator.scrape_recipe", return_value=None):
        import pytest
        with pytest.raises(ValueError, match="No recipe found"):
            run_recipe_pipeline("p", "m", "H100")


def test_pipeline_sorts_by_throughput(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recipe = VLLMRecipe(provider="p", model="m", flags={"model": "m"}, source_url="")
    baseline_c = make_candidate("baseline", 100, 0.7)
    slow = make_candidate("slow", 50, 0.9)
    fast = make_candidate("fast", 200, 0.5)
    candidates = [baseline_c, slow, fast]

    captured = []

    def fake_generate_report(cs, *a, **kw):
        captured[:] = [c.name for c in cs]
        return "# report"

    with (
        patch("auto_recipe.orchestrator.scrape_recipe", return_value=recipe),
        patch("auto_recipe.orchestrator.generate_variants", return_value=candidates),
        patch("auto_recipe.orchestrator.start_server", return_value=MagicMock()),
        patch("auto_recipe.orchestrator.stop_server"),
        patch("auto_recipe.orchestrator.run_benchmarks",
              side_effect=_bench_side_effect),
        patch("auto_recipe.orchestrator.run_eval",
              side_effect=lambda c, *a, **kw: c.evals),
        patch("auto_recipe.orchestrator.generate_report", side_effect=fake_generate_report),
    ):
        path = run_recipe_pipeline("p", "m", "H100")

    assert captured.index("fast") < captured.index("slow"), \
        f"Expected fast before slow, got {captured}"
    assert any(c.startswith("refine-") for c in captured)


def test_pipeline_sorts_by_eval_score_when_throughput_ties(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recipe = VLLMRecipe(provider="p", model="m", flags={"model": "m"}, source_url="")
    baseline_c = make_candidate("baseline", 80, 0.7)
    low_score = make_candidate("low-score", 100, 0.5)
    high_score = make_candidate("high-score", 100, 0.9)
    candidates = [baseline_c, low_score, high_score]

    captured = []

    def fake_generate_report(cs, *a, **kw):
        captured[:] = [c.name for c in cs]
        return "# report"

    with (
        patch("auto_recipe.orchestrator.scrape_recipe", return_value=recipe),
        patch("auto_recipe.orchestrator.generate_variants", return_value=candidates),
        patch("auto_recipe.orchestrator.start_server", return_value=MagicMock()),
        patch("auto_recipe.orchestrator.stop_server"),
        patch("auto_recipe.orchestrator.run_benchmarks",
              side_effect=_bench_side_effect),
        patch("auto_recipe.orchestrator.run_eval",
              side_effect=lambda c, *a, **kw: c.evals),
        patch("auto_recipe.orchestrator.generate_report", side_effect=fake_generate_report),
    ):
        path = run_recipe_pipeline("p", "m", "H100")

    assert captured.index("high-score") < captured.index("low-score"), \
        f"Expected high-score before low-score, got {captured}"
    assert any(c.startswith("refine-") for c in captured)
