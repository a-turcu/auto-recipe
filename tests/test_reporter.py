from auto_recipe.reporter import generate_report
from auto_recipe.types import Candidate, BenchmarkMetrics, EvalResult


def test_generate_report_has_tables():
    candidates = [
        Candidate(
            name="baseline",
            flags={},
            seed_config_name="",
            reasoning="stock",
            benchmarks=[BenchmarkMetrics(context_length=2048, throughput_req_per_s=850, ttft_ms=10, tpot_ms=5)],
            evals=[EvalResult(config_name="baseline", score=0.723, task="mmlu")],
        ),
        Candidate(
            name="var-1",
            flags={"kv-cache-dtype": "fp8"},
            seed_config_name="baseline",
            reasoning="test",
            benchmarks=[BenchmarkMetrics(context_length=2048, throughput_req_per_s=1020, ttft_ms=8, tpot_ms=4)],
            evals=[EvalResult(config_name="var-1", score=0.720, task="mmlu")],
        ),
    ]
    report = generate_report(candidates, "deepseek-ai/DeepSeek-R1", "H100")
    assert "baseline" in report
    assert "850" in report
    assert "var-1" in report
    assert "+20%" in report or "+20" in report
