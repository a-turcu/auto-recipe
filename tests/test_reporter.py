from auto_recipe.types import Candidate, BenchmarkMetrics
from auto_recipe.reporter import generate_report


def _make_candidate(name, tp=12000, ttft=45, tpot=12, rules=None):
    c = Candidate(
        name=name,
        flags={},
        seed_config_name="baseline",
        reasoning="",
        guide_rules_applied=rules or [],
    )
    c.benchmarks = [BenchmarkMetrics(
        context_length=2048,
        throughput_tok_per_s=tp,
        ttft_ms=ttft,
        tpot_ms=tpot,
    )]
    return c


def test_report_contains_comparison_table():
    candidates = [
        _make_candidate("baseline", tp=10000, ttft=50, tpot=15),
        _make_candidate("heuristic", tp=12000, ttft=40, tpot=12, rules=["kv_cache_fp8"]),
    ]
    report = generate_report(candidates, "meta/Llama-3.1-8B", "H100")
    assert "baseline" in report
    assert "heuristic" in report
    assert "Winner" in report
    assert "Next Runs to Try" in report


def test_report_shows_winner():
    candidates = [
        _make_candidate("baseline", tp=10000),
        _make_candidate("heuristic", tp=15000),
    ]
    report = generate_report(candidates, "meta/model", "H100")
    assert "Winner: `heuristic`" in report


def test_report_shows_baseline_win():
    candidates = [
        _make_candidate("baseline", tp=20000),
        _make_candidate("heuristic", tp=15000),
    ]
    report = generate_report(candidates, "meta/model", "H100")
    assert "Winner: `baseline`" in report


def test_report_handles_failed_benchmark():
    candidates = [
        _make_candidate("baseline", tp=10000),
        Candidate(name="heuristic", flags={}, seed_config_name="baseline", reasoning=""),
    ]
    report = generate_report(candidates, "meta/model", "H100")
    assert "FAILED" in report


def test_report_includes_guide_rules_applied():
    rules = ["kv_cache_fp8", "max_num_seqs_boost", "gpu_memory_utilization"]
    candidates = [
        _make_candidate("baseline"),
        _make_candidate("heuristic", tp=12000, rules=rules),
    ]
    report = generate_report(candidates, "meta/model", "H100")
    assert "Guide Rules Applied" in report
    for rule in rules:
        assert rule in report
