import pytest
from auto_recipe.types import Candidate
from auto_recipe.server import build_serve_command, start_server, stop_server
from auto_recipe.benchmark import build_bench_command


# --- server command construction ---


def test_build_serve_command_includes_model():
    c = Candidate(name="t", flags={"model": "mymodel", "dtype": "half"}, seed_config_name="", reasoning="")
    cmd = build_serve_command(c)
    assert cmd[0] == "vllm"
    assert cmd[1] == "serve"
    assert cmd[2] == "mymodel"


def test_build_serve_command_includes_flags():
    c = Candidate(name="t", flags={"model": "x", "dtype": "half", "max-num-seqs": "256"}, seed_config_name="", reasoning="")
    cmd = build_serve_command(c)
    assert "--dtype" in cmd
    assert "half" in cmd
    assert "--max-num-seqs" in cmd
    assert "256" in cmd


def test_build_serve_command_handles_bool_flags():
    c = Candidate(name="t", flags={"model": "x", "trust-remote-code": True, "enable-expert-parallel": True}, seed_config_name="", reasoning="")  # type: ignore
    cmd = build_serve_command(c)
    assert "--trust-remote-code" in cmd
    assert "--enable-expert-parallel" in cmd


def test_build_serve_command_does_not_mutate_candidate():
    c = Candidate(name="t", flags={"model": "x", "dtype": "half"}, seed_config_name="", reasoning="")
    before = dict(c.flags)
    build_serve_command(c)
    assert c.flags == before


def test_build_serve_command_includes_port():
    c = Candidate(name="t", flags={"model": "x"}, seed_config_name="", reasoning="")
    cmd = build_serve_command(c, port=9999)
    assert "--port" in cmd
    assert "9999" in cmd


def test_build_serve_command_default_port():
    c = Candidate(name="t", flags={"model": "x"}, seed_config_name="", reasoning="")
    cmd = build_serve_command(c)
    assert "--port" in cmd
    assert "8000" in cmd


def test_build_serve_command_skips_model_flag():
    c = Candidate(name="t", flags={"model": "x", "dtype": "half"}, seed_config_name="", reasoning="")
    cmd = build_serve_command(c)
    model_args = [i for i, x in enumerate(cmd) if x == "--model"]
    assert len(model_args) == 0, "--model flag should not appear; model is passed as positional arg"


# --- benchmark command construction ---


def test_build_bench_command_structure():
    cmd = build_bench_command(port=8000, ctx_len=4096)
    assert cmd[0] == "vllm"
    assert cmd[1] == "bench"
    assert "--model" in cmd
    assert "http://localhost:8000/v1" in cmd


def test_build_bench_command_uses_context_length():
    cmd = build_bench_command(port=8000, ctx_len=4096)
    input_idx = cmd.index("--input-len")
    output_idx = cmd.index("--output-len")
    assert cmd[input_idx + 1] == "2048"
    assert cmd[output_idx + 1] == "2048"


def test_build_bench_command_custom_port():
    cmd = build_bench_command(port=9999, ctx_len=2048)
    model_url = cmd[cmd.index("--model") + 1]
    assert model_url == "http://localhost:9999/v1"


def test_build_bench_command_defaults():
    cmd = build_bench_command(port=8000, ctx_len=2048)
    rate_idx = cmd.index("--request-rate")
    conc_idx = cmd.index("--max-concurrency")
    prompt_idx = cmd.index("--num-prompts")
    assert cmd[rate_idx + 1] == "10"
    assert cmd[conc_idx + 1] == "10"
    assert cmd[prompt_idx + 1] == "100"


def test_build_bench_command_custom_params():
    cmd = build_bench_command(port=8000, ctx_len=2048, request_rate=5, max_concurrency=8, num_prompts=50)
    rate_idx = cmd.index("--request-rate")
    conc_idx = cmd.index("--max-concurrency")
    prompt_idx = cmd.index("--num-prompts")
    assert cmd[rate_idx + 1] == "5"
    assert cmd[conc_idx + 1] == "8"
    assert cmd[prompt_idx + 1] == "50"


# --- integration tests (skipped without GPU) ---


@pytest.mark.skip(reason="requires GPU and vllm installation")
def test_start_stop_server():
    candidate = Candidate(
        name="test",
        flags={"model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "dtype": "half"},
        seed_config_name="",
        reasoning="test",
    )
    proc = start_server(candidate)
    assert proc is not None
    stop_server(proc)


@pytest.mark.skip(reason="requires GPU and vllm installation")
def test_run_benchmarks_returns_metrics():
    from auto_recipe.benchmark import run_benchmarks
    metrics = run_benchmarks(
        Candidate(name="test", flags={"model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "dtype": "half"}, seed_config_name="", reasoning="test"),
        context_lengths=[2048],
    )
    assert len(metrics) == 1
    assert metrics[0].throughput_req_per_s > 0
