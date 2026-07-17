import pytest
from auto_recipe.types import Candidate
from auto_recipe.eval import build_eval_command


# --- eval command construction ---


def test_build_eval_command_structure():
    cmd = build_eval_command(container_id="abc123", task="mmlu", port=8000)
    assert cmd[0] == "docker"
    assert cmd[1] == "exec"
    assert cmd[2] == "abc123"
    assert cmd[3] == "lm_eval"


def test_build_eval_command_includes_model():
    cmd = build_eval_command(container_id="abc123", task="mmlu", port=8000)
    model_idx = cmd.index("--model")
    assert cmd[model_idx + 1] == "local-completions"


def test_build_eval_command_includes_model_args():
    cmd = build_eval_command(container_id="abc123", task="mmlu", port=8000)
    args_idx = cmd.index("--model_args")
    assert "base_url=http://localhost:8000/v1/completions" in cmd[args_idx + 1]


def test_build_eval_command_custom_port():
    cmd = build_eval_command(container_id="abc123", task="mmlu", port=9999)
    args_idx = cmd.index("--model_args")
    assert "base_url=http://localhost:9999/v1/completions" in cmd[args_idx + 1]


def test_build_eval_command_includes_task():
    cmd = build_eval_command(container_id="abc123", task="mmlu", port=8000)
    tasks_idx = cmd.index("--tasks")
    assert cmd[tasks_idx + 1] == "mmlu"


def test_build_eval_command_custom_task():
    cmd = build_eval_command(container_id="abc123", task="gsm8k", port=8000)
    tasks_idx = cmd.index("--tasks")
    assert cmd[tasks_idx + 1] == "gsm8k"


def test_build_eval_command_no_num_fewshot_by_default():
    cmd = build_eval_command(container_id="abc123", task="mmlu", port=8000)
    assert "--num_fewshot" not in cmd


def test_build_eval_command_with_num_fewshot():
    cmd = build_eval_command(container_id="abc123", task="mmlu", port=8000, num_fewshot=5)
    fewshot_idx = cmd.index("--num_fewshot")
    assert cmd[fewshot_idx + 1] == "5"


# --- integration test (skipped) ---


@pytest.mark.skip(reason="requires lm-eval installation and GPU")
def test_run_eval_returns_scores():
    from auto_recipe.eval import run_eval
    candidate = Candidate(
        name="test",
        flags={},
        seed_config_name="",
        reasoning="test",
    )
    results = run_eval(candidate, tasks=["mmlu"])
    assert len(results) == 1
    assert 0 <= results[0].score <= 1
