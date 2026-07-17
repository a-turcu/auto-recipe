import subprocess
import json
import sys
from .types import Candidate, EvalResult
from .server import get_container_name


def build_eval_command(
    container_id: str,
    task: str,
    port: int = 8000,
    num_fewshot: int | None = None,
) -> list[str]:
    cmd = [
        "docker", "exec",
        container_id,
        "lm_eval",
        "--model", "local-completions",
        "--model_args", f"base_url=http://localhost:{port}/v1/completions",
        "--tasks", task,
    ]
    if num_fewshot is not None:
        cmd.extend(["--num_fewshot", str(num_fewshot)])
    return cmd


def run_eval(
    candidate: Candidate,
    tasks: list[str] | None = None,
    port: int = 8000,
) -> list[EvalResult]:
    if tasks is None:
        tasks = ["mmlu"]

    container_id = get_container_name(port)
    if not container_id:
        raise RuntimeError(f"No container found on port {port}")

    results: list[EvalResult] = []
    for task in tasks:
        cmd = build_eval_command(container_id, task=task, port=port)
        try:
            output = subprocess.check_output(
                cmd,
                stderr=subprocess.DEVNULL,
                timeout=1800,
            )
            data = json.loads(output)
            score = data.get("results", {}).get(task, {}).get("acc,none", 0)
            results.append(EvalResult(
                config_name=candidate.name,
                score=score,
                task=task,
            ))
        except (subprocess.CalledProcessError, json.JSONDecodeError) as e:
            print(f"Warning: eval failed for task {task}: {e}", file=sys.stderr)
            continue
    return results
