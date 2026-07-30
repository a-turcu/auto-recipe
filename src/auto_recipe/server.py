import os
import subprocess
import signal
import sys
import time
from typing import Optional
import requests
from .types import Candidate


DOCKER_IMAGE = "auto-recipe"


def _find_project_root() -> str:
    return os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    )


def ensure_image():
    """Build the Docker image if it doesn't exist."""
    result = subprocess.run(
        ["docker", "images", "-q", DOCKER_IMAGE],
        capture_output=True, text=True,
    )
    if result.stdout.strip():
        return
    dockerfile = os.path.join(_find_project_root(), "Dockerfile")
    if not os.path.exists(dockerfile):
        raise RuntimeError(
            f"Dockerfile not found at {dockerfile}. "
            "The auto-recipe Docker image must be built first."
        )
    print(f"Building Docker image {DOCKER_IMAGE}...", file=sys.stderr)
    subprocess.run(
        ["docker", "build", "-t", DOCKER_IMAGE, "-f", dockerfile, _find_project_root()],
        check=True,
    )


def build_serve_command(candidate: Candidate, port: int = 8000, name: str = "") -> list[str]:
    model = candidate.flags.get("model", "")
    cmd = [
        "docker", "run", "--gpus", "all",
        "-v", f"{os.path.expanduser('~/.cache/huggingface')}:/root/.cache/huggingface",
        "-p", f"{port}:{port}",
        "--ipc=host",
    ]
    if name:
        cmd.extend(["--name", name])
    else:
        cmd.extend(["--rm"])
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        cmd.extend(["--env", f"HF_TOKEN={hf_token}"])
    for k, v in candidate.env.items():
        cmd.extend(["--env", f"{k}={v}"])
    cmd += [
        DOCKER_IMAGE,
        "--model", model,
        "--port", str(port),
    ]
    for k, v in candidate.flags.items():
        if k == "model":
            continue
        if isinstance(v, bool):
            if v:
                cmd.append(f"--{k}")
        else:
            cmd.extend([f"--{k}", str(v)])
    return cmd


def wait_for_server(port: int, timeout_seconds: int = 600) -> bool:
    """Poll /health endpoint until server is ready."""
    start = time.time()
    while time.time() - start < timeout_seconds:
        try:
            r = requests.get(f"http://localhost:{port}/health", timeout=10)
            if r.status_code == 200:
                return True
        except requests.ConnectionError:
            pass
        time.sleep(5)
    return False


def start_server(candidate: Candidate, port: int = 8000, name: str = "") -> Optional[subprocess.Popen]:
    ensure_image()
    cmd = build_serve_command(candidate, port, name=name)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if not wait_for_server(port):
        proc.terminate()
        return None
    return proc


def stop_server(proc: subprocess.Popen, name: str = "") -> None:
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
    if name:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)


def get_container_name(port: int) -> str:
    result = subprocess.check_output(
        ["docker", "ps", "--filter", f"publish={port}", "--format", "{{.ID}}"],
        text=True,
    ).strip()
    return result
