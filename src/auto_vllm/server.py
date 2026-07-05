import subprocess
import signal
import time
from typing import Optional
import requests
from .types import Candidate


def build_serve_command(candidate: Candidate, port: int = 8000) -> list[str]:
    model = candidate.flags.get("model", "")
    cmd = ["vllm", "serve", model]
    for k, v in candidate.flags.items():
        if k == "model":
            continue
        if isinstance(v, bool):
            if v:
                cmd.append(f"--{k}")
        else:
            cmd.extend([f"--{k}", str(v)])
    cmd.extend(["--port", str(port)])
    return cmd


def wait_for_server(port: int, timeout_seconds: int = 300) -> bool:
    """Poll /health endpoint until server is ready."""
    start = time.time()
    while time.time() - start < timeout_seconds:
        try:
            r = requests.get(f"http://localhost:{port}/health", timeout=5)
            if r.status_code == 200:
                return True
        except requests.ConnectionError:
            pass
        time.sleep(5)
    return False


def start_server(candidate: Candidate, port: int = 8000) -> Optional[subprocess.Popen]:
    cmd = build_serve_command(candidate, port)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if not wait_for_server(port):
        proc.terminate()
        return None
    return proc


def stop_server(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
