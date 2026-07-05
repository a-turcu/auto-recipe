import subprocess
import signal
import time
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


def start_server(candidate: Candidate, port: int = 8000) -> subprocess.Popen:
    cmd = build_serve_command(candidate, port)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(30)
    return proc


def stop_server(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
