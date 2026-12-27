"""Small local service controller: start, pause and inspect this project's server."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

import psutil

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
STATE = RUNTIME / "server.json"
LOG = RUNTIME / "server.log"


def managed_process():
    """A stale PID must never cause another application to be stopped."""
    try:
        saved = json.loads(STATE.read_text(encoding="utf-8"))
        process = psutil.Process(saved["pid"])
        command = process.cmdline()
        same_root = any(os.path.normcase(arg) == os.path.normcase(str(ROOT)) for arg in command)
        if (abs(process.create_time() - saved["created_at"]) < .01
                and "uvicorn" in command and "backend.app:app" in command and same_root):
            return process, saved
    except (OSError, ValueError, KeyError, psutil.Error):
        pass
    return None, None


def ai_line(url: str) -> str:
    """The server checks the model server in the background; wait a moment for the answer."""
    ready = None
    for _ in range(32):
        with urlopen(url + "/api/health", timeout=2) as response:
            ready = json.load(response).get("llm_ready")
        if ready is not None:
            break
        time.sleep(.25)
    return "AI: ready" if ready else f"AI: NOT ready, the AI page cannot answer; the other pages work. See the log: {LOG}"


def start(port: int):
    process, saved = managed_process()
    if process:
        print(f"Already running: http://127.0.0.1:{saved['port']} (PID {process.pid})")
        return
    # Refuse to replace an unrelated service, even if it exposes a similar health URL.
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as exc:
            raise RuntimeError(f"Port {port} is in use. Choose another port: .\\start.ps1 -Port 3301") from exc
    for relative in ("data/events.parquet", "artifacts/pace_models.joblib"):
        if not (ROOT / relative).exists():
            raise RuntimeError(f"Missing {relative}. See README.md for local setup/training.")
    RUNTIME.mkdir(exist_ok=True)
    environment = dict(os.environ)
    environment.update(PYTHONUTF8="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    command = [sys.executable, "-X", "utf8", "-m", "uvicorn", "backend.app:app",
               "--app-dir", str(ROOT), "--host", "127.0.0.1", "--port", str(port)]
    with LOG.open("ab") as output:
        child = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                 stdout=output, stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    process = psutil.Process(child.pid)
    saved = {"pid": child.pid, "created_at": process.create_time(), "port": port}
    STATE.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    url = f"http://127.0.0.1:{port}"
    for _ in range(60):
        if child.poll() is not None:
            STATE.unlink(missing_ok=True)
            raise RuntimeError(f"Server exited. Read the log: {LOG}")
        try:
            with urlopen(url + "/api/health", timeout=.5) as response:
                health = json.load(response)
            if health.get("status") == "ok" and health.get("runtime") == "cpu":
                print(f"Started: {url} (PID {child.pid})")
                print(ai_line(url))
                print("Pause and release resources: .\\pause.ps1")
                print(f"Log: {LOG}")
                return
        except (OSError, ValueError, URLError):
            pass
        time.sleep(.25)
    # Do not leave an unverified server occupying the configured port.
    pause()
    raise RuntimeError(f"Startup timed out. Read the log: {LOG}")


def pause():
    process, _ = managed_process()
    if process is None:
        print("Already paused; no managed server is running.")
        return
    # Windows venv python.exe is a launcher; the actual server can be its child.
    # The saved PID/create-time/command check above identifies this entire tree.
    targets = [*reversed(process.children(recursive=True)), process]
    for target in targets:
        try:
            target.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(targets, timeout=5)
    for target in alive:
        try:
            target.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=5)
    STATE.unlink(missing_ok=True)
    print("Paused. Server stopped; data and trained models are saved. Resume: .\\start.ps1")


def status():
    process, saved = managed_process()
    if process is None:
        print("Paused. Start: .\\start.ps1")
        return
    print(f"Running: http://127.0.0.1:{saved['port']} (PID {process.pid})")
    processes = [process, *process.children(recursive=True)]
    memory = sum(p.memory_info().rss for p in processes if p.is_running())
    print(f"Server process tree memory: {memory / 1024 ** 2:.1f} MiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "pause", "status"))
    parser.add_argument("--port", type=int, default=3300)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    try:
        if args.action == "start":
            start(args.port)
        elif args.action == "pause":
            pause()
        else:
            status()
    except (OSError, RuntimeError, psutil.Error) as exc:
        print(f"PitWall: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
