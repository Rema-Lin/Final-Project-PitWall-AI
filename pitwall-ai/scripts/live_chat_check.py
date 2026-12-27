"""Opt-in browser Chat check with the real model server on temporary port 3399; never uses 3300."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request
from zoneinfo import ZoneInfo

import psutil

from agents.llm import ServerLLM
from scripts.browser_cdp import Browser, test_account

ROOT = Path(__file__).resolve().parents[1]
PORT = 3399
OBSERVE = """(() => {
 const Native = window.WebSocket;
 window.WebSocket = class extends Native {
  constructor(...args) { super(...args); this.addEventListener('message', event => {
   try { const data = JSON.parse(event.data); if (data.event === 'result') window.__liveChatResult = data.data; } catch (_) {}
  }); }
 };
})();"""


def stop_tree(process):
    try:
        parent = psutil.Process(process.pid)
        children = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
    for child in children:
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(children, timeout=5)
    for child in alive:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass


def main():
    llm = ServerLLM.from_env()
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=1)
    except OSError:
        pass
    else:
        llm.close()
        raise SystemExit("Temporary port 3399 is already occupied; no existing service was stopped")
    out = ROOT / "reports/live_chat_check_server"
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PITWALL_LLM_KEY_FILE"] = str(ROOT / ".env")
    env["PITWALL_TRACE_DIR"] = str(out / "traces")
    account = test_account(tempfile.mkdtemp(prefix="pitwall-live-"))
    env.update(account)
    report = {"passed": False, "real_model_called": False, "chat_requested": False, "local_gpu": True, "port_3300_used": False,
              "case_id": "dev_query_screen", "architecture": "C4", "question": "現在輪胎狀況怎麼樣？",
              "expected_context": {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20},
              "started_at": datetime.now(ZoneInfo("Asia/Taipei")).isoformat(), "llm": llm.describe()}
    started = time.perf_counter()
    log = (out / "server.log").open("w", encoding="utf-8")
    process = subprocess.Popen([sys.executable, "-X", "utf8", "-m", "uvicorn", "backend.app:app",
                                "--host", "127.0.0.1", "--port", str(PORT)], cwd=ROOT, env=env,
                               stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=1)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise RuntimeError("Temporary server did not start")
                time.sleep(.2)
        with Browser() as browser:
            browser.init_script(OBSERVE)
            browser.log_in(f"http://127.0.0.1:{PORT}/", account, "document.querySelectorAll('#race option').length > 50", 60)
            browser.set_value("#race", "2025_bahrain_R")
            browser.wait("[...document.querySelectorAll('#driver option')].some(o => o.value === 'VER')", 30)
            browser.set_value("#driver", "VER")
            browser.wait("state.ready && document.querySelector('#driver').value === 'VER'", 45)
            browser.set_value("#lap-number", 20)
            browser.wait("state.ready && document.querySelector('#lap').value === '20'", 45)
            browser.click("[data-panel=ask]")
            browser.set_value("#chat-input", report["question"], event="input")
            browser.wait("!document.querySelector('#chat-send').disabled", 20)
            browser.click("#chat-send")
            report["chat_requested"] = True
            browser.wait("window.__liveChatResult !== undefined", 210)
            result = browser.js("window.__liveChatResult")
            report["result"] = result
            report["real_model_called"] = result.get("budget", {}).get("used", {}).get("model_calls", 0) > 0
            report["visible_answer"] = browser.js("document.querySelector('.chat-turn .chat-answer')?.textContent || ''")
            report["steps_visible"] = browser.js("document.querySelectorAll('#chat-steps li').length")
            report["console_errors"] = list(browser.console_errors)
            report["screenshot"] = browser.screenshot(out / "live_chat.png", "#panel-ask")
            report["passed"] = (result.get("status") == "answered" and result.get("validation", {}).get("passed") is True
                                and result.get("context") == report["expected_context"] and report["visible_answer"]
                                and report["steps_visible"] > 0 and not report["console_errors"])
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        stop_tree(process)
        log.close()
        report["elapsed_s"] = round(time.perf_counter() - started, 2)
        report["completed_at"] = datetime.now(ZoneInfo("Asia/Taipei")).isoformat()
        (out / "live_chat_check.json").write_text(llm.redact(json.dumps(report, ensure_ascii=False, indent=2)), encoding="utf-8")
        llm.close()
    print(json.dumps({k: report.get(k) for k in ("passed", "elapsed_s", "error")}))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
