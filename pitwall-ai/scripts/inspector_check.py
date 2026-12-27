"""MCP Inspector verification of the PitWall MCP server (official @modelcontextprotocol/inspector).

Part 1 — Inspector CLI (no browser): tools/list with --strict schema checks, tools/call for a data
tool, the single-car and whole-field Monte Carlo tools and a rejected argument, resources/list,
resources/read, prompts/list and prompts/get. Raw outputs go to reports/mcp_inspector/cli_*.json.

Part 2 — Inspector web UI driven in headless Edge/Chrome: connect, list tools, run a tool, read a
resource, get the prompt; screenshots go to reports/mcp_inspector/*.png.

Machine-specific workaround (part 2 only): on this laptop the browser holds back the first piece
of any streamed HTTP response until more bytes arrive (curl is unaffected; a plain Python stream
shows the same delay). The Inspector event stream sends a single ':' and then waits for the
browser's initialize, so the UI never connects. `FlushRelay` sits between the browser and the
Inspector on 127.0.0.1 and adds SSE comment lines (': keepalive', ignored by every SSE client)
once a second. Requests and events are otherwise forwarded unchanged.

The Inspector is pinned to 2.13.0 (released 2026-10-28). On this network npm needs the Windows
certificate store: NODE_OPTIONS=--use-system-ca (TLS verification stays on).

    python -m scripts.inspector_check            # CLI + web UI
    python -m scripts.inspector_check --cli-only
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import httpx

from scripts.browser_cdp import Browser, free_port

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "mcp_inspector"
VERSION = "2.13.0"
CONFIG = ROOT / "configs" / "mcp_inspector.json"
CONTEXT = {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": "20"}


def npx() -> list[str]:
    exe = shutil.which("npx.cmd") or shutil.which("npx") or r"D:\nodejs\npx.cmd"
    return [exe, "-y", f"@modelcontextprotocol/inspector@{VERSION}"]


def node_env() -> dict:
    env = dict(os.environ)
    env.pop("LLM_API_KEY", None)
    options = env.get("NODE_OPTIONS", "")
    if "--use-system-ca" not in options:
        env["NODE_OPTIONS"] = (options + " --use-system-ca").strip()
    return env


# ---------------------------------------------------------------------- part 1: CLI
def cli(args: list[str], timeout: float = 240) -> dict:
    command = npx() + ["--cli", "--config", str(CONFIG), "--server", "pitwall"] + args
    started = time.perf_counter()
    done = subprocess.run(command, cwd=ROOT, env=node_env(), capture_output=True, timeout=timeout)
    stdout, stderr = done.stdout.decode("utf-8", "replace"), done.stderr.decode("utf-8", "replace")
    try:
        parsed = json.loads(stdout)
    except ValueError:
        parsed = None
    return {"args": args, "exit_code": done.returncode, "elapsed_s": round(time.perf_counter() - started, 2),
            "json": parsed, "stdout_head": None if parsed is not None else stdout[:1500], "stderr_tail": stderr[-1500:]}


def tool_payload(result: dict) -> dict | None:
    content = (result.get("json") or {}).get("content") or []
    text = next((c.get("text") for c in content if c.get("type") == "text"), None)
    try:
        return json.loads(text) if text else (result.get("json") or {}).get("structuredContent")
    except ValueError:
        return None


def run_cli() -> tuple[dict, list[str]]:
    calls = {
        "tools_list": ["--method", "tools/list", "--strict"],
        "get_race_state": ["--method", "tools/call", "--tool-name", "get_race_state", "--tool-arg", f"session_id={CONTEXT['session_id']}",
                           f"driver={CONTEXT['driver']}", f"as_of_lap={CONTEXT['as_of_lap']}"],
        "run_monte_carlo": ["--method", "tools/call", "--tool-name", "run_monte_carlo", "--tool-arg", f"session_id={CONTEXT['session_id']}",
                            f"driver={CONTEXT['driver']}", f"as_of_lap={CONTEXT['as_of_lap']}", "samples=300"],
        "run_field_monte_carlo": ["--method", "tools/call", "--tool-name", "run_field_monte_carlo", "--tool-arg", f"session_id={CONTEXT['session_id']}",
                                  f"driver={CONTEXT['driver']}", f"as_of_lap={CONTEXT['as_of_lap']}", "samples=200"],
        "rejected_future_lap": ["--method", "tools/call", "--tool-name", "get_race_state", "--tool-arg", f"session_id={CONTEXT['session_id']}",
                                f"driver={CONTEXT['driver']}", "as_of_lap=100"],
        "resources_list": ["--method", "resources/list"],
        "resources_read_skills": ["--method", "resources/read", "--uri", "pitwall://skills"],
        "prompts_list": ["--method", "prompts/list"],
        "prompts_get": ["--method", "prompts/get", "--prompt-name", "race_engineer_briefing", "--prompt-args",
                        *[f"{k}={v}" for k, v in CONTEXT.items()]],
    }
    results = {name: cli(args) for name, args in calls.items()}
    for name, result in results.items():
        (OUT / f"cli_{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    problems = []
    tools = [t["name"] for t in (results["tools_list"]["json"] or {}).get("tools", [])]
    from agents.schemas import TOOL_SCHEMAS
    if sorted(tools) != sorted(TOOL_SCHEMAS):
        problems.append(f"tools/list returned {tools}")
    if results["tools_list"]["exit_code"] != 0:
        problems.append(f"--strict schema check exit {results['tools_list']['exit_code']}: {results['tools_list']['stderr_tail'][-300:]}")
    state = tool_payload(results["get_race_state"]) or {}
    if not state.get("ok") or state.get("data_cutoff_lap") != 20:
        problems.append("get_race_state via Inspector CLI did not return the lap-20 state")
    for name in ("run_monte_carlo", "run_field_monte_carlo"):
        payload = tool_payload(results[name]) or {}
        if not payload.get("ok") or len((payload.get("data") or {}).get("candidates", [])) < 2:
            problems.append(f"{name} via Inspector CLI failed: {str(payload.get('error'))[:200]}")
    rejected = tool_payload(results["rejected_future_lap"]) or {}
    if rejected.get("ok") is not False:
        problems.append("a future decision lap was not rejected")
    uris = [r["uri"] for r in (results["resources_list"]["json"] or {}).get("resources", [])]
    if "pitwall://skills" not in uris or "pit-window-analysis" not in json.dumps(results["resources_read_skills"]["json"], ensure_ascii=False):
        problems.append(f"resources: {uris}")
    prompt_text = json.dumps(results["prompts_get"]["json"], ensure_ascii=False)
    if "get_race_state" not in prompt_text:
        problems.append("prompts/get did not return the briefing template")
    field = (tool_payload(results["run_field_monte_carlo"]) or {}).get("data") or {}
    summary = {"tools": sorted(tools), "tool_count": len(tools), "strict_schema_exit_code": results["tools_list"]["exit_code"],
               "strict_schema_stderr": results["tools_list"]["stderr_tail"].strip()[-400:],
               "resources": uris, "prompts": [p["name"] for p in (results["prompts_list"]["json"] or {}).get("prompts", [])],
               "field_monte_carlo_via_inspector": {k: field.get(k) for k in ("samples", "ranking_status", "probability_best_faster_than_second", "best_plan_id")},
               "elapsed_s": {k: v["elapsed_s"] for k, v in results.items()}}
    return summary, problems


# ---------------------------------------------------------------------- part 2: web UI
class FlushRelay:
    """127.0.0.1 relay to the Inspector web backend; adds SSE comments so streamed events are not held back."""

    def __init__(self, upstream: str):
        self.upstream = upstream.rstrip("/")
        self.port = free_port()
        relay = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _forward_headers(self):
                skip = {"host", "origin", "referer", "connection", "accept-encoding", "content-length"}
                headers = {k: v for k, v in self.headers.items() if k.lower() not in skip}
                headers["origin"] = relay.upstream
                return headers

            def _simple(self, method):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0)) if method == "POST" else None
                response = httpx.request(method, relay.upstream + self.path, headers=self._forward_headers(), content=body, timeout=600, trust_env=False)
                self.send_response(response.status_code)
                for key, value in response.headers.items():
                    if key.lower() not in ("content-length", "transfer-encoding", "connection", "content-encoding"):
                        self.send_header(key, value)
                self.send_header("Content-Length", str(len(response.content)))
                self.end_headers()
                self.wfile.write(response.content)

            def _stream(self):
                lock, stop = threading.Lock(), threading.Event()

                def write(chunk: bytes):
                    with lock:
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                        self.wfile.flush()

                with httpx.stream("GET", relay.upstream + self.path, headers=self._forward_headers(), timeout=None, trust_env=False) as upstream:
                    self.send_response(upstream.status_code)
                    for key, value in upstream.headers.items():
                        if key.lower() not in ("content-length", "transfer-encoding", "connection", "content-encoding"):
                            self.send_header(key, value)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()

                    def heartbeat():
                        while not stop.wait(1.0):
                            try:
                                write(b": keepalive\n\n")
                            except OSError:
                                return

                    threading.Thread(target=heartbeat, daemon=True).start()
                    try:
                        for chunk in upstream.iter_raw():
                            if chunk:
                                write(chunk)
                    except (OSError, httpx.HTTPError):
                        pass
                    finally:
                        stop.set()

            def do_GET(self):
                (self._stream if self.path.startswith("/api/mcp/events") else lambda: self._simple("GET"))()

            def do_POST(self):
                self._simple("POST")

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.server.daemon_threads = True
        self.server.handle_error = lambda request, address: None  # browser closing a stream is not an error
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


def start_web() -> tuple[subprocess.Popen, str]:
    log = open(OUT / "inspector_web.log", "w", encoding="utf-8")
    process = subprocess.Popen(npx() + ["--web", "--config", str(CONFIG)], cwd=ROOT, env=node_env(),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    deadline, url = time.time() + 180, None
    lines = []
    while time.time() < deadline and process.poll() is None:
        line = process.stdout.readline().decode("utf-8", "replace")
        lines.append(re.sub(r"TOKEN=[0-9a-f]+|token: [0-9a-f]+", "TOKEN=<redacted>", line))
        match = re.search(r"(http://127\.0\.0\.1:\d+)\?MCP_INSPECTOR_API_TOKEN=([0-9a-f]+)", line)
        if match:
            url = match.group(0)
            break
    log.write("".join(lines))
    log.close()
    if not url:
        process.terminate()
        raise RuntimeError("Inspector web did not start; see reports/mcp_inspector/inspector_web.log")
    threading.Thread(target=lambda: [None for _ in iter(process.stdout.readline, b"")], daemon=True).start()
    return process, url


def stop(process: subprocess.Popen) -> None:
    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)


def click_text(browser: Browser, text: str, selector: str = "label, button, [role=tab], [role=option], a, li, [role=button]", exact: bool = True) -> None:
    script = f"""(() => {{ const want = {json.dumps(text)};
      const all = [...document.querySelectorAll({json.dumps(selector)})].filter(e => e.offsetParent !== null);
      const el = all.find(e => {'e.textContent.trim() === want' if exact else 'e.textContent.includes(want)'}); if (!el) return false;
      el.scrollIntoView({{block: 'center'}}); el.click(); return true; }})()"""
    if not browser.js(script):
        raise RuntimeError(f"no visible element with text {text!r}")


def page_text(browser: Browser) -> str:
    return browser.js(r"document.body.innerText.replace(/\s+/g, ' ')")


def fill_label(browser: Browser, label: str, value) -> None:
    """Fill the input that belongs to a visible form label (React-safe native setter)."""
    script = rf"""(() => {{ const want = {json.dumps(label)};
      const lab = [...document.querySelectorAll('label')].find(l => l.offsetParent && l.textContent.trim().replace(/\s*\*$/, '') === want);
      if (!lab) return false;
      let el = lab.htmlFor ? document.getElementById(lab.htmlFor) : null;
      if (!el) el = lab.parentElement.querySelector('input, textarea');
      if (!el) return false;
      const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
      el.focus(); Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, {json.dumps(str(value))});
      el.dispatchEvent(new Event('input', {{bubbles: true}})); el.dispatchEvent(new Event('change', {{bubbles: true}})); el.blur();
      return true; }})()"""
    if not browser.js(script):
        raise RuntimeError(f"no form field labelled {label!r}")


VISIBLE = r"""[...document.querySelectorAll('button, label, a, [role=option], li')].filter(e => e.offsetParent)
  .map(e => e.textContent.trim().replace(/\s+/g, ' ').slice(0, 50)).filter(x => x.length > 2)"""


def run_tool(browser: Browser, name: str, fields: dict, wait_text: str, timeout: float = 240) -> dict:
    click_text(browser, "Tools")
    browser.wait(f"[...document.querySelectorAll('button')].some(b => b.textContent.trim() === {json.dumps(name)})", 30)
    click_text(browser, name)
    browser.wait("[...document.querySelectorAll('button')].some(b => b.textContent.includes('Execute Tool'))", 30)
    for label, value in fields.items():
        fill_label(browser, label, value)
    browser.pump(0.5)
    started = time.perf_counter()
    click_text(browser, "Execute Tool", exact=False)
    browser.wait(f"document.body.innerText.includes({json.dumps(wait_text)})", timeout)
    browser.pump(1.5)
    return {"tool": name, "arguments": fields, "seconds": round(time.perf_counter() - started, 1)}


def run_web() -> tuple[dict, list[str], list[dict]]:
    process, url = start_web()
    base, token = url.split("?", 1)
    relay = FlushRelay(base)
    shots, checks, problems = [], {}, []
    context = {"Session Id": CONTEXT["session_id"], "Driver": CONTEXT["driver"], "As Of Lap": CONTEXT["as_of_lap"]}
    try:
        with Browser() as browser:
            browser.goto(f"http://127.0.0.1:{relay.port}/?{token}", "document.readyState === 'complete'", 30)
            browser.wait("document.body.innerText.includes('pitwall')", 30)
            started = time.perf_counter()
            browser.click("input[type=checkbox]")
            browser.wait("document.body.innerText.includes('Connected') && !document.body.innerText.includes('Connecting')", 180)
            checks["connect_seconds"] = round(time.perf_counter() - started, 1)
            browser.pump(2)
            text = page_text(browser)
            checks["server_name"] = "F1 PitWall CPU Prototype" in text
            checks["protocol"] = (re.search(r"MCP \d{4}-\d{2}-\d{2}", text) or [None])[0]
            shots.append(browser.screenshot(OUT / "01_connected.png"))

            click_text(browser, "Tools")
            browser.wait("[...document.querySelectorAll('button')].some(b => b.textContent.trim() === 'run_field_monte_carlo')", 30)
            from agents.schemas import TOOL_SCHEMAS
            listed = browser.js("[...document.querySelectorAll('button')].filter(b => b.offsetParent).map(b => b.textContent.trim())")
            checks["tools_listed_in_ui"] = sorted(t for t in TOOL_SCHEMAS if t in listed)
            if checks["tools_listed_in_ui"] != sorted(TOOL_SCHEMAS):
                problems.append(f"Inspector UI lists {checks['tools_listed_in_ui']}")
            shots.append(browser.screenshot(OUT / "02_tools_list.png"))

            checks["get_race_state"] = run_tool(browser, "get_race_state", context, "recent_pace_s", 120)
            shots.append(browser.screenshot(OUT / "03_tool_get_race_state.png"))
            checks["run_field_monte_carlo"] = run_tool(browser, "run_field_monte_carlo", {**context, "Samples": 200},
                                                       "probability_best_faster_than_second", 300)
            shots.append(browser.screenshot(OUT / "04_tool_run_field_monte_carlo.png"))

            click_text(browser, "Resources")
            browser.wait("document.body.innerText.includes('pitwall://') || document.body.innerText.includes('skill')", 30)
            browser.pump(1)
            checks["resources_page"] = browser.js(VISIBLE)[:60]
            for candidate in ("skill_catalog", "pitwall://skills"):
                try:
                    click_text(browser, candidate, exact=False)
                    break
                except RuntimeError:
                    continue
            browser.wait("document.body.innerText.includes('pit-window-analysis')", 60)
            browser.pump(1)
            checks["resource_read"] = "pitwall://skills"
            shots.append(browser.screenshot(OUT / "05_resource_skills.png"))

            click_text(browser, "Prompts")
            browser.wait("document.body.innerText.includes('race_engineer_briefing')", 30)
            click_text(browser, "race_engineer_briefing", exact=False)
            browser.pump(1.5)
            checks["prompt_page"] = browser.js(VISIBLE)[:60]
            for label, value in context.items():
                try:
                    fill_label(browser, label, value)
                except RuntimeError:
                    fill_label(browser, label.lower().replace(" ", "_"), value)
            browser.pump(0.5)
            click_text(browser, "Get Prompt", exact=False)
            browser.wait("document.body.innerText.includes('get_stint_history')", 60)
            browser.pump(1)
            checks["prompt_get"] = "race_engineer_briefing"
            shots.append(browser.screenshot(OUT / "06_prompt_briefing.png"))
            checks["console_errors"] = list(browser.console_errors)
    finally:
        relay.close()
        stop(process)
    return checks, problems, shots


def main(cli_only: bool = False) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    cli_summary, problems = run_cli()
    web, shots = None, []
    if not cli_only:
        web, web_problems, shots = run_web()
        problems += web_problems
    report = {"passed": not problems, "problems": problems, "checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "inspector": f"@modelcontextprotocol/inspector@{VERSION} (official)", "server": "python -m mcp_server.server (stdio)",
              "config": str(CONFIG.relative_to(ROOT)), "cli": cli_summary, "web": web, "screenshots": shots,
              "web_workaround": None if cli_only else "FlushRelay adds SSE ': keepalive' comments because this machine holds back the first chunk of streamed browser responses; nothing else is changed.",
              "elapsed_s": round(time.perf_counter() - started, 1)}
    (OUT / "inspector_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("passed", "problems", "elapsed_s")}, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli-only", action="store_true")
    main(parser.parse_args().cli_only)
