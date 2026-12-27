"""Real-browser check of the Chat and Monte Carlo panels (headless Edge/Chrome, desktop 1440 x 900).

Starts its own temporary server on port 3399 (never the user's 3300 service) WITHOUT an LLM key,
drives the page and writes screenshots plus reports/ui_check/ui_check.json:

1. page load: no horizontal scroll, no browser console errors;
2. AI tab with no model key: it says so, nothing can be sent, and there is no choice of AI;
3. 2025 Bahrain, NOR, lap 9 (three short answers, then what really happened) and the whole-field Monte Carlo
   panel (real computation);
4. the single-car Monte Carlo panel (real computation);
5. Chat layout with a RECORDED real agent run replayed into the page (status and WebSocket are
   stubbed in the browser only; the answer, steps and evidence come unchanged from the newest saved
   real run that passes today's validator). This checks layout and rendering, not the model.
6. hold a genuine Monte Carlo HTTP response, change races, then deliver it: the old response
   must not appear under the newly selected race;
7. every race, dry, wet or 2026, shows the blind-test label on the random-simulation panel;
8. both side panels can be dragged wider on every tab, without breaking the page layout;
9. the last tests are listed under 測試紀錄, for the admin only, with who, when and how long, running buttons count the seconds,
   and opening a record from another race brings back exactly what was on the screen;
10. the login page comes first, and logging out returns to it;
11. your own plan is simulated, compared with the system and the real plan, and all three cars run together on the 3D
    track, each with its live gap; buttons add or remove a car;
12. a second person cannot calculate while the first one is testing, and is told that the admin is testing.

    python -m scripts.ui_check [--trace reports/traces/agent-....json]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from scripts.browser_cdp import Browser, test_account

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "ui_check"
PORT = 3399
TRACE_DIRS = ("reports/traces", "reports/live_chat_check_server/traces")  # the second one is in git

REPLAY = r"""(() => {
  const REC = __RECORDED__;
  const realFetch = window.fetch.bind(window);
  window.fetch = async (url, options) => {
    if (String(url).includes('/api/agent/status')) {
      const status = await (await realFetch(url, options)).json();
      status.llm_configured = true;
      status.model = REC.model + '（重播錄製的真實回答，非即時呼叫）';
      return new Response(JSON.stringify(status), {status: 200, headers: {'Content-Type': 'application/json'}});
    }
    return realFetch(url, options);
  };
  const RealWebSocket = window.WebSocket;
  class ReplaySocket {
    constructor(url) { this.url = url; setTimeout(() => this.onopen && this.onopen(), 20); }
    send(text) {
      const request = JSON.parse(text); let i = 0;
      const tick = () => {
        if (i < REC.trace.length) {
          this.onmessage({data: JSON.stringify({event: 'step', data: {...REC.trace[i++], analysis_id: request.analysis_id}})});
          setTimeout(tick, 60);
        } else {
          this.onmessage({data: JSON.stringify({event: 'result', data: {...REC.result, analysis_id: request.analysis_id, context_version: request.context_version}})});
        }
      };
      setTimeout(tick, 60);
    }
    close() {}
  }
  window.WebSocket = function (url, protocols) { return String(url).includes('/ws/chat') ? new ReplaySocket(url) : new RealWebSocket(url, protocols); };
})();"""

LAYOUT = """(() => ({scrollWidth: document.documentElement.scrollWidth, innerWidth: innerWidth,
  scrollHeight: document.documentElement.scrollHeight, innerHeight: innerHeight,
  overflowing: [...document.querySelectorAll('section, table, .chat-log, .chat-steps')].filter(el => el.offsetParent && el.scrollWidth > el.clientWidth + 2)
     .map(el => (el.id || el.className || el.tagName) + ':' + el.scrollWidth + '>' + el.clientWidth).slice(0, 8)}))()"""

HOLD_RESPONSE = r"""(() => {
  const realFetch = window.fetch.bind(window);
  const check = window.__uiStale = {started: false, held: false, delivered: false};
  window.fetch = async (url, options) => {
    if (!String(url).endsWith('/api/montecarlo') || check.started) return realFetch(url, options);
    check.started = true;
    check.request = JSON.parse(options.body);
    window.fetch = realFetch;
    const response = await realFetch(url, options);
    const result = await response.clone().json();
    check.response_ok = response.ok && result.ok === true;
    check.response_session_id = result.data?.session_id || null;
    // Only delivery is controlled. The server executed the unmodified, genuine API request.
    await new Promise(resolve => { check.release = resolve; check.held = true; });
    const read = response.json.bind(response);
    response.json = async () => { const data = await read(); check.delivered = true; return data; };
    return response;
  };
})()"""

STALE_UI_STATE = """(() => ({race: document.querySelector('#race').value, result: document.querySelector('#mc-result').textContent,
  table: !!document.querySelector('#mc-result table')}))()"""


def check_stale_response(browser: Browser) -> dict:
    """Exercise actual UI invalidation, controlling response delivery rather than replacing results."""
    browser.wait("!document.querySelector('#mc-run').disabled", 30)
    browser.js(HOLD_RESPONSE)
    browser.click("#mc-run")
    browser.wait("window.__uiStale.held", 120)
    source = browser.js("({request: __uiStale.request, response_ok: __uiStale.response_ok, response_session_id: __uiStale.response_session_id})")
    target = "2025_bahrain_R" if source["request"]["session_id"] != "2025_bahrain_R" else "2025_italy_R"
    browser.set_value("#race", target)
    browser.wait(f"document.querySelector('#race').value === {json.dumps(target)} && state.ready && state.history?.session_id === {json.dumps(target)}", 90)
    before = browser.js(STALE_UI_STATE)
    browser.js("__uiStale.release()")
    browser.wait("window.__uiStale.delivered", 30)
    browser.pump(0.5)  # let the page finish handling it
    after = browser.js(STALE_UI_STATE)
    return {"method": "genuine Monte Carlo calculation, delivery held in browser until after race change",
            "source": source, "target_session_id": target, "before_delivery": before, "after_delivery": after,
            "cleared_before_delivery": not before["table"] and "重新計算" in before["result"],
            "unchanged_after_delivery": before == after}


def check_side_panels(browser: Browser) -> dict:
    """Drag the real mouse on both edges: the right one on every tab, the left one once; double click restores."""
    size = lambda panel: browser.js(f"document.querySelector('{panel}').offsetWidth")

    def drag(grip: str, dx: int, clicks: int = 1) -> None:
        x, y = browser.js(f"(() => {{ const r = document.querySelector('{grip}').getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; }})()")
        for click in range(1, clicks + 1):
            browser.send("Input.dispatchMouseEvent", type="mousePressed", x=x, y=y, button="left", buttons=1, clickCount=click)
            if dx:
                browser.send("Input.dispatchMouseEvent", type="mouseMoved", x=x + dx, y=y, button="left", buttons=1)
            browser.send("Input.dispatchMouseEvent", type="mouseReleased", x=x + dx, y=y, button="left", clickCount=click)

    result = {}
    for panel, grip, dx, tabs in ((".side", "#side-resize", -120, ("plan", "driver", "trust", "ask")), (".tower-panel", "#tower-resize", 60, ("plan",))):
        for tab in tabs:
            browser.click(f"[data-panel={tab}]")
            before = size(panel)
            drag(grip, dx)
            wide = size(panel)
            layout = browser.js(LAYOUT)
            drag(grip, 0, clicks=2)
            result[f"{panel} {tab}"] = {"before": before, "dragged": wide, "restored": size(panel), "expected": before + abs(dx), "layout": layout}
    browser.click("[data-panel=plan]")
    return result


def check_whole_race_label(browser: Browser, session_id: str) -> dict:
    browser.set_value("#race", session_id)
    browser.wait(f"document.querySelector('#race').value === {json.dumps(session_id)} && state.ready && state.history?.session_id === {json.dumps(session_id)}", 90)
    browser.click("[data-panel=trust]")
    return {"session_id": session_id, **browser.js("""(() => { const x = document.querySelector('#whole-race-label-mc');
      return {label: x.getClientRects().length > 0 ? x.textContent : null, detail: x.title, race_tag: document.querySelector('#race-tag').textContent,
        mode: state.races.find(r => r.session_id === document.querySelector('#race').value).strategy_mode}; })()""")}


SHOWN = {"對答案": """[...document.querySelectorAll('#outlook-cards .question')].map(x => x.innerText).join('|') + document.querySelector('#real-strategy').innerText + document.querySelector('#reveal').hidden""",
         "全場比賽": "document.querySelector('#field-mc-result').innerHTML",
         "只看我方": "document.querySelector('#mc-result').innerHTML",
         "AI 助理": """document.querySelector('.chat-turn').innerText + document.querySelector('#chat-steps').innerText + document.querySelector('#flow-clock').textContent"""}
SCREEN = "['race', 'driver', 'lap', 'scenario'].map(id => document.querySelector('#' + id).value).join()"


def screen_of(browser: Browser, kind: str) -> dict:
    return {"screen": browser.js(SCREEN), "shown": browser.js(SHOWN[kind]), "tab": browser.js("document.querySelector('[role=tab][aria-selected=true]').dataset.panel")}


def check_restore(browser: Browser, expected: dict) -> dict:
    """Move to another race, open each saved test, and compare the page with what it showed at the time."""
    result = {}
    for kind, before in expected.items():
        browser.set_value("#race", "2025_italy_R")
        browser.wait("state.ready && state.history?.session_id === '2025_italy_R'", 90)
        browser.click("[data-panel=driver]")
        browser.click("#records-open")
        browser.wait("document.querySelector('#records-list .record')", 15)
        browser.js(f"[...document.querySelectorAll('.record')].find(r => r.querySelector('.tag').textContent === {json.dumps(kind)}).click()")
        browser.wait("!document.querySelector('#records').open", 60)
        browser.pump(1.5)  # long enough for a late answer to overwrite the page, if one could
        after = screen_of(browser, kind)
        result[kind] = {"same": after == before, "visible": browser.js("document.querySelector('.panel:not([hidden])').innerText.length > 50"),
                        "message": browser.js("document.querySelector('#notice').textContent"), **({} if after == before else {"before": before, "after": after})}
    return result


def check_one_at_a_time(url: str, account: dict) -> dict:
    """Someone else, in another browser, right after Tester calculated: every calculation is refused with a message."""
    result = {}
    with Browser() as other:
        other.log_in(url, account, "document.querySelectorAll('#race option').length > 50 && !document.querySelector('#reveal').disabled", name="Second")
        other.wait("!document.querySelector('#mc-run').disabled && !document.querySelector('#field-mc-run').disabled", 15)
        for button, tab in (("#reveal", "plan"), ("#field-mc-run", "trust"), ("#mc-run", "trust")):
            other.click(f"[data-panel={tab}]")
            other.js("document.querySelector('#notice').hidden = true")
            other.click(button)
            other.wait("!document.querySelector('#notice').hidden", 15)
            other.pump(0.5)
            result[button] = {"message": other.js("document.querySelector('#notice').textContent"), "can_retry": other.js(f"!document.querySelector('{button}').disabled")}
        other.click("[data-panel=trust]")
        other.screenshot(OUT / "09_someone_is_testing.png")
        result["records_hidden"] = other.js("fetch('/api/records').then(r => r.status === 403 && document.querySelector('#records-open').hidden)")
    return result


def start_server(account: dict) -> subprocess.Popen:
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=1)
        raise SystemExit(f"port {PORT} is already serving; stop that process first")
    except OSError:
        pass
    env = {k: v for k, v in os.environ.items() if k != "LLM_API_KEY"}
    env["PITWALL_LLM_KEY_FILE"] = "none"
    env.update(account)
    log = open(OUT / "server.log", "w", encoding="utf-8")
    process = subprocess.Popen([sys.executable, "-X", "utf8", "-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", str(PORT)],
                               cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.time() + 60
    while time.time() < deadline:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=2)
            return process
        except OSError:
            time.sleep(0.5)
    process.terminate()
    raise RuntimeError("temporary server did not start; see reports/ui_check/server.log")


def main(trace_path: str | None = None) -> dict:
    if trace_path is None:
        from agents.evidence import validate_answer
        for path in sorted((p for d in TRACE_DIRS for p in (ROOT / d).glob("agent-*.json")), key=lambda p: p.stat().st_mtime_ns, reverse=True):
            data = json.loads(path.read_text(encoding="utf-8"))
            answer = {k: (data.get("answer") or {}).get(k) for k in ("summary_zh", "facts")}
            if data.get("status") == "answered" and data.get("architecture") == "C4" and data.get("context") and not validate_answer(answer, data.get("evidence", []), data.get("question", "")):
                trace_path = path.relative_to(ROOT).as_posix()
                break
        if trace_path is None:
            raise RuntimeError("No saved real answer passes the current validator")
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    checks, shots = {}, []
    url = f"http://127.0.0.1:{PORT}/"
    folder = tempfile.TemporaryDirectory(prefix="pitwall-ui-", ignore_cleanup_errors=True)
    account = test_account(folder.name)
    server = start_server(account)
    shown = {}
    try:
        with Browser() as browser:
            browser.log_in(url, account, "document.querySelectorAll('#race option').length > 50 && !document.querySelector('#reveal').disabled", 60)
            browser.pump(1.0)
            checks["page_layout_on_load"] = browser.js(LAYOUT)
            browser.wait("document.querySelector('#chat-service').textContent.includes('尚未設定')", 15)
            checks["chat_without_key"] = browser.js("""({service: document.querySelector('#chat-service').textContent,
                send_disabled: document.querySelector('#chat-send').disabled, choices: document.querySelectorAll('#panel-ask select, #panel-ask [role=radio]').length,
                tools: [...document.querySelectorAll('#ai-tools [data-tool]')].map(x => x.dataset.tool)})""")
            browser.click("[data-panel=ask]")
            checks["page_layout_assistant"] = browser.js(LAYOUT)
            shots.append(browser.screenshot(OUT / "01_assistant_no_key.png"))

            browser.set_value("#race", "2025_bahrain_R")
            browser.wait("document.querySelector('#race').value === '2025_bahrain_R' && state.ready && state.history?.session_id === '2025_bahrain_R'", 90)
            browser.set_value("#driver", "NOR")
            browser.wait("state.ready && document.querySelector('#driver').value === 'NOR'", 60)
            browser.set_value("#lap-number", 9)
            browser.wait("state.ready && document.querySelector('#lap').value === '9' && !document.querySelector('#reveal').disabled", 60)
            browser.click("[data-panel=plan]")
            checks["pick_message_hidden"] = browser.js("document.querySelector('#notice').hidden")
            stops = "({laps: document.querySelectorAll('#lap-stops button').length, tyres: document.querySelectorAll('#lap-stops i').length, passed: [...document.querySelectorAll('#lap-stops button')].filter(b => Number(b.dataset.lap) < Number(document.querySelector('#lap').value)).length})"
            before = browser.js(stops)
            browser.click("#reveal")
            browser.wait("!document.querySelector('#real-strategy').hidden && document.querySelector('#real-strategy').textContent.length > 20", 90)
            checks["real_stops"] = {"before": before, "after": browser.js(stops)}
            checks["short_answers"] = browser.js("""({rejoin: document.querySelector('#rejoin-answer').textContent, score: document.querySelector('#rejoin-score').textContent,
                truth: document.querySelector('#rejoin-truth').textContent, compared: document.querySelector('#real-strategy').innerText.slice(0, 400)})""")
            shots.append(browser.screenshot(OUT / "02_short_answers_and_result.png"))
            # Your own plan: simulated first, then next to the system and the real plan; the 3D track follows.
            browser.set_value("#own-lap-1", 12)
            browser.set_value("#own-lap-2", 35)
            browser.wait("!document.querySelector('#own-run').disabled", 10)
            t = time.perf_counter()
            browser.click("#own-run")
            browser.wait("document.querySelector('#own-answer').textContent.length > 2", 60)
            replay = "(s => ({recorded: s.historical, cars: s.standings.length, simulated: s.ghosts.map(g => [g.name, Number.isFinite(g.gap_s)]), shown: [...document.querySelectorAll('#replay-source [aria-pressed=true]')].map(b => b.textContent), panel: document.querySelector('#live-compare-body').innerText}))(window.raceScene.getPlaybackState())"
            browser.wait("window.raceScene.getPlaybackState().ghosts.length === 1", 30)
            checks["own_plan"] = {"seconds": round(time.perf_counter() - t, 1), "before": browser.js(replay), "answer": browser.js("document.querySelector('#own-answer').textContent")}
            browser.click("#reveal")
            browser.wait("!document.querySelector('#real-strategy').hidden && document.querySelectorAll('#replay-source button').length === 3", 90)
            browser.wait("window.raceScene.getPlaybackState().ghosts.length === 2", 60)
            browser.pump(1.5)
            # At the finish the live gaps are the differences of the table.
            checks["own_plan"]["finish"] = browser.js("(() => { const at = window.raceScene.getPlaybackState(); const end = window.raceScene.seek(1e9).ghosts.map(g => Math.abs(g.gap_s).toFixed(1)); window.raceScene.seek(at.time_s); if (at.playing) window.raceScene.play(); return end; })()")
            checks["own_plan"].update(after=browser.js(replay), table=browser.js("[...document.querySelectorAll('#real-strategy tr')].map(r => [...r.cells].map(c => c.textContent))"),
                fits=browser.js("(e => e.scrollWidth <= e.clientWidth + 1)(document.querySelector('#real-strategy'))"))
            shots.append(browser.screenshot(OUT / "09_own_plan.png"))
            shown["對答案"] = screen_of(browser, "對答案")
            browser.js("document.querySelector('#replay-source [data-kind=real]').click()")
            browser.wait("!window.raceScene.getPlaybackState().historical && window.raceScene.getPlaybackState().ghosts.length === 1", 30)
            browser.js("document.querySelector('#replay-source [data-kind=real]').click()")
            browser.wait("window.raceScene.getPlaybackState().historical && window.raceScene.getPlaybackState().ghosts.length === 2", 30)
            browser.js("window.raceScene?.pause()")
            browser.click("#scene-motion")
            browser.wait("window.raceScene.getPlaybackState().playing", 10)
            browser.click("#scene-motion")
            browser.wait("!window.raceScene.getPlaybackState().playing", 10)
            browser.click("#scene-follow")
            checks["play_pause_follow"] = browser.js("({paused: !window.raceScene.getPlaybackState().playing, follow: window.raceScene.getCamera().follow})")
            browser.click("#scene-follow")
            browser.wait("!document.querySelector('#field-mc-run').disabled", 10)
            t = time.perf_counter()
            browser.click("[data-panel=trust]")
            browser.click("#field-mc-run")
            browser.pump(1.2)
            running = [browser.js("document.querySelector('#field-mc-run').textContent")]
            browser.wait("document.querySelector('#field-mc-result table') || document.querySelector('#field-mc-result .mc-error')", 180)
            checks["field_monte_carlo"] = {"seconds_in_browser": round(time.perf_counter() - t, 1), **browser.js("""(() => {
                const r = document.querySelector('#field-mc-result'), table = r.querySelector('table');
                return {error: r.querySelector('.mc-error')?.textContent || null, verdict: r.querySelector('.mc-verdict')?.textContent, events: r.querySelector('.mc-events')?.textContent,
                        rows: table ? table.tBodies[0].rows.length : 0, headers: table ? [...table.tHead.rows[0].cells].map(c => c.textContent) : [],
                        table_fits: table ? table.scrollWidth <= r.clientWidth + 1 : null}; })()""")}
            shown["全場比賽"] = screen_of(browser, "全場比賽")
            shots.append(browser.screenshot(OUT / "03_field_monte_carlo.png", "#field-mc"))

            browser.wait("!document.querySelector('#mc-run').disabled", 10)
            t = time.perf_counter()
            browser.click("[data-pane=single-mc]")
            browser.click("#mc-run")
            running.append(browser.js("document.querySelector('#mc-run').textContent"))
            browser.wait("document.querySelector('#mc-result table') || document.querySelector('#mc-result .mc-error')", 120)
            checks["single_car_monte_carlo"] = {"seconds_in_browser": round(time.perf_counter() - t, 1), **browser.js("""(() => {
                const r = document.querySelector('#mc-result'), table = r.querySelector('table');
                return {error: r.querySelector('.mc-error')?.textContent || null, verdict: r.querySelector('.mc-verdict')?.textContent,
                        rows: table ? table.tBodies[0].rows.length : 0, table_fits: table ? table.scrollWidth <= r.clientWidth + 1 : null}; })()""")}
            shown["只看我方"] = screen_of(browser, "只看我方")
            shots.append(browser.screenshot(OUT / "04_single_car_monte_carlo.png", "#single-mc"))
            checks["page_layout_after_results"] = browser.js(LAYOUT)
            browser.click("#records-open")
            browser.wait("document.querySelectorAll('.record').length === 4", 15)
            checks["test_records"] = {"running": running, **browser.js("""(() => { const box = document.querySelector('#records'), all = [...box.querySelectorAll('.record')];
              return {kinds: all.map(r => r.querySelector('.tag').textContent), text: all.map(r => r.innerText), signed: all.every(r => r.querySelector('small b').textContent === 'Tester' && /202\\d\\/\\d+\\/\\d+ \\d\\d:\\d\\d/.test(r.textContent)), timed: all.every(r => /用了 [\\d.]+ 秒/.test(r.textContent)),
                fits: box.getBoundingClientRect().bottom <= innerHeight && document.querySelector('#records-list').scrollWidth <= document.querySelector('#records-list').clientWidth + 1}; })()""")}
            shots.append(browser.screenshot(OUT / "07_test_records.png"))
            browser.click("#records-close")
            checks["restored_records"] = check_restore(browser, shown)
            browser.js("fetch('/api/me').then(r => r.status)")  # Tester is still here
            checks["one_at_a_time"] = check_one_at_a_time(url, account)
            checks["one_at_a_time"]["records_added"] = browser.js("fetch('/api/records').then(r => r.json()).then(r => r.records.filter(x => x.user === 'Second').length)")
            checks["side_panels"] = check_side_panels(browser)
            checks["stale_response"] = check_stale_response(browser)
            checks["whole_race_label"] = [check_whole_race_label(browser, session_id) for session_id in ("2025_bahrain_R", "2025_australia_R", "2026_saopaulo_R")]
            shots.append(browser.screenshot(OUT / "05_whole_race_label.png"))
            checks["page_layout_after_experimental"] = browser.js(LAYOUT)
            browser.click("#logout")
            browser.wait("location.pathname === '/login' && document.querySelector('#submit')", 15)
            browser.goto(url, "location.pathname === '/login' && document.querySelector('#submit')", 15)
            shots.append(browser.screenshot(OUT / "08_login.png"))
            checks["console_errors_live_page"] = list(browser.console_errors)

        trace = json.loads((ROOT / trace_path).read_text(encoding="utf-8"))
        recorded = {"model": trace.get("llm", {}).get("model", "unknown") if isinstance(trace.get("llm"), dict) else str(trace.get("llm")),
                    "trace": trace["trace"], "result": {k: v for k, v in trace.items() if k != "trace"}}
        context = trace["context"]
        with Browser() as browser:
            browser.init_script(REPLAY.replace("__RECORDED__", json.dumps(recorded, ensure_ascii=False)))
            browser.log_in(url, account, "document.querySelectorAll('#race option').length > 50", 60)
            browser.wait("document.querySelector('#chat-service').hidden", 15)
            browser.click("[data-panel=ask]")
            browser.set_value("#race", context["session_id"])
            browser.wait(f"[...document.querySelectorAll('#driver option')].some(o => o.value === '{context['driver']}')", 30)
            browser.pump(1.5)
            browser.set_value("#driver", context["driver"])
            browser.pump(1.5)
            browser.set_value("#lap-number", context["as_of_lap"])
            browser.wait(f"document.querySelector('#lap').value === '{context['as_of_lap']}'", 15)
            browser.pump(1.5)
            browser.set_value("#chat-input", trace["question"], event="input")
            browser.wait("!document.querySelector('#chat-send').disabled", 15)
            browser.click("#chat-send")
            browser.wait("document.querySelector('.chat-turn')", 30)
            browser.click(".chat-ref")
            browser.pump(0.5)
            checks["chat_replay"] = {"trace_file": trace_path, "model": recorded["model"], "architecture": trace["architecture"],
                                     "question": trace["question"], **browser.js("""(() => ({
                status: document.querySelector('.chat-turn .chat-status')?.textContent,
                answer: document.querySelector('.chat-turn .chat-answer')?.textContent,
                evidence_buttons: document.querySelectorAll('.chat-turn .chat-ref').length,
                evidence_panel_visible: !document.querySelector('#chat-evidence').hidden,
                empty_hint_left: !!document.querySelector('#chat-log .empty'),
                steps: document.querySelectorAll('#chat-steps li').length,
                meta: [...document.querySelectorAll('.chat-turn .chat-meta')].map(x => x.textContent)}))()"""),
                                     "layout": browser.js(LAYOUT)}
            shots.append(browser.screenshot(OUT / "06_chat_replayed_real_answer.png"))
            deadline = time.time() + 15
            while not browser.js("fetch('/api/records').then(r => r.json()).then(r => r.records.some(x => x.kind === 'AI 助理'))") and time.time() < deadline:
                browser.pump(0.5)
            checks["restored_records"].update(check_restore(browser, {"AI 助理": screen_of(browser, "AI 助理")}))
            checks["console_errors_replay_page"] = list(browser.console_errors)
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
        folder.cleanup()
    problems = []
    for name in ("page_layout_on_load", "page_layout_assistant", "page_layout_after_results", "page_layout_after_experimental"):
        if checks[name]["scrollWidth"] > checks[name]["innerWidth"] or checks[name]["scrollHeight"] > checks[name]["innerHeight"] or checks[name]["overflowing"]:
            problems.append(f"{name}: {checks[name]}")
    for name in ("field_monte_carlo", "single_car_monte_carlo"):
        if checks[name]["error"] or not checks[name]["rows"] or not checks[name]["table_fits"]:
            problems.append(f"{name}: {checks[name]}")
    if not checks["chat_without_key"]["send_disabled"] or checks["chat_without_key"]["choices"] or checks["chat_without_key"]["tools"] != ["model", "skill", "mcp"]:
        problems.append(f"chat without a key: {checks['chat_without_key']}")
    if not all(checks["short_answers"].values()) or "沒學過" not in checks["short_answers"]["score"]:
        problems.append(f"short answers: {checks['short_answers']}")
    before, after = checks["real_stops"]["before"], checks["real_stops"]["after"]
    if not (before["laps"] == after["laps"] == after["tyres"] > 0 and before["tyres"] == before["passed"] < before["laps"]):
        problems.append(f"real tyre changes: laps from the start, tyres after the reveal: {checks['real_stops']}")
    own = checks["own_plan"]
    compared = dict((row[0], row[1:]) for row in own["table"]).get("和當年比", [])
    if not (own["before"]["recorded"] and own["after"]["recorded"] and own["before"]["cars"] > 15 and own["before"]["simulated"] == [["你的模擬", True]]
            and own["after"]["simulated"] == [["你的模擬", True], ["系統模擬", True]] and own["after"]["shown"] == ["當年紀錄", "你的模擬", "系統模擬"]
            and "已扣掉" in own["after"]["panel"] and "的預測" in own["after"]["panel"] and own["fits"] and own["table"][0] == ["", "你的", "系統", "當年"]
            and all(gap in told or "秒" not in told for gap, told in zip(own["finish"], compared))):
        problems.append(f"own plan: {own}")
    if not checks["pick_message_hidden"]:
        problems.append("a message is shown after picking a race, driver or lap")
    records = checks["test_records"]
    if records["kinds"] != ["只看我方", "全場比賽", "對答案", "對答案"] or not records["fits"] or not records["timed"] or not records["signed"] or not all("秒" in text for text in records["running"]):
        problems.append(f"test records: {records}")
    refused = {k: v for k, v in checks["one_at_a_time"].items() if k.startswith("#")}
    if checks["one_at_a_time"]["records_added"] or not checks["one_at_a_time"]["records_hidden"] or not all("管理員正在測試" in x["message"] and x["can_retry"] for x in refused.values()):
        problems.append(f"second person: {checks['one_at_a_time']}")
    for kind, restored in checks["restored_records"].items():
        if not restored["same"] or not restored["visible"] or "已還原：Tester" not in restored["message"]:
            problems.append(f"record not restored: {kind}: {restored}")
    replay = checks["chat_replay"]
    if replay["empty_hint_left"]:
        problems.append("chat_replay: the 'no question yet' hint is still shown under the answer")
    if replay["status"] != "已回答" or not replay["evidence_buttons"] or not replay["evidence_panel_visible"] or replay["steps"] != len(recorded["trace"]):
        problems.append(f"chat_replay: {replay['status']} buttons={replay['evidence_buttons']} steps={replay['steps']}/{len(recorded['trace'])}")
    if checks["console_errors_live_page"] or checks["console_errors_replay_page"]:
        problems.append("browser console errors")
    if not checks["play_pause_follow"]["paused"] or not checks["play_pause_follow"]["follow"]:
        problems.append("play/pause/follow controls failed")
    for name, side in checks["side_panels"].items():
        if side["dragged"] != side["expected"] or side["restored"] != side["before"] or side["layout"]["scrollWidth"] > side["layout"]["innerWidth"] or side["layout"]["overflowing"]:
            problems.append(f"side panel {name}: {side}")
    stale = checks["stale_response"]
    if (not stale["source"]["response_ok"] or stale["source"]["response_session_id"] != stale["source"]["request"]["session_id"]
            or stale["after_delivery"]["race"] != stale["target_session_id"]
            or not stale["cleared_before_delivery"] or not stale["unchanged_after_delivery"]):
        problems.append("old Monte Carlo response replaced or changed the new race context")
    for race in checks["whole_race_label"]:
        if not "測試" in (race["label"] or "") or "未經驗證" in race["race_tag"] or race["mode"] == "experimental" and not race["detail"]:
            problems.append(f"whole-race label missing: {race}")
    report = {"passed": not problems, "problems": problems, "checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "browser": "headless Chromium (Edge/Chrome) via CDP, 1440x900, desktop only", "server": f"temporary uvicorn on {PORT}, no LLM_API_KEY",
              "screenshots": shots, "checks": checks, "elapsed_s": round(time.perf_counter() - started, 1),
              "limitation": "Chat replays a recorded real model run for layout only; no model call. The stale-result check delays delivery of a genuine Monte Carlo response only, so it tests UI invalidation rather than server speed."}
    (OUT / "ui_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("passed", "problems", "elapsed_s")}, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace")
    raise SystemExit(0 if main(parser.parse_args().trace)["passed"] else 1)
