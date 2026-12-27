"""Minimal headless-browser driver over the Chrome DevTools Protocol (CDP).

Uses the locally installed Microsoft Edge or Google Chrome and the `websockets` package that
already ships with the API server; nothing is downloaded. Desktop viewport only (1440 x 900).
Used by scripts.ui_check and scripts.inspector_check for screenshots and layout checks.
"""
from __future__ import annotations

import base64
import json
import os
import secrets
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from websockets.sync.client import connect

CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]


def test_account(folder: str) -> dict:
    """Environment for a temporary server: its own account and its own record file, never the real ones."""
    return {"PITWALL_ACCOUNTS": "Tester,Second", "PITWALL_ADMIN": "Tester", "PITWALL_PASSWORD": secrets.token_urlsafe(12), "PITWALL_DB": str(Path(folder) / "records.sqlite")}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def find_browser() -> str:
    for path in [os.environ.get("PITWALL_BROWSER", ""), *CANDIDATES]:
        if path and Path(path).exists():
            return path
    raise FileNotFoundError("No Edge/Chrome found; set PITWALL_BROWSER to a Chromium browser executable")


class Browser:
    def __init__(self, width: int = 1440, height: int = 900):
        self.width, self.height = width, height
        self.profile = tempfile.mkdtemp(prefix="pitwall-cdp-")
        self.port = free_port()
        self.process = subprocess.Popen([find_browser(), "--headless=new", f"--remote-debugging-port={self.port}",
                                         f"--user-data-dir={self.profile}", f"--window-size={width},{height}",
                                         "--no-first-run", "--no-default-browser-check", "--disable-extensions",
                                         "--hide-scrollbars", "--lang=zh-TW",
                                         *os.environ.get("PITWALL_BROWSER_ARGS", "").split(), "about:blank"],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 20
        while True:
            try:
                targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/list", timeout=2).read())
                page = next(t for t in targets if t.get("type") == "page")
                break
            except Exception:
                if time.time() > deadline:
                    raise RuntimeError("browser did not start")
                time.sleep(0.3)
        self.ws = connect(page["webSocketDebuggerUrl"], max_size=None, open_timeout=10)
        self._id = 0
        self.events: list[dict] = []
        self.console_errors: list[str] = []
        for method in ("Page.enable", "Runtime.enable", "Log.enable"):
            self.send(method)
        self.send("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=False)

    # ------------------------------------------------------------------ protocol
    def _record(self, message: dict) -> None:
        method = message.get("method")
        params = message.get("params", {})
        if method == "Runtime.exceptionThrown":
            details = params.get("exceptionDetails", {})
            self.console_errors.append(details.get("exception", {}).get("description") or details.get("text", "exception"))
        elif method == "Runtime.consoleAPICalled" and params.get("type") == "error":
            self.console_errors.append(" ".join(str(a.get("value", a.get("description", ""))) for a in params.get("args", [])))
        elif method == "Log.entryAdded" and params.get("entry", {}).get("level") == "error":
            entry = params["entry"]
            self.console_errors.append(f"{entry.get('source')}: {entry.get('text')} {entry.get('url', '')}".strip())
        self.events.append(message)
        del self.events[:-200]

    def send(self, method: str, timeout: float = 60, **params) -> dict:
        self._id += 1
        mine = self._id
        self.ws.send(json.dumps({"id": mine, "method": method, "params": params}))
        deadline = time.time() + timeout
        while True:
            message = json.loads(self.ws.recv(timeout=max(0.1, deadline - time.time())))
            if message.get("id") == mine:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message.get("result", {})
            self._record(message)

    def pump(self, seconds: float = 0.2) -> None:
        end = time.time() + seconds
        while time.time() < end:
            try:
                self._record(json.loads(self.ws.recv(timeout=max(0.05, end - time.time()))))
            except TimeoutError:
                return

    # ------------------------------------------------------------------ page helpers
    def init_script(self, source: str) -> None:
        self.send("Page.addScriptToEvaluateOnNewDocument", source=source)

    def goto(self, url: str, wait_js: str = "document.readyState === 'complete'", timeout: float = 30) -> None:
        self.send("Page.navigate", url=url)
        self.wait(wait_js, timeout)

    def log_in(self, url: str, account: dict, wait_js: str, timeout: float = 60, name: str = "Tester") -> None:
        """Through the real login page, which the site shows first."""
        self.goto(url, "location.pathname === '/login' && document.readyState === 'complete'", timeout)
        self.set_value("#name", name)
        self.set_value("#password", account["PITWALL_PASSWORD"])
        self.click("#submit")
        self.wait(wait_js, timeout)

    def js(self, expression: str, timeout: float = 60):
        result = self.send("Runtime.evaluate", timeout=timeout, expression=expression, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in result:
            raise RuntimeError(f"JS error in {expression[:80]!r}: {result['exceptionDetails'].get('exception', {}).get('description')}")
        return result.get("result", {}).get("value")

    def wait(self, expression: str, timeout: float = 30, interval: float = 0.25):
        deadline = time.time() + timeout
        while True:
            try:
                value = self.js(f"(() => {{ try {{ return !!({expression}); }} catch (e) {{ return false; }} }})()")
            except RuntimeError:
                value = False
            if value:
                return value
            if time.time() > deadline:
                raise TimeoutError(f"timed out waiting for: {expression}")
            self.pump(interval)

    def click(self, selector: str) -> None:
        if not self.js(f"(() => {{ const el = document.querySelector({json.dumps(selector)}); if (!el) return false; el.scrollIntoView({{block: 'center'}}); el.click(); return true; }})()"):
            raise RuntimeError(f"no element to click: {selector}")

    def set_value(self, selector: str, value, event: str = "change") -> None:
        """Set an input/select value the way a person would, including React-controlled inputs."""
        script = f"""(() => {{
          const el = document.querySelector({json.dumps(selector)}); if (!el) return false;
          const proto = el.tagName === 'SELECT' ? HTMLSelectElement.prototype : el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
          Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, {json.dumps(str(value))});
          el.dispatchEvent(new Event('input', {{bubbles: true}})); el.dispatchEvent(new Event({json.dumps(event)}, {{bubbles: true}}));
          return true; }})()"""
        if not self.js(script):
            raise RuntimeError(f"no element to fill: {selector}")

    def screenshot(self, path: Path, selector: str | None = None, pad: int = 8) -> dict:
        path.parent.mkdir(parents=True, exist_ok=True)
        params = {"format": "png", "captureBeyondViewport": True}
        box = None
        if selector:
            box = self.js(f"""(() => {{ const el = document.querySelector({json.dumps(selector)}); if (!el) return null;
              el.scrollIntoView({{block: 'start'}}); const r = el.getBoundingClientRect();
              return {{x: r.left + scrollX, y: r.top + scrollY, width: r.width, height: r.height}}; }})()""")
            if not box:
                raise RuntimeError(f"no element to capture: {selector}")
            params["clip"] = {"x": max(0, box["x"] - pad), "y": max(0, box["y"] - pad),
                              "width": min(self.width, box["width"] + 2 * pad), "height": box["height"] + 2 * pad, "scale": 1}
        data = self.send("Page.captureScreenshot", **params)["data"]
        path.write_bytes(base64.b64decode(data))
        return {"file": path.name, "selector": selector, "box": box}

    def close(self) -> None:
        try:
            try:
                self.send("Browser.close", timeout=5)
            except Exception:
                pass
            self.ws.close()
        except Exception:
            pass
        finally:
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            # Chromium leaves renderer/GPU/utility children behind if only the parent is stopped.
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(self.process.pid), "/T", "/F"], capture_output=True)
            elif self.process.poll() is None:
                self.process.kill()
            time.sleep(0.5)
            shutil.rmtree(self.profile, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
