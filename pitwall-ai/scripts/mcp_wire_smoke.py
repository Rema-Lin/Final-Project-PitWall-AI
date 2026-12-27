"""Bounded synchronous stdio JSON-RPC client for Windows transport verification.

The server is the official MCP SDK. The client deliberately uses ordinary
subprocess pipes so the check does not depend on Windows asyncio pipe support.
No LLM or external service is involved.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class WireClient:
    def __enter__(self):
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        self.process = subprocess.Popen([sys.executable, "-m", "mcp_server.server"], cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
        self.messages = queue.Queue()
        self.errors = []
        self.next_id = 0

        def read():
            for line in self.process.stdout:
                try:
                    self.messages.put(json.loads(line))
                except json.JSONDecodeError:
                    self.messages.put({"invalid_protocol_line": line})
            self.messages.put({"eof": True})

        def errors():
            for line in self.process.stderr:
                self.errors.append(line)

        threading.Thread(target=read, daemon=True).start()
        threading.Thread(target=errors, daemon=True).start()
        return self

    def send(self, message):
        self.process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

    def request(self, method, params=None):
        self.next_id += 1
        request_id = self.next_id
        message = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            message["params"] = params
        self.send(message)
        deadline = time.monotonic() + 30
        while True:
            try:
                response = self.messages.get(timeout=max(0.01, deadline - time.monotonic()))
            except queue.Empty as exc:
                raise TimeoutError(f"MCP method {method} timed out: {''.join(self.errors)}") from exc
            if response.get("eof") or "invalid_protocol_line" in response:
                raise RuntimeError(f"Invalid/closed stdio protocol: {response}; {''.join(self.errors)}")
            if response.get("id") == request_id:
                if "error" in response:
                    raise RuntimeError(response["error"])
                return response["result"]

    def call(self, name, arguments):
        response = self.request("tools/call", {"name": name, "arguments": arguments})
        if response.get("isError"):
            raise AssertionError(response)
        result = response.get("structuredContent")
        if result is None:
            result = json.loads(next(item["text"] for item in response["content"] if item["type"] == "text"))
        return result.get("result", result)

    def __exit__(self, *args):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=5)


def main(target: Path | None = None):
    started = time.perf_counter()
    with WireClient() as client:
        initialized = client.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "pitwall-bounded-wire-client", "version": "0.1"}})
        client.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        tools = client.request("tools/list")["tools"]
        names = sorted(tool["name"] for tool in tools)
        expected = sorted(["short_term_outlook", "blind_review", "query_history", "list_races", "get_race_state", "get_stint_history", "predict_lap_times", "simulate_strategy", "compare_strategies", "run_monte_carlo", "render_scenario", "optimize_race_time", "simulate_field", "run_field_monte_carlo"])
        assert names == expected, names
        assert all(tool["inputSchema"].get("additionalProperties") is False for tool in tools)
        resources = client.request("resources/list")["resources"]
        client.request("resources/read", {"uri": "pitwall://skills"})
        prompts = client.request("prompts/list")["prompts"]
        client.request("prompts/get", {"name": "race_engineer_briefing", "arguments": {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": "20"}})
        races = client.call("list_races", {})
        assert races["ok"], races
        supported = [r for r in races["data"]["races"] if r.get("supported")]
        race = next((r for r in supported if int(r["season"]) == 2025), supported[0])
        driver = "VER" if "VER" in race["drivers"] else race["drivers"][0]
        context = {"session_id": race["session_id"], "driver": driver, "as_of_lap": 20}
        state = client.call("get_race_state", context)
        assert state["ok"], state
        history = client.call("get_stint_history", context)
        assert history["ok"] and all(s["last_observed_lap"] <= 20 for s in history["data"]["stints"]), history
        prediction = client.call("predict_lap_times", {**context, "horizon": 5})
        assert prediction["ok"], prediction
        comparison = client.call("compare_strategies", {**context, "search_window": 3, "max_stops": 2})
        assert comparison["ok"], comparison
        stops = comparison["data"]["top_strategies"][0]["stops"]
        simulation = client.call("simulate_strategy", {**context, "stops": stops})
        assert simulation["ok"], simulation
        rendering = client.call("render_scenario", {**context, "stops": stops})
        assert rendering["ok"], rendering
        field = client.call("optimize_race_time", context)
        assert field["ok"] and field["data"]["mode"] == "decision_time", field.get("error")
        field_stops = field["data"]["recommended"]["stops"]
        replay = client.call("simulate_field", {**context, "stops": field_stops})
        assert replay["ok"] and replay["data"]["selected"]["race_time_from_cutoff_s"] == field["data"]["recommended"]["race_time_from_cutoff_s"], replay.get("error")
        mc = client.call("run_monte_carlo", {**context, "samples": 500})
        assert mc["ok"] and mc["data"]["samples"] == 500 and len(mc["data"]["candidates"]) >= 2, mc.get("error")
        assert all(0 <= c["probability_fastest_among_candidates"] <= 1 for c in mc["data"]["candidates"]), mc["data"]["candidates"]
        field_mc = client.call("run_field_monte_carlo", {**context, "samples": 200})
        assert field_mc["ok"] and field_mc["data"]["samples"] == 200 and field_mc["data"]["mode"] == "decision_time", field_mc.get("error")
        assert sum(c["probability_fastest_among_candidates"] for c in field_mc["data"]["candidates"]) > 0.999, field_mc["data"]["candidates"]
        outlook = client.call("short_term_outlook", context)
        assert outlook["ok"] and outlook["data"]["rejoin"]["available"], outlook.get("error")
        review = client.call("blind_review", {**context, "include_events": True})
        assert review["ok"] and review["data"]["timeline"]["events"], review.get("error")
        wins = client.call("query_history", {"subject": "race_results", "measure": "wins", "group_by": "driver", "seasons": [2025], "limit": 40})
        assert wins["ok"] and sum(r["value"] for r in wins["data"]["rows"]) == 24, wins.get("error")
        assert not client.call("query_history", {"subject": "race_results", "measure": "longest_laps"})["ok"]
        future = client.call("get_race_state", {**context, "as_of_lap": 100})
        assert not future["ok"], future
        invalid = client.request("tools/call", {"name": "get_race_state", "arguments": {**context, "as_of_lap": "20"}})
        assert invalid.get("isError") is True, invalid
        report = {"passed": True, "client": "custom_bounded_synchronous_jsonrpc_stdio", "server": initialized["serverInfo"], "mcp_version": version("mcp"), "tools": names, "tool_count": len(names), "resources": [r["uri"] for r in resources], "prompts": [p["name"] for p in prompts], "real_context": context, "checks": ["initialize", "list_14_tools_strict_schemas", "list_resources", "read_resource", "list_prompts", "get_prompt", "call_all_14_tools", "field_optimize_matches_field_replay", "future_cutoff_rejected", "monte_carlo_candidates_and_probabilities", "field_monte_carlo_with_traffic_and_random_incidents", "raw_string_lap_rejected"], "elapsed_s": round(time.perf_counter() - started, 3), "limitation": "Custom synchronous stdio client against the official SDK server; MCP Inspector UI and LLM tools not evaluated."}
    target = target or ROOT / "reports" / "tools_mcp_wire_smoke.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
