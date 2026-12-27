"""Run with `python -m mcp_server.server`; stdout is reserved for MCP."""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import StrictBool, StrictInt, StrictStr, ValidationError

from agents.schemas import TOOL_DESCRIPTIONS, TOOL_SCHEMAS, Scenario, Stop
from agents.service import PitWallService


class StrictFastMCP(FastMCP):
    """Validate raw JSON before SDK convenience parsing can coerce/drop fields."""

    async def list_tools(self):
        tools = await super().list_tools()
        for tool in tools:
            if tool.name in TOOL_SCHEMAS:
                tool.inputSchema = TOOL_SCHEMAS[tool.name].model_json_schema()
                tool.description = TOOL_DESCRIPTIONS[tool.name]
        return tools

    async def call_tool(self, name: str, arguments: dict):
        if name in TOOL_SCHEMAS:
            try:
                TOOL_SCHEMAS[name].model_validate(arguments)
            except ValidationError as exc:
                raise ToolError(f"invalid_arguments: {exc}") from exc
        return await super().call_tool(name, arguments)


mcp = StrictFastMCP(
    "F1 PitWall CPU Prototype",
    instructions="F1 歷史賽事策略工具（2022–2026 本機正賽）。所有分析必須指定 session_id、driver、as_of_lap，只用決策截點以前的觀測（optimize_race_time／simulate_field 的 rival_policy=actual 是標明的賽後檢討）。list_races 的 supported 表示已驗證的乾地範圍，strategy_available 才是可否試算；雨戰、紅旗與 2026 為標示的實驗性外推。run_monte_carlo 以圈速模型誤差與進站損失抽樣比較單車方案；run_field_monte_carlo 再加上全場交通、隨機安全車／VSC 與對手退賽（2022–2024 年紀錄估計）。兩者的機率都是「方案 A 比 B 快」的模擬機率，不是勝率。short_term_outlook 只用當下資料回答三個短期問題並附盲測成績；blind_review 是賽後對答案；query_history 是跨場歷史統計，不需要指定車手與圈數。此伺服器只提供數值工具與資源，不含語言模型；Agent 由應用程式的 MCP Client 另行驅動。",
    log_level="WARNING",
)


@lru_cache(maxsize=1)
def service() -> PitWallService:
    return PitWallService()


@mcp.tool()
def list_races() -> dict:
    """List locally cached historical sessions, drivers and support status."""
    return service().call_tool("list_races", {})


@mcp.tool()
def get_race_state(session_id: StrictStr, driver: StrictStr, as_of_lap: StrictInt) -> dict:
    """Return the driver's observed state at the completed decision lap; no future rows."""
    return service().call_tool("get_race_state", locals())


@mcp.tool()
def get_stint_history(session_id: StrictStr, driver: StrictStr, as_of_lap: StrictInt) -> dict:
    """Return only stints and pit-in events observed through the completed decision lap."""
    return service().call_tool("get_stint_history", locals())


@mcp.tool()
def predict_lap_times(session_id: StrictStr, driver: StrictStr, as_of_lap: StrictInt, horizon: StrictInt = 10, compound: Literal["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"] | None = None, model: Literal["linear", "xgboost"] = "xgboost") -> dict:
    """Predict future normal laps from frozen current weather and recent pace, in seconds."""
    return service().call_tool("predict_lap_times", locals())


@mcp.tool()
def simulate_strategy(session_id: StrictStr, driver: StrictStr, as_of_lap: StrictInt, stops: list[Stop], model: Literal["linear", "xgboost"] = "xgboost", scenario: Scenario | None = None) -> dict:
    """Simulate a legal strategy; a stop is at END of lap, with as_of_lap meaning pit now."""
    args = dict(locals())
    args["stops"] = [stop.model_dump() for stop in stops]
    args["scenario"] = scenario.model_dump() if scenario else None
    return service().call_tool("simulate_strategy", args)


@mcp.tool()
def compare_strategies(session_id: StrictStr, driver: StrictStr, as_of_lap: StrictInt, model: Literal["linear", "xgboost"] = "xgboost", scenario: Scenario | None = None, search_window: StrictInt = 15, max_stops: StrictInt = 2) -> dict:
    """Enumerate and rank legal candidates; report top three and uncertainty warnings."""
    args = dict(locals())
    args["scenario"] = scenario.model_dump() if scenario else None
    return service().call_tool("compare_strategies", args)


@mcp.tool()
def run_monte_carlo(session_id: StrictStr, driver: StrictStr, as_of_lap: StrictInt, model: Literal["linear", "xgboost"] = "xgboost", scenario: Scenario | None = None, search_window: StrictInt = 15, max_stops: StrictInt = 2, samples: StrictInt = 1000, seed: StrictInt = 20261112, candidates: StrictInt = 5) -> dict:
    """Residual-bootstrap comparison of the leading single-car plans: P5-P95 remaining time and the simulated probability that one plan is faster than another."""
    args = dict(locals())
    args["scenario"] = scenario.model_dump() if scenario else None
    return service().call_tool("run_monte_carlo", args)


@mcp.tool()
def render_scenario(session_id: StrictStr, driver: StrictStr, as_of_lap: StrictInt, stops: list[Stop] | None = None, model: Literal["linear", "xgboost"] = "xgboost", scenario: Scenario | None = None) -> dict:
    """Return lap-based observed history up to cutoff and optional labelled counterfactual."""
    args = dict(locals())
    args["stops"] = [stop.model_dump() for stop in stops] if stops is not None else None
    args["scenario"] = scenario.model_dump() if scenario else None
    return service().call_tool("render_scenario", args)


@mcp.tool()
def optimize_race_time(session_id: StrictStr, driver: StrictStr, as_of_lap: StrictInt, rival_policy: Literal["model_best", "actual"] = "model_best", scenario: Scenario | None = None, model: Literal["linear", "xgboost"] = "xgboost") -> dict:
    """Search pit laps/tyres for our shortest expected finish time, including time lost behind other cars (whole-field simulation). model_best rivals use only pre-cutoff data; actual is a labelled hindsight review."""
    args = dict(locals())
    args["scenario"] = scenario.model_dump() if scenario else None
    return service().call_tool("optimize_race_time", args)


@mcp.tool()
def simulate_field(session_id: StrictStr, driver: StrictStr, as_of_lap: StrictInt, stops: list[Stop], rival_policy: Literal["model_best", "actual"] = "model_best", scenario: Scenario | None = None, model: Literal["linear", "xgboost"] = "xgboost") -> dict:
    """Our finish time (traffic included) and a whole-field replay for one chosen plan; stop = END of lap."""
    args = dict(locals())
    args["stops"] = [stop.model_dump() for stop in stops]
    args["scenario"] = scenario.model_dump() if scenario else None
    return service().call_tool("simulate_field", args)


@mcp.tool()
def run_field_monte_carlo(session_id: StrictStr, driver: StrictStr, as_of_lap: StrictInt, scenario: Scenario | None = None, model: Literal["linear", "xgboost"] = "xgboost", samples: StrictInt = 1000, seed: StrictInt = 20261112, candidates: StrictInt = 5, random_events: StrictBool = True) -> dict:
    """Whole-field Monte Carlo of the leading traffic-aware plans: lap-time error, pit-time variation and random SC/VSC/retirements; simulated probability that one plan is faster than another (not a win probability)."""
    args = dict(locals())
    args["scenario"] = scenario.model_dump() if scenario else None
    return service().call_tool("run_field_monte_carlo", args)


@mcp.tool()
def short_term_outlook(session_id: StrictStr, driver: StrictStr, as_of_lap: StrictInt) -> dict:
    """Where would we rejoin, will the neighbours stop within 5 laps, can stopping first gain the place; with blind-test scores."""
    return service().call_tool("short_term_outlook", locals())


@mcp.tool()
def blind_review(session_id: StrictStr, driver: StrictStr, as_of_lap: StrictInt, include_strategy: StrictBool = False, include_events: StrictBool = False, own_stops: list[Stop] | None = None) -> dict:
    """Hindsight only: the short-term answers next to what really happened, optionally with the real strategy and the race's events."""
    args = dict(locals())
    args["own_stops"] = [stop.model_dump() for stop in own_stops] if own_stops is not None else None
    return service().call_tool("blind_review", args)


@mcp.tool()
def query_history(subject: StrictStr, measure: StrictStr, group_by: StrictStr = "none", seasons: list[StrictInt] = [], tracks: list[StrictStr] = [],
                  drivers: list[StrictStr] = [], teams: list[StrictStr] = [], compounds: list[StrictStr] = [], flags: list[StrictStr] = [],
                  weather: StrictStr = "any", nth: StrictInt | None = None, finish_within: StrictInt | None = None, lap_from: StrictInt | None = None,
                  lap_to: StrictInt | None = None, order: StrictStr = "desc", limit: StrictInt = 5, min_cases: StrictInt = 3) -> dict:
    """Cross-race statistics from a fixed menu; anything outside the menu is refused."""
    return service().call_tool("query_history", locals())


@mcp.resource("pitwall://races")
def available_races() -> str:
    """Cached sessions and support status, with no future timing rows."""
    return json.dumps(service().call_tool("list_races", {}), ensure_ascii=False)


@mcp.resource("pitwall://model-evaluation")
def model_evaluation() -> str:
    """Frozen model metadata and completed CPU experiment summaries."""
    return json.dumps(service()._model_metadata(), ensure_ascii=False)


@mcp.resource("pitwall://rules")
def rules() -> str:
    """Versioned rule configuration and explicitly assumed track parameters."""
    root = service().root / "configs"
    records = {}
    for path in sorted(root.glob("*.json")):
        if "rule" in path.name:
            records[path.name] = json.loads(path.read_text(encoding="utf-8"))
    return json.dumps({"rules": records, "scope": "Historical supported dry races only; inventory and special rules are not inferred."}, ensure_ascii=False)


@mcp.resource("pitwall://skills")
def skill_catalog() -> str:
    """Workflow descriptions. Skill bodies load only for selected workflow."""
    return json.dumps(service().skill_catalog(), ensure_ascii=False)


@mcp.prompt()
def race_engineer_briefing(session_id: str, driver: str, as_of_lap: str) -> str:
    """Evidence-first briefing template for an external MCP client."""
    return f"使用繁體中文分析 {session_id} / {driver}，決策時點是已完成第 {as_of_lap} 圈。先查 get_race_state 與 get_stint_history，再比較合法策略。只引述工具回傳欄位，附 trace_id、plan_id、欄位與秒數單位；說明天氣與進站損失假設、誤差及是否足以排序。不得讀取未來圈速；Monte Carlo 的機率只能稱為方案比較的模擬機率，不是勝率。此伺服器不包含 LLM；你所用客戶端必須另行評估工具調用能力。"


if __name__ == "__main__":
    # Import numerical extension modules before stdio starts worker threads.
    # On this Windows/Python build a first NumPy import inside a live stdio
    # callback blocked at native module creation; startup eager import avoids it.
    instance = service()
    try:
        instance.models._load()
    except (ValueError, FileNotFoundError):
        # Discovery and data queries remain available before model training.
        pass
    mcp.run(transport="stdio")
