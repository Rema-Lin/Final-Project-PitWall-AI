"""Evidence-bearing CPU tool service and bounded deterministic workflow.

The role names are workflow labels. This module does not invoke a language
model and cannot measure the proposal's LLM/Skills/Multi-Agent research claims.
"""
from __future__ import annotations

import copy
from contextlib import nullcontext
import hashlib
import json
import math
import os
import re
import time
from functools import wraps
from threading import RLock
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agents.schemas import TOOL_SCHEMAS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MONTE_CARLO_QUEUE = RLock()


def _initialization_locked(method):
    @wraps(method)
    def locked(self):
        with self._init_lock:
            return method(self)
    return locked
# Whole-race answers of any season carry the same blind-test result; get_race_state announces it to the page.
WHOLE_RACE_TOOLS = {"get_race_state", "simulate_strategy", "compare_strategies", "run_monte_carlo", "render_scenario", "optimize_race_time", "simulate_field",
                    "run_field_monte_carlo"}
UNITS = {"time": "s", "lap": "completed_laps", "temperature": "degC", "delta_s": "s", "remaining_time_s": "s"}
SKILLS = {
    "pit-window-analysis": "查詢決策圈狀態，列舉合法進站策略並核對證據。",
    "safety-car-response": "比較使用者明確指定的 SC/VSC 固定情境。",
    "counterfactual-replay": "固定決策截點後模擬替代策略；不讀取未來天氣。",
    "post-race-review": "以歷史決策截點檢視方案；完整賽後真值僅供事後評分。",
    "race-time-optimization": "依目前賽況（含前後車交通）搜尋讓我方預期完賽時間最短的進站圈與輪胎。",
    "lap-time-forecast": "預測接下來幾圈的單圈時間；沿用目前的胎或換上指定的新胎。",
}


def _season(session_id: str) -> int:
    return int(session_id[:4]) if session_id[:4].isdigit() else 0


def json_safe(value: Any) -> Any:
    """Normalize NumPy/Pandas scalars and prohibit NaN in API JSON."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        return json_safe(value.item())
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


class EvidenceError(ValueError):
    pass


def validate_evidence(refs: list[dict], outputs: dict[str, dict], context: dict) -> None:
    """Validate provenance, field, plan, units and value, not a loose number match."""
    for ref in refs:
        for key in ("session_id", "driver", "as_of_lap"):
            if ref.get(key) != context.get(key):
                raise EvidenceError(f"Evidence {key} does not match requested analysis")
        output = outputs.get(ref.get("trace_id"))
        if not output or not output.get("ok"):
            raise EvidenceError("Evidence source is missing or unsuccessful")
        if output.get("data_cutoff_lap") != context["as_of_lap"]:
            raise EvidenceError("Evidence cutoff does not match decision lap")
        source_data = output["data"]
        if any(source_data.get(key) != context[key] for key in ("session_id", "driver")):
            raise EvidenceError("Evidence source context does not match requested analysis")
        if source_data.get("data_cutoff_lap") != context["as_of_lap"]:
            raise EvidenceError("Evidence source payload cutoff does not match")
        current: Any = output["data"]
        try:
            for part in ref["field"].split("."):
                current = current[int(part)] if isinstance(current, list) else current[part]
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise EvidenceError("Evidence field cannot be resolved") from exc
        if ref.get("unit") != "s" or not ref["field"].endswith(("remaining_time_s", "delta_s")):
            raise EvidenceError("Evidence field/unit mismatch")
        if isinstance(current, bool) or not isinstance(current, (int, float)):
            raise EvidenceError("Evidence is not a numerical time")
        if isinstance(ref.get("value"), bool) or not isinstance(ref.get("value"), (int, float)) or not math.isfinite(float(ref["value"])):
            raise EvidenceError("Evidence claim is not a finite numerical time")
        if not math.isclose(float(current), float(ref["value"]), abs_tol=0.000001, rel_tol=0):
            raise EvidenceError("Evidence value mismatch")
        plan_path = ref["field"].rsplit(".", 1)[0]
        plan: Any = output["data"]
        for part in plan_path.split("."):
            plan = plan[int(part)] if isinstance(plan, list) else plan[part]
        if plan.get("plan_id") != ref.get("plan_id"):
            raise EvidenceError("Evidence strategy does not match")


class PitWallService:
    def __init__(self, root: str | Path | None = None, *, store=None, engine=None, models=None):
        self.root = Path(root) if root else PROJECT_ROOT
        if store is None:
            from data_pipeline.store import RaceStore
            store = RaceStore(self.root)
        if models is None and engine is None:
            from ml.models import PaceModels
            models = PaceModels(self.root)
        if engine is None:
            from simulator.site_limits import SiteEngine
            engine = SiteEngine(store=store, models=models)
        self.store, self.engine, self.models = store, engine, models
        self._init_lock = RLock()
        self.trace_dir = Path(os.environ.get("PITWALL_TRACE_DIR", self.root / "reports" / "traces"))
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self._trace_writes = 0

    @property
    @_initialization_locked
    def field(self):
        """Multi-car simulator sharing this service's engine; built on first use."""
        if getattr(self, "_field", None) is None:
            from simulator.field import FieldSimulator
            from simulator.site_limits import SiteEngine, SiteFieldEngine
            self._field = FieldSimulator(engine=SiteFieldEngine(self.engine) if isinstance(self.engine, SiteEngine) else self.engine)
        return self._field

    @property
    @_initialization_locked
    def monte_carlo(self):
        """Residual-bootstrap strategy comparison sharing this service's engine; built on first use."""
        if getattr(self, "_monte_carlo", None) is None:
            from simulator.montecarlo import MonteCarlo
            self._monte_carlo = MonteCarlo(self.engine, self.root)
        return self._monte_carlo

    @property
    @_initialization_locked
    def field_monte_carlo(self):
        """Whole-field Monte Carlo (traffic, random incidents) sharing this service's field simulator."""
        if getattr(self, "_field_monte_carlo", None) is None:
            from simulator.field_montecarlo import FieldMonteCarlo
            self._field_monte_carlo = FieldMonteCarlo(self.field, self.root)
        return self._field_monte_carlo

    @property
    @_initialization_locked
    def short_term(self):
        """The three short questions, decision-time data only."""
        if getattr(self, "_short_term", None) is None:
            from simulator.short_term import ShortTerm
            self._short_term = ShortTerm(self.store, self.root)
        return self._short_term

    @property
    @_initialization_locked
    def blind_review(self):
        """HINDSIGHT ONLY: the same answers next to what really happened."""
        if getattr(self, "_blind_review", None) is None:
            from simulator.blind_review import BlindReview
            self._blind_review = BlindReview(self.short_term, self.field)
        return self._blind_review

    def _outlook(self, params: dict) -> dict:
        from data_pipeline.reliability import confidence, observed_frequency, reliability
        data, season = self.short_term.outlook(**params), _season(params["session_id"])
        rejoin, assumed = data["rejoin"], data["pit_loss_source"] == "assumed_23_s"
        if rejoin["available"]:
            rejoin["confidence"] = confidence(rejoin["low"], rejoin["high"], assumed_pit_loss=assumed)
        data["reliability"] = {"rejoin": reliability("rejoin", season, assumed_pit_loss=assumed),
                               "rival_pit": reliability("rival_pit", season), "undercut": reliability("undercut", season)}
        for side in ("ahead", "behind"):
            car = data["rival_stops"].get(side)
            if car:
                car["observed_frequency"] = observed_frequency(car.get("probability"), season)
        return data

    def _model_metadata(self) -> dict:
        try:
            return self.models.metadata() if self.models is not None else {}
        except (FileNotFoundError, ValueError):
            return {}

    def call_tool(self, name: str, arguments: dict) -> dict:
        trace_id = uuid.uuid4().hex
        started = time.perf_counter()
        envelope = {
            "ok": False, "tool": name, "trace_id": trace_id,
            "data_cutoff_lap": arguments.get("as_of_lap") if isinstance(arguments, dict) else None,
            "model_version": self._model_metadata().get("version", "unavailable"),
            "rules_version": "not_applicable", "scenario_id": "green-fixed",
            "units": copy.deepcopy(UNITS), "assumptions": [], "error": None, "data": None,
        }
        try:
            if name not in TOOL_SCHEMAS:
                raise LookupError("Unknown tool")
            parsed = TOOL_SCHEMAS[name].model_validate(arguments)
            params = parsed.model_dump()
            scenario = params.get("scenario")
            if scenario is not None:
                if scenario["end_lap"] < scenario["start_lap"]:
                    raise ValueError("Scenario end_lap must be at or after start_lap")
                if scenario["start_lap"] <= params["as_of_lap"]:
                    raise ValueError("Scenario must start after the completed decision lap")
                envelope["scenario_id"] = hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest()[:12]
            with MONTE_CARLO_QUEUE if name in {"run_monte_carlo", "run_field_monte_carlo"} else nullcontext():
                data = self._dispatch(name, params)
            if name in WHOLE_RACE_TOOLS and isinstance(data, dict):
                from data_pipeline.reliability import reliability
                data = {**data, "strategy_reliability": reliability("race_order", _season(params["session_id"]))}
            envelope["ok"] = True
            envelope["data"] = json_safe(data)
            if isinstance(data, dict):
                for key in ("rules_version", "model_version", "scenario_id", "assumptions", "data_cutoff_time_s", "decision_context"):
                    if key in data:
                        envelope[key] = json_safe(data[key])
        except ValidationError as exc:
            envelope["error"] = {"code": "invalid_arguments", "message": str(exc)}
        except LookupError as exc:
            envelope["error"] = {"code": "unknown_tool", "message": str(exc)}
        except FileNotFoundError as exc:
            envelope["error"] = {"code": "data_or_model_unavailable", "message": str(exc)}
        except (ValueError, TypeError) as exc:
            code = "data_or_model_unavailable" if str(exc).startswith("model_unavailable:") else "invalid_state_or_strategy"
            envelope["error"] = {"code": code, "message": str(exc)}
        except Exception as exc:
            # Expected service failures are a recoverable, structured API result.
            envelope["error"] = {"code": "tool_failure", "message": f"{type(exc).__name__}: {exc}"}
        envelope["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return json_safe(envelope)

    def _dispatch(self, name: str, params: dict) -> Any:
        if name == "list_races":
            return {"races": self.store.list_races(), "runner_mode": "deterministic_cpu_no_llm"}
        if name == "get_race_state":
            return self.store.state(**params)
        if name == "get_stint_history":
            state = self.store.state(**params)
            frame = self.store.laps(params["session_id"])
            frame = frame.loc[(frame["driver"] == params["driver"]) & (frame["lap"] <= params["as_of_lap"])]
            stints = []
            for stint, group in frame.groupby("stint", sort=True):
                group = group.sort_values("lap")
                stints.append({"stint": int(stint), "compound": group.iloc[-1]["compound"], "first_lap": int(group["lap"].min()), "last_observed_lap": int(group["lap"].max()), "observed_laps": len(group), "pit_in_laps": group.loc[group["pit_in"] == True, "lap"].astype(int).tolist()})
            return {"session_id": params["session_id"], "driver": params["driver"], "data_cutoff_lap": params["as_of_lap"], "stints": stints, "source": state.get("source")}
        if name in ("predict_lap_times", "simulate_strategy", "compare_strategies"):
            return getattr(self.engine, name)(**params)
        if name == "optimize_race_time":
            return self.field.optimize_time(**params)
        if name == "run_monte_carlo":
            return self.monte_carlo.run(**params)
        if name == "run_field_monte_carlo":
            return self.field_monte_carlo.run(**params)
        if name == "simulate_field":
            return self.field.simulate_field(**params)
        if name == "short_term_outlook":
            return self._outlook(params)
        if name == "blind_review":
            events = params.pop("include_events")
            data = self.blind_review.review(**params)
            if events:
                from data_pipeline.race_story import race_story
                data["timeline"] = race_story(self.store, params["session_id"], params["driver"])
            return data
        if name == "query_history":
            from data_pipeline.history_query import run
            return run(self.root, params)
        if name == "render_scenario":
            state = self.store.state(params["session_id"], params["driver"], params["as_of_lap"])
            frame = self.store.laps(params["session_id"])
            observed = frame.loc[(frame["driver"] == params["driver"]) & (frame["lap"] <= params["as_of_lap"])].sort_values("lap")
            columns = [c for c in ("lap", "lap_time_s", "compound", "tyre_age", "stint", "position", "pit_in", "pit_out", "track_status") if c in observed.columns]
            historical = observed[columns].where(observed[columns].notna(), None).to_dict("records")
            result = {"session_id": params["session_id"], "driver": params["driver"], "data_cutoff_lap": params["as_of_lap"], "historical": historical, "historical_label": "observed_history_to_cutoff", "simulation": None, "simulation_label": "counterfactual_progress_not_gps", "source": state.get("source")}
            if params["stops"] is not None:
                from simulator.replay import strategy_timeline
                args = {k: v for k, v in params.items() if k != "stops"}
                result["simulation"] = self.engine.simulate_strategy(**args, stops=params["stops"])
                result["baseline"] = self.engine.baseline_strategy(**args)
                selected = strategy_timeline(result["simulation"], state)
                baseline = strategy_timeline(result["baseline"], state) if result["baseline"].get("predictions") else []
                result.update({
                    "timeline": {"selected": selected, "baseline": baseline},
                    "pit_events": {"selected": [s for s in selected if s["kind"] == "pit"], "baseline": [s for s in baseline if s["kind"] == "pit"]},
                    "duration_s": max((segments[-1]["end_time_s"] for segments in (selected, baseline) if segments), default=0),
                    "initial_state": state, "total_laps": state["total_laps"],
                    "scenario": result["simulation"].get("scenario"),
                    "model_version": result["simulation"]["model_version"],
                    "rules_version": result["simulation"]["rules_version"],
                    "scenario_id": result["simulation"]["scenario_id"],
                    "assumptions": result["simulation"]["assumptions"],
                    "units": {"time": "s", "progress": "completed_laps"},
                    "replay_note": "同一模擬時鐘將圈速映射至賽道中心線；進站動畫使用額外時間損失，不代表 GPS、完整 pit lane 通行時間、車距或超車結果。",
                })
            return result
        raise LookupError("Unknown tool")

    def skill_catalog(self) -> list[dict]:
        return [{"name": name, "description": description} for name, description in SKILLS.items()]

    def _load_skill(self, name: str) -> dict:
        if name not in SKILLS:
            raise ValueError("Unknown skill")
        text = (self.root / "skills" / name / "SKILL.md").read_text(encoding="utf-8")
        return {"name": name, "description": SKILLS[name], "text": text, "loaded_characters": len(text), "tokens": None, "token_note": "未使用模型 tokenizer，不將字元數冒充 tokens。"}

    def analyze(self, session_id: str, driver: str, as_of_lap: int, question: str = "", scenario: dict | None = None) -> dict:
        started = time.perf_counter()
        context = {"session_id": session_id, "driver": driver, "as_of_lap": as_of_lap}
        trace_id = uuid.uuid4().hex
        trace: list[dict] = []
        outputs: dict[str, dict] = {}
        calls = 0

        def invoke(role: str, name: str, args: dict) -> dict:
            nonlocal calls
            calls += 1
            if calls > 16:
                raise ValueError("Tool call budget exceeded")
            output = self.call_tool(name, args)
            outputs[output["trace_id"]] = output
            trace.append({"role": role, "tool": name, "arguments": args, "trace_id": output["trace_id"], "ok": output["ok"], "elapsed_ms": output["elapsed_ms"], "summary": output.get("error") or {"data_cutoff_lap": output["data_cutoff_lap"], "model_version": output["model_version"]}})
            return output

        result = {"ok": False, "tool": "analyze", "trace_id": trace_id, "data_cutoff_lap": as_of_lap, "units": copy.deepcopy(UNITS), "model_version": self._model_metadata().get("version", "unavailable"), "rules_version": "not_applicable", "scenario_id": "green-fixed", "assumptions": [], "error": None, "data": {"runner_mode": "deterministic_cpu_no_llm", "question": question, "context": context, "trace": trace, "evidence_refs": [], "review": {"passed": False}, "limitations": ["此流程以程式固定路由；未測試本地 LLM 工具選擇、中文理解或 Multi-Agent 效益。", "問題文字只作記錄；實際計算使用畫面中明確選定的賽事、車手、圈數與情境。"]}}
        try:
            if not isinstance(question, str) or len(question) > 2000:
                raise ValueError("question must be a string of at most 2000 characters")
            # The explicit selector chooses a workflow. No claim of natural-language intent parsing.
            skill_name = "safety-car-response" if scenario else "pit-window-analysis"
            skill = self._load_skill(skill_name)
            trace.append({"role": "Supervisor", "tool": "load_skill", "arguments": {"name": skill_name}, "ok": True, "summary": {"name": skill_name, "loaded_characters": skill["loaded_characters"], "selection_mode": "explicit_scenario_or_default"}})
            result["data"]["skill"] = {k: v for k, v in skill.items() if k != "text"}
            state = invoke("Data Analyst", "get_race_state", context)
            if not state["ok"]:
                result["error"] = state["error"]
                return self._finish(result, started)
            result["data"]["state"] = state["data"]
            history = invoke("Data Analyst", "get_stint_history", context)
            if not history["ok"]:
                result["error"] = history["error"]
                return self._finish(result, started)
            result["data"]["stint_history"] = history["data"]
            comparison = invoke("Strategy", "compare_strategies", {**context, "scenario": scenario})
            if not comparison["ok"]:
                result["error"] = comparison["error"]
                return self._finish(result, started)
            comparison_data = comparison["data"]
            result["data"]["comparison"] = comparison_data
            for key in ("rules_version", "model_version", "scenario_id", "assumptions"):
                result[key] = comparison.get(key, result[key])
            plans = comparison_data.get("top_strategies", [])
            if not plans:
                raise ValueError("No legal strategy is available")
            refs = []
            for index, plan in enumerate(plans):
                for field in ("remaining_time_s", "delta_s"):
                    if field in plan:
                        refs.append({**context, "trace_id": comparison["trace_id"], "field": f"top_strategies.{index}.{field}", "plan_id": plan["plan_id"], "unit": "s", "value": plan[field]})
            validate_evidence(refs, outputs, context)
            result["data"]["evidence_refs"] = refs
            best = plans[0]
            stops = best.get("stops", [])
            schedule = "；".join(f"第 {s['lap']} 圈結束換 {s['compound']}" for s in stops) or "保持目前輪胎至完賽"
            confidence = "證據不足以明確排序；排序尚不可靠，需先檢查外推風險與模型誤差。" if comparison_data.get("ranking_status") != "clear" else "排序僅在所列模擬假設內成立。"
            warnings = comparison_data.get("warnings", [])
            risk_note = "候選含有超出訓練範圍的條件，請先檢查警示。" if any("extrapolation" in str(w).lower() for w in warnings) else "請一併檢查模型與進站損失假設的警示。"
            recommendation = {"plan_id": best["plan_id"], "stops": stops, "remaining_time_s": best["remaining_time_s"], "ranking_status": comparison_data.get("ranking_status", "insufficient_evidence"), "text": f"模型內最快候選：{schedule}。預估剩餘時間 {best['remaining_time_s']:.2f} 秒。{confidence}{risk_note}未計入完整交通、超車或未來隨機事件。", "evidence_trace_id": comparison["trace_id"], "warnings": warnings}
            result["data"]["recommendation"] = recommendation
            result["data"]["review"] = {"passed": True, "reviewer_mode": "deterministic_schema_cutoff_field_plan_unit_value_validation", "evidence_count": len(refs), "llm_semantic_review": False}
            trace.append({"role": "Risk Reviewer", "tool": "validate_evidence", "ok": True, "summary": result["data"]["review"]})
            result["ok"] = True
        except (ValueError, EvidenceError, KeyError, TypeError, FileNotFoundError) as exc:
            result["error"] = {"code": "analysis_validation_failed", "message": str(exc)}
            result["data"].pop("recommendation", None)
        return self._finish(result, started)

    def _finish(self, result: dict, started: float) -> dict:
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
        result = json_safe(result)
        result["recorded_at_utc"] = datetime.now(timezone.utc).isoformat()
        (self.trace_dir / f"{result['trace_id']}.json").write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        with self._init_lock:
            self._trace_writes += 1
            if self._trace_writes % 50 == 0:
                self.prune_tool_traces()
        return result

    def prune_tool_traces(self, retain: int = 200) -> int:
        """Bound generated numerical-tool logs; preserve every Agent research trace."""
        directory = self.trace_dir.resolve()
        paths = sorted((p for p in directory.glob("*.json") if re.fullmatch(r"[0-9a-f]{32}\.json", p.name)),
                       key=lambda p: p.stat().st_mtime_ns, reverse=True)
        removed = 0
        for path in paths[max(0, retain):]:
            if path.resolve().parent != directory:
                continue
            try:
                path.unlink()
                removed += 1
            except FileNotFoundError:
                pass
        return removed
