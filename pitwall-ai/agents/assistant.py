"""AI 助理: one question, at most two model calls, every number from a tool.

Fixed rules read the question first. The language model does only two things: fill the query fields when
the rules cannot read the wording, and (on request) rephrase checked race events, sentence by sentence.
It never decides when to stop. Without a model key everything else still works. The C1–C4 agents in
agents/runtime.py stay for the comparison experiments.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
import uuid

from agents import assistant_text as say
from agents.assistant_parse import PARSE_RULES, PARSE_TOOLS, RIVAL_ACTS, Parsed, Reader, classify, from_llm, read_names, read_seasons, screen_line, settle_now, tidy
from agents.commentary import NO_GRID, Checker, pick, prompt_text
from agents.context import ScreenContext, track_of
from agents.llm import LLMError
from agents.skills import SkillLibrary
from data_pipeline.names import DRIVERS, FLAGS, race_name, team_name

ROOT = Path(__file__).resolve().parents[1]
LIMITS = {"model_calls": 2, "tool_calls": 10, "review_returns": 0}
LABEL = "助理"
ASSISTANT_TOOLS = ("short_term_outlook", "query_history", "blind_review", "simulate_field", "optimize_race_time", "simulate_strategy", "compare_strategies", "get_race_state", "get_stint_history", "list_races")
SKILL = "post-race-review"
KINDS = {"now": "短期推估", "plan": "情境比較", "status": "目前狀況", "history": "歷史統計", "scenario": "情境比較", "explain": "賽後講評"}
TYPICAL_LAPS = {"SC": 4, "VSC": 2, "RED": 1}  # medians of 81 safety cars and 80 VSC periods, 2022–2026; a red flag stops the race
AI_OPTIONS = ("history", "scenario", "commentary")  # failed the evaluation: off in configs/assistant.json, each user may switch them on in the page
EXAMPLES = ("2025 哪幾場先進站最常超車成功？", "為什麼這次進站後掉名次？", "如果第 45 圈出安全車，換硬胎會怎樣？")


LAP_SAID = r"\d+\s*圈|現在|這一?圈|下一?圈|馬上|立刻|早|晚|提前|延後|安全車|vsc|紅旗"


class Refused(Exception):
    """The question is understood but cannot be answered; the message says why."""

    def __init__(self, message: str, status: str = "out_of_scope"):
        super().__init__(message)
        self.status = status


class Assistant:
    def __init__(self, tools, llm=None, *, root: Path | None = None, save_traces: bool = True, settings: dict | None = None):
        self.tools, self.llm, self.root, self.save_traces = tools, llm, Path(root) if root else ROOT, save_traces
        self.settings = settings or json.loads((self.root / "configs" / "assistant.json").read_text(encoding="utf-8"))
        self.trace_dir = Path(os.environ.get("PITWALL_TRACE_DIR", self.root / "reports" / "traces"))
        self._races: dict | None = None

    def races(self) -> dict:
        if self._races is None:
            output = self.tools.call_tool("list_races", {})
            if not output.get("ok"):
                return {}
            self._races = {r["session_id"]: r for r in output["data"]["races"]}
        return self._races

    def options(self) -> dict[str, bool]:
        return {**{k: self.settings["parse"][k] for k in ("history", "scenario")}, "commentary": self.settings["commentary"] != "off"}

    def warm(self) -> bool:
        """Lets the model service read the fixed instructions once, so the first real question does not wait for it."""
        if self.llm is None:
            return False
        try:
            self.llm.chat(PARSE_RULES, [{"role": "user", "content": "問題："}], tools=PARSE_TOOLS, timeout_s=60, max_tokens=1)
        except LLMError:
            return False
        return True

    def run(self, question: str, screen: ScreenContext | None = None, *, commentary: bool = False, previous: str | None = None, emit=None, analysis_id: str | None = None,
            ai: list[str] | None = None) -> dict:
        """`ai` names the AI_OPTIONS that are on for this question; without it the settings file decides."""
        return _Turn(self, question.strip(), screen or ScreenContext(), commentary, previous, emit, analysis_id, ai).execute()


class _Turn:
    def __init__(self, assistant: Assistant, question, screen, commentary, previous, emit, analysis_id, ai=None):
        self.a, self.question, self.screen, self.want_commentary, self.previous, self.emit = assistant, question, screen, commentary, previous, emit
        self.on = assistant.options() if ai is None else {k: k in ai for k in AI_OPTIONS}
        self.reads = {**assistant.settings["parse"], "history": self.on["history"], "scenario": self.on["scenario"]}
        self.id = analysis_id or uuid.uuid4().hex
        self.started, self.trace, self.refs, self.notes = time.perf_counter(), [], [], []
        self.counts, self.usage, self.spent = {"model_calls": 0, "tool_calls": 0, "review_returns": 0}, {}, {"model_s": 0.0, "tool_s": 0.0}
        self.context = {"session_id": screen.session_id, "driver": screen.driver, "as_of_lap": screen.as_of_lap, "mode": "decision_time"}
        self.validation = {"passed": False, "dropped": []}
        self.parsed: Parsed | None = None
        self.follow_up, self.opened = False, None

    # ---------------------------------------------------------------- steps shown on screen (same event format as the C1–C4 agents)
    def event(self, kind: str, role: str = "Single Agent", **fields) -> dict:
        entry = {"analysis_id": self.id, "context_version": self.screen.context_version, "seq": len(self.trace) + 1, "event": kind, "role": role,
                 "t_s": round(time.perf_counter() - self.started, 2), **fields}
        self.trace.append(entry)
        if self.emit:
            self.emit(entry)
        return entry

    def notify(self, kind: str, role: str = "Single Agent", **fields) -> None:
        if self.emit:
            self.emit({"analysis_id": self.id, "context_version": self.screen.context_version, "seq": len(self.trace), "event": kind, "role": role,
                       "t_s": round(time.perf_counter() - self.started, 2), "live": True, **fields})

    def tool(self, name: str, **arguments) -> dict:
        """The tool's data; a refusal becomes Refused with a plain reason."""
        if self.counts["tool_calls"] >= LIMITS["tool_calls"]:
            raise Refused("這題要查太多次，請問得小一點。", "error")
        self.counts["tool_calls"] += 1
        self.notify("tool_started", tool=name)
        started = time.perf_counter()
        output = self.a.tools.call_tool(name, arguments)
        elapsed = time.perf_counter() - started
        self.spent["tool_s"] += elapsed
        self.event("tool_completed", tool=name, arguments=arguments, ok=bool(output.get("ok")), elapsed_s=round(elapsed, 2), trace_id=output.get("trace_id"), error=output.get("error"))
        if not output.get("ok"):
            raise ToolError((output.get("error") or {}).get("message", ""))
        self.last = output
        return output["data"]

    def cite(self, field: str, unit: str = "", semantics: str = "") -> None:
        """Remember which tool field a displayed number came from."""
        value = self.last["data"]
        for part in field.split("."):
            value = value[int(part)] if isinstance(value, list) else value[part]
        context = self.last["data"] if isinstance(self.last["data"], dict) else {}
        self.refs.append({"tool": self.last["tool"], "field": field, "value": value, "unit": unit, "semantics": semantics, "trace_id": self.last["trace_id"], "plan_id": None,
                          "session_id": context.get("session_id"), "driver": context.get("driver"), "as_of_lap": context.get("data_cutoff_lap")})

    def model(self, purpose: str, system: str, content: str, **options):
        if self.counts["model_calls"] >= LIMITS["model_calls"]:
            raise LLMError("budget", "模型呼叫次數已用完")
        self.counts["model_calls"] += 1
        self.notify("model_started")
        started = time.perf_counter()
        try:
            reply = self.a.llm.chat(system, [{"role": "user", "content": content}], **options)
        except LLMError as exc:
            self.event("model_failed", ok=False, purpose=purpose, elapsed_s=round(time.perf_counter() - started, 2), error={"code": exc.code, "message": str(exc)[:200]})
            raise
        finally:
            self.spent["model_s"] += time.perf_counter() - started
        if reply.stop_reason == "max_tokens":
            self.notes.append("AI 的回答太長，被截斷過，內容可能不完整。")
        for key, value in (reply.usage or {}).items():
            if isinstance(value, int):
                self.usage[key] = self.usage.get(key, 0) + value
        self.event("model_completed", purpose=purpose, elapsed_s=round(time.perf_counter() - started, 2), tool_calls=[c["name"] for c in reply.tool_calls], text=reply.text[:600],
                   model=reply.model, usage=reply.usage)
        return reply

    # ---------------------------------------------------------------- 1. what is being asked
    def parse(self) -> Parsed:
        s, rules = self.screen, classify(self.question, self.screen.as_of_lap)
        self.follow_up = follow_up = bool(self.previous) and not (rules.sure and rules.kind in ("now", "plan", "status", "explain", "cannot")) and len(self.question) <= 24 and re.search(r"^\s*(?:那|換成|改成|同樣|再看)|呢\s*[?？]?\s*$", self.question)
        self.event("rules_read", "System", question_kind=rules.kind, sure=rules.sure and not follow_up, fields=rules.fields)
        if rules.sure and not follow_up:
            return rules
        if self.a.llm is not None and any(self.reads.values()):
            content = screen_line(s.session_id, s.driver, s.as_of_lap) + (f"\n上一題：{self.previous[:200]}\n這一題接著問，沒講的條件沿用上一題。" if follow_up else "") + self._laps_left() + f"\n問題：{self.question}"
            try:
                reply = self.model("parse", PARSE_RULES, content, tools=PARSE_TOOLS, tool_choice={"type": "any"}, timeout_s=self.a.settings["parse_timeout_s"], max_tokens=300)
            except LLMError as exc:
                self.notes += ["AI 沒有連上，這題只用固定規則判讀。", f"{exc}。"]
            else:
                parsed = from_llm(reply.tool_calls[0]["name"], reply.tool_calls[0]["input"], self.question, s.driver) if reply.tool_calls else Parsed("unclear", by="llm")
                allowed = self.reads.get(parsed.kind if parsed.kind in ("history", "scenario") else "other", False)
                self.event("fields_filled", "System", question_kind=parsed.kind, fields=parsed.fields, ok=allowed and parsed.kind != "unclear")
                if parsed.kind == "cannot" and reply.tool_calls[0]["name"] == "explain" and rules.kind == "scenario" and any(rules.fields.values()):
                    return rules  # "假如換白胎不是黃胎" is a plan, not something that happened; the rules read the tyre
                if parsed.kind in ("now", "plan") and rules.kind == "scenario" and rules.fields.get("stops") and all(x["lap"] for x in rules.fields["stops"]):
                    return rules  # "if he stops this lap, what is fastest?": the lap was said, so it is not dropped
                if allowed and parsed.kind != "unclear":
                    if parsed.kind == "scenario":
                        parsed.fields["stops"] = settle_now(parsed.fields["stops"], self.question, s.as_of_lap)
                    if parsed.kind in ("history", "scenario"):
                        self.notes.append("條件是 AI 判讀的，可能有錯，請確認上面的條件對不對。")
                    return parsed
        if rules.kind == "scenario" and not rules.fields.get("scenario") and rules.fields.get("stops") is None:
            return Parsed("unclear")
        if rules.kind == "history" and not rules.sure:  # half the conditions would give a precise answer to another question
            return Parsed("unclear")
        if rules.kind in ("history", "scenario") and rules.fields:
            self.notes.append("這題沒有沿用上一題的條件。" if rules.sure else "有些字沒看懂，請確認上面的條件對不對。")
        return rules

    def _laps_left(self) -> str:
        """"With 15 laps to go" as a lap number; the model does not know how long the race is."""
        left = re.search(r"剩[下餘]?\s*(\d+)\s*圈", tidy(self.question))
        total = (self.a.races().get(self.screen.session_id) or {}).get("total_laps") if left else None
        return f"\n剩 {left[1]} 圈＝第 {total - int(left[1])} 圈。" if total and int(left[1]) < total else ""

    # ---------------------------------------------------------------- 2. the answer, written by the program
    def _screen(self) -> dict:
        s = self.screen
        if not (s.session_id and s.driver and s.as_of_lap):
            raise Refused("請先在左邊選比賽、車手和圈數。", "clarification")
        return {"session_id": s.session_id, "driver": s.driver, "as_of_lap": s.as_of_lap}

    def _now(self, parsed) -> dict:
        data = self.tool("short_term_outlook", **self._screen())
        out = say.outlook(data)
        if data["rejoin"]["available"]:
            self.cite("rejoin.position", "名", "現在進站的預估出站名次")
        for side in ("ahead", "behind"):
            if (data["rival_stops"].get(side) or {}).get("probability") is not None:
                self.cite(f"rival_stops.{side}.probability", "", "5 圈內進站的機率")
        if re.search(r"該|要不要|需不需要|應不應", self.question):
            out["lines"].append("要不要進站由你決定：整場策略的盲測沒有勝過猜名次不變。")
        return out

    def _plan(self, parsed) -> dict:
        context, conditions = self._screen(), []
        self._leave_pits(context, conditions)
        conditions += self._place(context)
        data, single = self._best_plans(context, None)
        out = say.plans(data, single)
        return {**out, "conditions": conditions, "lines": self._scope_lines(data, single)}

    def _leave_pits(self, context: dict, conditions: list[str], later: int | None = None, state: dict | None = None) -> None:
        """A car in the pits cannot be simulated: start from the lap before its stop, or after it when only something later is asked about."""
        lap, state = context["as_of_lap"], state or self.tool("get_race_state", **context)
        if state["pit_in"] and lap > 1:
            context["as_of_lap"] = lap + 1 if later and later > lap + 1 else lap - 1
            self.context = {**self.context, **context}
            conditions.append(f"第 {lap} 圈當年正在進站，改從第 {context['as_of_lap']} 圈跑完時算起")

    def _place(self, context: dict, state: dict | None = None) -> list[str]:
        state = state if state and state["lap"] == context["as_of_lap"] else self.tool("get_race_state", **context)
        return [f"第 {context['as_of_lap']} 圈結束時排第 {state['position']:g}"] if state.get("position") else []

    def _stops_in_all(self) -> int | None:
        """"What about two stops?" gives a number but no laps; the laps then come from the search, never from the model."""
        said = tidy(self.question)
        number = re.search(r"停\s*([123])\s*次|(?<!第)(?<!\d)([123])\s*停|(?:進站|換胎)\s*([123])\s*次", said)
        return int(next(filter(None, number.groups()))) if number and not re.search(LAP_SAID, said) else None

    def _open_stop(self, stops: list[dict] | None) -> list[dict] | None:
        """A tyre without a lap ("假如換白胎呢") means the real stop next to the screen, or else now; the model's guess is not used."""
        said = tidy(self.question + (self.previous or "" if self.follow_up else ""))
        if len(stops or []) != 1 or re.search(LAP_SAID, said):
            return stops
        s = self.screen
        real = [e["lap"] for e in self._story(s.session_id, s.driver, s.as_of_lap)["events"] if e["type"] == "stop" and abs(e["lap"] - s.as_of_lap) <= 1]
        lap = real[0] if real else s.as_of_lap
        self.opened = f"沒說第幾圈，用當年進站的第 {lap} 圈" if real else f"沒說第幾圈，先當作現在（第 {lap} 圈）"
        return [{**stops[0], "lap": lap}]

    def _best_plans(self, context: dict, scenario: dict | None) -> tuple[dict, bool]:
        """Whole-field search; when a lapped car makes that impossible, our car alone."""
        extra = {"scenario": scenario} if scenario else {}
        try:
            data = self.tool("optimize_race_time", **context, **extra)
            self.cite("recommended.race_time_from_cutoff_s", "s", "模擬剩餘時間，含交通")
            return data, False
        except ToolError as exc:
            if "unsupported_lapped_field" not in exc.raw:
                raise
        return self.tool("compare_strategies", **context, **extra), True

    def _scope_lines(self, data: dict, single: bool) -> list[str]:
        lines = [data["strategy_reliability"]["label"]]
        if single:
            lines.append("有車被套圈，算不了全場，這裡只算我方，不含名次。")
        return lines

    def _status(self, parsed) -> dict:
        context = self._screen()
        state = self.tool("get_race_state", **context)
        self.cite("position", "名", "這一圈結束時的名次")
        self.cite("tyre_age", "圈", "這套輪胎用了幾圈")
        stints = self.tool("get_stint_history", **context)["stints"]
        season, typical = int(state["season"]), None
        if season > 2022 and state["compound"] in say.TYRES:
            try:  # only seasons before this race, so nothing later than the lap on screen is used
                typical = self.tool("query_history", subject="stints", measure="average_laps", compounds=[state["compound"]], tracks=[track_of(context["session_id"])], seasons=list(range(2022, season)))
            except ToolError:
                typical = None
        return say.status(state, stints, typical)

    def _history(self, parsed) -> dict:
        about = parsed.fields.get("about")
        query = {k: v for k, v in parsed.fields.items() if k != "about"}
        data = self.tool("query_history", **query)
        if about:
            data["ranking"] = self.tool("query_history", **{**query, "limit": 40})["rows"]
        if data["rows"]:
            self.cite("rows.0.value", data["unit"], data["measure"])
            self.cite("rows.0.cases", "筆", "樣本數")
        out = say.history(query, data, about)
        flag = query.get("flags") or []
        if query["subject"] == "pit_stops" and query["measure"] == "average_places_lost" and len(flag) == 1 and flag != ["GREEN"] and query.get("group_by", "none") == "none" and data["rows"] and re.search(r"比較|會不會|是不是|更", self.question):
            usual = self.tool("query_history", **{**query, "flags": ["GREEN"]})["rows"]  # "do you lose less under a safety car?" needs the usual number too
            if usual:
                out["summary_zh"] += say.spaced(f"沒有安全車或紅旗時是 {say.number(usual[0]['value'], data['unit'], query['measure'])}（{usual[0]['cases']} 筆）。")
        return {**out, "conditions": say.history_conditions(query, data), "links": say.history_links(data), "lines": [data["note"]]}

    def _scenario(self, parsed) -> dict:
        context, conditions, lines = self._screen(), [], []
        in_all = self._stops_in_all()
        stops = parsed.fields["stops"] = None if in_all else self._open_stop(parsed.fields.get("stops"))
        scenario = parsed.fields.get("scenario")
        if self.opened:
            conditions.append(self.opened)
        if any(s["lap"] is None for s in stops or []):
            raise Refused("要在第幾圈進站？請寫成「第 40 圈」這樣。", "clarification")
        state = self.tool("get_race_state", **context)
        total = state["total_laps"]
        if scenario:
            end = scenario["end_lap"] or min(scenario["start_lap"] + TYPICAL_LAPS[scenario["kind"]] - 1, total)
            conditions.append(say.scenario_text({**scenario, "end_lap": end}) + ("" if scenario["end_lap"] else "（沒說多久，先用過去的中位數）"))
            scenario = {**scenario, "end_lap": end}
        late = [x for x in ([scenario["start_lap"], scenario["end_lap"]] if scenario else []) + [s["lap"] for s in stops or []] if x > total]
        if late:
            raise Refused(f"這場只有 {total} 圈，沒有第 {late[0]} 圈。", "clarification")
        begin = min([context["as_of_lap"]] + ([scenario["start_lap"] - 1] if scenario else []) + [s["lap"] for s in stops or []])
        if begin < 1:
            raise Refused("從第 1 圈就開始的情境算不了，前面沒有圈速可以參考。")
        if begin != context["as_of_lap"]:
            conditions.append(f"比畫面早，改從第 {begin} 圈跑完時算起")
            context["as_of_lap"] = self.context["as_of_lap"] = begin
            state = None
        self._leave_pits(context, conditions, scenario["start_lap"] if scenario and stops is None else None, state)
        conditions += self._place(context, state)
        if re.search(RIVAL_ACTS, tidy(self.question)):
            conditions.append("對手怎麼做由模擬決定，不能指定")
        best, single = self._best_plans(context, scenario)
        extra = {"scenario": scenario} if scenario else {}
        plans = say.plans(best, single)
        lines += self._scope_lines(best, single)
        if in_all:
            made = sum(len(s["pit_in_laps"]) for s in self.tool("get_stint_history", **context)["stints"])
            ranked = best.get("top_plans") or best["top_strategies"]
            conditions.append(f"沒說第幾圈，找總共停 {in_all} 次裡最快的" + (f"（已停 {made} 次）" if made else ""))
            plan = next((p for p in ranked if len(p["stops"]) == in_all - made), None)
            if in_all < made:
                text = f"到這一圈已經停了 {made} 次。"
            elif plan is None:
                text = f"模擬裡最快的 {len(ranked)} 個辦法，沒有總共停 {in_all} 次的。"
            else:
                text = f"總共停 {in_all} 次，最快是{say.stops_text(plan['stops'])}" + (f"，模擬完賽第 {plan['position']}" if plan.get("position") else "") + (f"，比模擬最快的慢 {plan['delta_s']:.1f} 秒。" if plan is not ranked[0] else "，也是目前最快的辦法。")
            return {**plans, "summary_zh": text + ("" if plan is ranked[0] else plans["summary_zh"]), "conditions": conditions, "lines": lines}
        if stops is None:
            head = f"假設{say.scenario_text(scenario)}：" if scenario else ""
            return {**plans, "summary_zh": head + plans["summary_zh"], "conditions": conditions or ["沒有指定情境"], "lines": lines}
        choices = [stops]
        if any(s["compound"] is None for s in stops):
            dry = best.get("strategy_mode") != "wet"
            choices = [[{**s, "compound": s["compound"] or c} for s in stops] for c in (("SOFT", "MEDIUM", "HARD") if dry else ("INTERMEDIATE", "WET"))]
        results, reasons = [], []
        for choice in choices:
            try:
                if single:
                    data = self.tool("simulate_strategy", **context, stops=choice, **extra)
                    results.append((data["remaining_time_s"], choice, {"race_time_from_cutoff_s": data["remaining_time_s"], "position": None}))
                else:
                    data = self.tool("simulate_field", **context, stops=choice, **extra)["selected"]
                    results.append((data["race_time_from_cutoff_s"], choice, data))
            except ToolError as exc:
                reasons.append(("、".join(say.TYRES[s["compound"]] for s in choice if s["compound"]), str(exc)))
        conditions.append("你的進站：" + (say.stops_text(stops) if all(s["compound"] for s in stops) else "、".join(f"第 {s['lap']} 圈" for s in stops) + "（沒說換什麼，各種都試）"))
        head = f"假設{say.scenario_text(scenario)}，" if scenario else ""
        alone = (best.get("references") or {}).get("time_best")
        if alone and "單車" in self.question:
            lines.append(f"只看單車時間最快的是{say.stops_text(alone['stops'])}，放進全場" + (f"慢 {alone['delta_s']:.1f} 秒。" if alone["delta_s"] > .05 else "也是最快。"))
        if not results and all(s["compound"] for s in stops):
            return {**plans, "summary_zh": f"{head}{say.stops_text(stops)}算不了：{reasons[0][1]}{plans['summary_zh']}", "conditions": conditions, "lines": lines}
        if not results:  # no tyre lasts to the end from that lap; a plan that stops then and once more may still be ranked
            ranked = best.get("top_plans") or best["top_strategies"]
            again = next((p for p in ranked if len(p["stops"]) > len(stops) and [s["lap"] for s in p["stops"]][:len(stops)] == [s["lap"] for s in stops]), None)
            lines += [f"只停這{'一' if len(stops) == 1 else '兩'}次、換{tyre}：{why.split('，算不出')[0].rstrip('。')}。" for tyre, why in reasons]
            text = f"第 {stops[0]['lap']} 圈進站的話，最快是{say.stops_text(again['stops'])}，比模擬最快的慢 {again['delta_s']:.1f} 秒。" if again else "照這個進站時間，每種輪胎都算不了，原因在下面。"
            return {**plans, "summary_zh": head + text + plans["summary_zh"], "conditions": conditions, "lines": lines}
        _, choice, mine = min(results, key=lambda r: r[0])
        if single:
            gap = mine["race_time_from_cutoff_s"] - best["top_strategies"][0]["remaining_time_s"]
            text = f"{say.stops_text(choice)}：" + ("只算我方時，這是最快的辦法。" if gap <= .05 else f"只算我方，比最快的（{say.stops_text(best['top_strategies'][0]['stops'])}）慢 {gap:.1f} 秒。")
        else:
            self.cite("selected.race_time_from_cutoff_s", "s", "照這個辦法的模擬剩餘時間")
            text = say.compare_plan(mine, best["recommended"], plans["why_unclear"], choice)
        return {"summary_zh": head + text, "table": plans["table"], "conditions": conditions, "lines": lines}

    def _who(self, parsed) -> tuple[str, str, int | None, str | None]:
        """Race, driver, lap and (when two cars are compared) the other car of a "why" question."""
        s, seasons = self.screen, read_seasons(Reader(self.question))
        named, session = read_names(Reader(self.question), seasons), s.session_id
        if named["tracks"]:
            years = seasons or ([int(session[:4])] if session else [])
            found = [k for y in years for t in named["tracks"] if (k := f"{y}_{t}_R") in self.a.races()]
            if len(found) != 1:
                raise Refused("要解釋哪一場？請寫出年份和站名。" if len(found) > 1 or not years else "資料裡沒有這一場。", "clarification")
            session = found[0]
        if not session:
            raise Refused("請先選比賽，或在問題裡寫出年份和站名。", "clarification")
        lap = s.as_of_lap if session == s.session_id else None
        text = tidy(self.question)
        spots = {code: min(i for w in (code.lower(), *DRIVERS[code]) if (i := text.find(w)) >= 0) for code in named["drivers"]}
        cars = sorted(spots, key=spots.get)
        mine = s.driver if session == s.session_id else None
        he = bool(re.search(r"他|她|這台|這輛|自己|我們", text))
        if parsed.by == "llm" and parsed.fields.get("driver") in {mine, *cars} and parsed.fields.get("driver"):
            driver = parsed.fields["driver"]
            other = next((c for c in cars if c != driver), None)
        elif not cars:
            driver, other = parsed.fields.get("driver") or mine, None
        elif mine and he and mine not in cars:
            driver, other = mine, cars[0]
        elif mine and mine in cars:
            driver, other = mine, next((c for c in cars if c != mine), None)
        elif len(cars) > 1:
            driver, other = cars[0], cars[1]
        else:
            word = next(w for w in (cars[0].lower(), *DRIVERS[cars[0]]) if w in text)
            against = re.search(rf"(?:輸給|輸|讓給|送給|超過|超越|超|被|贏過|贏|落後|領先|比|不如|追上|追不上|跟|和|與|擋住?)\s*{re.escape(word)}", text) or re.search(rf"{re.escape(word)}[^,。?]{{0,8}}(?:他|這台|我)", text)
            driver, other = (mine, cars[0]) if mine and against else (cars[0], None)
        if not driver:
            raise Refused("要解釋哪位車手？請在問題裡寫出來。", "clarification")
        return session, driver, lap, other or (self._teammate(session, driver, lap) if re.search(r"隊友|2\s*[台位個]|另1?[台位個]|另一[台位個]", text) else None)

    def _teammate(self, session: str, driver: str, lap: int | None) -> str | None:
        for at in dict.fromkeys([lap or 5, 5, 1]):  # a car that is already out has no state on the screen lap
            try:
                team = team_name(self.tool("get_race_state", session_id=session, driver=driver, as_of_lap=at)["team"])
                cars = self.tool("query_history", subject="race_results", measure="count", group_by="driver", seasons=[int(session[:4])], tracks=[track_of(session)], teams=[team])["rows"]
                return next((r["key"] for r in cars if r["key"] != driver), None)
            except ToolError:
                continue
        return None

    def _story(self, session: str, driver: str, lap: int | None) -> dict:
        for at in dict.fromkeys([lap or 5, 5, 1]):
            try:
                return self.tool("blind_review", session_id=session, driver=driver, as_of_lap=at, include_events=True)["timeline"]
            except ToolError as exc:
                failed = exc
        raise Refused(f"{race_name(session)}沒有 {driver} 的完整紀錄。") from failed

    def _explain(self, parsed) -> dict:
        session, driver, lap, other = self._who(parsed)
        self.context = {"session_id": session, "driver": driver, "as_of_lap": lap, "mode": "hindsight_review"}
        story = self._story(session, driver, lap)
        self.cite("timeline.total_laps", "圈", "事件取自這場比賽的圈速、進站與賽會訊息")
        rival = self._story(session, other, lap) if other else None
        picked = pick(self.question, story, lap, rival)
        shown = [f for f in picked["facts"] if f["type"] != "correction" and f is not picked["main"] and f is not picked["also"]]
        main = picked["main"]["text"] + (picked["also"]["text"] if picked["also"] else "") if picked["main"] else (shown[0]["text"] if shown else f"{driver} 這幾圈沒有名次變化或進站。")
        ended = next((f for f in picked["facts"] if f["type"] == "finish"), None)
        if picked["scope"] == "race" and picked["main"] and picked["main"]["type"] == "balance":  # a stop under a safety car is often what decided it
            for fact in picked["facts"]:
                cheap = fact["type"] == "stop" and re.search(r"（(虛擬安全車|安全車|紅旗)期間）。.*?(名次不變|[掉進] \d+ 名)", fact["text"])
                main += f"第 {fact['lap']} 圈在{cheap[1]}期間進站，{cheap[2]}。" if cheap else ""
        retired = ended and "沒有完賽" in ended["text"] and picked["to_lap"] >= ended["lap"]
        if ended and ended is not picked["main"] and (retired or re.search(r"第幾|幾名|什麼名次|結果", tidy(self.question))):
            main += ended["text"]
        reasons = [n for n in picked["notes"] if n != NO_GRID]
        out = {"summary_zh": "".join([*picked["corrections"], *reasons, main]), "conditions": [race_name(session), driver] + ([f"和 {other} 比"] if other else []) + ([f"第 {picked['from_lap']}" + (f"–{picked['to_lap']}" if picked["to_lap"] > picked["from_lap"] else "") + " 圈"] if picked["scope"] != "race" else ["整場"]),
               "events": [{**f, "session_id": session, "driver": driver} for f in shown], "lines": [n for n in picked["notes"] if n == NO_GRID] + ["用賽後紀錄整理，不是預測。"],
               "commentary": None, "can_comment": self.a.llm is not None and self.on["commentary"]}
        if self.want_commentary and out["can_comment"]:
            out["commentary"] = self._comment(picked, story, race_name(session))
        return out

    def _comment(self, picked: dict, story: dict, race: str) -> list[dict]:
        """The first sentence answers the question, so a text whose first sentence fails is not shown; it may be rewritten once."""
        # Kept out of SKILL.md: the four roles read that file and must answer in JSON, not in this format.
        skill = SkillLibrary(self.a.root).reference("commentary")
        rules = skill["body"].strip()
        self.event("skill_loaded", skill=SKILL, loaded_characters=len(rules), sha256=skill["sha256"])
        content, dropped = prompt_text(self.question, picked, story["driver"], race, story["total_laps"]), []
        while True:
            checker = Checker(picked["facts"], story["driver"], story["total_laps"], self.question, publish=lambda s: self.notify("sentence", sentence=s))
            try:
                self.model("commentary", rules, content, timeout_s=self.a.settings["commentary_timeout_s"], max_tokens=300, on_text=checker.feed)
            except LLMError as exc:
                self.notes += ["AI 沒有連上，只顯示程式整理的紀錄。", f"{exc}。"]
                break
            checker.close()
            dropped += checker.dropped
            if checker.kept or self.counts["model_calls"] >= LIMITS["model_calls"]:
                break
            content += "\n你上一版第一句被退回，因為事件裡沒有：" + "；".join(d["reason"].removeprefix("not_in_events: ") for d in checker.dropped[:1]) + "。請重寫。"
        self.validation["dropped"] = dropped
        if not checker.kept and dropped:
            self.notes.append("AI 寫的句子沒有通過核對，只顯示程式整理的紀錄。")
        self.event("validation", "Program Validator", ok=bool(checker.kept), kept=len(checker.kept), dropped=dropped)
        return checker.kept

    # ---------------------------------------------------------------- 3. result
    def execute(self) -> dict:
        self.event("started", "System", architecture="assistant")
        try:
            self.parsed = self.parse()
            if self.parsed.kind == "cannot":
                raise Refused("這題答不了：" + (self.parsed.fields.get("reason") or "資料沒有這項").rstrip("。") + "。")
            if self.parsed.kind == "unclear":
                raise Refused("我沒看懂這題。可以問：" + "　".join(EXAMPLES), "clarification")
            if self.screen.scenario and self.parsed.kind in ("now", "plan"):  # a safety car was set on screen: answer under that assumption
                self.parsed.fields = {"scenario": dict(self.screen.scenario), "stops": None}
                answer = self._scenario(self.parsed)
            else:
                answer = getattr(self, "_" + self.parsed.kind)(self.parsed)
        except Refused as exc:
            return self.result(exc.status, message=str(exc), error={"code": "refused", "message": str(exc)} if exc.status == "error" else None)
        except ToolError as exc:
            return self.result("out_of_scope", message=str(exc))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            return self.result("error", error={"code": "assistant_failure", "message": "這題沒有算出來，請換個問法。", "detail": f"{type(exc).__name__}: {exc}"[:300]})
        answer.setdefault("lines", [])
        answer["lines"] = [*answer["lines"], *self.notes]
        if self.parsed.kind != "explain" or not self.want_commentary:
            self.event("validation", "Program Validator", ok=True)
        return self.result("answered", answer={"kind": self.parsed.kind, "label": KINDS[self.parsed.kind], **answer, "facts": [], "evidence_refs": self.refs})

    def result(self, status: str, *, answer: dict | None = None, message: str | None = None, error: dict | None = None) -> dict:
        ok = status in ("answered", "clarification", "out_of_scope")
        self.validation["passed"] = status == "answered"
        llm = self.a.llm
        payload = {"ok": ok, "tool": "agent_chat", "analysis_id": self.id, "trace_id": self.id, "context_version": self.screen.context_version, "status": status, "architecture": "assistant",
                   "architecture_label": LABEL, "runner_mode": "rules_first_llm_optional", "question": self.question,
                   "screen_context": {k: getattr(self.screen, k) for k in ("session_id", "driver", "as_of_lap", "mode", "scenario")}, "context": self.context,
                   "message": message, "notice": "".join(self.notes) if status != "answered" and self.notes else None, "answer": answer, "parsed": None if self.parsed is None else {"kind": self.parsed.kind, "by": self.parsed.by, "sure": self.parsed.sure, "fields": self.parsed.fields},
                   "validation": self.validation, "fallback": {"used": False}, "budget": {"used": dict(self.counts), "limits": dict(LIMITS)},
                   "usage": {"tokens": self.usage or "unknown", "calls_without_usage": 0},
                   "timing": {"total_s": round(time.perf_counter() - self.started, 3), "model_s": round(self.spent["model_s"], 3), "tool_s": round(self.spent["tool_s"], 3)},
                   "llm": llm.describe() if hasattr(llm, "describe") else {}, "tool_transport": self.a.tools.describe() if hasattr(self.a.tools, "describe") else {}, "error": error, "trace": self.trace,
                   "recorded_at_utc": datetime.now(timezone.utc).isoformat()}
        self.event("result", "System", ok=ok, status=status)
        if self.a.save_traces:
            text = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
            self.a.trace_dir.mkdir(parents=True, exist_ok=True)
            (self.a.trace_dir / f"agent-{self.id}.json").write_text(llm.redact(text) if hasattr(llm, "redact") else text, encoding="utf-8")
        return payload


class ToolError(Exception):
    """A tool declined; `raw` keeps the original message, str() is the plain reason."""

    def __init__(self, raw: str):
        super().__init__(say.refusal(raw))
        self.raw = raw


__all__ = ["AI_OPTIONS", "ASSISTANT_TOOLS", "Assistant", "EXAMPLES", "FLAGS", "LABEL", "LIMITS"]
