"""Local CPU application. Replay and decision-time endpoints are separate."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import threading
from contextlib import asynccontextmanager, nullcontext
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr
from starlette.concurrency import run_in_threadpool

from backend import accounts, turn

ROOT = Path(__file__).resolve().parents[1]


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Looks at the model server once at the start, in the background: everything but the AI works without it."""
    accounts.take_over()
    threading.Thread(target=lambda: model_problem(log=True), daemon=True).start()
    yield


app = FastAPI(title="F1 PitWall AI · CPU Prototype", version="0.1.0", lifespan=lifespan)
app.add_middleware(accounts.LoginRequired)
app.add_middleware(GZipMiddleware, minimum_size=1000)


@lru_cache(maxsize=1)
def service():
    from agents.service import PitWallService
    return PitWallService(ROOT)


@lru_cache(maxsize=1)
def store():
    from data_pipeline.store import RaceStore
    return RaceStore(ROOT)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, "item"):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["SC", "VSC", "RED"]
    start_lap: StrictInt = Field(ge=1)
    end_lap: StrictInt = Field(ge=1)


def result_status(result: dict) -> int:
    if result.get("ok", True):
        return 200
    error = result.get("error") or {}
    if error.get("code") == "data_or_model_unavailable":
        return 503
    if str(error.get("message", "")).startswith(("unknown_session:", "unsupported_session:", "missing_state:")):
        return 404
    return 400


@app.exception_handler(turn.Busy)
def busy(request: Request, exc: turn.Busy):
    return JSONResponse({"ok": False, "detail": str(exc)}, 409)


def tool_result(name: str, arguments: dict, user: str | None = None):
    """`user`: a heavy calculation, only allowed when nobody else is testing."""
    try:
        with turn.take(user) if user else nullcontext():
            result = service().call_tool(name, arguments)
        return JSONResponse(json_safe(result), status_code=result_status(result))
    except (ValueError, KeyError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(503, "本機資料或模型尚未建立，請先執行資料下載與 CPU 訓練。") from exc


_model = {"client": None, "ready": None}  # ready: None until the first check


def model_problem(log: bool = False, max_age_s: float = 30) -> str | None:
    """Why the AI cannot be used now, or None when it can (or is not set up at all)."""
    from agents.llm import LLMError, ServerLLM
    try:
        _model["client"] = _model["client"] or ServerLLM.from_env()
    except LLMError as exc:
        _model["ready"] = False
        if log:
            logging.getLogger("uvicorn.error").warning("AI: %s", exc)
        return None
    problem = _model["client"].problem(max_age_s)
    _model["ready"] = problem is None
    if log:
        logging.getLogger("uvicorn.error").log(logging.WARNING if problem else logging.INFO, "AI: %s", problem or f"{_model['client'].model} ready")
    return problem


_agent_lock = threading.Lock()
_agent = {"tools": None, "runtime": None}


def _agent_tools():
    """The one MCP client of the agents; call with the lock held."""
    if _agent["tools"] is None:
        from agents.mcp_client import DirectToolClient, MCPToolClient
        _agent["tools"] = DirectToolClient(service()) if os.environ.get("PITWALL_TOOL_TRANSPORT") == "direct" else MCPToolClient(ROOT).start()
    return _agent["tools"]


def agent_runtime():
    """The agents over the MCP client. Built on first use; a missing key is not cached."""
    with _agent_lock:
        if _agent["runtime"] is None:
            from agents.llm import ServerLLM
            from agents.runtime import AgentRuntime
            llm = ServerLLM.from_env()  # raises LLMError(llm_unavailable) without LLM_API_KEY
            _agent["runtime"] = AgentRuntime(llm, _agent_tools(), root=ROOT, deadline_s=600)
        return _agent["runtime"]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: StrictStr = Field(min_length=1, max_length=500)
    session_id: StrictStr | None = Field(default=None, max_length=100)
    driver: StrictStr | None = Field(default=None, max_length=5)
    as_of_lap: StrictInt | None = Field(default=None, ge=1)
    mode: Literal["decision_time", "hindsight_review"] = "decision_time"
    scenario: Scenario | None = None
    architecture: Literal["C4"] = "C4"  # the website only uses four roles with Skills; C1–C3 are for scripts.agent_eval
    analysis_id: StrictStr | None = Field(default=None, pattern=r"^[A-Za-z0-9-]{8,64}$")
    context_version: StrictStr | None = Field(default=None, max_length=64)


def _run_chat(request: ChatRequest, user: str, emit=None, gone=None) -> dict:
    """The model server and the CPU do one thing at a time, so a question waits in line and the page shows its place."""
    def told(ahead: int, who: str | None) -> None:
        if emit:
            who = who and ("你" if who == user else turn.shown_name(who))  # account names stay on the server
            emit({"analysis_id": request.analysis_id, "context_version": request.context_version, "event": "queued", "role": "System", "live": True, "ahead": ahead, "who": who})
    with turn.wait(user, told, gone):
        return _answer(request, emit)


def _answer(request: ChatRequest, emit=None) -> dict:
    from agents.context import ScreenContext
    screen = ScreenContext(session_id=request.session_id, driver=request.driver, as_of_lap=request.as_of_lap, mode=request.mode,
                           scenario=request.scenario.model_dump() if request.scenario else None, context_version=request.context_version)
    return agent_runtime().run(request.question, screen, request.architecture, emit=emit, analysis_id=request.analysis_id)


def _chat_unavailable(request: ChatRequest, exc) -> dict:
    return {"ok": False, "tool": "agent_chat", "status": "error", "analysis_id": request.analysis_id,
            "context_version": request.context_version, "architecture": request.architecture, "answer": None,
            "error": {"code": getattr(exc, "code", "agent_unavailable"), "message": str(exc)}}


class Login(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: StrictStr = Field(max_length=100)
    password: StrictStr = Field(max_length=200)


@app.post("/api/login")
def login(request: Request, form: Login):
    if not accounts.names():
        raise HTTPException(503, "還沒設定帳號，請看 README 第 2 節")
    try:
        session = accounts.log_in(form.name, form.password, request.client.host if request.client else "")
    except accounts.Locked as exc:
        raise HTTPException(429, f"密碼錯太多次，已鎖定，請 {exc.wait}後再試") from exc
    if session is None:
        raise HTTPException(401, "帳號或密碼不對，錯 2 次會鎖定 1 小時")
    response = JSONResponse({"user": session[0]})
    response.set_cookie(accounts.COOKIE, session[1], max_age=accounts.SESSION_DAYS * 86400, httponly=True, samesite="lax", secure=request.url.scheme == "https")
    return response


@app.post("/api/logout")
def logout(request: Request):
    accounts.log_out(request.cookies.get(accounts.COOKIE))
    turn.leave(request.state.user)
    response = JSONResponse({"ok": True})
    response.delete_cookie(accounts.COOKIE)
    return response


@app.get("/api/me")
def me(request: Request):
    return {"user": request.state.user, "can_see_records": accounts.is_admin(request.state.user)}


class NewRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: StrictStr = Field(min_length=1, max_length=20)
    title: StrictStr = Field(max_length=1000)
    result: StrictStr = Field(max_length=5000)
    seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    snapshot: dict[str, Any]


def _admin_only(request: Request) -> None:
    if not accounts.is_admin(request.state.user):
        raise HTTPException(403, "只有管理員能用")


@app.get("/api/records")
def records(request: Request):
    """The last test records of every account, newest first, without what was on the screen. For the admin only."""
    _admin_only(request)
    return {"records": accounts.list_records(), "keep": accounts.KEEP}


@app.post("/api/records")
def add_record(request: Request, record: NewRecord):
    """Who and when are filled in here, never taken from the page."""
    try:
        return {"id": accounts.add_record(request.state.user, **record.model_dump())}
    except ValueError as exc:
        raise HTTPException(413, "紀錄太大，沒有存") from exc


@app.get("/api/records/{record_id}")
def record(request: Request, record_id: int):
    _admin_only(request)
    found = accounts.get_record(record_id)
    if found is None:
        raise HTTPException(404, "這筆紀錄已經刪除")
    return found


class AccountName(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: StrictStr = Field(max_length=100)


class AccountPassword(AccountName):
    password: StrictStr = Field(max_length=1000)


class AccountRename(AccountName):
    new_name: StrictStr = Field(max_length=100)


@app.get("/api/accounts")
def account_list(request: Request):
    """For the settings screen: every account and whether it is locked, never a password."""
    _admin_only(request)
    return {"accounts": accounts.overview()}


@app.post("/api/accounts")
def add_account(request: Request, form: AccountPassword):
    _admin_only(request)
    try:
        return {"name": accounts.add_account(form.name, form.password)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/accounts/password")
def change_password(request: Request, form: AccountPassword):
    """The account has to log in again; an admin who changes their own password stays logged in on this page."""
    _admin_only(request)
    try:
        return {"name": accounts.set_password(form.name, form.password, request.cookies.get(accounts.COOKIE))}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/accounts/name")
def rename_account(request: Request, form: AccountRename):
    """Nobody is logged out by it; from the next login on, only the new name works."""
    _admin_only(request)
    try:
        return {"name": accounts.rename(form.name, form.new_name)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/accounts/unlock")
def unlock_account(request: Request, form: AccountName):
    _admin_only(request)
    accounts.unlock(form.name)
    return {"ok": True}


@app.get("/api/health")
def health():
    from agents.llm import api_key
    return {"status": "ok", "runtime": "cpu", "llm_enabled": bool(api_key()[0]), "llm_ready": _model["ready"], "version": app.version}


@app.get("/api/gpu")
def gpu():
    """For the badge at the top of the page, which asks every 30 s. It does not count as using the system (accounts.QUIET_PATHS)."""
    problem = model_problem(max_age_s=10)
    client = _model["client"]
    state = "unset" if client is None else "connected" if problem is None else "error" if client.reachable else "failed"
    return {"state": state, "problem": problem}


@app.get("/api/agent/status")
def agent_status():
    """Whether the model service is configured; never returns or logs the key."""
    from agents.llm import MODEL, api_key, read_settings
    from agents.runtime import ARCHITECTURES, LIMITS, ROLE_TOOLS
    from agents.skills import SkillLibrary
    settings = read_settings()
    key, key_source = api_key()
    return {"llm_configured": bool(key) and bool(settings.get("LLM_BASE_URL")), "key_source": key_source,
            "model": MODEL, "provider": "strata", "problem": model_problem(),
            "hardware": settings.get("LLM_HARDWARE") or "unknown",
            "architecture": "C4", "architecture_label": ARCHITECTURES["C4"]["label"],
            "limits": LIMITS, "role_tools": {k: list(v) for k, v in ROLE_TOOLS.items() if k != "Single Agent"},
            "tool_transport": "direct_function_call" if os.environ.get("PITWALL_TOOL_TRANSPORT") == "direct" else "mcp_stdio_official_sdk_client",
            "skills": SkillLibrary(ROOT).catalog(),
            "setup_hint": "在 pitwall-ai/.env 填好 LLM_API_KEY 與 LLM_BASE_URL（或啟動前在同一個終端機設定環境變數 LLM_API_KEY），再重新啟動服務。"}


@app.post("/api/agent/warm")
def agent_warm(request: Request):
    """Starts the tool process and checks the model service; the page calls this when the tab opens."""
    if turn.taken_by_other(request.state.user):  # only a head start, so it can wait
        return {"tools": False, "model": False}
    try:
        with _agent_lock:
            tools = _agent_tools()
        return {"tools": bool(tools.call_tool("list_races", {}).get("ok")), "model": model_problem() is None and bool(_model["ready"])}
    except RuntimeError as exc:  # MCP server could not start
        return JSONResponse({"tools": False, "model": False, "message": str(exc)[:200]}, status_code=503)


@app.post("/api/chat")
def chat(request: ChatRequest, http: Request):
    """A question in plain words, answered by four roles with Skills (C4); numbers come only from the shared tools."""
    from agents.llm import LLMError
    try:
        result = _run_chat(request, http.state.user)
    except turn.Busy as exc:
        return JSONResponse(_chat_unavailable(request, exc), status_code=409)
    except LLMError as exc:
        return JSONResponse(_chat_unavailable(request, exc), status_code=503)
    except RuntimeError as exc:  # MCP server could not start
        return JSONResponse(_chat_unavailable(request, exc), status_code=503)
    return JSONResponse(json_safe(result), status_code=200)


@app.get("/api/races")
def races():
    return tool_result("list_races", {})


@app.get("/api/state")
def state(session_id: str, driver: str, as_of_lap: int = Query(ge=1)):
    return tool_result("get_race_state", {"session_id": session_id, "driver": driver, "as_of_lap": as_of_lap})


@app.get("/api/outlook")
def outlook(session_id: str, driver: str, as_of_lap: int = Query(ge=1)):
    """The three short questions, answered from data known at the decision lap only."""
    return tool_result("short_term_outlook", {"session_id": session_id, "driver": driver, "as_of_lap": as_of_lap})


@app.get("/api/review")
def review(http: Request, session_id: str, driver: str, as_of_lap: int = Query(ge=1), strategy: bool = False,
           own: str | None = Query(default=None, max_length=60, pattern=r"^(\d{1,3}-[A-Z]+(,\d{1,3}-[A-Z]+)?)?$")):
    """HINDSIGHT: the same answers next to what really happened, optionally with the real strategy.

    `own` is the user's plan, e.g. 31-HARD,45-MEDIUM; empty means no more stops."""
    stops = None if own is None else [{"lap": int(lap), "compound": tyre} for lap, tyre in (part.split("-") for part in own.split(",") if part)]
    return tool_result("blind_review", {"session_id": session_id, "driver": driver, "as_of_lap": as_of_lap, "include_strategy": strategy, "own_stops": stops}, http.state.user)


class PlanStop(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lap: StrictInt = Field(ge=1, le=100)
    compound: Literal["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]


class PlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: StrictStr = Field(min_length=1, max_length=100)
    driver: StrictStr = Field(min_length=2, max_length=5)
    as_of_lap: StrictInt = Field(ge=1)
    stops: list[PlanStop] = Field(max_length=2)
    hindsight: StrictBool = False


@app.post("/api/plan")
def plan(request: PlanRequest, http: Request):
    """One hand-picked plan in the whole-field simulation, with the replay for the 3D track.

    Decision-time data only, unless `hindsight` asks for the real rivals, safety cars and retirements."""
    args = request.model_dump(exclude={"hindsight"})
    return tool_result("simulate_field", {**args, "rival_policy": "actual" if request.hindsight else "model_best"}, http.state.user)


@app.post("/api/history/query")
def history_query(arguments: dict):
    """Cross-race statistics; the shared strict schema rejects anything outside the menu."""
    return tool_result("query_history", arguments)


@app.get("/api/decision-default")
@lru_cache(maxsize=512)
def decision_default(session_id: str, driver: str):
    from scripts.refresh_scope import availability
    try:
        meta = next((r for r in store().list_races() if r["session_id"] == session_id), None)
        if meta is None or driver not in meta["drivers"]:
            raise HTTPException(404, "unknown session or driver")
        return availability(service().engine, session_id, driver, field=service().field)
    except (ValueError, StopIteration) as exc:
        raise HTTPException(404, "unknown session or driver") from exc


class MonteCarloRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: StrictStr = Field(min_length=1, max_length=100)
    driver: StrictStr = Field(min_length=2, max_length=5)
    as_of_lap: StrictInt = Field(ge=1)
    scenario: Scenario | None = None
    model: Literal["linear", "xgboost"] = "xgboost"
    samples: StrictInt = Field(default=1000, ge=200, le=5000)


@app.post("/api/montecarlo")
def monte_carlo(request: MonteCarloRequest, http: Request):
    """Residual-bootstrap uncertainty for the leading single-car plans; probabilities compare plans, not race wins."""
    return tool_result("run_monte_carlo", request.model_dump(exclude_none=True), http.state.user)


class FieldMonteCarloRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: StrictStr = Field(min_length=1, max_length=100)
    driver: StrictStr = Field(min_length=2, max_length=5)
    as_of_lap: StrictInt = Field(ge=1)
    scenario: Scenario | None = None
    model: Literal["linear", "xgboost"] = "xgboost"
    samples: StrictInt = Field(default=1000, ge=200, le=2000)
    random_events: StrictBool = True


@app.post("/api/field/montecarlo")
def field_monte_carlo(request: FieldMonteCarloRequest, http: Request):
    """Whole-field Monte Carlo with traffic and random SC/VSC/retirements; decision time only, probabilities compare plans."""
    return tool_result("run_field_monte_carlo", request.model_dump(exclude_none=True), http.state.user)


@app.get("/api/replay")
def replay(session_id: str, driver: str):
    """Full historical rows are display-only; service tools do not call this endpoint."""
    try:
        frame = store().laps(session_id)
        frame = frame.loc[frame["driver"].eq(driver)].sort_values("lap")
        if frame.empty:
            raise ValueError("找不到指定車手")
        fields = [x for x in ["lap", "lap_time_s", "compound", "tyre_age", "stint", "pit_in", "pit_out", "clean", "position", "track_status"] if x in frame]
        rows = json.loads(frame[fields].to_json(orient="records"))
        return {"session_id": session_id, "driver": driver, "mode": "historical_replay_only", "units": {"lap_time_s": "s"}, "laps": rows}
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc


def with_starting_grid(data: dict) -> dict:
    """Add each car's place on the official starting grid (display only, never a decision input).

    Only cars that started get a place, so a withdrawn car leaves no gap. A car the official grid does
    not list (a pit-lane start) goes to the back. Without a stored grid nothing is added.
    """
    path = ROOT / "data" / "starting_grids.json"
    grid = json.loads(path.read_text(encoding="utf-8")).get(data["session_id"]) if path.exists() else None
    if grid:
        place = {driver: i for i, driver in enumerate(grid["order"])}
        raced = sorted((car for car in data["drivers"] if car["laps"] and car["status"] != "DNS"),
                       key=lambda car: (place.get(car["driver"], len(place)), car["laps"][0]["position"] or 99))
        for i, car in enumerate(raced, 1):
            car["grid_position"] = i
        data["grid_source_url"] = grid["source_url"]
    return data


@app.get("/api/history")
def history(session_id: str):
    """Actual historical positions and classification, display only; service tools never call this."""
    try:
        return json_safe(with_starting_grid(store().history(session_id)))
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/evaluation")
def evaluation():
    reports = {}
    for name in ("prototype_summary", "field_backtest"):
        path = ROOT / "reports" / f"{name}.json"
        if not path.exists():
            continue
        try:
            reports[path.stem] = _evaluation_report(str(path), path.stat().st_mtime_ns)
        except (ValueError, OSError):
            continue
    from data_pipeline.reliability import scorecard
    return json_safe({"reports": reports, "blind_test": scorecard(), "runtime": "cpu", "llm_evaluated": False,
                      "llm_note": "此頁是 CPU 數值模型報告；Agent 評估結果在 reports/agent_eval/。"})


@lru_cache(maxsize=4)
def _evaluation_report(path, stamp):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@app.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket):
    """Streams each role/tool event when it completes, then the result. Every message carries analysis_id."""
    await websocket.accept()
    gone, closed = threading.Event(), None
    try:
        request = ChatRequest.model_validate(await websocket.receive_json())
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        task = asyncio.ensure_future(run_in_threadpool(_run_chat, request, websocket.state.user, lambda event: loop.call_soon_threadsafe(queue.put_nowait, event), gone.is_set))
        task.add_done_callback(lambda t: t.cancelled() or t.exception())  # a closed page leaves nobody to read it
        closed = asyncio.ensure_future(websocket.receive())  # the page sends nothing more, so this means it was closed
        while True:
            getter = asyncio.ensure_future(queue.get())
            done, _ = await asyncio.wait({getter, task, closed}, return_when=asyncio.FIRST_COMPLETED)
            if closed in done:
                getter.cancel()
                return
            if getter in done:
                await websocket.send_json({"event": "step", "data": json_safe(getter.result())})
                continue
            getter.cancel()
            while not queue.empty():
                await websocket.send_json({"event": "step", "data": json_safe(queue.get_nowait())})
            break
        try:
            result = task.result()
        except Exception as exc:
            result = _chat_unavailable(request, exc)
        await websocket.send_json({"event": "result", "data": json_safe(result)})
    except WebSocketDisconnect:
        return
    except Exception as exc:
        await websocket.send_json({"event": "error", "message": str(exc)[:300]})
    finally:
        gone.set()
        if closed:
            closed.cancel()
        try:
            await websocket.close()
        except RuntimeError:
            pass


@app.get("/")
def index():
    return FileResponse(ROOT / "frontend" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/login")
def login_page():
    return FileResponse(ROOT / "frontend" / "login.html", headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=ROOT / "frontend"), name="static")
