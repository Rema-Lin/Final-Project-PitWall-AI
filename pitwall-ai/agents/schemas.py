"""Shared strict tool arguments. Unknown arguments fail closed."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class EmptyArgs(StrictArgs):
    pass


class StateArgs(StrictArgs):
    session_id: Annotated[str, Field(min_length=3, max_length=100)]
    driver: Annotated[str, Field(pattern=r"^[A-Z]{3}$")]
    as_of_lap: Annotated[int, Field(ge=1, le=100)]


class Scenario(StrictArgs):
    kind: Literal["SC", "VSC", "RED"]
    start_lap: Annotated[int, Field(ge=1, le=100)]
    end_lap: Annotated[int, Field(ge=1, le=100)]


class Stop(StrictArgs):
    lap: Annotated[int, Field(ge=1, le=100)]
    compound: Literal["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]


class PredictionArgs(StateArgs):
    horizon: Annotated[int, Field(ge=1, le=60)] = 10
    compound: Literal["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"] | None = None
    model: Literal["linear", "xgboost"] = "xgboost"


class SimulationArgs(StateArgs):
    stops: Annotated[list[Stop], Field(max_length=2)]
    model: Literal["linear", "xgboost"] = "xgboost"
    scenario: Scenario | None = None


class ComparisonArgs(StateArgs):
    model: Literal["linear", "xgboost"] = "xgboost"
    scenario: Scenario | None = None
    search_window: Annotated[int, Field(ge=1, le=15)] = 15
    max_stops: Annotated[int, Field(ge=0, le=2)] = 2


class MonteCarloArgs(ComparisonArgs):
    samples: Annotated[int, Field(ge=200, le=5000)] = 1000
    seed: Annotated[int, Field(ge=0, le=2**31 - 1)] = 20261112
    candidates: Annotated[int, Field(ge=2, le=8)] = 5


class FieldArgs(StateArgs):
    rival_policy: Literal["model_best", "actual"] = "model_best"
    scenario: Scenario | None = None
    model: Literal["linear", "xgboost"] = "xgboost"


class FieldMonteCarloArgs(StateArgs):
    scenario: Scenario | None = None
    model: Literal["linear", "xgboost"] = "xgboost"
    samples: Annotated[int, Field(ge=200, le=2000)] = 1000
    seed: Annotated[int, Field(ge=0, le=2**31 - 1)] = 20261112
    candidates: Annotated[int, Field(ge=2, le=6)] = 5
    random_events: bool = True


class FieldSimulationArgs(StateArgs):
    stops: Annotated[list[Stop], Field(max_length=2)]
    rival_policy: Literal["model_best", "actual"] = "model_best"
    scenario: Scenario | None = None
    model: Literal["linear", "xgboost"] = "xgboost"


class RenderArgs(StateArgs):
    stops: Annotated[list[Stop], Field(max_length=2)] | None = None
    model: Literal["linear", "xgboost"] = "xgboost"
    scenario: Scenario | None = None


class ReviewArgs(StateArgs):
    include_strategy: bool = False
    own_stops: Annotated[list[Stop], Field(max_length=2)] | None = None
    include_events: bool = False


Season = Annotated[int, Field(ge=2022, le=2026)]
Compound = Literal["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]


class HistoryArgs(StrictArgs):
    """A question about past races, as fixed choices only."""
    subject: Literal["pit_stops", "stints", "undercuts", "safety_car_choices", "race_results", "safety_cars"]
    measure: Literal["count", "average_places_lost", "average_lap", "average_laps", "longest_laps", "success_rate", "pit_share", "average_finish", "wins",
                     "podiums", "points", "retirements", "average_stops", "average_gained", "most_gained", "race_share", "average_start_lap"]
    group_by: Literal["none", "season", "race", "track", "driver", "team", "compound", "flag"] = "none"
    seasons: Annotated[list[Season], Field(max_length=5)] = []
    tracks: Annotated[list[str], Field(max_length=10)] = []
    drivers: Annotated[list[Annotated[str, Field(pattern=r"^[A-Z]{3}$")]], Field(max_length=10)] = []
    teams: Annotated[list[str], Field(max_length=10)] = []
    compounds: Annotated[list[Compound], Field(max_length=5)] = []
    flags: Annotated[list[Literal["GREEN", "SC", "VSC", "RED"]], Field(max_length=4)] = []
    weather: Literal["any", "rain", "dry"] = "any"
    nth: Annotated[int, Field(ge=1, le=9)] | None = None
    finish_within: Annotated[int, Field(ge=1, le=22)] | None = None
    lap_from: Annotated[int, Field(ge=1, le=100)] | None = None
    lap_to: Annotated[int, Field(ge=1, le=100)] | None = None
    order: Literal["desc", "asc"] = "desc"
    limit: Annotated[int, Field(ge=1, le=40)] = 5
    min_cases: Annotated[int, Field(ge=1, le=100)] = 3


TOOL_SCHEMAS = {
    "list_races": EmptyArgs,
    "get_race_state": StateArgs,
    "get_stint_history": StateArgs,
    "predict_lap_times": PredictionArgs,
    "simulate_strategy": SimulationArgs,
    "compare_strategies": ComparisonArgs,
    "run_monte_carlo": MonteCarloArgs,
    "render_scenario": RenderArgs,
    "optimize_race_time": FieldArgs,
    "simulate_field": FieldSimulationArgs,
    "run_field_monte_carlo": FieldMonteCarloArgs,
    "short_term_outlook": StateArgs,
    "blind_review": ReviewArgs,
    "query_history": HistoryArgs,
}


# 工具說明與 schema 同檔維護；MCP Server、Agent 與評估腳本都從這裡讀取。
TOOL_DESCRIPTIONS = {
    "list_races": "列出本機賽事、車手及是否支援試算；不需參數。",
    "get_race_state": "查指定賽事與車手在已完成決策圈的輪胎、胎齡與近期圈速；只讀截至該圈資料。",
    "get_stint_history": "查截至決策圈的輪胎 stint 歷程、已觀察進站圈；不含未來進站。",
    "predict_lap_times": "從決策圈狀態預測未來 horizon 圈的單圈時間；預設沿用目前這套胎。compound 代表「換上一套全新的這種胎」（胎齡從 1 起算），只有使用者要問換上某種胎時才填；只問接下來幾圈的圈速時不要填，也不要填目前的配方。",
    "simulate_strategy": "試算使用者指定 stops 的單車策略，不計全場交通；換胎發生在指定圈結束後，最多兩次。",
    "compare_strategies": "比較合法換胎策略的單車剩餘時間；用於一般策略比較或明確只看單車的比較。",
    "run_monte_carlo": "單車策略的 Monte Carlo：用圈速模型的歷史誤差與進站損失變動重複抽樣，比較前幾名候選方案的剩餘時間 P5–P95 與「方案 A 比 B 快」的模擬機率；不含安全車、事故、天氣與交通，不是贏得比賽的機率。",
    "render_scenario": "取得截至決策圈的歷史重播資料；有指定 stops 時再附該替代方案的單車示意重播。",
    "optimize_race_time": "搜尋我方預期完賽時間最短的進站圈與輪胎，包含全場跟車/超車交通損失；model_best 是即時決策，actual 是有未來對手資料的賽後檢討。",
    "simulate_field": "將使用者指定 stops 放進全場多車模擬，計算含交通的完賽時間與重播；不替使用者重新搜尋方案。",
    "run_field_monte_carlo": "全場（含交通）Monte Carlo：先做含交通的完賽時間搜尋，再對前幾名方案重複整場模擬；每次抽樣每台車的圈速誤差、進站時間，以及依 2022–2024 年紀錄估計的隨機安全車／VSC 與對手退賽（random_events=false 可關閉），遇到安全車時各車依自己的模型時間決定是否提早進站。回報完賽時間 P5–P95、卡車損失與「方案 A 比 B 快」的模擬機率。只做即時決策；不是勝率、名次或積分機率。約 10–20 秒。",
    "short_term_outlook": "只用當下資料回答三個短期問題：現在進站會排第幾、前後對手 5 圈內會不會進站、先進站能不能超過前車。每題附盲測成績（reliability）與簡單規則的答案。只適用乾地；雨戰、安全車、紅旗時回覆不適用的原因。",
    "blind_review": "賽後對答案（hindsight_review）：把 short_term_outlook 當時的答案和真實結果對照。include_strategy=true 時，再把當時的整場建議與當年實際策略並列；差距不到 10 秒算差不多；後來下雨、紅旗、退賽或當下算不出建議時不能比。own_stops 可再加一個使用者自己選的進站方案一起比。include_events=true 時再附整場事件（進站、名次變化與原因分類、安全車、處罰、結果）。不可用於當下決策。",
    "query_history": "跨場歷史統計，只能用固定選單，不是預測。subject 選資料：pit_stops 進站換胎、stints 每套輪胎用幾圈、undercuts 先進站是否超過前車、safety_car_choices 安全車時有沒有進站、race_results 比賽結果、safety_cars 安全車與紅旗出現紀錄。measure 選算法，group_by 選分組，其餘欄位是篩選條件；nth 是第幾次進站或第幾套輪胎（1＝起跑胎），finish_within=1 是冠軍；average_gained、most_gained 從第 1 圈結束算到完賽（資料沒有起跑排位）。選單沒有的條件會被拒絕。",
}


def tool_specs(names=None) -> list[dict]:
    """Anthropic-format native tool definitions built from the shared schemas."""
    names = list(TOOL_SCHEMAS) if names is None else list(names)
    return [{"name": name, "description": TOOL_DESCRIPTIONS[name],
             "input_schema": TOOL_SCHEMAS[name].model_json_schema()} for name in names]
