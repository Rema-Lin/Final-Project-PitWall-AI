"""Compact tool-routing prompt, checked against the tool schemas by an offline test."""
from __future__ import annotations

import json

from agents.schemas import TOOL_SCHEMAS
from scripts.routing_cases import TOOL_DESCRIPTIONS, ROUTING_RULES, SCOPE_RULES


def schema_tools(names=None):
    names = list(TOOL_SCHEMAS) if names is None else names
    result = [{"name": name, "description": TOOL_DESCRIPTIONS[name],
               "input_schema": TOOL_SCHEMAS[name].model_json_schema()} for name in names]
    result.append({"name": "ask_clarification", "description": "缺少必要資料時，先向使用者追問，不猜測。",
                   "input_schema": {"type": "object", "properties": {"question": {"type": "string", "minLength": 1}},
                                    "required": ["question"], "additionalProperties": False}})
    return result


def compact_router_prompt(catalog: list[dict]) -> str:
    """Share identical property schemas; preserve every validation constraint."""
    def without_titles(value):
        if isinstance(value, dict):
            return {k: without_titles(v) for k, v in value.items() if k != "title"}
        if isinstance(value, list):
            return [without_titles(v) for v in value]
        return value
    properties, definitions, specs = {}, {}, []
    for tool in schema_tools():
        schema = without_titles(tool["input_schema"])
        definitions.update(schema.get("$defs", {}))
        overrides = {}
        for name, prop in schema["properties"].items():
            if name in properties and properties[name] != prop:
                overrides[name] = prop
            else:
                properties[name] = prop
        spec = {"name": tool["name"], "description": tool["description"],
                "required": schema.get("required", []), "allowed": list(schema["properties"])}
        if overrides:
            spec["property_schema_overrides"] = overrides
        specs.append(spec)
    compact = {"properties_shared_by_name": properties, "$defs": definitions,
               "extra_arguments_allowed": False, "tools": specs,
               "sessions": {race["session_id"]: {"supported": race["supported"], **({"strategy_available": race["strategy_available"], "strategy_mode": race.get("strategy_mode")} if "strategy_available" in race else {})} for race in catalog}}
    return (ROUTING_RULES + '\n' + SCOPE_RULES + '\n只輸出一個 JSON：{"tool":"工具名稱","arguments":{...}}。'
            '\n下列規格把同名參數的 schema 共用，各工具僅能使用其 allowed 欄位且必須提供 required。'
            '工具有 property_schema_overrides 時，以其覆寫的欄位規格優先。'
            'session_id 是否支援列於 sessions；車手存在與策略合法性仍由工具核驗。\n'
            + json.dumps(compact, ensure_ascii=False, separators=(",", ":")))
