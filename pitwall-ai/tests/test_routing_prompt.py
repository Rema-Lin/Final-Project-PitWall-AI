"""The compact routing prompt keeps every tool validation constraint; no model is called."""
import json

from scripts import routing_prompt


def test_compact_prompt_reconstructs_every_tool_validation_schema():
    """Sharing fields must preserve render_scenario's optional stops override."""
    def without_titles(value):
        if isinstance(value, dict):
            return {key: without_titles(item) for key, item in value.items() if key != "title"}
        if isinstance(value, list):
            return [without_titles(item) for item in value]
        return value

    catalog = [{"session_id": "fixture_session", "supported": False,
                "drivers": ["VER"], "unsupported_reasons": ["synthetic fixture"]}]
    compact = json.loads(routing_prompt.compact_router_prompt(catalog).rsplit("\n", 1)[1])
    original = {tool["name"]: without_titles(tool["input_schema"])
                for tool in routing_prompt.schema_tools()}
    assert {tool["name"] for tool in compact["tools"]} == original.keys()
    for tool in compact["tools"]:
        schema = original[tool["name"]]
        overrides = tool.get("property_schema_overrides", {})
        restored_properties = {name: overrides.get(name, compact["properties_shared_by_name"][name])
                               for name in tool["allowed"]}
        assert restored_properties == schema["properties"], tool["name"]
        assert tool["required"] == schema.get("required", []), tool["name"]
        assert compact["extra_arguments_allowed"] == schema["additionalProperties"], tool["name"]
        assert schema["type"] == "object", tool["name"]
        for name, definition in schema.get("$defs", {}).items():
            assert compact["$defs"][name] == definition, (tool["name"], name)
    # This deliberately narrows catalog context; drivers/reasons were not schema constraints.
    assert compact["sessions"] == {"fixture_session": {"supported": False}}
