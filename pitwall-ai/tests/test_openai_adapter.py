"""Protocol preparation with a fake in-process transport; never connects a local GPU."""
import json

import httpx
import pytest

from agents.llm import assistant_message, tool_results_message, LLMError
from agents.openai_adapter import OpenAICompatibleLLM


def test_compatible_native_tool_roundtrip_and_token_cap():
    seen = []
    def handler(request):
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        seen.append(body)
        if len(seen) == 1:
            assert body["max_tokens"] == 300
            assert body["tools"][0]["function"]["name"] == "example"
            return httpx.Response(200, json={"choices": [{"message": {"content": None, "tool_calls": [
                {"id": "t1", "function": {"name": "example", "arguments": '{"lap":20}'}}]}, "finish_reason": "tool_calls"}]})
        assert body["messages"][2]["tool_calls"][0]["id"] == "t1"
        assert body["messages"][3] == {"role": "tool", "tool_call_id": "t1", "content": '{"ok": true}'}
        return httpx.Response(200, json={"choices": [{"message": {"content": "完成"}, "finish_reason": "stop"}],
                                        "usage": {"prompt_tokens": 10, "completion_tokens": 2}})
    llm = OpenAICompatibleLLM("http://mock.invalid/v1", "mock", "synthetic", transport=httpx.MockTransport(handler))
    try:
        first = llm.chat("system", [{"role": "user", "content": "query"}], [
            {"name": "example", "description": "test", "input_schema": {"type": "object"}}], max_tokens=300)
        final = llm.chat("system", [{"role": "user", "content": "query"}, assistant_message(first),
                                   tool_results_message([("t1", {"ok": True}, False)])])
        assert final.text == "完成" and final.usage_record()["completion_tokens"] == 2
        assert llm.describe()["deployment_verified"] is False
    finally:
        llm.close()


def test_compatible_malformed_response_fails_closed():
    llm = OpenAICompatibleLLM("http://mock.invalid", "mock", "synthetic", transport=httpx.MockTransport(
        lambda _: httpx.Response(200, json={"choices": []})))
    try:
        with pytest.raises(LLMError, match="Invalid compatible response"):
            llm.chat("system", [])
    finally:
        llm.close()
