"""Preparation for an OpenAI-compatible chat endpoint. No local runtime is started or connected.

The current application continues to use ServerLLM. This explicit adapter shares its
normalised reply format and is verified with httpx.MockTransport only.
"""
import json
import time

import httpx

from agents.llm import ServerLLM, LLMError, LLMReply


def convert_messages(system, messages):
    converted = [{"role": "system", "content": system}]
    for message in messages:
        blocks = message["content"]
        if isinstance(blocks, str):
            converted.append(dict(message))
            continue
        text, calls = [], []
        for block in blocks:
            if block["type"] == "text":
                text.append(block["text"])
            elif block["type"] == "tool_use":
                calls.append({"id": block["id"], "type": "function", "function": {
                    "name": block["name"], "arguments": json.dumps(block["input"], ensure_ascii=False)}})
            elif block["type"] == "tool_result":
                converted.append({"role": "tool", "tool_call_id": block["tool_use_id"], "content": block["content"]})
            else:
                raise LLMError("llm_protocol_error", "Unsupported message content type")
        if text or calls:
            converted.append({"role": message["role"], "content": "\n".join(text) or None,
                              **({"tool_calls": calls} if calls else {})})
    return converted


class OpenAICompatibleLLM(ServerLLM):
    def describe(self):
        return {**super().describe(), "provider": "openai_compatible_chat_completions", "deployment_verified": False}

    def chat(self, system, messages, tools=None, timeout_s=None, max_tokens=None):
        body = {"model": self.model, "temperature": 0, "stream": False, "reasoning_effort": "none",  # thinking off, as in ServerLLM
                "max_tokens": min(self.max_tokens, max_tokens or self.max_tokens),
                "messages": convert_messages(system, messages)}
        if tools:
            body["tools"] = [{"type": "function", "function": {"name": tool["name"], "description": tool["description"],
                              "parameters": tool["input_schema"]}} for tool in tools]
        base = self.base_url if self.base_url.endswith("/v1") else self.base_url + "/v1"
        started = time.perf_counter()
        try:
            response = self._client.post(base + "/chat/completions", json=body,
                                         timeout=httpx.Timeout(timeout_s or self.timeout_s, connect=8))
        except httpx.TimeoutException as exc:
            raise LLMError("llm_timeout", "Compatible endpoint timed out") from exc
        except httpx.HTTPError as exc:
            raise LLMError("llm_unavailable", "Compatible endpoint unavailable") from exc
        if not response.is_success:
            raise LLMError("llm_http_error", self.redact(f"HTTP {response.status_code}: {response.text[:300]}"))
        try:
            data = response.json()
            choice = data["choices"][0]
            message = choice["message"]
            text = message.get("content") or ""
            if not isinstance(text, str):
                raise ValueError("Expected text content")
            calls = []
            for call in message.get("tool_calls") or []:
                arguments = json.loads(call["function"]["arguments"])
                if not isinstance(arguments, dict):
                    raise ValueError("Tool arguments must be objects")
                calls.append({"id": call["id"], "name": call["function"]["name"], "input": arguments})
            content = ([{"type": "text", "text": text}] if text else []) + [
                {"type": "tool_use", **call} for call in calls]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("llm_protocol_error", "Invalid compatible response") from exc
        return LLMReply(text, calls, data.get("usage"), choice.get("finish_reason"), data.get("model"),
                        time.perf_counter() - started, content)
