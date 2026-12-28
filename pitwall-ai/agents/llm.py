"""Model-service adapter: one message format, native tool calls, timing and usage.

The Strata server speaks the Anthropic Messages protocol and answers one request at a time. Connection settings and the key
come from this project's own `.env` (pitwall-ai/.env, user request 2026-11-13); a
process environment variable overrides the file. No other project's files are read.
The key is never written to traces, reports or error text. A missing usage block is reported as "unknown", never estimated
from characters.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

import httpx

SETTINGS_DIR = Path(__file__).resolve().parents[1]  # pitwall-ai/.env
MODEL = "qwen4-35b-a3b-ud-q5_k_xl"  # the only model in use, on the self-hosted AI server, since 2026-12-27
CONTEXT = 32768  # input plus output tokens
TIMEOUT_S, RETRIES = 300, 2
_one_at_a_time = threading.Lock()  # the server handles one request at a time, whoever in this process sends it
NON_SECRET_SETTINGS = ("LLM_BASE_URL", "LLM_TIMEOUT", "LLM_MAX_TOKENS", "LLM_HARDWARE")


class LLMError(RuntimeError):
    """A model call failed; `code` is llm_unavailable, llm_timeout, llm_http_error, llm_protocol_error,
    llm_wrong_model or llm_too_long. `again`: the same request may work a moment later."""

    def __init__(self, code: str, message: str, again: bool = False):
        super().__init__(message)
        self.code, self.again = code, again


@dataclass
class LLMReply:
    text: str
    tool_calls: list[dict]  # [{"id", "name", "input"}]
    usage: dict | None
    stop_reason: str | None
    model: str | None
    elapsed_s: float
    content: list[dict] = field(default_factory=list)  # text + tool_use blocks to send back

    @property
    def cut_off(self) -> bool:
        return self.stop_reason == "max_tokens"

    def usage_record(self) -> dict | str:
        """Token usage as reported by the service, or the literal string "unknown"."""
        if not isinstance(self.usage, dict):
            return "unknown"
        kept = {k: v for k, v in self.usage.items() if isinstance(v, int) and not isinstance(v, bool)}
        return kept or "unknown"


def assistant_message(reply: LLMReply) -> dict:
    return {"role": "assistant", "content": reply.content or [{"type": "text", "text": reply.text or "（無文字）"}]}


def tool_results_message(results: list[tuple[str, Any, bool]], note: str = "") -> dict:
    """results: (tool_use_id, JSON-serialisable content, is_error). note: what to do next, after the results."""
    return {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": call_id,
         "content": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False),
         **({"is_error": True} if is_error else {})}
        for call_id, content, is_error in results] + ([{"type": "text", "text": note}] if note else [])}


def parse_json_object(text: str) -> dict:
    """A JSON object, optionally inside one Markdown fence or surrounded by prose."""
    clean = (text or "").strip()
    if clean.startswith("```"):
        clean = clean.split("\n", 1)[1] if "\n" in clean else clean[3:]
        clean = clean.rsplit("```", 1)[0].strip()
    try:
        value = json.loads(clean)
    except json.JSONDecodeError:
        start, end = clean.find("{"), clean.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Expected a JSON object")
        value = json.loads(clean[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def read_settings(hub: Path | None = None) -> dict:
    """Non-secret connection settings from pitwall-ai/.env; process environment overrides."""
    settings: dict[str, str] = {}
    env_file = (hub or SETTINGS_DIR) / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() in NON_SECRET_SETTINGS:  # the key line is never read
                settings[key.strip()] = value.strip().strip("\"'")
    if os.environ.get("LLM_BASE_URL"):  # another server: the file's hardware label does not describe it
        settings.pop("LLM_HARDWARE", None)
    for key in NON_SECRET_SETTINGS:
        if os.environ.get(key):
            settings[key] = os.environ[key]
    return settings


KEY_FILE_SETTING = "PITWALL_LLM_KEY_FILE"  # path of the .env holding LLM_API_KEY; "none" disables the file


def api_key(hub: Path | None = None) -> tuple[str, str]:
    """(key, source). Process environment first, then LLM_API_KEY in pitwall-ai/.env (user request
    2026-11-13). The key is only held in memory: never copied, logged, traced or written elsewhere."""
    if os.environ.get("LLM_API_KEY"):
        return os.environ["LLM_API_KEY"], "environment"
    override = os.environ.get(KEY_FILE_SETTING, "")
    if override.lower() == "none":
        return "", "missing"
    env_file = Path(override) if override else (hub or SETTINGS_DIR) / ".env"
    try:
        lines = env_file.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return "", "missing"
    for line in lines:
        name, sep, value = line.partition("=")
        if sep and name.strip() == "LLM_API_KEY" and value.strip().strip("\"'"):
            return value.strip().strip("\"'"), "project_env_file"
    return "", "missing"


class ServerLLM:
    """Synchronous client. One instance may be shared; httpx.Client is thread-safe."""
    supports_token_limit = True

    def __init__(self, base_url: str, model: str, key: str, *, timeout_s: float = TIMEOUT_S,
                 max_tokens: int = 4000, retries: int = RETRIES, transport: httpx.BaseTransport | None = None,
                 hardware: str = "unknown"):
        if not key:
            raise LLMError("llm_unavailable", "未提供模型服務金鑰（環境變數 LLM_API_KEY）。")
        self.base_url, self.model = base_url.rstrip("/"), model
        self.timeout_s, self.max_tokens, self.retries = float(timeout_s), int(max_tokens), retries
        self._checked, self._problem = 0.0, None
        self.reachable = False  # the last check got an answer, whatever it said
        self.hardware = hardware  # label from the settings, not detected
        self._key = key
        self._client = httpx.Client(
            headers={"Authorization": f"Bearer {key}", "x-api-key": key, "anthropic-version": "2023-06-01"},
            timeout=httpx.Timeout(self.timeout_s, connect=8), trust_env=False, transport=transport)

    @classmethod
    def from_env(cls, hub: Path | None = None) -> "ServerLLM":
        key, _ = api_key(hub)
        settings = read_settings(hub)
        if not key or not settings.get("LLM_BASE_URL"):
            raise LLMError("llm_unavailable", "模型服務尚未設定：pitwall-ai/.env 沒有 LLM_API_KEY／LLM_BASE_URL，也沒有設定環境變數 LLM_API_KEY。")
        return cls(settings["LLM_BASE_URL"], MODEL, key,
                   timeout_s=min(float(settings.get("LLM_TIMEOUT", TIMEOUT_S)), TIMEOUT_S),
                   max_tokens=int(settings.get("LLM_MAX_TOKENS", 4000)),
                   hardware=settings.get("LLM_HARDWARE") or "unknown")

    def describe(self) -> dict:
        """Goes into traces and reports, so the server address is left out."""
        return {"provider": "strata_messages_api", "model": self.model, "hardware": self.hardware,
                "timeout_s": self.timeout_s, "max_tokens": self.max_tokens, "temperature": 0}

    def redact(self, text: str) -> str:
        return text.replace(self._key, "[REDACTED]")

    def problem(self, max_age_s: float = 30) -> str | None:
        """Why the server cannot be used now, or None. It answers with whatever model is loaded, without an error, so the name is checked."""
        if not self._checked or time.monotonic() - self._checked > max_age_s:
            try:
                self.reachable = False
                health = self._client.get(self.base_url + "/health", timeout=5)
                self.reachable = True
                loaded = health.json().get("model") if health.is_success else None
                self._problem = (f"AI 伺服器沒有正常回應（HTTP {health.status_code}）" if not health.is_success
                                 else None if loaded == self.model else f"AI 伺服器現在載入的是 {loaded}，不是 {self.model}")
            except (httpx.HTTPError, ValueError, AttributeError):
                self._problem = "連不上 AI 伺服器"
            self._checked = time.monotonic()
        return self._problem

    def _fit(self, body: dict) -> None:
        """Input plus output must stay within CONTEXT. A token is at least about one character, so most requests need no counting."""
        if len(json.dumps([body["system"], body["messages"], body.get("tools")], ensure_ascii=False)) + body["max_tokens"] <= CONTEXT:
            return
        try:
            asked = {k: body[k] for k in ("model", "system", "messages", "tools") if k in body}
            size = int(self._client.post(self.base_url + "/v1/messages/count_tokens", json=asked, timeout=15).json()["input_tokens"])
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return  # not countable now: the server decides
        if size >= CONTEXT:
            raise LLMError("llm_too_long", "這題要讀的內容太長，AI 讀不完，請問得小一點。")
        body["max_tokens"] = min(body["max_tokens"], CONTEXT - size)

    def chat(self, system: str, messages: list[dict], tools: list[dict] | None = None,
             timeout_s: float | None = None, max_tokens: int | None = None, *, tool_choice: dict | None = None,
             on_text=None) -> LLMReply:
        """`on_text(piece)` streams the reply text as it is written; the returned reply is the same either way."""
        body = {"model": self.model, "max_tokens": min(self.max_tokens, max_tokens or self.max_tokens), "temperature": 0,
                "stream": on_text is not None, "system": system, "messages": messages,
                "thinking": {"type": "disabled"}}  # the server thinks first unless told not to, which is slow
        if tools:
            body["tools"] = tools
        if tool_choice:
            body["tool_choice"] = tool_choice
        shown = []  # text already on the screen cannot be taken back, so such a reply is not asked for again

        def show(piece: str) -> None:
            shown.append(piece)
            on_text(piece)

        with _one_at_a_time:
            self._fit(body)
            for attempt in range(self.retries + 1):
                try:
                    reply = self._send(body, timeout_s or self.timeout_s, show if on_text is not None else None)
                    break
                except LLMError as exc:
                    if not exc.again or shown or attempt == self.retries:
                        tried = f"，重試 {attempt} 次仍然失敗，請稍後再問" if exc.again and attempt else ""
                        raise LLMError(exc.code, f"{exc}{tried}") from exc
                    time.sleep(1 + attempt)
        if reply.model and reply.model != self.model:
            raise LLMError("llm_wrong_model", f"AI 伺服器現在載入的是 {reply.model}，不是 {self.model}")
        return reply

    def _send(self, body: dict, seconds: float, on_text) -> LLMReply:
        started = time.perf_counter()
        try:
            limit = httpx.Timeout(seconds, connect=8)
            if on_text is not None:
                return self._stream(body, limit, on_text, started)
            response = self._client.post(self.base_url + "/v1/messages", json=body, timeout=limit)
        except httpx.TimeoutException as exc:
            raise LLMError("llm_timeout", f"AI 伺服器 {seconds:.0f} 秒內沒有回應", again=True) from exc
        except httpx.HTTPError as exc:
            raise LLMError("llm_unavailable", "連不上 AI 伺服器", again=True) from exc
        elapsed = time.perf_counter() - started
        if not response.is_success:
            raise self._refused(response)
        try:
            data = response.json()
            blocks = data.get("content") or []
            content, calls, texts = [], [], []
            for block in blocks:
                if block.get("type") == "text" and block.get("text"):
                    texts.append(block["text"])
                    content.append({"type": "text", "text": block["text"]})
                elif block.get("type") == "tool_use":
                    if not isinstance(block.get("input"), dict) or not block.get("name") or not block.get("id"):
                        raise ValueError("malformed tool_use block")
                    calls.append({"id": block["id"], "name": block["name"], "input": block["input"]})
                    content.append({"type": "tool_use", "id": block["id"], "name": block["name"], "input": block["input"]})
        except (ValueError, AttributeError, TypeError) as exc:
            raise LLMError("llm_protocol_error", f"模型服務回應格式不符：{exc}") from exc
        return LLMReply(text="\n".join(texts).strip(), tool_calls=calls, usage=data.get("usage"),
                        stop_reason=data.get("stop_reason"), model=data.get("model"), elapsed_s=elapsed, content=content)

    def _refused(self, response: httpx.Response) -> LLMError:
        busy = response.status_code in (429, 502, 503, 504)  # overloaded or starting
        return LLMError("llm_http_error", self.redact(f"AI 伺服器回覆錯誤（HTTP {response.status_code}）：{response.text[:300]}"), again=busy)

    def _stream(self, body: dict, limit, on_text, started: float) -> LLMReply:
        """Text only: tool calls are always requested without streaming."""
        texts, usage, stop, model = [], {}, None, None
        deadline = started + (limit.read or self.timeout_s)
        with self._client.stream("POST", self.base_url + "/v1/messages", json=body, timeout=limit) as response:
            if not response.is_success:
                response.read()
                raise self._refused(response)
            for line in response.iter_lines():
                if time.perf_counter() > deadline:
                    raise LLMError("llm_timeout", f"AI 伺服器 {limit.read:.0f} 秒內沒有回應", again=True)
                if not line.startswith("data:") or line[5:].strip() in ("", "[DONE]"):
                    continue
                try:
                    event = json.loads(line[5:])
                except ValueError as exc:
                    raise LLMError("llm_protocol_error", "模型服務串流格式不符") from exc
                kind = event.get("type")
                if kind == "message_start":
                    model = event["message"].get("model")
                    usage.update(event["message"].get("usage") or {})
                elif kind == "content_block_delta" and event["delta"].get("text"):
                    texts.append(event["delta"]["text"])
                    on_text(event["delta"]["text"])
                elif kind == "message_delta":
                    stop = event["delta"].get("stop_reason")
                    usage.update(event.get("usage") or {})
                elif kind == "error":
                    raise LLMError("llm_http_error", self.redact(str(event.get("error"))[:300]))
        text = "".join(texts).strip()
        return LLMReply(text=text, tool_calls=[], usage=usage or None, stop_reason=stop, model=model, elapsed_s=time.perf_counter() - started,
                        content=[{"type": "text", "text": text}] if text else [])

    def models(self) -> list[str]:
        response = self._client.get(self.base_url + "/v1/models")
        response.raise_for_status()
        return [m.get("id") for m in response.json().get("data", [])]

    def close(self) -> None:
        self._client.close()
