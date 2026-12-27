"""Tool transports for the agent runtime.

`MCPToolClient` is the application's MCP client: the official SDK ClientSession
over stdio to `mcp_server.server`. `DirectToolClient` calls the same service in
process and exists for tests and for the MCP-versus-direct latency comparison.
Both return the service's result envelope.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]


def _rejected(name: str, message: str, code: str = "invalid_arguments") -> dict:
    return {"ok": False, "tool": name, "trace_id": uuid.uuid4().hex, "data_cutoff_lap": None,
            "error": {"code": code, "message": message[:600]}, "data": None, "elapsed_ms": 0.0}


class DirectToolClient:
    transport = "direct_function_call"

    def __init__(self, service=None):
        if service is None:
            from agents.service import PitWallService
            service = PitWallService()
        self.service = service

    def call_tool(self, name: str, arguments: dict) -> dict:
        return self.service.call_tool(name, arguments)

    def describe(self) -> dict:
        return {"transport": self.transport}

    def close(self) -> None:
        pass


class MCPToolClient:
    """Synchronous facade over one long-lived official-SDK stdio session."""

    transport = "mcp_stdio_official_sdk_client"

    def __init__(self, root: Path | None = None, call_timeout_s: float = 60):
        self.root = Path(root) if root else ROOT
        self.call_timeout_s = call_timeout_s
        self._loop: asyncio.AbstractEventLoop | None = None
        self._session = None
        self._stop: asyncio.Event | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._lock = threading.Lock()  # one request at a time on the pipe
        self.server_info: dict = {}

    def start(self) -> "MCPToolClient":
        if self._thread and self._thread.is_alive():
            return self
        self._ready.clear()
        self._error = None
        self._thread = threading.Thread(target=self._run, name="pitwall-mcp-client", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=45) or self._error is not None:
            raise RuntimeError(f"MCP server did not start: {self._error!r}")
        return self

    def _run(self) -> None:
        try:
            asyncio.run(self._main())
        except BaseException as exc:  # surfaced to start()/call_tool()
            self._error = exc
            self._ready.set()

    async def _main(self) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env.pop("LLM_API_KEY", None)  # the numerical server never needs the model credential
        params = StdioServerParameters(command=sys.executable, args=["-X", "utf8", "-m", "mcp_server.server"],
                                       cwd=str(self.root), env=env)
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                init = await session.initialize()
                self.server_info = {"name": init.serverInfo.name, "version": init.serverInfo.version,
                                    "protocol_version": str(init.protocolVersion)}
                self._session = session
                self._ready.set()
                await self._stop.wait()
        self._session = None

    def _submit(self, coroutine_factory, timeout: float | None = None):
        self.start()
        with self._lock:
            future = asyncio.run_coroutine_threadsafe(coroutine_factory(self._session), self._loop)
            return future.result(timeout=timeout or self.call_timeout_s)

    def call_tool(self, name: str, arguments: dict) -> dict:
        started = time.perf_counter()
        try:
            result = self._submit(lambda s: s.call_tool(name, arguments))
        except TimeoutError:
            return _rejected(name, f"MCP 工具逾時（{self.call_timeout_s:.0f} 秒）", "tool_timeout")
        except Exception as exc:
            return _rejected(name, f"MCP 傳輸失敗：{type(exc).__name__}: {exc}", "mcp_transport_error")
        text = next((c.text for c in result.content if getattr(c, "type", "") == "text"), "")
        if result.isError:
            return _rejected(name, text or "MCP server rejected the call")
        payload = result.structuredContent
        if payload is None:
            payload = json.loads(text)
        payload = payload.get("result", payload)
        payload["mcp_round_trip_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return payload

    def list_tools(self) -> list[dict]:
        result = self._submit(lambda s: s.list_tools())
        return [{"name": t.name, "description": t.description, "input_schema": t.inputSchema} for t in result.tools]

    def list_resources(self) -> list[str]:
        return [str(r.uri) for r in self._submit(lambda s: s.list_resources()).resources]

    def read_resource(self, uri: str) -> str:
        result = self._submit(lambda s: s.read_resource(uri))
        return "".join(getattr(c, "text", "") for c in result.contents)

    def get_prompt(self, name: str, arguments: dict) -> str:
        result = self._submit(lambda s: s.get_prompt(name, arguments))
        return "\n".join(getattr(m.content, "text", "") for m in result.messages)

    def describe(self) -> dict:
        return {"transport": self.transport, "server": self.server_info}

    def close(self) -> None:
        if self._loop and self._stop and self._thread and self._thread.is_alive():
            self._loop.call_soon_threadsafe(self._stop.set)
            self._thread.join(timeout=10)
        self._thread = None
