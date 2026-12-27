"""The model client against a fake server: one request at a time, retries, clear errors, the right model."""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

import agents.llm as module
from agents.llm import CONTEXT, MODEL, LLMError, ServerLLM

ASK = ("s", [{"role": "user", "content": "q"}])


def reply(text="好", stop="end_turn", model=MODEL):
    return httpx.Response(200, json={"model": model, "stop_reason": stop, "content": [{"type": "text", "text": text}], "usage": {"input_tokens": 1, "output_tokens": 1}})


def client(monkeypatch, handler):
    monkeypatch.setattr(module, "time", type("Clock", (), {"sleep": staticmethod(lambda s: None), "perf_counter": time.perf_counter, "monotonic": time.monotonic}))
    return ServerLLM("http://server", MODEL, "secret-key", transport=httpx.MockTransport(handler))


@pytest.mark.parametrize("problem,code,words", [(httpx.ConnectError("no"), "llm_unavailable", "連不上 AI 伺服器"), (httpx.ReadTimeout("slow"), "llm_timeout", "300 秒內沒有回應")])
def test_two_retries_then_a_clear_message(monkeypatch, problem, code, words):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) in (3, 4, 5, 6):
            if len(calls) == 3:
                return reply()
        raise problem
    llm = client(monkeypatch, handler)
    assert llm.chat(*ASK).text == "好" and len(calls) == 3
    calls[:] = [None] * 3
    with pytest.raises(LLMError) as failed:
        llm.chat(*ASK)
    assert len(calls) == 6 and failed.value.code == code and words in str(failed.value) and "重試 2 次" in str(failed.value)


def test_a_refused_request_is_not_repeated_and_the_key_stays_out(monkeypatch):
    calls = []
    llm = client(monkeypatch, lambda request: calls.append(1) or httpx.Response(401, text="bad secret-key"))
    with pytest.raises(LLMError) as failed:
        llm.chat(*ASK)
    assert len(calls) == 1 and "401" in str(failed.value) and "secret-key" not in str(failed.value)


def test_another_model_is_noticed(monkeypatch):
    llm = client(monkeypatch, lambda request: httpx.Response(200, json={"status": "ok", "model": "other"}) if request.url.path == "/health" else reply(model="other"))
    assert "other" in llm.problem() and MODEL in llm.problem()
    with pytest.raises(LLMError) as failed:
        llm.chat(*ASK)
    assert failed.value.code == "llm_wrong_model"
    assert client(monkeypatch, lambda request: httpx.Response(200, json={"status": "ok", "model": MODEL})).problem() is None

    def down(request):
        raise httpx.ConnectError("no")
    assert client(monkeypatch, down).problem() == "連不上 AI 伺服器"


def test_a_cut_off_answer_is_marked(monkeypatch):
    assert client(monkeypatch, lambda request: reply(stop="max_tokens")).chat(*ASK).cut_off
    assert not client(monkeypatch, lambda request: reply()).chat(*ASK).cut_off


def test_input_plus_output_stays_inside_the_limit(monkeypatch):
    sent, size = [], {"n": CONTEXT - 500}

    def handler(request):
        if request.url.path.endswith("count_tokens"):
            return httpx.Response(200, json={"input_tokens": size["n"]})
        sent.append(json.loads(request.content))
        return reply()
    llm, long = client(monkeypatch, handler), [{"role": "user", "content": "長" * CONTEXT}]
    llm.chat("s", long, max_tokens=1200)
    assert sent[0]["max_tokens"] == 500 and sent[0]["thinking"] == {"type": "disabled"}
    size["n"] = CONTEXT
    with pytest.raises(LLMError) as failed:
        llm.chat("s", long, max_tokens=1200)
    assert failed.value.code == "llm_too_long" and len(sent) == 1


def test_only_one_request_at_a_time_across_clients(monkeypatch):
    now, most, guard = [0], [0], threading.Lock()

    def handler(request):
        with guard:
            now[0] += 1; most[0] = max(most[0], now[0])
        time.sleep(.02)
        with guard:
            now[0] -= 1
        return reply()
    clients = [client(monkeypatch, handler) for _ in range(6)]
    with ThreadPoolExecutor(6) as pool:
        assert [r.text for r in pool.map(lambda llm: llm.chat(*ASK), clients)] == ["好"] * 6
    assert most[0] == 1
