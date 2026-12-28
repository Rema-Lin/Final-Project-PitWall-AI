"""Several people logged in: one of them calculates, the others are told that someone or the admin is testing, never the name. Questions to the AI wait in line."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

import backend.app as backend
from backend import accounts, turn

CTX = {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20}
HEAVY = [("GET", "/api/review", {"params": CTX}), ("POST", "/api/plan", {"json": {**CTX, "stops": []}}), ("POST", "/api/montecarlo", {"json": CTX}),
         ("POST", "/api/field/montecarlo", {"json": CTX})]
QUESTION = {**CTX, "question": "現在該進站嗎？", "analysis_id": "abcdef12-turn"}


@pytest.fixture
def people(monkeypatch):
    monkeypatch.setattr(accounts, "user_of", accounts.real_user_of)
    monkeypatch.setattr(accounts, "_failures", [])
    accounts.take_over()

    def log_in(name):
        client = TestClient(backend.app)
        assert client.post("/api/login", json={"name": name, "password": "secret"}).status_code == 200
        return client
    return log_in("Ann"), log_in("Bob")


@pytest.fixture
def slow(monkeypatch):
    """Calculations that last until the test lets them end, counting how many run at the same time."""
    state = {"now": 0, "most": 0, "calls": 0, "started": threading.Event(), "end": threading.Event()}
    guard = threading.Lock()

    def work(*args, **kwargs):
        with guard:
            state["now"] += 1; state["calls"] += 1; state["most"] = max(state["most"], state["now"])
        state["started"].set()
        assert state["end"].wait(20)
        with guard:
            state["now"] -= 1
        return {"ok": True, "status": "answered"}
    monkeypatch.setattr(backend, "service", lambda: type("Service", (), {"call_tool": work})())
    monkeypatch.setattr(backend, "_answer", work)
    return state


def test_everybody_else_is_told_that_the_admin_is_testing(people, slow):
    ann, bob = people
    with ThreadPoolExecutor() as pool:
        running = pool.submit(ann.post, "/api/field/montecarlo", json=CTX)
        assert slow["started"].wait(10)
        for method, path, body in HEAVY:
            refused = bob.request(method, path, **body)
            said = refused.json()
            assert refused.status_code == 409 and said["detail"] == "管理員正在測試，請稍後再試", path
        assert "你上一次的計算還沒跑完" in ann.get("/api/review", params=CTX).json()["detail"], "a second window of the same person waits too"
        assert bob.get("/api/evaluation").status_code == 200, "looking around is still possible"
        assert bob.post("/api/agent/warm").json() == {"tools": False, "model": False}
        slow["end"].set()
        assert running.result().status_code == 200
    assert slow["calls"] == slow["most"] == 1


def test_the_gpu_badge_does_not_keep_the_system_taken(people, monkeypatch):
    ann, _ = people
    monkeypatch.setattr(backend, "model_problem", lambda **kwargs: None)
    monkeypatch.setitem(turn._now, "user", "Ann")
    monkeypatch.setitem(turn._now, "seen", 1.0)
    assert ann.get("/api/gpu").status_code == 200 and turn._now["seen"] == 1.0
    assert ann.get("/api/me").status_code == 200 and turn._now["seen"] > 1.0


def test_questions_wait_in_line_and_show_their_place(people, slow):
    ann, bob = people
    with ThreadPoolExecutor() as pool:
        running = pool.submit(ann.post, "/api/montecarlo", json=CTX)
        assert slow["started"].wait(10)
        with bob.websocket_connect("/ws/chat") as first:
            first.send_json(QUESTION)
            place = first.receive_json()
            assert place["event"] == "step" and {k: place["data"][k] for k in ("event", "ahead", "who", "analysis_id")} == {
                "event": "queued", "ahead": 1, "who": "管理員", "analysis_id": "abcdef12-turn"}
            with bob.websocket_connect("/ws/chat") as second:
                second.send_json(QUESTION)
                assert second.receive_json()["data"]["ahead"] == 2
                assert slow["calls"] == 1, "nobody in line has started"
                slow["end"].set()
                for socket in (first, second):
                    while (message := socket.receive_json())["event"] == "step":
                        assert message["data"]["event"] == "queued"
                    assert message["data"]["status"] == "answered"
        assert running.result().status_code == 200
    assert slow["calls"] == 3 and slow["most"] == 1
    assert bob.get("/api/review", params=CTX).status_code == 409, "the questions did not take Ann's place"
    assert ann.get("/api/review", params=CTX).status_code == 200


def test_a_closed_page_leaves_the_line(people, slow):
    ann, bob = people
    with ThreadPoolExecutor() as pool:
        running = pool.submit(ann.post, "/api/montecarlo", json=CTX)
        assert slow["started"].wait(10)
        with bob.websocket_connect("/ws/chat") as socket:
            socket.send_json(QUESTION)
            assert socket.receive_json()["data"]["event"] == "queued"
        for _ in range(100):
            if not turn._line:
                break
            time.sleep(.05)
        assert not turn._line
        slow["end"].set()
        running.result()
    assert slow["calls"] == 1


def test_other_testers_stay_anonymous(people, slow):
    ann, bob = people
    slow["end"].set()
    assert bob.get("/api/review", params=CTX).status_code == 200
    assert ann.get("/api/review", params=CTX).json()["detail"] == "有人正在測試，請稍後再試"


def test_the_tester_keeps_the_system_until_leaving_or_idle(people, slow, monkeypatch):
    ann, bob = people
    slow["end"].set()
    ask = lambda client: client.get("/api/review", params=CTX).status_code
    assert ask(ann) == 200 and ask(bob) == 409, "still Ann's between two calculations"
    assert ask(ann) == 200
    turn._now["seen"] -= turn.IDLE_S - 1
    ann.get("/api/records")  # still using the site
    turn._now["seen"] -= 5
    assert ask(bob) == 409
    turn._now["seen"] -= turn.IDLE_S
    assert ask(bob) == 200 and ask(ann) == 409, "idle: the next person starts"
    bob.post("/api/logout")
    assert ask(ann) == 200


def test_logging_out_during_a_calculation_does_not_let_two_run(people, slow):
    ann, bob = people
    with ThreadPoolExecutor() as pool:
        running = pool.submit(ann.post, "/api/montecarlo", json=CTX)
        assert slow["started"].wait(10)
        ann.post("/api/logout")
        assert bob.post("/api/montecarlo", json=CTX).status_code == 409
        slow["end"].set()
        running.result()
    assert bob.post("/api/montecarlo", json=CTX).status_code == 200 and slow["most"] == 1


def test_a_failed_calculation_frees_the_cpu(people, monkeypatch):
    def broken(*args):
        raise ValueError("no")
    monkeypatch.setattr(backend, "service", lambda: type("Service", (), {"call_tool": broken})())
    ann = people[0]
    assert [ann.post("/api/montecarlo", json=CTX).status_code for _ in range(2)] == [400, 400]


def test_many_at_the_same_moment_only_one_starts():
    start, inside, results = threading.Barrier(20), threading.Event(), []

    def one(i):
        start.wait()
        try:
            with turn.take(f"user{i}"):
                inside.wait(5)
                return "ran"
        except turn.Busy:
            return "refused"
    with ThreadPoolExecutor(20) as pool:
        jobs = [pool.submit(one, i) for i in range(20)]
        while sum(j.done() for j in jobs) < 19:
            pass
        inside.set()
        results = [j.result() for j in jobs]
    assert results.count("ran") == 1
