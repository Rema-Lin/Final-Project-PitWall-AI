"""Login, the guard around every route, and the shared test records."""
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend import accounts
from backend.app import app

RECORD = {"kind": "對答案", "title": "2025 巴林・VER・第 20 圈", "result": "✗ 差 1 名", "seconds": 1.5, "snapshot": {"view": "review", "screen": {"lap": 20}, "data": {"a": [1, None]}}}


@pytest.fixture
def site(monkeypatch):
    """The real guard, unlike in the other tests (see conftest.py)."""
    monkeypatch.setattr(accounts, "user_of", accounts.real_user_of)
    monkeypatch.setattr(accounts, "_failures", [])
    return lambda: TestClient(app, follow_redirects=False)


def log_in(client, name="Ann", password="secret"):
    return client.post("/api/login", json={"name": name, "password": password})


def pass_time(seconds):
    accounts._failures[:] = [(t - seconds, *rest) for t, *rest in accounts._failures]


def test_nothing_but_the_login_page_is_open_without_a_login(site):
    client = site()
    assert client.get("/").headers["location"] == "/login"
    assert client.get("/login").status_code == client.get("/api/health").status_code == client.get("/static/style.css").status_code == 200
    for route in app.routes:
        path = getattr(route, "path", "")
        if path in accounts.OPEN_PATHS or path in ("/", "/static", "/ws/chat"):
            continue
        method = "GET" if "GET" in (route.methods or ()) else "POST"
        assert client.request(method, path.replace("{record_id}", "1")).status_code == 401, path
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/chat"):
            pass


def test_login_and_logout(site):
    client = site()
    assert log_in(client, password="wrong").status_code == log_in(client, "Eve").status_code == 401
    answer = log_in(client, " ann ")
    assert answer.json() == {"user": "Ann"}
    cookie = answer.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie and "secure" not in cookie
    token = client.cookies[accounts.COOKIE]
    assert client.get("/api/me").json() == {"user": "Ann"} and client.get("/").status_code == 200
    with accounts.database() as db:
        assert token not in str([tuple(row) for row in db.execute("SELECT * FROM sessions")])
    client.post("/api/logout")
    client.cookies.set(accounts.COOKIE, token)
    assert client.get("/api/me").status_code == 401, "a copied cookie stops working after logging out"


def test_cookie_is_https_only_behind_the_tunnel(site):
    client = TestClient(app, base_url="https://example.test")
    assert "secure" in log_in(client).headers["set-cookie"].lower()


def test_session_ends_with_time_a_new_password_or_a_removed_account(site, monkeypatch):
    client = site()
    log_in(client)
    for name, value in (("PITWALL_PASSWORD", "changed"), ("PITWALL_ACCOUNTS", "Bob"), ("PITWALL_ACCOUNTS", "")):
        with monkeypatch.context() as patch:
            patch.setenv(name, value)
            assert client.get("/api/me").status_code == 401, name
    assert client.get("/api/me").status_code == 200
    with accounts.database() as db:
        db.execute("UPDATE sessions SET expires_at = 1")
    assert client.get("/api/me").status_code == 401


def test_no_accounts_configured_means_nobody_gets_in(site, monkeypatch):
    monkeypatch.setenv("PITWALL_PASSWORD", "")
    assert log_in(site(), password="").status_code == 503


def test_two_wrong_passwords_lock_the_account(site):
    client = site()
    assert [log_in(client, password="wrong").status_code, log_in(client).status_code] == [401, 200], "one mistake is forgiven"
    assert [log_in(client, password="wrong").status_code, log_in(client, " ANN", "wrong").status_code] == [401, 401], "the count starts again after a login"
    assert log_in(client).status_code == 429, "even the right password waits"
    assert client.get("/api/me").status_code == 200, "someone already logged in is not thrown out"
    assert log_in(site(), "Bob").status_code == 200, "the other accounts still work"
    assert "1 小時" in log_in(client).json()["detail"]
    pass_time(accounts.LOCK_S)
    assert log_in(client).status_code == 200


def test_the_hour_starts_at_the_second_mistake(site):
    client = site()
    log_in(client, password="wrong")
    pass_time(3000)
    log_in(client, password="wrong")
    pass_time(3500)
    assert log_in(client).status_code == 429
    pass_time(100)
    assert log_in(client).status_code == 200


def test_guessing_with_many_names_is_stopped(site):
    for i in range(accounts.TRIES_PER_ADDRESS):
        assert accounts.log_in(f"name{i}", "x", "1.1.1.1") is None
    with pytest.raises(accounts.Locked):
        accounts.log_in("Ann", "secret", "1.1.1.1")
    assert accounts.log_in("Ann", "secret", "2.2.2.2")
    pass_time(accounts.WIDE_LOCK_S)
    assert accounts.log_in("Ann", "secret", "1.1.1.1"), "an address waits 10 minutes, not an hour"
    accounts._failures.extend((accounts.time.time(), str(i), str(i)) for i in range(accounts.TRIES_IN_TOTAL))
    with pytest.raises(accounts.Locked):
        accounts.log_in("Ann", "secret", "2.2.2.2")


def test_records_say_who_and_when_and_everybody_sees_them(site):
    ann, bob = site(), site()
    log_in(ann), log_in(bob, "Bob")
    first = ann.post("/api/records", json=RECORD).json()["id"]
    bob.post("/api/records", json={**RECORD, "seconds": None})
    listed = ann.get("/api/records").json()
    assert [r["user"] for r in listed["records"]] == ["Bob", "Ann"] and listed["keep"] == 150
    assert "snapshot" not in listed["records"][0] and listed["records"][1]["created_at"].endswith("+00:00")
    opened = bob.get(f"/api/records/{first}").json()
    assert opened["user"] == "Ann" and opened["snapshot"] == RECORD["snapshot"]
    assert ann.post("/api/records", json={**RECORD, "user": "Bob"}).status_code == 422, "the page cannot choose who tested"
    assert ann.post("/api/records", json={**RECORD, "snapshot": {"x": "a" * accounts.MAX_SNAPSHOT}}).status_code == 413


def test_only_the_last_150_records_are_kept(site):
    ids = [accounts.add_record("Ann", "x", str(i), "", None, {}) for i in range(153)]
    kept = accounts.list_records()
    assert len(kept) == 150 and kept[0]["title"] == "152" and kept[-1]["title"] == "3"
    assert accounts.get_record(ids[2]) is None and accounts.get_record(ids[3])
