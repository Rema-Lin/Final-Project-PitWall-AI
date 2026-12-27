"""Login, the guard around every route, and the test records."""
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend import accounts, turn
from backend.app import app

RECORD = {"kind": "對答案", "title": "2025 巴林・VER・第 20 圈", "result": "✗ 差 1 名", "seconds": 1.5, "snapshot": {"view": "review", "screen": {"lap": 20}, "data": {"a": [1, None]}}}


@pytest.fixture
def site(monkeypatch):
    """The real guard, unlike in the other tests (see conftest.py)."""
    monkeypatch.setattr(accounts, "user_of", accounts.real_user_of)
    monkeypatch.setattr(accounts, "_failures", [])
    accounts.take_over()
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
    assert client.get("/api/me").json() == {"user": "Ann", "can_see_records": True} and client.get("/").status_code == 200
    with accounts.database() as db:
        assert token not in str([tuple(row) for row in db.execute("SELECT * FROM sessions")])
    client.post("/api/logout")
    client.cookies.set(accounts.COOKIE, token)
    assert client.get("/api/me").status_code == 401, "a copied cookie stops working after logging out"


def test_cookie_is_https_only_behind_the_tunnel(site):
    client = TestClient(app, base_url="https://example.test")
    assert "secure" in log_in(client).headers["set-cookie"].lower()


def test_session_ends_with_time(site):
    client = site()
    log_in(client)
    assert client.get("/api/me").status_code == 200
    with accounts.database() as db:
        db.execute("UPDATE sessions SET expires_at = 1")
    assert client.get("/api/me").status_code == 401


def test_no_accounts_means_nobody_gets_in(site):
    with accounts.database() as db:
        db.execute("DELETE FROM users")
    assert log_in(site(), password="").status_code == 503


@pytest.fixture
def env_file(monkeypatch, tmp_path):
    """The start of a real server, in a folder of its own: settings in .env, database in data/."""
    for name in (*accounts.SETTINGS, "PITWALL_DB"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(accounts, "ROOT", tmp_path)
    monkeypatch.setattr(accounts, "_failures", [])
    (tmp_path / "data").mkdir()
    return tmp_path / ".env"


def state():
    return [(a["name"], a["admin"]) for a in accounts.overview()]


def test_accounts_move_from_the_env_file_into_the_database(env_file):
    rest = "# 模型\r\nLLM_API_KEY=k=1\r\n\r\n"
    env_file.write_bytes((rest + "PITWALL_ACCOUNTS=Ann, Bob\r\nPITWALL_ADMIN=ann\r\nPITWALL_PASSWORD='old'\r\nLLM_TIMEOUT=9").encode())
    accounts.take_over()
    assert env_file.read_bytes().decode() == rest + "LLM_TIMEOUT=9" and not env_file.with_name(".env.part").exists()
    assert state() == [("Ann", True), ("Bob", False)] and accounts.log_in("bob", "old", "") and accounts.log_in("Ann", "old", "")
    accounts.rename("Bob", "Rob"), accounts.set_password("Ann", "changed")
    accounts.take_over()
    assert state() == [("Ann", True), ("Rob", False)] and accounts.log_in("Ann", "changed", ""), "a later start changes nothing"
    # The way back in after losing the admin's password.
    env_file.write_text("PITWALL_ACCOUNTS=Ann,Help\nPITWALL_ADMIN=Help\nPITWALL_PASSWORD=again", encoding="utf-8")
    accounts.take_over()
    assert state() == [("Ann", False), ("Rob", False), ("Help", True)] and env_file.read_text() == ""
    assert accounts.log_in("Help", "again", "") and accounts.log_in("Ann", "changed", ""), "an existing account keeps its password"


def test_incomplete_settings_stay_in_the_env_file(env_file):
    for text in ("PITWALL_ACCOUNTS=Ann\nPITWALL_ADMIN=Ann\n", "PITWALL_ACCOUNTS=Ann\nPITWALL_PASSWORD=x\nPITWALL_ADMIN=Typo\n"):
        env_file.write_text(text, encoding="utf-8")
        accounts.take_over()
        assert env_file.read_text(encoding="utf-8") == text


def test_temporary_servers_leave_the_real_env_file_alone(env_file, monkeypatch, tmp_path):
    env_file.write_text("PITWALL_ACCOUNTS=Ann\nPITWALL_PASSWORD=x\n", encoding="utf-8")
    monkeypatch.setenv("PITWALL_DB", str(tmp_path / "other.sqlite"))
    accounts.take_over()
    assert accounts.names() == [] and "Ann" in env_file.read_text()


def test_passwords_changed_before_the_move_are_kept(env_file):
    """The database of 2026-12-27: only own passwords and added accounts in it, the rest in .env."""
    env_file.write_text("PITWALL_ACCOUNTS=Ann,Bob\nPITWALL_ADMIN=Ann\nPITWALL_PASSWORD=shared", encoding="utf-8")
    with accounts.database() as db:
        db.execute("CREATE TABLE accounts (key TEXT PRIMARY KEY, name TEXT NOT NULL, password TEXT NOT NULL, added INTEGER NOT NULL)")
        for name, added in (("Ann", 0), ("Eve", 1), ("Gone", 0)):
            db.execute("INSERT INTO accounts VALUES (?, ?, ?, ?)", (name.casefold(), name, accounts._hashed(f"own-{name}", b"salt"), added))
        db.execute("INSERT INTO sessions VALUES ('x', 'Ann', 9e9)")
    accounts.take_over()
    assert state() == [("Ann", True), ("Bob", False), ("Eve", False)] and not any(a["logged_in"] for a in accounts.overview())
    assert accounts.log_in("Ann", "own-Ann", "") and accounts.log_in("Bob", "shared", "") and accounts.log_in("Eve", "own-Eve", "")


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


def test_records_say_who_and_when_and_only_the_admin_sees_them(site):
    ann, bob = site(), site()
    log_in(ann), log_in(bob, "Bob")
    first = ann.post("/api/records", json=RECORD).json()["id"]
    bob.post("/api/records", json={**RECORD, "seconds": None})
    listed = ann.get("/api/records").json()
    assert [r["user"] for r in listed["records"]] == ["Bob", "Ann"] and listed["keep"] == 150
    assert "snapshot" not in listed["records"][0] and listed["records"][1]["created_at"].endswith("+00:00")
    opened = ann.get(f"/api/records/{first}").json()
    assert opened["user"] == "Ann" and opened["snapshot"] == RECORD["snapshot"]
    assert bob.get("/api/me").json() == {"user": "Bob", "can_see_records": False}
    assert [bob.get(path).status_code for path in ("/api/records", f"/api/records/{first}", f"/api/records/{first + 1}")] == [403] * 3, "not even Bob's own"
    assert ann.post("/api/records", json={**RECORD, "user": "Bob"}).status_code == 422, "the page cannot choose who tested"
    assert ann.post("/api/records", json={**RECORD, "snapshot": {"x": "a" * accounts.MAX_SNAPSHOT}}).status_code == 413


def test_the_admin_adds_an_account_and_changes_passwords(site):
    ann, bob, eve = site(), site(), site()
    log_in(ann), log_in(bob, "Bob")
    assert ann.post("/api/accounts", json={"name": " Eve ", "password": "eve-pass"}).json() == {"name": "Eve"}
    assert log_in(eve, "eve").status_code == 401, "a new account has its own password"
    assert log_in(eve, "eve", "eve-pass").json() == {"user": "Eve"}
    assert ann.get("/api/accounts").json()["accounts"] == [
        {"name": "Ann", "admin": True, "logged_in": True, "locked_minutes": 0},
        {"name": "Bob", "admin": False, "logged_in": True, "locked_minutes": 0},
        {"name": "Eve", "admin": False, "logged_in": True, "locked_minutes": 0}]
    for client, name in ((ann, "ann"), (bob, "Bob"), (eve, "Eve")):
        assert ann.post("/api/accounts/password", json={"name": name, "password": f"new-{name}"}).status_code == 200
        assert client.get("/api/me").status_code == (200 if client is ann else 401), "everybody but the admin on this page logs in again"
    assert [log_in(site(), "Bob").status_code, log_in(site(), "Bob", "new-Bob").status_code] == [401, 200]
    assert log_in(site(), "Ann", "new-ann").status_code == log_in(site(), "Eve", "new-Eve").status_code == 200
    with accounts.database() as db:
        stored = str([tuple(row) for row in db.execute("SELECT * FROM users")])
    assert "new-" not in stored and "eve-pass" not in stored


def test_bad_names_and_passwords_are_refused(site):
    ann = site()
    log_in(ann)
    for name, password in (("BOB", "long-enough"), ("", "long-enough"), ("a,b", "long-enough"), ("a\nb", "long-enough"), ("x" * 31, "long-enough"), ("Eve", "short")):
        answer = ann.post("/api/accounts", json={"name": name, "password": password})
        assert answer.status_code == 400 and isinstance(answer.json()["detail"], str), name
    assert ann.post("/api/accounts/password", json={"name": "Nobody", "password": "long-enough"}).status_code == 400
    assert ann.post("/api/accounts/password", json={"name": "Bob", "password": "short"}).status_code == 400
    assert [a["name"] for a in ann.get("/api/accounts").json()["accounts"]] == ["Ann", "Bob"]


def test_the_admin_unlocks_an_account(site):
    ann, bob = site(), site()
    log_in(ann)
    locked = lambda: {a["name"]: a["locked_minutes"] for a in ann.get("/api/accounts").json()["accounts"]}
    log_in(bob, "Bob", "wrong")
    assert locked() == {"Ann": 0, "Bob": 0}, "one mistake is not a lock"
    log_in(bob, "bob", "wrong")
    assert locked() == {"Ann": 0, "Bob": 60} and log_in(bob, "Bob").status_code == 429
    pass_time(1800)
    assert locked()["Bob"] == 30
    assert ann.post("/api/accounts/unlock", json={"name": "Bob"}).status_code == 200
    assert locked()["Bob"] == 0 and log_in(bob, "Bob").status_code == 200
    log_in(bob, "Bob", "wrong"), log_in(bob, "Bob", "wrong")
    ann.post("/api/accounts/password", json={"name": "Bob", "password": "brand-new"})
    assert log_in(bob, "Bob", "brand-new").status_code == 200, "a new password also unlocks"


def rename(client, old, new):
    return client.post("/api/accounts/name", json={"name": old, "new_name": new})


def test_a_renamed_account_keeps_everything(site):
    ann, bob = site(), site()
    log_in(ann), log_in(bob, "Bob")
    bob.post("/api/records", json=RECORD)
    with turn.take("Bob"):
        assert rename(ann, "bob", " Robert ").json() == {"name": "Robert"}
    assert turn.taken_by_other("Ann") and not turn.taken_by_other("Robert"), "still Robert's turn"
    assert bob.get("/api/me").json()["user"] == "Robert", "not logged out"
    assert ann.get("/api/records").json()["records"][0]["user"] == "Robert"
    assert [log_in(site(), "Bob").status_code, log_in(site(), "Robert").status_code] == [401, 200]
    ann.post("/api/accounts/password", json={"name": "Robert", "password": "own-pass"})
    rename(ann, "Robert", "Rob"), rename(ann, "Rob", "ROB")
    assert log_in(site(), "rob", "own-pass").json() == {"user": "ROB"}, "a second new name, and only other capitals"
    # The old name is free: a new account with it is somebody else.
    ann.post("/api/accounts", json={"name": "Bob", "password": "another"})
    assert log_in(site(), "Bob", "another").json() == {"user": "Bob"} and log_in(site(), "ROB", "own-pass").status_code == 200
    rename(ann, "Bob", "Eve")
    assert [a["name"] for a in ann.get("/api/accounts").json()["accounts"]] == ["Ann", "ROB", "Eve"]
    assert log_in(site(), "Eve", "another").status_code == 200


def test_the_admin_stays_the_admin_under_a_new_name(site):
    ann = site()
    log_in(ann)
    assert rename(ann, "Ann", "Boss").status_code == 200
    assert ann.get("/api/me").json() == {"user": "Boss", "can_see_records": True}
    ann.post("/api/accounts", json={"name": "Ann", "password": "somebody"})
    other = site()
    log_in(other, "Ann", "somebody")
    assert other.get("/api/me").json() == {"user": "Ann", "can_see_records": False}, "the old name gives no rights"
    assert other.get("/api/accounts").status_code == 403 and ann.get("/api/accounts").status_code == 200


def test_refused_new_names_and_a_lock_that_stays(site):
    ann, bob = site(), site()
    log_in(ann)
    for old, new in (("Bob", "ann"), ("Bob", ""), ("Bob", "a,b"), ("Bob", "x" * 31), ("Nobody", "Eve")):
        assert rename(ann, old, new).status_code == 400, new
    log_in(bob, "Bob", "wrong"), log_in(bob, "Bob", "wrong")
    rename(ann, "Bob", "Robert")
    assert log_in(bob, "Robert").status_code == 429, "a new name is not a way around the lock"
    ann.post("/api/accounts/unlock", json={"name": "Robert"})
    assert log_in(bob, "Robert").status_code == 200


def test_only_the_admin_reaches_the_settings(site):
    bob = site()
    log_in(bob, "Bob")
    body = {"name": "Bob", "password": "long-enough"}
    assert [bob.get("/api/accounts").status_code, bob.post("/api/accounts", json=body).status_code, bob.post("/api/accounts/password", json=body).status_code,
            bob.post("/api/accounts/unlock", json={"name": "Ann"}).status_code, bob.post("/api/accounts/name", json={"name": "Bob", "new_name": "Rob"}).status_code] == [403] * 5
    assert log_in(site(), "Bob").status_code == 200, "nothing changed"


def test_only_the_last_150_records_are_kept(site):
    ids = [accounts.add_record("Ann", "x", str(i), "", None, {}) for i in range(153)]
    kept = accounts.list_records()
    assert len(kept) == 150 and kept[0]["title"] == "152" and kept[-1]["title"] == "3"
    assert accounts.get_record(ids[2]) is None and accounts.get_record(ids[3])
