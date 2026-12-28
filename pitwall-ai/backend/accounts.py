"""Login and the test records, kept in one small SQLite file (data/records.sqlite, never in git).

The admin adds and renames accounts, changes passwords and unlocks accounts on the settings screen.
Passwords are kept only as salted hashes. The first accounts are written in pitwall-ai/.env; when the server
starts they move into the database and leave that file (`take_over`).
Every account's tests are recorded, but only the admin can read the records.
Everything except the login page, /api/health and the static files needs a login, so the site can be
shared through a temporary public address.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse, RedirectResponse

from backend import turn

ROOT = Path(__file__).resolve().parents[1]
COOKIE, SESSION_DAYS = "pitwall_session", 7
KEEP = 150  # test records; the oldest one is deleted when another is added
MAX_SNAPSHOT = 2_000_000
OPEN_PATHS = {"/login", "/api/login", "/api/health"}
QUIET_PATHS = {"/api/gpu"}  # the page asks by itself, so it does not show that somebody is there
LOCK_S = 3600  # an account stays locked for this long after its last wrong password
WIDE_LOCK_S = 600  # the limits per address and in total are shorter, because they also stop people who did nothing wrong
TRIES_PER_ACCOUNT, TRIES_PER_ADDRESS, TRIES_IN_TOTAL = 2, 10, 50
MAX_NAME, MIN_PASSWORD, MAX_PASSWORD = 30, 6, 200

_failures: list[tuple[float, str, str]] = []  # when, account name as typed, address
_failures_lock = threading.RLock()  # also held while a password changes, so no login with the old one slips in


SETTINGS = ("PITWALL_ACCOUNTS", "PITWALL_PASSWORD", "PITWALL_ADMIN")


def is_admin(user: str) -> bool:
    """Only this account may read the test records and open the settings."""
    with database() as db:
        return db.execute("SELECT 1 FROM users WHERE key = ? AND admin = 1", (user.casefold(),)).fetchone() is not None


@contextmanager
def database():
    path = Path(os.environ.get("PITWALL_DB") or ROOT / "data" / "records.sqlite")
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    try:
        with db:  # commits, or rolls back on an error
            db.execute("CREATE TABLE IF NOT EXISTS sessions (token_hash TEXT PRIMARY KEY, user TEXT NOT NULL, expires_at REAL NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS records (id INTEGER PRIMARY KEY AUTOINCREMENT, user TEXT NOT NULL, created_at TEXT NOT NULL, "
                       "kind TEXT NOT NULL, title TEXT NOT NULL, result TEXT NOT NULL, seconds REAL, snapshot TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS users (key TEXT PRIMARY KEY, name TEXT NOT NULL, password TEXT NOT NULL, admin INTEGER NOT NULL DEFAULT 0)")
            yield db
    finally:
        db.close()


def names() -> list[str]:
    with database() as db:
        return [row["name"] for row in db.execute("SELECT name FROM users ORDER BY rowid")]


def _find(name: str) -> str | None:
    typed = name.strip().casefold()
    return next((n for n in names() if n.casefold() == typed), None)


# ---------------------------------------------------------------- passwords
def _hashed(password: str, salt: bytes) -> str:
    return f"{salt.hex()}${hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1).hex()}"


def _right_password(user: str, password: str) -> bool:
    with database() as db:
        stored = db.execute("SELECT password FROM users WHERE key = ?", (user.casefold(),)).fetchone()["password"]
    return hmac.compare_digest(_hashed(password, bytes.fromhex(stored.split("$")[0])), stored)


# ---------------------------------------------------------------- the accounts written in .env
def _line(line: str) -> tuple[str, str]:
    key, _, value = line.partition("=")
    return key.strip(), value.strip().strip("\"'")


def take_over() -> None:
    """At every start: accounts written in .env move into the database, then those lines are deleted from the file.

    An account that already exists keeps its password; PITWALL_ADMIN always decides who the admin is, which is also the way
    back in when the admin's password is lost. Temporary servers and tests give the settings as environment variables or use
    their own database; they never read or change the real file."""
    env_file, given = ROOT / ".env", {k: os.environ[k] for k in SETTINGS if k in os.environ}
    use_file = not given and "PITWALL_DB" not in os.environ and env_file.exists()
    if use_file:
        given = {k: v for k, v in map(_line, env_file.read_text(encoding="utf-8-sig").splitlines()) if k in SETTINGS}
    listed = [name.strip() for name in given.get("PITWALL_ACCOUNTS", "").split(",") if name.strip()]
    password, admin = given.get("PITWALL_PASSWORD", ""), given.get("PITWALL_ADMIN", "").strip()
    with _failures_lock, database() as db:
        add = lambda name, stored: db.execute("INSERT OR IGNORE INTO users (key, name, password) VALUES (?, ?, ?)", (name.casefold(), name, stored))
        # Before 2026-12-28 this table held only the passwords and accounts made on the settings screen.
        old = db.execute("SELECT * FROM accounts").fetchall() if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'accounts'").fetchone() else []
        own = {row["key"]: row["password"] for row in old}
        for name in listed:
            if name.casefold() in own or password:
                add(name, own.get(name.casefold()) or _hashed(password, secrets.token_bytes(16)))
        for row in old:
            if row["added"] or not listed:
                add(row["name"], row["password"])
        db.execute("DROP TABLE IF EXISTS accounts")
        known = {row["key"] for row in db.execute("SELECT key FROM users")}
        if admin.casefold() in known:
            db.execute("UPDATE users SET admin = (key = ?)", (admin.casefold(),))
        if use_file and given:
            db.execute("DELETE FROM sessions")  # their tokens were tied to the shared password
    if not use_file or not given:
        return
    log = logging.getLogger("uvicorn.error")
    if not {name.casefold() for name in (*listed, admin) if name} <= known:
        return log.warning("accounts in .env not moved: PITWALL_PASSWORD is missing, or PITWALL_ADMIN is not an account")
    kept = b"".join(line for line in env_file.read_bytes().splitlines(keepends=True) if _line(line.decode("utf-8-sig"))[0] not in SETTINGS)
    part = env_file.with_name(".env.part")
    try:
        part.write_bytes(kept)
        os.replace(part, env_file)  # all or nothing: the file also holds the key of the model server
        log.info("accounts moved from .env into the database")
    except OSError as exc:
        part.unlink(missing_ok=True)
        log.warning("accounts are in the database, but .env could not be changed: %s", exc)


# ---------------------------------------------------------------- login
# ---------------------------------------------------------------- login
def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Locked(Exception):
    """Too many wrong passwords for this account, from this address or in total."""

    def __init__(self, seconds: int):
        super().__init__(seconds)
        self.wait = "1 小時" if seconds == LOCK_S else f"{seconds // 60} 分鐘"


def _check(name: str, password: str, address: str) -> str | None:
    """The account, or None when the name or the password is wrong. One at a time, so parallel guesses are counted too."""
    typed = name.strip().casefold()
    with _failures_lock:
        now = time.time()
        _failures[:] = [f for f in _failures if f[0] > now - LOCK_S]
        if sum(f[1] == typed for f in _failures) >= TRIES_PER_ACCOUNT:
            raise Locked(LOCK_S)
        recent = [f for f in _failures if f[0] > now - WIDE_LOCK_S]
        if len(recent) >= TRIES_IN_TOTAL or sum(f[2] == address for f in recent) >= TRIES_PER_ADDRESS:
            raise Locked(WIDE_LOCK_S)
        user = _find(name)
        if user is None or not _right_password(user, password):
            _failures[:] = [(now, *f[1:]) if f[1] == typed else f for f in _failures]  # the full hour starts at the last mistake
            _failures.append((now, typed, address))
            return None
        _failures[:] = [f for f in _failures if f[1] != typed]
    return user


def log_in(name: str, password: str, address: str) -> tuple[str, str] | None:
    """(account, new session token), or None when the name or the password is wrong; raises Locked."""
    with _failures_lock:
        user = _check(name, password, address)
        if user is None:
            return None
        token = secrets.token_urlsafe(32)
        with database() as db:
            db.execute("DELETE FROM sessions WHERE expires_at < ?", (time.time(),))
            db.execute("INSERT INTO sessions VALUES (?, ?, ?)", (_token_hash(token), user, time.time() + SESSION_DAYS * 86400))
        return user, token


def log_out(token: str | None) -> None:
    if token:
        with database() as db:
            db.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))


def user_of(token: str | None) -> str | None:
    if not token:
        return None
    with database() as db:
        row = db.execute("SELECT name FROM sessions JOIN users ON name = user WHERE token_hash = ? AND expires_at > ?", (_token_hash(token), time.time())).fetchone()
    return row["name"] if row else None


# ---------------------------------------------------------------- settings screen, for the admin only (backend/app.py checks it)
def overview() -> list[dict]:
    """Every account: is it the admin, has it a login that still counts, and for how many more minutes is it locked."""
    now = time.time()
    with database() as db:
        logged_in = {row["user"] for row in db.execute("SELECT DISTINCT user FROM sessions WHERE expires_at > ?", (now,))}
    with _failures_lock:
        wrong = [f for f in _failures if f[0] > now - LOCK_S]
    found = []
    for name in names():
        mine = [f[0] for f in wrong if f[1] == name.casefold()]
        left = max(mine) + LOCK_S - now if len(mine) >= TRIES_PER_ACCOUNT else 0
        found.append({"name": name, "admin": is_admin(name), "logged_in": name in logged_in, "locked_minutes": math.ceil(left / 60)})
    return found


def unlock(name: str) -> None:
    """Forgets the wrong passwords typed for this account."""
    typed = name.strip().casefold()
    with _failures_lock:
        _failures[:] = [f for f in _failures if f[1] != typed]


def _save(name: str, password: str, keep_token: str | None = None) -> None:
    """Stores the password, unlocks the account and ends its logins, except the one that is making the change."""
    if not MIN_PASSWORD <= len(password) <= MAX_PASSWORD:
        raise ValueError(f"密碼要 {MIN_PASSWORD} 到 {MAX_PASSWORD} 個字")
    kept = _token_hash(keep_token) if keep_token else ""
    with database() as db:
        db.execute("INSERT INTO users (key, name, password) VALUES (?, ?, ?) ON CONFLICT (key) DO UPDATE SET password = excluded.password",
                   (name.casefold(), name, _hashed(password, secrets.token_bytes(16))))
        db.execute("DELETE FROM sessions WHERE user = ? AND token_hash != ?", (name, kept))
    unlock(name)


def _good_name(name: str) -> str:
    name = name.strip()
    if not 1 <= len(name) <= MAX_NAME or not name.isprintable() or "," in name:
        raise ValueError(f"使用者名稱要 1 到 {MAX_NAME} 個字，不能有逗號")
    return name


def add_account(name: str, password: str) -> str:
    name = _good_name(name)
    with _failures_lock:
        if _find(name):
            raise ValueError("這個使用者名稱已經有了")
        _save(name, password)
    return name


def set_password(name: str, password: str, keep_token: str | None = None) -> str:
    with _failures_lock:
        user = _find(name)
        if user is None:
            raise ValueError("沒有這個帳號")
        _save(user, password, keep_token)
    return user


def rename(name: str, new: str) -> str:
    """The password, the logins, a lock, the test records and being the admin all move to the new name."""
    new = _good_name(new)
    with _failures_lock:
        user = _find(name)
        if user is None:
            raise ValueError("沒有這個帳號")
        if _find(new) not in (None, user):
            raise ValueError("這個使用者名稱已經有了")
        if new == user:
            return user
        old_key, new_key = user.casefold(), new.casefold()
        with database() as db:
            db.execute("UPDATE users SET key = ?, name = ? WHERE key = ?", (new_key, new, old_key))
            db.execute("UPDATE sessions SET user = ? WHERE user = ?", (new, user))
            db.execute("UPDATE records SET user = ? WHERE user = ?", (new, user))
        if new_key != old_key:
            _failures[:] = [(t, new_key, address) if typed == old_key else (t, typed, address) for t, typed, address in _failures if typed != new_key]
        turn.rename(user, new)
    return new


class LoginRequired:
    """Guards HTTP and WebSocket alike; a new route is closed unless it is listed in OPEN_PATHS."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket") or scope["path"] in OPEN_PATHS or scope["path"].startswith("/static/"):
            return await self.app(scope, receive, send)
        user = user_of(HTTPConnection(scope).cookies.get(COOKIE))
        if user:
            scope.setdefault("state", {})["user"] = user
            if scope["path"] not in QUIET_PATHS:
                turn.touch(user)
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await receive()
            return await send({"type": "websocket.close", "code": 1008, "reason": "login required"})
        response = RedirectResponse("/login", 303) if scope["path"] == "/" else JSONResponse({"detail": "請先登入"}, 401)
        return await response(scope, receive, send)


# ---------------------------------------------------------------- test records
def add_record(user: str, kind: str, title: str, result: str, seconds: float | None, snapshot: dict) -> int:
    text = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
    if len(text) > MAX_SNAPSHOT:
        raise ValueError("snapshot_too_large")
    with database() as db:
        added = db.execute("INSERT INTO records (user, created_at, kind, title, result, seconds, snapshot) VALUES (?, ?, ?, ?, ?, ?, ?)",
                           (user, datetime.now(timezone.utc).isoformat(timespec="seconds"), kind, title, result, seconds, text)).lastrowid
        db.execute("DELETE FROM records WHERE id <= (SELECT id FROM records ORDER BY id DESC LIMIT 1 OFFSET ?)", (KEEP,))
    return added


def list_records() -> list[dict]:
    with database() as db:
        return [dict(row) for row in db.execute("SELECT id, user, created_at, kind, title, result, seconds FROM records ORDER BY id DESC")]


def get_record(record_id: int) -> dict | None:
    with database() as db:
        row = db.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
    return {**dict(row), "snapshot": json.loads(row["snapshot"])} if row else None
