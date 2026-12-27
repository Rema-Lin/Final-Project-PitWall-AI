"""Login and the shared test records, kept in one small SQLite file (data/records.sqlite, never in git).

Account names and the shared password come from pitwall-ai/.env or the environment, never from the code.
Everything except the login page, /api/health and the static files needs a login, so the site can be
shared through a temporary public address.
"""
from __future__ import annotations

import hashlib
import hmac
import json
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
LOCK_S = 3600  # an account stays locked for this long after its last wrong password
WIDE_LOCK_S = 600  # the limits per address and in total are shorter, because they also stop people who did nothing wrong
TRIES_PER_ACCOUNT, TRIES_PER_ADDRESS, TRIES_IN_TOTAL = 2, 10, 50

_failures: list[tuple[float, str, str]] = []  # when, account name as typed, address
_failures_lock = threading.Lock()


def settings() -> tuple[list[str], str]:
    """(account names, shared password); both empty when nothing is configured, and then nobody can log in."""
    found = {}
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() in ("PITWALL_ACCOUNTS", "PITWALL_PASSWORD"):
                found[key.strip()] = value.strip().strip("\"'")
    found.update({k: os.environ[k] for k in ("PITWALL_ACCOUNTS", "PITWALL_PASSWORD") if k in os.environ})
    names = [name.strip() for name in found.get("PITWALL_ACCOUNTS", "").split(",") if name.strip()]
    password = found.get("PITWALL_PASSWORD", "")
    return (names, password) if names and password else ([], "")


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
            yield db
    finally:
        db.close()


# ---------------------------------------------------------------- login
def _token_hash(token: str, password: str) -> str:
    """Tied to the password, so changing it logs everybody out."""
    return hmac.new(password.encode(), token.encode(), hashlib.sha256).hexdigest()


class Locked(Exception):
    """Too many wrong passwords for this account, from this address or in total."""

    def __init__(self, seconds: int):
        super().__init__(seconds)
        self.wait = "1 小時" if seconds == LOCK_S else f"{seconds // 60} 分鐘"


def _check(name: str, password: str, address: str) -> str | None:
    """The account, or None when the name or the password is wrong. One at a time, so parallel guesses are counted too."""
    names, expected = settings()
    typed = name.strip().casefold()
    with _failures_lock:
        now = time.time()
        _failures[:] = [f for f in _failures if f[0] > now - LOCK_S]
        if sum(f[1] == typed for f in _failures) >= TRIES_PER_ACCOUNT:
            raise Locked(LOCK_S)
        recent = [f for f in _failures if f[0] > now - WIDE_LOCK_S]
        if len(recent) >= TRIES_IN_TOTAL or sum(f[2] == address for f in recent) >= TRIES_PER_ADDRESS:
            raise Locked(WIDE_LOCK_S)
        user = next((n for n in names if n.casefold() == typed), None)
        if user is None or not hmac.compare_digest(password.encode(), expected.encode()):
            _failures[:] = [(now, *f[1:]) if f[1] == typed else f for f in _failures]  # the full hour starts at the last mistake
            _failures.append((now, typed, address))
            return None
        _failures[:] = [f for f in _failures if f[1] != typed]
    return user


def log_in(name: str, password: str, address: str) -> tuple[str, str] | None:
    """(account, new session token), or None when the name or the password is wrong; raises Locked."""
    user = _check(name, password, address)
    if user is None:
        return None
    token = secrets.token_urlsafe(32)
    with database() as db:
        db.execute("DELETE FROM sessions WHERE expires_at < ?", (time.time(),))
        db.execute("INSERT INTO sessions VALUES (?, ?, ?)", (_token_hash(token, settings()[1]), user, time.time() + SESSION_DAYS * 86400))
    return user, token


def log_out(token: str | None) -> None:
    if token:
        with database() as db:
            db.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token, settings()[1]),))


def user_of(token: str | None) -> str | None:
    names, password = settings()
    if not token or not names:
        return None
    with database() as db:
        row = db.execute("SELECT user FROM sessions WHERE token_hash = ? AND expires_at > ?", (_token_hash(token, password), time.time())).fetchone()
    return row["user"] if row and row["user"] in names else None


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
