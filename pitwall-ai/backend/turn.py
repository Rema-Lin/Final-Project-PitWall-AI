"""One tester at a time: the first person to calculate has the system until they log out or stop using it.

The others can still look at races, but a calculation is refused. They are told that someone, or the admin, is testing, never the account name.
A question to the AI is not refused: it waits in line and runs between two calculations (`wait`).
Kept in memory, so it only works with a single server process, which is how scripts/manage.py starts it.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager

IDLE_S = 180  # no request from the tester for this long: the next person may start
WAIT_S = 900  # a question waits at most this long

_lock = threading.Condition()
_now = {"user": None, "seen": 0.0, "running": False, "leaving": False}  # and "by": who is calculating
_line: list[object] = []  # waiting questions, first come first served


class Busy(Exception):
    code = "busy"


class Left(Exception):
    """The page of a waiting question was closed."""


def shown_name(user: str) -> str:
    """What the other people are told instead of the account name."""
    from backend import accounts  # accounts imports this module
    return "管理員" if accounts.is_admin(user) else "有人"


def _taken(user: str) -> bool:
    return _now["user"] not in (None, user) and (_now["running"] or time.monotonic() - _now["seen"] < IDLE_S)


def taken_by_other(user: str) -> bool:
    with _lock:
        return _taken(user)


def touch(user: str) -> None:
    """Any request from the tester, such as changing the race, counts as still using the system."""
    with _lock:
        if _now["user"] == user:
            _now["seen"] = time.monotonic()


def leave(user: str) -> None:
    with _lock:
        if _now["user"] == user:
            if _now["running"]:
                _now["leaving"] = True  # the calculation cannot be stopped: free when it ends
            else:
                _now["user"] = None


def rename(old: str, new: str) -> None:
    """The account has a new name; it keeps its turn."""
    with _lock:
        _now.update({key: new for key in ("user", "by") if _now.get(key) == old})


@contextmanager
def take(user: str):
    """Around every heavy calculation, in the thread that does it, so a closed page does not free the CPU too early."""
    with _lock:
        if _now["running"] and _now.get("by") == user:
            raise Busy("你上一次的計算還沒跑完，請稍後再試")
        if _now["running"] or _taken(user):
            raise Busy(f"{shown_name(_now['by'] if _now['running'] else _now['user'])}正在測試，請稍後再試")
        _begin(user)
    try:
        yield
    finally:
        _end(user)


def _begin(user: str) -> None:
    """With the lock held. Someone else's reservation stays theirs while a waiting question runs."""
    if not _taken(user):
        _now.update(user=user, seen=time.monotonic(), leaving=False)
    _now.update(running=True, by=user)


def _end(user: str) -> None:
    with _lock:
        if _now["leaving"]:
            _now["user"] = None
        elif _now["user"] == user:
            _now["seen"] = time.monotonic()
        _now.update(running=False, by=None, leaving=False)
        _lock.notify_all()


@contextmanager
def wait(user: str, told=None, gone=None):
    """Around a question to the AI: waits until nothing runs and it is first in line.

    `told(ahead, who)` is called when the place in line changes, and every 15 s so the connection stays open.
    `gone()` is true once the page is closed; the question then leaves the line."""
    ticket, said, said_at, give_up = object(), None, 0.0, time.monotonic() + WAIT_S
    with _lock:
        _line.append(ticket)
    try:
        while True:
            with _lock:
                place = _line.index(ticket)
                if not _now["running"] and place == 0:
                    _line.remove(ticket)
                    _begin(user)
                    break
                now = (place + _now["running"], _now.get("by"))
            if gone and gone():
                raise Left()
            if time.monotonic() > give_up:
                raise Busy("排隊太久，請稍後再問")
            if told and (now != said or time.monotonic() - said_at > 15):
                said, said_at = now, time.monotonic()
                told(*now)
            with _lock:
                if _now["running"] or _line[0] is not ticket:
                    _lock.wait(1)
    finally:
        with _lock:
            if ticket in _line:
                _line.remove(ticket)
                _lock.notify_all()
    try:
        yield
    finally:
        _end(user)
