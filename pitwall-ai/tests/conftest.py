"""Tests never read the real model-server key from pitwall-ai/.env (they would call the live model), nor the real accounts and records."""
import pytest

from backend import accounts, turn

accounts.real_user_of = accounts.user_of


@pytest.fixture(autouse=True)
def _no_key_file(monkeypatch, tmp_path):
    monkeypatch.setenv("PITWALL_LLM_KEY_FILE", "none")
    monkeypatch.setenv("PITWALL_TRACE_DIR", str(tmp_path / "traces"))


@pytest.fixture(autouse=True)
def _logged_in(monkeypatch, tmp_path):
    """Every request counts as logged in; tests/test_accounts.py puts the real check back."""
    monkeypatch.setenv("PITWALL_DB", str(tmp_path / "records.sqlite"))
    monkeypatch.setenv("PITWALL_ACCOUNTS", "Ann,Bob")
    monkeypatch.setenv("PITWALL_ADMIN", "Ann")
    monkeypatch.setenv("PITWALL_PASSWORD", "secret")
    monkeypatch.setattr(accounts, "user_of", lambda token: "Ann")
    monkeypatch.setattr(turn, "_now", {"user": None, "seen": 0.0, "running": False, "leaving": False})
