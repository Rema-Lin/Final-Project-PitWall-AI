"""Track identity shared by data, rules, model metadata and the UI (no heavy imports)."""
from __future__ import annotations

import unicodedata


def track_key(race: str) -> str:
    """Stable ASCII key: "Bahrain" / "Bahrain Grand Prix" -> "bahrain", "São Paulo" -> "saopaulo"."""
    text = unicodedata.normalize("NFKD", str(race)).encode("ascii", "ignore").decode().lower()
    return "".join(ch for ch in text if ch.isalnum()).removesuffix("grandprix")
