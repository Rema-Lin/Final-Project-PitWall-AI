"""Progressive Skill loading: catalogue first, body on selection, references on demand.

Only `name` and `description` from each SKILL.md front matter enter the prompt at
start. Every body or reference load is recorded with its size and hash so the
context cost of Skills can be measured; tokens stay None unless the model
service reports them.

Each body has one part per role (ROLE_SECTIONS). With four roles, every role gets
its own part; a single agent reads the whole body. A Skill may add a SECOND_ROUND
part: the Strategy role gets it once, after its first calculations succeeded.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
# 原計畫書的四個核心 Skills；race-time-optimization 和 lap-time-forecast 是後來加的。
CORE_SKILLS = ("pit-window-analysis", "safety-car-response", "counterfactual-replay", "post-race-review")
# Author is the Supervisor when it writes the answer.
ROLE_SECTIONS = {"Strategy": "計算步驟", "Author": "寫答案", "Risk Reviewer": "檢查重點"}
SECOND_ROUND = "第二輪"


class SkillLibrary:
    def __init__(self, root: Path | None = None):
        self.dir = (Path(root) if root else ROOT) / "skills"
        self._catalog: list[dict] | None = None

    def catalog(self) -> list[dict]:
        if self._catalog is None:
            entries = []
            for path in sorted(self.dir.glob("*/SKILL.md")):
                meta = self._front_matter(path)
                if meta.get("name") == path.parent.name and meta.get("description"):
                    entries.append({"name": meta["name"], "description": meta["description"],
                                    "core": meta["name"] in CORE_SKILLS})
            self._catalog = entries
        return [dict(e) for e in self._catalog]

    @staticmethod
    def _front_matter(path: Path) -> dict:
        meta, inside = {}, False
        with path.open(encoding="utf-8") as handle:  # stop at the closing fence: body is not read here
            for line in handle:
                line = line.rstrip("\n")
                if line.strip() == "---":
                    if inside:
                        break
                    inside = True
                    continue
                if inside and ":" in line:
                    key, value = line.split(":", 1)
                    meta[key.strip()] = value.strip()
        return meta

    def names(self) -> list[str]:
        return [e["name"] for e in self.catalog()]

    def load(self, name: str) -> dict:
        if name not in self.names():
            raise ValueError(f"Unknown skill: {name}")
        text = (self.dir / name / "SKILL.md").read_text(encoding="utf-8")
        body = text.split("---", 2)[2].strip() if text.startswith("---") else text
        parts = re.split(r"^## +(.+?) *$", body, flags=re.M)
        return {"name": name, "body": body, "loaded_characters": len(body),
                "sections": {title: part.strip() for title, part in zip(parts[1::2], parts[2::2])},
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "tokens": None}

    def reference(self, name: str = "rules") -> dict:
        path = (self.dir / "references" / f"{name}.md").resolve()
        if path.parent != (self.dir / "references").resolve() or not path.exists():
            raise ValueError(f"Unknown skill reference: {name}")
        text = path.read_text(encoding="utf-8")
        return {"name": name, "body": text, "loaded_characters": len(text),
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "tokens": None}
