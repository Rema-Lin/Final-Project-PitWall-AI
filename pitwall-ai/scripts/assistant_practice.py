"""Ask the assistant practice questions and print the answers for reading. Nothing is scored.

    python -m scripts.assistant_practice            # all of them, with the language model
    python -m scripts.assistant_practice B,C02      # by letter or id
    python -m scripts.assistant_practice all nollm  # fixed rules only

evals/assistant_practice.json may be read and tuned on; the 50 frozen questions in evals/assistant_usefulness.json may not.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

from agents.assistant import Assistant
from agents.context import ScreenContext
from agents.llm import ServerLLM
from agents.mcp_client import DirectToolClient

QUESTIONS = Path(__file__).resolve().parents[1] / "evals" / "assistant_practice.json"


def main() -> None:
    wanted = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] != "all" else None
    assistant = Assistant(DirectToolClient(), None if "nollm" in sys.argv else ServerLLM.from_env(), save_traces=False)
    for q in json.loads(QUESTIONS.read_text(encoding="utf-8")):
        if wanted and not any(q["id"] == w or q["id"][0] == w for w in wanted):
            continue
        started = time.perf_counter()
        result = assistant.run(q["question"], ScreenContext(q["session_id"], q["driver"], q["lap"]), commentary=True)
        answer, parsed = result["answer"] or {}, result["parsed"] or {}
        print(f"\n### {q['id']} {q['question']}  [{q['session_id']} {q['driver']} L{q['lap']}] {time.perf_counter() - started:.1f}s, model x{result['budget']['used']['model_calls']}")
        if q.get("truth"):
            print("truth:", q["truth"])
        print("read as:", parsed.get("kind"), parsed.get("by"), json.dumps(parsed.get("fields"), ensure_ascii=False))
        print("conditions:", answer.get("conditions"))
        print("answer:", answer.get("summary_zh") or result["message"] or result["error"])
        for row in ((answer.get("table") or {}).get("rows") or [])[:4]:
            print("   ", row)
        if answer.get("commentary") is not None:
            print("AI:", "".join(s["text"] for s in answer["commentary"]), "| dropped:", [(d["text"], d["reason"]) for d in result["validation"].get("dropped", [])])
        print("notes:", answer.get("lines"), flush=True)


if __name__ == "__main__":
    main()
