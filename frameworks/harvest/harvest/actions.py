"""Learn from an action log: what was known, what the system did, and what the person did about it.

    {"seen": "zoom to the anchor", "did": "zoom_in", "result": "undone", "instead": "goto anchorage",
     "episode": "s41/17", "step": 0, "group": "session 41", "time": "2026-12-22T09:14:03Z",
     "actions": ["zoom_in", "goto anchorage", "wait", "ask"], "cost": {"wrong action": 10}}

Only `seen`, `did` and `result` are required. `seen` holds what was known at that moment and
nothing that came later. `did` and `instead` are an action's name or its JSON.

    kept        nobody took it back. Weak evidence that it was right
    corrected   taken back, and something else was done `instead`. A candidate, not a truth
    undone      taken back, or it failed or was refused, and nothing says what was right

People change their minds, so none of this scores a model. It is imitated until a person has
looked, and what they undid is what `queue` asks about first. When a person or a safety rule
refused an action, whatever came next is not recorded as the fix.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from . import env, factory
from .mine import digest, grouped, seal
from .redact import Redactor

SURE = {"kept": 0.9, "corrected": 0.5, "undone": 0.0, "failed": 0.0, "refused": 0.0}


def text_of(action) -> str:
    return action.strip() if isinstance(action, str) else json.dumps(action, ensure_ascii=False)


def load(home: Path, files: list[Path], sealed_frac: float = 0.2, min_size: int = 5) -> dict:
    """Bring logs into a factory directory. Loading a longer log again keeps every label a person gave."""
    redactor, cases, said = Redactor(), {}, []
    for file in files:
        for n, row in enumerate(factory._read(file), 1):
            result = row.get("result")
            if not isinstance(row.get("seen"), str) or not row["seen"].strip() or row.get("did") is None or result not in SURE:
                raise SystemExit(f"harvest: {file.name} line {n}: needs `seen`, `did` and a `result`, one of {', '.join(SURE)}")
            seen, did = redactor.text(row["seen"].strip()), text_of(row["did"])
            episode = str(row.get("episode") or digest(file.name, str(n)))
            case = digest(episode, str(row.get("step") or 0), seen)
            cases[case] = {"id": case, "text": seen, "did": did, "result": result, "episode": episode, "group": str(row.get("group") or episode),
                           "time": str(row.get("time") or ""), "label": None,
                           **{k: row[k] for k in ("system", "actions", "cost") if row.get(k)}}
            right = did if result == "kept" else text_of(row["instead"]) if result == "corrected" and row.get("instead") else ""
            said.append({"case": case, "label": right, "by": result, "confidence": SURE[result] if right else 0.0})
    if not cases:
        raise SystemExit("harvest: the log is empty")
    rows = list(cases.values())
    seal(rows, sealed_frac)
    patterns = grouped(rows, min_size)
    got = factory.save(home, {"kind": "log", "cases": rows, "patterns": patterns, "redactions": dict(redactor.counts)})
    side = {c["id"]: c["split"] for c in rows}
    with open(home / "decisions.jsonl", "a", encoding="utf-8", newline="\n") as fh:  # the exam is told nothing
        fh.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in said if side[s["case"]] == "train")
    return {**got, "results": dict(Counter(c["result"] for c in rows).most_common())}


def tasks(cases: list[dict], labels: dict[str, str], guessed: dict[str, dict]) -> tuple[list[dict], dict]:
    """A person's answers score a model; what stood or was done instead is only imitated."""
    out, count = [], Counter()
    for c in cases:
        said, guess = labels.get(c["id"]), guessed.get(c["id"], {})
        right = said or (guess.get("label") if c["split"] == "train" else None)
        if not right:
            count["open"] += 1
            continue
        origin = "confirmed" if said else guess["by"]
        count[origin] += 1
        out.append({**env.decision_task(c["text"], right, c.get("actions"), c.get("system"), c.get("cost")), "origin": origin,
                    "confidence": 1.0 if said else guess["confidence"], "case": c["id"], "pattern": c["pattern"], "split": c["split"],
                    "time": c["time"], "group": c["group"]})
    return out, dict(count)
