"""A model does the reading: it names the groups `mine` found, then sorts every record into them.

Any OpenAI-compatible endpoint works. The prompts are the ones the small labelling model is
trained on (`bench/curator.py`). What the model says is kept apart from what a person says:
its labels may be imitated, never examined with and never paid a reward on. Where it answers
"none of these" or is unsure, the record stays open and `queue` asks a person first.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import env, factory
from .corpus import write_atomic

RECORDS = 8  # shown to name a group
EXAMPLES = 4  # similar confirmed records shown with the one to sort
CHECKED = 200  # confirmed records also sorted, to see how often the model agrees with a person


def answer(url: str, model: str, prompt: list[dict]) -> tuple[str, float | None]:
    """(reply, the probability the model gave it, if the endpoint reports one)."""
    got = factory.chat(url, model, prompt, 64, 120, temperature=0.0, seed=0, reasoning_effort="none", logprobs=True)
    text = env.answer_text(got["message"].get("content") or "").split("\n")[0].strip()
    parts = (got.get("logprobs") or {}).get("content") or []
    return text, round(math.exp(sum(p["logprob"] for p in parts)), 4) if parts else None


def _records(home: Path) -> tuple[dict, list[dict], dict[str, str]]:
    meta, cases = factory.load(home)
    if meta["kind"] != "records":
        raise SystemExit("harvest: only records are named and labelled; sessions are reviewed by pattern")
    train = [c for c in cases if c["split"] == "train"]
    _, labels = factory.decisions(home, cases)
    return meta, train, {c["id"]: said for c in train if (said := labels.get(c["id"]) or c["label"])}


def names(home: Path, model: str, url: str) -> dict:
    """Propose a category per group, reusing a name when it already fits. Writes names.json, for a person to edit."""
    meta, train, known = _records(home)
    used = [n for n, _ in Counter(known.values()).most_common()]
    of, members = {}, {}
    for c in sorted(train, key=lambda c: c["id"]):  # ids are hashes: a stable shuffle
        if c["pattern"]:
            members.setdefault(c["pattern"], []).append(c["text"])
    for p in meta["patterns"]:  # largest first
        said, _ = answer(url, model, env.name_prompt(members[p["name"]][:RECORDS], used))
        name = next((n for n in used if env.clean_label(n) == env.clean_label(said)), said)
        if not name or len(name) > 80 or env.clean_label(name) == env.NONE:
            continue
        if name not in used:
            used.append(name)
        of[p["name"]] = name
    write_atomic(home / "names.json", json.dumps({"names": used, "by": model, "patterns": of}, indent=1, ensure_ascii=False) + "\n")
    return {"names": used, "by": model, "patterns": of}


def label(home: Path, model: str, url: str, categories: list[str] | None = None, workers: int = 4, least: float = 0.5) -> dict:
    """Sort every open training record. Records that were already sorted by this model into these names are kept."""
    from .connect import Space

    began = time.monotonic()
    _, train, known = _records(home)
    if not categories and (home / "names.json").is_file():
        categories = json.loads((home / "names.json").read_text(encoding="utf-8"))["names"]
    categories = list(dict.fromkeys(n.strip() for n in categories or sorted(set(known.values())) if n.strip()))
    if len(categories) < 2:
        raise SystemExit("harvest: no categories yet; run `harvest factory names`, or pass --names")
    exact = {env.clean_label(n): n for n in categories}
    if len(exact) < len(categories):
        raise SystemExit(f"harvest: some names differ only in case or spacing; make them one: {categories}")
    before = {c for c, g in factory.guesses(home).items() if g["by"] == model and (g["label"] in categories or not g["label"])}
    checked = [c for c in sorted(train, key=lambda c: c["id"]) if c["id"] in known][:CHECKED]
    todo = [c for c in train if c["id"] not in known and c["id"] not in before] + [c for c in checked if c["id"] not in before]

    shown: dict[str, list[tuple[str, str]]] = {}
    told = [c for c in train if known.get(c["id"]) in categories]
    if told and todo:
        space = Space([c["text"] for c in told])
        near = space.embed([c["text"] for c in todo]) @ space.vectors.T
        for c, row in zip(todo, near):  # a record is never shown its own answer
            best = [told[i] for i in row.argsort()[::-1][:EXAMPLES + 1] if told[i]["id"] != c["id"]][:EXAMPLES]
            shown[c["id"]] = [(t["text"], known[t["id"]]) for t in reversed(best)]

    def one(c: dict) -> dict:
        said, sure = answer(url, model, env.sort_prompt(c["text"], categories, shown.get(c["id"], ())))
        name = exact.get(env.clean_label(said), "")
        return {"case": c["id"], "label": name if sure is None or sure >= least else "", "by": model, "confidence": sure}

    labelled = open_ = 0
    # Written as it goes, so a run that is cut off keeps its work.
    with ThreadPoolExecutor(workers) as pool, open(home / "decisions.jsonl", "a", encoding="utf-8", newline="\n") as fh:
        for row in pool.map(one, todo):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if row["case"] not in known:
                labelled, open_ = labelled + bool(row["label"]), open_ + (not row["label"])
    got = factory.guesses(home)
    agreed = [got[c["id"]]["label"] == known[c["id"]] for c in checked if got[c["id"]]["label"]]
    return {"model": model, "labelled": labelled, "unsure": open_, "names": categories,
            "agreement": {"checked": len(agreed), "right": sum(agreed)} if agreed else None,
            "seconds": round(time.monotonic() - began, 1)}
