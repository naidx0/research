"""The corpus: redacted ATIF trajectories plus one index row per source file.

Layout under the corpus directory:

    index.jsonl                      one row per session file: provenance, metrics, signals
    atif/<harness>/<session>-<h>.json  the redacted trajectory, readable by Repo2RLEnv

Export is incremental: a source whose size, mtime and export settings are unchanged
keeps its row and file. Files that disappear from the harness stay in the corpus.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Iterable

from . import signals
from .atif import convert
from .redact import RULES_VERSION, Redactor
from .sources import Source

FORMAT = 1  # bump when index rows or ATIF output change meaning; forces a re-export
INDEX = "index.jsonl"


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._\-]+", "_", s)[:120]


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def load_index(corpus: Path) -> dict[str, dict]:
    path = corpus / INDEX
    if not path.is_file():
        return {}
    rows = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                rows[row["source"]] = row
    return rows


def write_index(corpus: Path, rows: Iterable[dict]) -> None:
    ordered = sorted(rows, key=lambda r: (r.get("started_at") or "", r["source"]))
    write_atomic(corpus / INDEX, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered))


def process(source: Source, corpus: Path, anonymize: bool, names: list[str] | None) -> dict:
    """Convert, redact, measure and store one session file. Never raises."""
    row: dict = {
        "format": FORMAT,
        "source": str(source.path),
        "harness": source.harness,
        "size": source.size,
        "mtime_ns": source.mtime_ns,
        "anonymized": anonymize,
        "rules": RULES_VERSION,
        "subagent": source.subagent,
    }
    try:
        atif, rows = convert(source.path, source.harness, source.subagent)
        row["sha256"] = rows.sha256
        row["session_id"] = atif["session_id"]
        if not any(s["source"] == "agent" for s in atif["steps"]):
            row["empty"] = True
            return row
        redactor = Redactor(anonymize, names)
        atif = redactor.tree(atif)
        extra = atif["extra"]
        first_call = next(
            (c.get("tool_call_id") for s in atif["steps"] for c in s.get("tool_calls", ()) if c.get("tool_call_id")),
            None,
        )
        tag = hashlib.sha256(str(source.path).encode()).hexdigest()[:8]
        rel = f"atif/{source.harness}/{safe_name(atif['session_id'])}-{tag}.json"
        write_atomic(corpus / rel, json.dumps(atif, ensure_ascii=False, separators=(",", ":")))
        row.update(
            atif=rel,
            model=atif["agent"].get("model_name"),
            agent_version=atif["agent"].get("version"),
            cwd=extra.get("cwd"),
            git_branch=extra.get("git_branch"),
            parent_session=extra.get("parent_session"),
            title=extra.get("title"),
            started_at=extra.get("started_at"),
            ended_at=extra.get("ended_at"),
            first_call_id=first_call,
            metrics=atif["final_metrics"],
            signals=signals.compute(atif),
            redactions=dict(redactor.counts),
            unparsed_lines=extra.get("unparsed_lines", 0),
            orphan_results=extra.get("orphan_results", 0),
        )
    except Exception as exc:  # one bad file must not stop a 10 GB export
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _process_star(args: tuple) -> dict:
    return process(*args)


def fresh(row: dict | None, source: Source, anonymize: bool) -> bool:
    return bool(
        row
        and row.get("format") == FORMAT
        and row.get("size") == source.size
        and row.get("mtime_ns") == source.mtime_ns
        and row.get("anonymized") == anonymize
        and row.get("rules") == RULES_VERSION
        and "error" not in row
    )


def export(
    corpus: Path,
    sources: list[Source],
    anonymize: bool = False,
    names: list[str] | None = None,
    jobs: int | None = None,
    force: bool = False,
    log: Callable[[str], None] = lambda m: print(m, file=sys.stderr),
) -> dict:
    started = time.monotonic()
    index = load_index(corpus)
    todo = [s for s in sources if force or not fresh(index.get(str(s.path)), s, anonymize)]
    todo.sort(key=lambda s: s.size, reverse=True)  # big files first keeps workers busy
    log(f"harvest: {len(sources)} session files, {len(todo)} to export, {len(sources) - len(todo)} unchanged")
    work = [(s, corpus, anonymize, names) for s in todo]
    jobs = jobs or min(8, os.cpu_count() or 1)
    if jobs == 1 or len(work) < 2:
        results = map(_process_star, work)
    else:
        pool = ProcessPoolExecutor(jobs)
        results = pool.map(_process_star, work, chunksize=4)
    done = 0
    try:
        for row in results:
            index[row["source"]] = row
            done += 1
            if done % 200 == 0:
                log(f"harvest: exported {done}/{len(todo)}")
    finally:
        if jobs != 1 and len(work) >= 2:
            pool.shutdown()
    write_index(corpus, index.values())

    current = {str(s.path) for s in sources}
    rows = [r for r in index.values() if r["source"] in current]
    redactions: Counter[str] = Counter()
    for r in rows:
        redactions.update(r.get("redactions") or {})
    return {
        "corpus": str(corpus),
        "session_files": len(sources),
        "exported": len(todo),
        "unchanged": len(sources) - len(todo),
        "trajectories": sum(1 for r in rows if r.get("atif")),
        "empty": sum(1 for r in rows if r.get("empty")),
        "errors": [{"source": r["source"], "error": r["error"]} for r in rows if r.get("error")],
        "redactions": dict(redactions.most_common()),
        "seconds": round(time.monotonic() - started, 2),
    }


def select(
    index: dict[str, dict],
    harnesses: set[str] | None = None,
    since: str | None = None,
    until: str | None = None,
    subagents: bool = True,
) -> list[dict]:
    """Index rows that have a trajectory and match the filters; dates compare as ISO prefixes."""
    out = []
    for r in index.values():
        if not r.get("atif") or (harnesses and r["harness"] not in harnesses):
            continue
        if not subagents and r.get("subagent"):
            continue
        day = (r.get("started_at") or "")[:10]
        if (since and day < since) or (until and day > until):
            continue
        out.append(r)
    return sorted(out, key=lambda r: (r.get("started_at") or "", r["source"]))


def load_atif(corpus: Path, row: dict) -> dict:
    with open(corpus / row["atif"], encoding="utf-8") as fh:
        return json.load(fh)
