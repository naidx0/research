"""Unlabelled sources -> cases, patterns and the conditions behind them.

Sessions label themselves: every tool call has a recorded outcome. `sessions` reads the
corpus twice. The first pass collects failures, the call that later fixed each one and
what each tool accepts when it works. The failures of the older sessions are grouped;
the second pass then tests, over every call, which condition known *before* the call
separates a group's failures from the calls that worked ("Bash and at least 7,500
bytes"). Conditions are chosen on the older sessions and scored on the newest, which
took no part in the choice.

`records` reads any CSV, TSV, JSON, JSONL, SQLite table or folder of text files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

from .corpus import load_atif
from .redact import Redactor
from .signals import command_of

LOOKAHEAD = 6  # calls after a failure searched for its fix
WORD = re.compile(r"\w{2,}")
TOKEN = re.compile(r"[A-Za-z_][\w.\-]{2,}|`+|\$\(|<<|--[\w-]+")
# A refusal by a person or a safety check. What the agent ran next is not a fix, and
# learning from it would teach a way around the refusal.
DENIED = re.compile(r"denied by|denied this command|safety check|doesn't want to proceed|tool use was rejected|"
                    r"requires? approval|protected from removal|hook error", re.I)
MIN_PRECISION = 0.2  # of the calls meeting a condition, the share that must have failed this way
MIN_SHARE = 0.1  # of a pattern's failures, the share a condition must cover
MIN_LIFT = 10  # times likelier to fail when the condition holds than when it does not
SECOND = 0.05  # F1 a second condition must add; less than that is fitting noise


def digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8", "replace")).hexdigest()[:16]


def call_text(tool: str, args: dict) -> str:
    command = command_of(tool, args)
    return command if command is not None else json.dumps(args, ensure_ascii=False, sort_keys=True)


def overlap(a: str, b: str) -> float:
    x, y = Counter(WORD.findall(a)), Counter(WORD.findall(b))
    return 2 * sum((x & y).values()) / max(1, sum(x.values()) + sum(y.values()))


def system_of(cwd: str | None) -> str:
    return "windows" if re.match(r"[A-Za-z]:", cwd or "") else "posix"


def calls_of(atif: dict) -> list[dict]:
    """Answered calls in order, with the user's last message before each."""
    out, ask = [], ""
    for step in atif.get("steps", ()):
        if step.get("source") == "user":
            ask = step.get("message") or ask
        results = {r.get("source_call_id"): r for r in (step.get("observation") or {}).get("results", ())}
        for call in step.get("tool_calls", ()):
            result = results.get(call.get("tool_call_id"))
            args = call.get("arguments")
            if result is None or not isinstance(args, dict):
                continue
            out.append({"id": call["tool_call_id"], "tool": call.get("function_name") or "?", "args": args, "ask": ask,
                        "failed": bool((result.get("extra") or {}).get("is_error")), "output": result.get("content") or ""})
    return out


def _collect(job: tuple[Path, dict]) -> dict:
    """First pass over one session: failures with fixes, tool contracts, sample commands."""
    corpus, row = job
    calls = calls_of(load_atif(corpus, row))
    failures, contracts, commands = [], defaultdict(Counter), []
    for i, c in enumerate(calls):
        text = call_text(c["tool"], c["args"])
        if not c["failed"]:
            contracts[c["tool"]].update({"": 1, **{k: 1 for k in c["args"]}})
            if c["tool"] in ("Bash", "bash") and 40 <= len(text) <= 400 and "<<" not in text and "[REDACTED" not in text:
                commands.append((c["id"], text))
            continue
        denied = bool(DENIED.search(c["output"][:4000]))
        fix = None if denied else next(
            (n for n in calls[i + 1:i + 1 + LOOKAHEAD]
             if not n["failed"] and n["tool"].lower() == c["tool"].lower() and n["args"] != c["args"]
             and overlap(text, call_text(n["tool"], n["args"])) >= 0.6), None)
        failures.append({
            "call": c["id"], "tool": c["tool"], "args": c["args"], "error": c["output"][:4000], "ask": c["ask"][-1500:],
            "denied": denied, "fix": fix and {"tool": fix["tool"], "args": fix["args"]},
        })
    return {"failures": failures, "contracts": {k: dict(v) for k, v in contracts.items()}, "commands": commands}


def holds(kind: str, value, tool: str, args: dict, text: str, where: str) -> bool:
    if kind == "bytes":
        return len(text.encode("utf-8", "replace")) >= value
    if kind == "contains":
        return value in text
    if kind == "without":
        return value not in args
    if kind == "with":
        return value in args
    return where == value  # "system"


def _measure(job: tuple[Path, dict, dict]) -> list[tuple[str, str, int]]:
    """Second pass over one session: per call, which candidate conditions hold, as a bit mask."""
    corpus, row, conditions = job
    where = system_of(row.get("cwd"))
    out = []
    for c in calls_of(load_atif(corpus, row)):
        wanted = conditions.get(c["tool"])
        if wanted:
            text = call_text(c["tool"], c["args"])
            mask = sum(1 << b for b, (k, v) in enumerate(wanted) if holds(k, v, c["tool"], c["args"], text, where))
            out.append((c["id"], c["tool"], mask))
    return out


def newest(rows: list[dict], frac: float, origin) -> set[str]:
    """The newest sessions holding `frac` of all tool calls; a session and its subagents stay together.

    Counting calls rather than sessions keeps a run of small recent sessions from
    leaving the sealed side nearly empty.
    """
    start, calls = {}, Counter()
    for r in rows:
        g = origin(r)
        start[g] = min(start.get(g, "~"), r.get("started_at") or "")
        calls[g] += r["signals"]["tool_calls"]
    sealed, room = set(), frac * sum(calls.values())
    for g in sorted(start, key=lambda g: (start[g], g), reverse=True)[:-1]:
        if room <= 0:
            break
        sealed.add(g)
        room -= calls[g]
    return sealed if frac > 0 else set()


def _pool(work, jobs: list, workers: int | None):
    workers = workers or min(8, os.cpu_count() or 1)
    if workers == 1 or len(jobs) < 16:
        return [work(j) for j in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(work, jobs, chunksize=8))


def candidates(cases: list[dict], others: list[dict], keys: set[str]) -> list[tuple[str, object]]:
    """Conditions worth testing for one group of failures of one tool."""
    texts = [call_text(c["tool"], c["args"]) for c in cases]
    sizes = sorted(len(t.encode("utf-8", "replace")) for t in texts)
    out: list[tuple[str, object]] = [("bytes", b) for q in (0.02, 0.05, 0.1, 0.25, 0.5)
                                     if (b := sizes[int(q * (len(sizes) - 1))] // 100 * 100) >= 500]
    common = Counter(t for text in texts for t in set(TOKEN.findall(text)))
    usual = Counter(t for c in others for t in set(TOKEN.findall(call_text(c["tool"], c["args"]))))
    frequent = [t for t, n in common.items() if n >= 0.6 * len(texts)]
    frequent.sort(key=lambda t: usual[t] / max(1, len(others)) - common[t] / len(texts))
    out += [("contains", t) for t in frequent[:8]]
    present = Counter(k for c in cases for k in c["args"])
    out += [("without", k) for k in sorted(keys) if present[k] <= 0.1 * len(cases)]
    out += [("with", k) for k in sorted(present) if present[k] >= 0.6 * len(cases) and k not in keys]
    where = Counter(c["system"] for c in cases)
    if where.most_common(1)[0][1] >= 0.9 * len(cases):
        out.append(("system", where.most_common(1)[0][0]))
    return list(dict.fromkeys(out))


def phrase(kind: str, value) -> str:
    if kind == "bytes":
        return f"at least {value:,} bytes"
    return {"contains": "contains `{}`", "without": "no `{}` argument", "with": "has a `{}` argument",
            "system": "on {}"}[kind].format(value)


def explain(patterns: list[dict], conditions: dict[str, list], calls: dict[str, tuple], group_of: dict[str, int]) -> None:
    """Attach to each pattern the condition that best predicts it, with old and new scores."""
    import numpy as np

    by_tool: dict[str, list] = defaultdict(list)
    for cid, (tool, mask, sealed) in calls.items():
        by_tool[tool].append((mask, sealed, group_of.get(cid, -1)))
    tables = {}
    for tool, rows in by_tool.items():
        bits = np.array([[m >> b & 1 for b in range(len(conditions[tool]))] for m, _, _ in rows], dtype=bool)
        tables[tool] = bits, np.array([s for _, s, _ in rows], dtype=bool), np.array([g for _, _, g in rows])
    for p in patterns:
        best = None
        for tool in p["tools"]:
            size = 1
            if tool not in tables:
                continue
            bits, sealed, group = tables[tool]
            hit = group == p["index"]
            old, total = ~sealed, int((hit & ~sealed).sum())
            for combo in [c for n in (1, 2) for c in combinations(p["conditions"].get(tool, ()), n)]:
                fires = bits[:, list(combo)].all(1)
                n, good = int((fires & old).sum()), int((fires & hit & old).sum())
                if good < max(4, MIN_SHARE * p["failures"]) or good / n < MIN_PRECISION:
                    continue
                if (good / n) < MIN_LIFT * (total - good) / max(1, int(old.sum()) - n):
                    continue
                score = 2 * good / (n + total)  # F1
                if best is None or score > best[0] + (SECOND if len(combo) > size else 1e-9):
                    best, size = (score, tool, combo, n, good, total, fires, hit, sealed), len(combo)
        if best:
            _, tool, combo, n, good, total, fires, hit, sealed = best
            old_all, new_n = int((~sealed).sum()), int((fires & sealed).sum())
            new_good = int((fires & hit & sealed).sum())
            p["condition"] = {
                "when": f"{tool} call, " + " and ".join(phrase(*conditions[tool][b]) for b in combo),
                "tests": [[tool, *conditions[tool][b]] for b in combo],
                "calls": n, "failed": good, "of": total,
                "otherwise": round((total - good) / max(1, old_all - n), 6),
                "sealed_calls": new_n, "sealed_failed": new_good, "sealed_of": int((hit & sealed).sum()),
            }
        del p["conditions"]


def sessions(corpus: Path, rows: list[dict], sealed_frac: float = 0.2, min_size: int = 5, workers: int | None = None) -> dict:
    """Cases (one per distinct failed call), patterns, tool contracts and commands that worked."""
    from .connect import Groups, signature

    rows = [r for r in rows if (r.get("signals") or {}).get("tool_calls")]
    origin = lambda r: r.get("parent_session") or r.get("session_id") or r["source"]  # noqa: E731
    sealed_groups = newest(rows, sealed_frac, origin)
    seen: set[str] = set()
    cases, commands = [], []
    seen_args: dict[str, Counter] = defaultdict(Counter)
    for row, got in zip(rows, _pool(_collect, [(corpus, r) for r in rows], workers)):
        sealed = origin(row) in sealed_groups
        if not sealed:
            for tool, counts in got["contracts"].items():
                seen_args[tool].update(counts)
        for f in got["failures"]:
            if f["call"] in seen:  # a resumed session repeats the original's calls
                continue
            seen.add(f["call"])
            cases.append({
                "id": digest(f["call"]), **f, "text": signature(f["error"]), "group": origin(row), "source": row["atif"],
                "time": row.get("started_at") or "", "system": system_of(row.get("cwd")), "model": row.get("model"),
                "harness": row["harness"], "split": "sealed" if sealed else "train",
            })
        commands += [(digest(c), text, "sealed" if sealed else "train", row.get("started_at") or "")
                     for c, text in got["commands"] if not (c in seen or seen.add(c))]

    contracts = {t: {"tool": t, "calls": c[""], "required": sorted(k for k, n in c.items() if k and n >= 0.99 * c[""]),
                     "allowed": sorted(k for k in c if k)} for t, c in seen_args.items() if c[""] >= 5}
    train = [c for c in cases if c["split"] == "train"]
    held = [c for c in cases if c["split"] == "sealed"]
    groups = Groups([c["text"] for c in train], min_size)
    for c, g in zip(train + held, groups.of + groups.assign([c["text"] for c in held])):
        c["pattern"] = g

    patterns, conditions = [], defaultdict(list)
    for g in range(groups.count):
        mine = [c for c in train if c["pattern"] == g]
        tools = [t for t, n in Counter(c["tool"] for c in mine).most_common() if n >= max(3, 0.1 * len(mine))]
        bits = {}
        for tool in tools:
            own = [c for c in mine if c["tool"] == tool]
            others = [c for c in train if c["tool"] == tool and c["pattern"] != g]
            found = candidates(own, others, set(contracts.get(tool, {}).get("required", ())))
            conditions[tool] += [x for x in found if x not in conditions[tool]]
            bits[tool] = [conditions[tool].index(x) for x in found]
        example = Counter(c["text"] for c in mine).most_common(1)[0][0]
        after = [c for c in held if c["pattern"] == g]
        patterns.append({
            "index": g, "key": digest(example), "example": example, "tools": tools, "conditions": bits,
            "failures": len(mine), "sessions": len({c["group"] for c in mine}), "sealed_failures": len(after),
            "fixed": sum(bool(c["fix"]) for c in mine), "last_seen": max(c["time"] for c in mine + after)[:10],
        })

    calls: dict[str, tuple] = {}
    if patterns:
        work = [(corpus, r, dict(conditions)) for r in rows]
        for row, got in zip(rows, _pool(_measure, work, workers)):
            for cid, tool, mask in got:
                calls.setdefault(cid, (tool, mask, origin(row) in sealed_groups))
        explain(patterns, conditions, calls, {c["call"]: c["pattern"] for c in cases})
    patterns.sort(key=lambda p: -(p["failures"] + p["sealed_failures"]))
    names = {p["index"]: f"P{i + 1}" for i, p in enumerate(patterns)}
    for p in patterns:
        p["name"] = names[p.pop("index")]
    for c in cases:
        c["pattern"] = names.get(c["pattern"])
    return {"kind": "sessions", "cases": cases, "patterns": patterns, "contracts": contracts, "commands": commands}


# ---------------------------------------------------------------- any other data

def seal(cases: list[dict], frac: float) -> None:
    """Give every case a split: the newest groups are sealed. With no clock, a stable pseudo-random choice of groups."""
    first: dict[str, str] = {}
    for c in cases:
        first[c["group"]] = min(first.get(c["group"], "~"), c["time"] or digest(c["group"]))
    order = sorted(first, key=lambda g: (first[g], g))
    sealed = set(order[len(order) - round(len(order) * frac):]) if frac else set()
    for c in cases:
        c["split"] = "sealed" if c["group"] in sealed else "train"


def grouped(cases: list[dict], min_size: int) -> list[dict]:
    """Give every case its pattern. Groups are found on the training side; the sealed cases only join them."""
    from .connect import Groups

    train = [c for c in cases if c["split"] == "train"]
    held = [c for c in cases if c["split"] == "sealed"]
    groups = Groups([c["text"] for c in train], min_size)
    for c, g in zip(train + held, groups.of + groups.assign([c["text"] for c in held])):
        c["pattern"] = g
    sizes = Counter(c["pattern"] for c in train if c["pattern"] >= 0)
    names = {g: f"P{i + 1}" for i, (g, _) in enumerate(sizes.most_common())}
    patterns = []
    for g, name in names.items():
        mine = [c for c in train if c["pattern"] == g]
        example = min((c["text"] for c in mine), key=len)
        patterns.append({"name": name, "key": digest(example), "example": example, "records": len(mine),
                         "labels": dict(Counter(c["label"] for c in mine if c["label"]).most_common(5))})
    for c in cases:
        c["pattern"] = names.get(c["pattern"])
    return patterns


def _rows_of(path: Path | str, table: str | None):
    if str(path).startswith("hf:"):
        from .hub import rows
        yield from rows(str(path))
        return
    kind = path.suffix.lower()
    if path.is_dir():
        for f in sorted(p for p in path.rglob("*") if p.suffix.lower() in (".txt", ".md", ".log")):
            yield {"text": f.read_text(encoding="utf-8", errors="replace"), "file": f.relative_to(path).as_posix()}
    elif kind in (".csv", ".tsv"):
        csv.field_size_limit(2**31 - 1)
        with open(path, encoding="utf-8-sig", errors="replace", newline="") as fh:
            yield from csv.DictReader(fh, delimiter="\t" if kind == ".tsv" else ",")
    elif kind in (".jsonl", ".ndjson"):
        with open(path, encoding="utf-8", errors="replace") as fh:
            yield from (json.loads(line) for line in fh if line.strip())
    elif kind == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        yield from data if isinstance(data, list) else next((v for v in data.values() if isinstance(v, list)), [])
    elif kind in (".db", ".sqlite", ".sqlite3"):
        db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            tables = [t for (t,) in db.execute("select name from sqlite_master where type='table' order by name")]
            if table not in tables:
                raise SystemExit(f"harvest: pass --table, one of: {', '.join(tables)}")
            cursor = db.execute('select * from "{}"'.format(table.replace('"', '""')))
            names = [d[0] for d in cursor.description]
            yield from (dict(zip(names, r)) for r in cursor)
        finally:
            db.close()
    else:
        raise SystemExit(f"harvest: cannot read {path}; give a CSV, TSV, JSON, JSONL, SQLite file or a folder of text")


def as_text(value) -> str:
    return value if isinstance(value, str) else "" if value is None else json.dumps(value, ensure_ascii=False)


def text_column(rows: list[dict], skip: set[str]) -> str:
    """The column that reads like prose: the longest on average, by distinct content."""
    sample, score = rows[:500], {}
    for key in {k for r in sample for k in r if k} - skip:
        values = [as_text(r.get(key)) for r in sample]
        score[key] = sum(map(len, values)) / len(values) * len(set(values)) / len(values)
    if not score:
        raise SystemExit("harvest: no text column found; pass --text")
    return max(sorted(score), key=score.get)


def records(path: Path | str, text: str | None = None, label: str | None = None, time: str | None = None,
            group: str | None = None, table: str | None = None, sealed_frac: float = 0.2, min_size: int = 5) -> dict:
    """Cases (one per distinct record), and patterns over the ones that are not sealed."""
    raw = [r for r in _rows_of(path, table) if isinstance(r, dict)]
    if not raw:
        raise SystemExit(f"harvest: no records in {path}")
    fields = [f.strip() for f in text.split(",")] if text else [text_column(raw, {label, time, group} - {None})]
    missing = [f for f in [*fields, label, time, group] if f and not any(f in r for r in raw)]
    if missing:
        raise SystemExit(f"harvest: no column {', '.join(missing)}; found: {', '.join(sorted({k for r in raw for k in r if k}))}")
    redactor, cases, seen = Redactor(), [], {}
    for n, r in enumerate(raw):
        body = redactor.text("\n".join(filter(None, (as_text(r.get(f)).strip() for f in fields))))
        key = digest(re.sub(r"\s+", " ", body.lower()))
        given = as_text(r.get(label)).strip() if label else ""
        if not body or key in seen:
            if body and given and seen[key]["label"] not in (None, given):
                seen[key]["conflict"] = True  # one text, two labels: neither is trusted
            continue
        seen[key] = {"id": key, "text": body, "row": n, "time": as_text(r.get(time)) if time else "",
                     "group": as_text(r.get(group)) if group else key, "label": given or None}
        cases.append(seen[key])
    for c in cases:
        if c.pop("conflict", False):
            c["label"] = None
    seal(cases, sealed_frac)
    patterns = grouped(cases, min_size)
    return {"kind": "records", "cases": cases, "patterns": patterns, "duplicates": len(raw) - len(cases),
            "columns": fields, "redactions": dict(redactor.counts)}
