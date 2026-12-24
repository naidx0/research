"""The data factory: mine -> review -> build -> prove, kept in one directory.

    cases.jsonl       one row per distinct failure or record, with its pattern and split
    patterns.json     groups found, the condition behind each, scores on sealed sessions
    report.md         the same for a person or an agent to read
    decisions.jsonl   what a reviewer decided; append-only, survives a new `mine`
    data/             tasks, SFT rows and preference pairs, plus the sealed exam's hash

The newest cases are sealed at `mine`: no group, condition, label or example is chosen
with them. `build` refuses to write training rows that repeat a sealed one.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import time
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import env
from .corpus import write_atomic
from .mine import call_text, digest

ACTIONS = ("teach", "rule", "skip")
PER_PATTERN = 40  # training rows one pattern may contribute, so a frequent cause cannot flood the set


def _read(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write(path: Path, rows: list[dict]) -> None:
    write_atomic(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def save(home: Path, mined: dict) -> dict:
    """Write a mining result; earlier decisions stay and are matched again by example."""
    _write(home / "cases.jsonl", mined["cases"])
    _write(home / "commands.jsonl", [dict(zip(("id", "text", "split", "time"), c)) for c in mined.get("commands", ())])
    meta = {k: v for k, v in mined.items() if k not in ("cases", "commands")}
    write_atomic(home / "patterns.json", json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    write_atomic(home / "report.md", report(home))
    splits = Counter(c["split"] for c in mined["cases"])
    return {"factory": str(home), "kind": mined["kind"], "cases": dict(splits), "patterns": len(mined["patterns"]),
            "in_a_pattern": sum(bool(c["pattern"]) for c in mined["cases"]),
            **{k: mined[k] for k in ("duplicates", "columns", "redactions") if k in mined}}


def load(home: Path) -> tuple[dict, list[dict]]:
    path = home / "patterns.json"
    if not path.is_file():
        raise SystemExit(f"harvest: nothing mined in {home}; run `harvest factory mine` first")
    return json.loads(path.read_text(encoding="utf-8")), _read(home / "cases.jsonl")


def decisions(home: Path, cases: list[dict]) -> tuple[dict[str, dict], dict[str, str]]:
    """(pattern name -> decision, case id -> a person's label). A pattern is found again by its example."""
    pattern_of = {c["text"]: c["pattern"] for c in cases if c.get("pattern")}
    patterns, labels = {}, {}
    for d in _read(home / "decisions.jsonl"):
        if "by" in d:
            continue
        if "case" in d:
            labels[d["case"]] = d["label"]
        elif name := pattern_of.get(d["example"]):
            patterns[name] = d
    return patterns, labels


def guesses(home: Path) -> dict[str, dict]:
    """case id -> the newest label a model gave it: {label, by, confidence}. The label is empty where it was unsure."""
    return {d["case"]: d for d in _read(home / "decisions.jsonl") if "by" in d}


def decide(home: Path, pattern: str, action: str, title: str, lesson: str) -> dict:
    meta, _ = load(home)
    found = next((p for p in meta["patterns"] if p["name"] == pattern), None)
    if not found:
        raise SystemExit(f"harvest: no pattern {pattern}; see {home / 'report.md'}")
    row = {"example": found["example"], "action": action, "title": title, "lesson": lesson}
    with open(home / "decisions.jsonl", "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_atomic(home / "report.md", report(home))
    return {"pattern": pattern, **row}


def _cell(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text).replace("|", "\\|")
    return text if len(text) <= limit else text[:limit - 1] + "…"


def report(home: Path) -> str:
    meta, cases = load(home)
    decided, _ = decisions(home, cases)
    splits = Counter(c["split"] for c in cases)
    grouped = sum(bool(c["pattern"]) for c in cases)
    out = [f"# Factory report\n\n{len(cases):,} distinct cases ({splits['train']:,} train, {splits['sealed']:,} sealed), "
           f"{len(meta['patterns'])} patterns covering {grouped / max(1, len(cases)):.0%}.\n"]
    if meta["kind"] in ("records", "log"):
        out += ["| Pattern | Records | Labels seen | Example |", "|---|---:|---|---|"]
        out += [f"| {p['name']} | {p['records']} | {', '.join(f'{k} {v}' for k, v in p['labels'].items()) or 'none'} | "
                f"{_cell(p['example'], 110)} |" for p in meta["patterns"][:60]]
        return "\n".join(out) + "\n"
    out += ["`Known before the call` is the condition that best predicts the failure, chosen on older sessions. The two "
            "scores are failures out of calls that met it, on those sessions and on the sealed newest ones.\n",
            "| Pattern | Failures (sealed) | Sessions | Last seen | Known before the call | Older | Sealed | Decision | Example |",
            "|---|---:|---:|---|---|---:|---:|---|---|"]
    for p in meta["patterns"][:60]:
        c, d = p.get("condition"), decided.get(p["name"])
        out.append(
            f"| {p['name']} | {p['failures']} ({p['sealed_failures']}) | {p['sessions']} | {p['last_seen']} | "
            + (f"{_cell(c['when'], 120)} | {c['failed']}/{c['calls']} | {c['sealed_failed']}/{c['sealed_calls']} | " if c else "none found | | | ")
            + f"{d['action'] + ': ' + _cell(d['title'], 60) if d else ''} | {_cell(p['example'], 140)} |")
    return "\n".join(out) + "\n"


def search(home: Path, query: str, k: int = 8) -> list[dict]:
    """The cases most like a question or an error message, with what fixed them."""
    from .connect import nearest

    _, cases = load(home)
    text = lambda c: c["text"] if "tool" not in c else f"{c['tool']} {c['text']} {call_text(c['tool'], c['args'])[:400]}"  # noqa: E731
    out = []
    for score, i in nearest([text(c) for c in cases], query, k):
        c = cases[i]
        row = {"similarity": score, "id": c["id"], "pattern": c["pattern"], "text": c["text"][:300]}
        if "tool" in c:
            row |= {"tool": c["tool"], "call": call_text(c["tool"], c["args"])[:300], "session": c["source"],
                    "fix": c["fix"] and call_text(c["fix"]["tool"], c["fix"]["args"])[:300]}
        elif c.get("label") and c["split"] != "sealed":
            row["label"] = c["label"]
        out.append(row)
    return out


# ---------------------------------------------------------------- labels for records

def queue(home: Path, n: int, path: Path) -> dict:
    """A CSV of the records most worth labelling, plus sealed ones to score the result on."""
    from .connect import Space, typical

    meta, cases = load(home)
    if meta["kind"] not in ("records", "log"):
        raise SystemExit("harvest: only records and action logs are labelled one by one; sessions are reviewed by pattern: `harvest factory decide`")
    _, labels = decisions(home, cases)
    done = {c["id"] for c in cases if c["label"] or c["id"] in labels}
    train = [c for c in cases if c["split"] == "train"]
    if guessed := guesses(home):  # a person's time goes to what the model is least sure of
        sure = lambda c: guessed[c["id"]]["confidence"] or 0.0 if c["id"] in guessed else 0.0  # noqa: E731
        picked = sorted((c for c in train if c["id"] not in done), key=lambda c: (sure(c), c["id"]))[:n]
    else:
        picked = [train[i] for i in typical(Space([c["text"] for c in train]), n, {i for i, c in enumerate(train) if c["id"] in done})]
    held = [c for c in cases if c["split"] == "sealed" and c["id"] not in done]
    exam = random.Random(0).sample(held, min(len(held), max(20, n // 4)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        log = meta["kind"] == "log"  # a reviewer sees what was done and what became of it
        w.writerow(["id", "split", "pattern", "text", "label", *(("did", "result", "instead") if log else ())])
        w.writerows([c["id"], c["split"], c["pattern"] or "", c["text"], "",
                     *((c["did"], c["result"], guessed.get(c["id"], {}).get("label", "") if c["result"] == "corrected" else "") if log else ())]
                    for c in picked + exam)
    return {"queue": str(path), "train": len(picked), "sealed": len(exam)}


def answer(home: Path, path: Path) -> dict:
    """Take the filled-in labels from a queue file. A row that names a model or an agent under `by` is not a person's."""
    _, cases = load(home)
    split = {c["id"]: c["split"] for c in cases}
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if (r.get("label") or "").strip():
                rows.append({"case": r["id"], "label": r["label"].strip()})
                if by := (r.get("by") or "").strip():
                    rows[-1] |= {"by": by, "confidence": float(r["confidence"]) if r.get("confidence") else None}
    unknown = [r["case"] for r in rows if r["case"] not in split]
    if unknown:
        raise SystemExit(f"harvest: {len(unknown)} ids in {path} are not in this factory, first: {unknown[0]}")
    if examined := [r["case"] for r in rows if "by" in r and split[r["case"]] == "sealed"]:
        raise SystemExit(f"harvest: only a person labels the exam; {len(examined)} exam rows name {rows[0].get('by')!r}")
    with open(home / "decisions.jsonl", "a", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return {"labels": len(rows), "distinct": len({r["label"] for r in rows})}


# ---------------------------------------------------------------- build

def skeleton(task: dict) -> str:
    """What makes two tasks the same lesson: a record's words, or the reference without paths, numbers and case."""
    kind = task.get("check", {}).get("kind")
    if kind in ("label", "name", "decision"):
        text = task["prompt"][-1]["content"].casefold()
        return digest(" ".join(re.findall(r"\w+", text)) or text)
    if kind and kind not in env.CHECKS:  # what matters in a plugged-in task is unknown, so only its spacing is ignored
        return digest(" ".join(task["prompt"][-1]["content"].split()))
    text = re.sub(r"(?:[A-Za-z]:)?(?:[\\/]+[\w.@~+\-]+)+[\\/]*", "P", task["solution"].lower())
    return digest(re.sub(r"\W+", " ", re.sub(r"\d+", "N", text)))


def session_tasks(meta: dict, cases: list[dict], commands: list[dict], limit: int, exam: int) -> list[dict]:
    """Real failures the checks can judge, then real commands broken the way real ones break."""
    tasks = []
    shells = [c for c in cases if c["tool"] in ("Bash", "bash") and c["fix"] and "<<" not in str(c["args"].get("command"))]
    with ThreadPoolExecutor(min(16, (os.cpu_count() or 4) * 2)) as pool:
        errors = list(pool.map(lambda c: env.syntax_error(str(c["args"].get("command") or "")), shells))
    for c, error in zip(shells, errors):
        start, fixed = str(c["args"].get("command") or ""), str(c["fix"]["args"].get("command") or "")
        if error and len(start) <= 2000:
            tasks.append({**env.bash_task(start, fixed, c["error"][-600:]), "origin": "failure", "case": c["id"],
                          "pattern": c["pattern"], "split": c["split"], "time": c["time"]})
    for c in cases:
        fix = c["fix"]
        contract = fix and meta["contracts"].get(fix["tool"])
        # A shared argument with another value means the later call was about something else.
        if not contract or any(c["args"][k] != v for k, v in fix["args"].items() if k in c["args"]):
            continue
        if env.violations(contract, c["tool"], c["args"]) and len(json.dumps(c["args"])) <= 4000:
            tasks.append({**env.call_task(c["tool"], c["args"], fix["args"], contract, c["error"][:1200]), "origin": "failure",
                          "case": c["id"], "pattern": c["pattern"], "split": c["split"], "time": c["time"]})
    # Broken copies: the original is a reference that is known to have run.
    room = {"train": limit, "sealed": exam}
    heads, chosen = Counter(), []
    for c in sorted(commands, key=lambda c: c["id"]):  # ids are hashes: a stable shuffle
        head = (c["split"], *re.findall(r"[\w./-]+", re.sub(r"^\s*cd\s+\S+\s*(?:&&|;)", "", c["text"]))[:2])
        broken = env.breaks(c["text"], random.Random(c["id"]))
        if broken and room[c["split"]] and heads[head] < 10:
            heads[head] += 1
            room[c["split"]] -= 1
            chosen.append((c, broken))
    with ThreadPoolExecutor(min(16, (os.cpu_count() or 4) * 2)) as pool:
        errors = list(pool.map(lambda x: env.syntax_error(x[1]), chosen))
    for (c, broken), error in zip(chosen, errors):
        if not error:  # still a valid command, so nothing shows what to repair
            continue
        tasks.append({**env.bash_task(broken, c["text"], error, same_words=True), "origin": "broken copy",
                      "case": c["id"], "pattern": None, "split": c["split"], "time": c["time"]})
    return tasks


def record_tasks(cases: list[dict], labels: dict[str, str], guessed: dict[str, dict], confidence: float) -> tuple[list[dict], dict]:
    """Labelled records. Train holds confirmed labels and a model's, or confidently spread ones; sealed only confirmed."""
    from .connect import Space, spread

    train = [c for c in cases if c["split"] == "train"]
    truth = {c["id"]: labels.get(c["id"]) or c["label"] for c in cases}
    known = {i: truth[c["id"]] for i, c in enumerate(train) if truth[c["id"]]}
    told = {i: g for i, c in enumerate(train) if i not in known and (g := guessed.get(c["id"])) and g["label"]}
    names = sorted({*known.values(), *(g["label"] for g in told.values())})
    if len(names) < 2:
        raise SystemExit("harvest: label at least two kinds first: `harvest factory queue`, fill it in, then `answer`")
    if len({env.clean_label(n) for n in names}) < len(names):
        raise SystemExit(f"harvest: some labels differ only in case or spacing; make them one: {names}")
    checked = None
    if told:  # what the model left open waits for a person; spreading would only guess again
        guess = {**known, **{i: g["label"] for i, g in told.items()}}
        sure = {i: g["confidence"] for i, g in told.items()}
        origin = {**dict.fromkeys(known, "confirmed"), **dict.fromkeys(told, "model")}
        both = [(g["label"], known[i]) for i, c in enumerate(train) if i in known and (g := guessed.get(c["id"])) and g["label"]]
        checked = {"kept": len(both), "of": len(known), "precision": round(sum(a == b for a, b in both) / len(both), 3)} if both else None
    else:
        space = Space([c["text"] for c in train])
        guess, sure = spread(space, known)
        origin = {i: "confirmed" if i in known else "spread" for i in range(len(train)) if i in known or sure[i] >= confidence}
    if not told and len(known) >= 50:  # hide a fifth of the answers and see how often the spread finds them
        order = sorted(known, key=lambda i: train[i]["id"])
        right = total = 0
        for fold in range(5):
            hidden = set(order[fold::5])
            rest = {i: v for i, v in known.items() if i not in hidden}
            if len(set(rest.values())) < 2:
                continue
            g, s = spread(space, rest)
            kept = [i for i in hidden if s[i] >= confidence]
            right, total = right + sum(g[i] == known[i] for i in kept), total + len(kept)
        checked = {"kept": total, "of": len(known), "precision": round(right / total, 3) if total else None}
    tasks = []
    for i, how in sorted(origin.items()):
        c = train[i]
        tasks.append({**env.label_task(c["text"], guess[i], names), "origin": how,
                      "confidence": 1.0 if i in known else sure[i], "case": c["id"], "pattern": c["pattern"], "split": "train",
                      "time": c["time"], "group": c["group"]})
    for c in cases:
        if c["split"] == "sealed" and truth[c["id"]] in names:
            tasks.append({**env.label_task(c["text"], truth[c["id"]], names), "origin": "confirmed", "case": c["id"],
                          "pattern": c["pattern"], "split": "sealed", "time": c["time"], "group": c["group"]})
    count = Counter(origin.values())
    return tasks, {"confirmed": len(known), "spread": count["spread"], "model": count["model"],
                   "left_out": len(train) - len(origin), "spread_check": checked}


def _reply(check: dict, text: str) -> str:
    return f"```bash\n{text}\n```" if check["kind"] == "bash" else text


def build(home: Path, limit: int = 1000, confidence: float = 0.8, exam: int = 200) -> dict:
    started = time.monotonic()
    meta, cases = load(home)
    decided, labels = decisions(home, cases)
    extra: dict = {}
    if meta["kind"] == "sessions":
        tasks = session_tasks(meta, cases, _read(home / "commands.jsonl"), limit, exam)
    elif meta["kind"] == "environment":
        env.use_checks(home / "data/checks")
        tasks = _read(home / "environment.jsonl")
    elif meta["kind"] == "log":
        from . import actions
        tasks, extra = actions.tasks(cases, labels, guesses(home))
    else:
        tasks, extra = record_tasks(cases, labels, guesses(home), confidence)

    refused: Counter[str] = Counter()
    skipped = {name for name, d in decided.items() if d["action"] == "skip"}
    kept, seen = [], {}
    if meta["kind"] in ("records", "log"):
        verdicts = [env.admit(t) for t in tasks]
    else:
        with ThreadPoolExecutor(min(16, (os.cpu_count() or 4) * 2)) as pool:
            verdicts = list(pool.map(env.admit, tasks))
    per_pattern: Counter = Counter()
    # Sealed first, so a lesson that exists on both sides stays in the exam and leaves training.
    first = lambda x: (x[0]["split"] != "sealed", x[0]["origin"] not in ("failure", "confirmed"), x[0]["case"])  # noqa: E731
    for t, why in sorted(zip(tasks, verdicts), key=first):
        key = skeleton(t)
        if why is None and t["pattern"] in skipped:
            why = "skipped_pattern"
        if why is None and key in seen:
            why = "repeats_sealed" if seen[key] == "sealed" and t["split"] == "train" else "duplicate"
        if why is None and meta["kind"] == "sessions" and t["origin"] == "failure" and t["split"] == "train":
            per_pattern[t["pattern"]] += 1
            if t["pattern"] and per_pattern[t["pattern"]] > PER_PATTERN:
                why = "pattern_full"
        if why:
            refused[why] += 1
            continue
        seen[key] = t["split"]
        kept.append({"id": digest(t["case"], t["start"]), **t})

    data = home / "data"
    learn = [t for t in kept if t["split"] == "train"]
    # A label nobody confirmed is right most of the time: good enough to imitate, not to pay a reward on.
    unsure = {"spread": "similar records", "model": "a model's label", "kept": "nobody took it back",
              "corrected": "done instead of what was taken back"}
    train = [t for t in learn if t["origin"] not in unsure]
    sealed = [t for t in kept if t["split"] == "sealed"]
    # `check` travels as a string so mixed kinds load as one column.
    line = lambda t: {**{k: v for k, v in t.items() if k != "check"}, "check": json.dumps(t["check"], ensure_ascii=False)}  # noqa: E731
    _write(data / "tasks/train.jsonl", [line(t) for t in train])
    _write(data / "tasks/sealed.jsonl", [line(t) for t in sealed])
    seal = hashlib.sha256((data / "tasks/sealed.jsonl").read_bytes()).hexdigest()
    write_atomic(data / "tasks/sealed.sha256", seal + "\n")

    sft = [{"messages": t["prompt"] + [{"role": "assistant", "content": t["solution"]}],
            "meta": {"id": t["id"], "origin": t["origin"], "evidence": "checked"} if t["origin"] not in unsure else
                    {"id": t["id"], "origin": t["origin"], "evidence": unsure[t["origin"]], "confidence": t["confidence"]}} for t in learn]
    dpo = [{"prompt": t["prompt"], "chosen": [{"role": "assistant", "content": t["solution"]}],
            "rejected": [{"role": "assistant", "content": _reply(t["check"], t["start"])}],
            "meta": {"id": t["id"], "origin": t["origin"], "evidence": "checked"}} for t in train if t["start"]]
    # Fixes no check can judge enter only for patterns a reviewer chose to teach.
    taught = 0
    sealed_keys = {k for k, side in seen.items() if side == "sealed"}
    for c in cases if meta["kind"] == "sessions" else ():
        d = decided.get(c["pattern"])
        if not (d and d["action"] == "teach" and c["fix"] and c["split"] == "train") or per_pattern[c["pattern"]] >= PER_PATTERN:
            continue
        if any(t["case"] == c["id"] for t in train):
            continue
        start = json.dumps({"tool": c["tool"], "arguments": c["args"]}, ensure_ascii=False)
        fix = json.dumps({"tool": c["fix"]["tool"], "arguments": c["fix"]["args"]}, ensure_ascii=False)
        if len(start) + len(fix) > 16_000 or skeleton({"solution": fix}) in sealed_keys:
            continue
        per_pattern[c["pattern"]] += 1
        taught += 1
        prompt = env.messages(env.CALL_PROMPT, f"Call:\n{start}\n\nError:\n{c['error'][:1200]}\n\nLesson: {d['lesson']}")
        about = {"id": c["id"], "origin": "failure", "evidence": "the next similar call worked", "pattern": c["pattern"]}
        sft.append({"messages": prompt + [{"role": "assistant", "content": fix}], "meta": about})
        dpo.append({"prompt": prompt, "chosen": [{"role": "assistant", "content": fix}],
                    "rejected": [{"role": "assistant", "content": start}], "meta": about})
    _write(data / "sft.jsonl", sft)
    _write(data / "dpo.jsonl", dpo)
    write_atomic(data / "playbook.md", playbook(meta, decided))
    summary = {
        "out": str(data), "tasks": {"train": len(train), "sealed": len(sealed)},
        "by_kind": {f"{k} · {o} · {s}": n for (k, o, s), n in sorted(Counter((t["check"]["kind"], t["origin"], t["split"]) for t in kept).items())},
        "refused": dict(refused.most_common()), "sft": len(sft), "dpo": len(dpo), "taught_pairs": taught,
        "lessons": len({(d["title"], d["lesson"]) for d in decided.values() if d["action"] != "skip" and d["lesson"]}), **extra,
        "sealed_sha256": seal, "seconds": round(time.monotonic() - started, 2),
    }
    write_atomic(data / "manifest.json", json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def playbook(meta: dict, decided: dict[str, dict]) -> str:
    """Reviewed lessons as instructions an agent can be given today, before any training."""
    lessons: dict[tuple[str, str], list[dict]] = defaultdict(list)  # one cause may span several patterns
    for p in meta["patterns"]:
        d = decided.get(p["name"])
        if d and d["action"] != "skip" and d["lesson"]:
            lessons[d["title"], d["lesson"]].append(p)
    count = lambda ps: sum(p.get("failures", 0) + p.get("sealed_failures", 0) for p in ps)  # noqa: E731
    out = [f"- **{title}** {lesson} ({count(ps)} failures, last {max(p.get('last_seen', '') for p in ps)})"
           for (title, lesson), ps in sorted(lessons.items(), key=lambda x: -count(x[1]))]
    return "\n".join(["# Lessons from past sessions\n", *out]) + "\n"


# ---------------------------------------------------------------- prove

def ask(url: str, model: str, prompt: list[dict], temperature: float, seed: int, think: bool, timeout: int = 300) -> str:
    return chat(url, model, prompt, 4096 if think else 1024, timeout, temperature=temperature, seed=seed,
                **({} if think else {"reasoning_effort": "none"}))["message"].get("content") or ""


def chat(url: str, model: str, prompt: list[dict], max_tokens: int, timeout: int, **options) -> dict:
    """The first choice of an OpenAI-compatible endpoint."""
    # Tokenizers that join a letter with its accent did so in training. Servers built on llama.cpp do not, and then read
    # Vietnamese typed on a Mac, for one, as other tokens than the model learned.
    prompt = [{**m, "content": unicodedata.normalize("NFC", m["content"])} if isinstance(m.get("content"), str) else m for m in prompt]
    body = {"model": model, "messages": prompt, "max_tokens": max_tokens, **options}
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("HARVEST_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    # Windows tries IPv6 first for `localhost`; a local model listens on IPv4, and every request would wait two seconds.
    url = re.sub(r"^(https?://)localhost(?=[:/]|$)", r"\g<1>127.0.0.1", url)
    request = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)["choices"][0]


def evidence(task: dict) -> str:
    """What a task shares with others that are not separate evidence: its group (a customer), else its session's start."""
    return task.get("group") or task["time"] or task["id"]


def interval(differences: list[float], groups: list[str] | None = None) -> list[float]:
    """95% bootstrap interval of a mean paired difference. Items of one group are drawn together:
    commands from one session resemble each other and are not separate evidence."""
    parts: dict = defaultdict(lambda: [0.0, 0])
    for key, d in zip(groups or range(len(differences)), differences):
        parts[key][0] += d
        parts[key][1] += 1
    rng, pool, means = random.Random(0), list(parts.values()), []
    for _ in range(4000):
        drawn = rng.choices(pool, k=len(pool))
        means.append(sum(p[0] for p in drawn) / sum(p[1] for p in drawn))
    means.sort()
    return [round(means[100], 3), round(means[3899], 3)]


def with_memory(tasks: list[dict], train: list[dict], k: int = 3) -> list[list[dict]]:
    """Each prompt with the `k` most similar solved training tasks of its kind in front."""
    from .connect import Space

    out: dict[str, list[dict]] = {}
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for t in train:
        by_kind[t["check"]["kind"]].append(t)
    for kind, pool in by_kind.items():
        mine = [t for t in tasks if t["check"]["kind"] == kind]
        if len(pool) < 3 or not mine:
            continue
        space = Space([t["prompt"][1]["content"] for t in pool])
        for t, row in zip(mine, space.embed([t["prompt"][1]["content"] for t in mine]) @ space.vectors.T):
            shots = [m for i in reversed(row.argsort()[-k:])
                     for m in (pool[i]["prompt"][1], {"role": "assistant", "content": pool[i]["solution"]})]
            out[t["id"]] = [t["prompt"][0], *shots, t["prompt"][1]]
    return [out.get(t["id"], t["prompt"]) for t in tasks]


def _tasks(home: Path, side: str) -> list[dict]:
    path = home / f"data/tasks/{side}.jsonl"
    if not path.is_file():
        raise SystemExit("harvest: no tasks; run `harvest factory build` first")
    if side == "sealed":
        want = (home / "data/tasks/sealed.sha256").read_text(encoding="utf-8").strip()
        if hashlib.sha256(path.read_bytes()).hexdigest() != want:
            raise SystemExit("harvest: the sealed exam changed since it was built; build again")
    env.use_checks(home / "data/checks")
    return [{**t, "check": json.loads(t["check"])} for t in _read(path)]


def prove(home: Path, model: str, url: str, n: int, think: bool = False, workers: int = 2) -> dict:
    """Score a model on sealed tasks twice: alone, and shown the factory's most similar solved cases."""
    started = time.monotonic()
    train, exam = _tasks(home, "train"), _tasks(home, "sealed")
    exam = sorted(exam, key=lambda t: (t["origin"] == "broken copy", t["id"]))[:n]  # real failures first
    arms = {"alone": [t["prompt"] for t in exam], "with_factory": with_memory(exam, train)}
    scores, replies = {}, []
    with ThreadPoolExecutor(workers) as pool:
        for arm, prompts in arms.items():
            texts = list(pool.map(lambda p: ask(url, model, p, 0.0, 0, think), prompts))
            scores[arm] = [env.reward(t["check"], x) for t, x in zip(exam, texts)]
            replies += [{"task": t["id"], "arm": arm, "reward": r, "reply": x} for t, r, x in zip(exam, scores[arm], texts)]
    gain = [b - a for a, b in zip(scores["alone"], scores["with_factory"])]
    sessions = [evidence(t) for t in exam]
    by_kind = {}
    for key in sorted({(t["check"]["kind"], t["origin"]) for t in exam}):
        rows = [i for i, t in enumerate(exam) if (t["check"]["kind"], t["origin"]) == key]
        by_kind[" · ".join(key)] = {"tasks": len(rows), **{a: round(sum(s[i] for i in rows) / len(rows), 3) for a, s in scores.items()}}
    result = {"model": model, "tasks": len(exam), **{a: round(sum(s) / len(s), 3) for a, s in scores.items()},
              "gain": round(sum(gain) / len(gain), 3), "gain_95": interval(gain, sessions),
              "fixed": gain.count(1.0), "broken": gain.count(-1.0), "by_kind": by_kind, "seconds": round(time.monotonic() - started, 1)}
    name = re.sub(r"[^\w.-]+", "_", model)
    _write(home / f"proof/{name}.jsonl", replies)
    write_atomic(home / f"proof/{name}.json", json.dumps(result, indent=2) + "\n")
    return result


def difficulty(home: Path, model: str, url: str, n: int, samples: int = 4, workers: int = 2) -> dict:
    """Sample training tasks and keep those a model solves sometimes: the only ones GRPO learns from."""
    tasks = sorted(_tasks(home, "train"), key=lambda t: t["id"])[:n]
    jobs = [(t, s) for t in tasks for s in range(samples)]
    with ThreadPoolExecutor(workers) as pool:
        got = list(pool.map(lambda j: env.reward(j[0]["check"], ask(url, model, j[0]["prompt"], 0.9, j[1], False)), jobs))
    rates = {t["id"]: sum(got[i * samples:(i + 1) * samples]) / samples for i, t in enumerate(tasks)}
    mixed = [t for t in tasks if 0 < rates[t["id"]] < 1]
    _write(home / "data/tasks/train_mixed.jsonl",
           [{**t, "check": json.dumps(t["check"], ensure_ascii=False), "pass_rate": rates[t["id"]]} for t in mixed])
    return {"model": model, "tasks": len(tasks), "samples": samples, "never": sum(r == 0 for r in rates.values()),
            "sometimes": len(mixed), "always": sum(r == 1 for r in rates.values()), "out": str(home / "data/tasks/train_mixed.jsonl")}
