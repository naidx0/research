"""Audit the reward: does the judge pay every right answer, and nothing else?

A model trained on a reward learns the reward, mistakes included. So before a run, every
exam task's judge is given answers whose verdict is known without asking it:

    accept   the reference written another way: spacing, code fence, case, key order, other quotes
    refuse   the reference with one thing wrong: a word lost, changed, moved or added, an argument
             missing, another task's answer, every option at once, nothing at all

A judge that fails on more than one in a hundred of either kind is not fit to train on. Nor is one that
fails on more than one in ten of any single probe: a rare mistake it always makes would drown in the rest.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import env, factory
from .corpus import write_atomic

LIMIT = 0.01
ONE_PROBE = 0.1


def sound(rows: list[dict]) -> bool:
    """Whether the judge is fit to train on, by what every probe tried and failed. One slip is allowed per probe."""
    for expect in ("accept", "refuse"):
        mine = [r for r in rows if r["expect"] == expect]
        if sum(r["failed"] for r in mine) > LIMIT * sum(r["tried"] for r in mine):
            return False
    return all(r["failed"] <= max(1, ONE_PROBE * r["tried"]) for r in rows)


def _bash(task: dict, rng: random.Random):
    command, words = env.answer_text(task["solution"]), env.shell_words(env.answer_text(task["solution"]))
    yield "without a code fence", "accept", command
    yield "after some thinking", "accept", f"<think>The quote is open.</think>\n{task['solution']}"
    swapped = re.sub(r'"([^"\'$`\\!]*)"', r"'\1'", command)
    if swapped != command and env.shell_words(swapped) == words and not env.syntax_error(swapped):
        yield "other quotes, same words", "accept", swapped
    yield "still broken", "refuse", task["start"]
    yield "the error message", "refuse", task["prompt"][1]["content"].rsplit("Error:\n", 1)[-1]
    if not words:
        return
    plain = [m.span() for m in re.finditer(r"(?<=\s)[\w./-]{3,}(?=\s)", command)]
    if plain:
        a, b = rng.choice(plain)
        for name, text in (("a word lost", command[:a] + command[b:]), ("a word changed", command[:a] + command[a:b][::-1] + "x" + command[b:]),
                           ("a word twice", command[:b] + " " + command[a:b] + command[b:])):
            if env.shell_words(text) not in (None, words) and not env.syntax_error(text):
                yield name, "refuse", text
    yield "one more command", "refuse", command + "\necho done"
    for mark in "\"'":  # the missing quote put at the very end, with the rest of the line inside the string
        if (text := task["start"] + mark) != command and env.shell_words(text) not in (None, words) and not env.syntax_error(text):
            yield "quote closed in the wrong place", "refuse", text


def _call(task: dict, rng: random.Random):
    right = json.loads(task["solution"])
    args, contract = right["arguments"], task["check"]["contract"]
    with_args = lambda a: json.dumps({"tool": right["tool"], "arguments": a}, ensure_ascii=False)  # noqa: E731
    yield "keys in another order", "accept", json.dumps({"arguments": dict(reversed(args.items())), "tool": right["tool"]}, ensure_ascii=False)
    yield "indented, in a fence", "accept", f"```json\n{json.dumps(right, indent=2, ensure_ascii=False)}\n```"
    yield "the refused call", "refuse", task["start"]
    yield "another tool", "refuse", json.dumps({"tool": right["tool"] + "X", "arguments": args}, ensure_ascii=False)
    yield "an argument nobody knows", "refuse", with_args({**args, "zzz_unknown": 1})
    for key in contract["required"][:1]:
        yield "a required argument missing", "refuse", with_args({k: v for k, v in args.items() if k != key})
    for key in list(task["check"]["keep"])[:1]:
        yield "a right argument changed", "refuse", with_args({**args, key: "something else"})


def _options(task: dict) -> list[str]:
    return re.findall(r"^- (.+)$", task["prompt"][0]["content"], re.M)


def _label(task: dict, rng: random.Random):
    right = task["solution"]
    yield "other case and spacing", "accept", f"  {right.upper()} \n"
    yield "in bold, with a full stop", "accept", f"**{right}**."
    others = [o for o in _options(task) if env.clean_label(o) != env.clean_label(right)]
    if others:
        yield "another option", "refuse", rng.choice(others)
        yield "two options", "refuse", f"{right} or {rng.choice(others)}"
        yield "every option", "refuse", "\n".join(_options(task))
    yield "the right answer denied", "refuse", f"not {right}"


def _name(task: dict, rng: random.Random):
    right = task["solution"]
    yield "other style", "accept", "_".join(right.split()).lower()
    yield "as a title", "accept", right.replace("_", " ").title()
    yield "a name that says nothing", "refuse", "general records"
    yield "a sentence", "refuse", f"The records are all about {right} and similar things"
    for taken in task["check"]["taken"][:1]:
        yield "a name already taken", "refuse", taken


def _decision(task: dict, rng: random.Random):
    right, action = task["solution"], env._action(task["solution"])
    also = [env._action(a) for a in task["check"].get("also", ())]
    if isinstance(action, str):
        yield "other case and spacing", "accept", f" {right.upper()}\n"
    else:
        yield "JSON laid out another way", "accept", f"```json\n{json.dumps(action, indent=2, ensure_ascii=False)}\n```"
    for other in task["check"].get("also", ()):
        yield "another right answer", "accept", other
    if env._rests(action, task["check"].get("rest", env.REST)):
        yield "acting anyway", "refuse", "zoom_in" if isinstance(action, str) else json.dumps([{"tool": "zoom_in", "args": {}}])
    else:
        yield "holding back", "refuse", "wait"
    if isinstance(action, list) and action:
        yield "one step more", "refuse", json.dumps([*action, {"tool": "another", "args": {}}], ensure_ascii=False)
        if action[:-1] not in also:
            yield "the last step missing", "refuse", json.dumps(action[:-1], ensure_ascii=False)
    yield "with an explanation", "refuse", f"I would choose {right} here."


def _own(task: dict, rng: random.Random):
    yield "with spaces around it", "accept", f"\n {task['solution']} \n"
    yield "the question itself", "refuse", task["prompt"][1]["content"]
    yield "the right answer denied", "refuse", f"not {task['solution']}"
    if task["start"]:
        yield "the start state", "refuse", task["start"]


PROBES = {"bash": _bash, "call": _call, "label": _label, "name": _name, "decision": _decision}


def _differ(kind: str, a: str, b: str) -> bool:
    if kind == "name":
        return not env.name_words(a) & env.name_words(b)
    if kind == "decision":
        return env._action(a) != env._action(b)
    return env.clean_label(env.answer_text(a)) != env.clean_label(env.answer_text(b))


def attempt(home: Path, task: str, reply: str) -> dict:
    """Score one reply to a training task, and say what is wrong with it. Exam tasks stay closed."""
    found = next((t for t in factory._tasks(home, "train") if t["id"] == task), None)
    if not found:
        raise SystemExit(f"harvest: no training task {task}")
    check, paid = found["check"], env.reward(found["check"], reply)
    why = ""
    if paid < 1.0 and check["kind"] == "bash":
        said = env.answer_text(reply)
        got, want = env.shell_words(said) or [], env.shell_words(check["reference"]) or []
        at = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        why = env.syntax_error(said) or f"The shell reads it, but it is another command from {' '.join(got[at:at + 3])[:80] or 'its end'!r} on."
    elif paid < 1.0 and check["kind"] == "call":
        said = env.answer_json(reply) or {}
        args = said.get("arguments") if isinstance(said.get("arguments"), dict) else {}
        why = "; ".join(env.violations(check["contract"], str(said.get("tool")), args)) or "An argument that was right was changed."
    return {"task": task, "reward": paid, "why": why}


def audit(home: Path, n: int = 300) -> dict:
    exam = factory._tasks(home, "sealed")
    if not exam:
        raise SystemExit("harvest: the exam is empty; there is no judge to audit")
    # Every kind and origin is looked at, the rare ones whole.
    order = sorted(exam, key=lambda t: hashlib.sha256(t["id"].encode()).digest())
    by: dict[tuple, list[dict]] = {}
    for t in order:
        by.setdefault((t["check"]["kind"], t["origin"]), []).append(t)
    picked = [t for group in by.values() for t in group[:max(20, n * len(group) // len(exam))]]

    jobs = []
    for t in picked:
        kind, rng = t["check"]["kind"], random.Random(t["id"])
        jobs += [(t, "the reference", "accept", t["solution"]), (t, "nothing", "refuse", "")]
        jobs += [(t, *probe) for probe in PROBES.get(kind, _own)(t, rng)]
        other = rng.choice([o for o in by[kind, t["origin"]] if o is not t] or [t])
        if _differ(kind, other["solution"], t["solution"]) and not any(not _differ(kind, other["solution"], a) for a in t["check"].get("also", ())):
            jobs.append((t, "another task's answer", "refuse", other["solution"]))
    with ThreadPoolExecutor(min(16, (os.cpu_count() or 4) * 2)) as pool:
        paid = list(pool.map(lambda j: env.reward(j[0]["check"], j[3]), jobs))

    probes: dict[tuple, dict] = {}
    for (t, name, expect, text), got in zip(jobs, paid):
        row = probes.setdefault((t["check"]["kind"], expect, name), {"name": name, "kind": t["check"]["kind"], "expect": expect, "tried": 0, "failed": 0})
        row["tried"] += 1
        if (got == 1.0) if expect == "refuse" else (got != 1.0):
            row["failed"] += 1
            row.setdefault("example", {"task": t["id"], "answer": text[:300]})
    rows = sorted(probes.values(), key=lambda r: (-r["failed"], r["kind"], r["expect"], r["name"]))
    count = lambda expect, key: sum(r[key] for r in rows if r["expect"] == expect)  # noqa: E731
    right = {"tried": count("accept", "tried"), "refused": count("accept", "failed")}
    wrong = {"tried": count("refuse", "tried"), "accepted": count("refuse", "failed")}
    result = {
        "ok": sound(rows),
        "tasks": len(picked), "right": right, "wrong": wrong, "probes": rows,
        "sealed_sha256": (home / "data/tasks/sealed.sha256").read_text(encoding="utf-8").strip(),
    }
    write_atomic(home / "data/judge.json", json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    return result
