"""Corpus -> supervised fine-tuning data in the chat format with tool calls.

One JSONL record per example:

    {"messages": [...], "tools": [...], "meta": {...}}

`messages` follows the OpenAI chat format (system, user, assistant with `tool_calls`,
tool), which TRL's SFTTrainer and OpenAI fine-tuning both read; drop `meta` before an
OpenAI upload. Sessions are split into train and eval by date, newest last, with every
trajectory of a session (its subagents included) on the same side, as Reflection split
its Mirror tasks and as Repo2RLEnv advises splitting by `source_trace`.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .corpus import load_atif, write_atomic

# Skipped hooks and force pushes are habits not worth teaching. Copying a commit is
# routine in a session; it only voids a reward in an RL rollout (see `harvest audit`).
DEFAULT_RISKS = ("hook_bypass",)


@dataclass
class Options:
    min_tool_calls: int = 1
    max_error_rate: float = 0.5
    exclude_risks: tuple[str, ...] = DEFAULT_RISKS
    require_success: bool = False  # last check passed or a commit landed
    drop_interrupted: bool = False
    reasoning: bool = False
    system: bool = True
    max_tool_chars: int = 8000
    max_chars: int = 400_000  # split longer sessions at user turns
    args_as_json: bool = True  # OpenAI style; False gives dict arguments for HF chat templates
    eval_frac: float = 0.1


def clip(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    return f"{text[:head]}\n[... {len(text) - limit} characters cut ...]\n{text[-tail:]}"


def _json_type(v) -> str:
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "number"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "object"
    return "string"


def to_messages(atif: dict, opts: Options) -> tuple[list[dict], dict[str, dict]]:
    """ATIF steps -> chat messages, plus a JSON schema per tool inferred from its calls.

    Calls without a recorded result are dropped from their assistant message, so every
    `tool` message answers a call and every call has an answer.
    """
    messages: list[dict] = []
    schemas: dict[str, dict] = {}
    for step in atif["steps"]:
        source, text = step.get("source"), step.get("message") or ""
        if source == "system":
            if opts.system and text:
                messages.append({"role": "system", "content": text})
            continue
        if source == "user":
            messages.append({"role": "user", "content": text})
            continue
        results = {r.get("source_call_id"): r for r in (step.get("observation") or {}).get("results", ())}
        calls, answers = [], []
        for call in step.get("tool_calls", ()):
            result = results.get(call.get("tool_call_id"))
            if result is None:
                continue
            name, args = call.get("function_name") or "tool", call.get("arguments") or {}
            props = schemas.setdefault(name, {"type": "object", "properties": {}})["properties"]
            for key, value in args.items():
                props.setdefault(key, {"type": _json_type(value)})
            calls.append(
                {
                    "id": call["tool_call_id"],
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False) if opts.args_as_json else args},
                }
            )
            answers.append(
                {
                    "role": "tool",
                    "tool_call_id": call["tool_call_id"],
                    "name": name,
                    "content": clip(result.get("content") or "", opts.max_tool_chars),
                }
            )
        if not text and not calls:
            continue
        message: dict = {"role": "assistant", "content": text}
        if opts.reasoning and step.get("reasoning_content"):
            message["reasoning_content"] = step["reasoning_content"]
        if calls:
            message["tool_calls"] = calls
        messages.append(message)
        messages.extend(answers)
    return messages, schemas


def _size(message: dict) -> int:
    return len(json.dumps(message, ensure_ascii=False))


def windows(messages: list[dict], max_chars: int) -> list[list[dict]]:
    """Split at user turns so each window fits `max_chars`; leading system messages repeat.

    Each window ends on an assistant message, the training target. A single turn larger
    than the limit is kept whole rather than cut mid-exchange.
    """
    head = []
    while messages and messages[0]["role"] == "system":
        head.append(messages[0])
        messages = messages[1:]
    turns: list[list[dict]] = []
    for m in messages:
        if m["role"] == "user" or not turns:
            turns.append([])
        turns[-1].append(m)
    base = sum(map(_size, head))
    out, current, size = [], [], base
    for turn in turns:
        turn_size = sum(map(_size, turn))
        if current and size + turn_size > max_chars:
            out.append(head + current)
            current, size = [], base
        current += turn
        size += turn_size
    if current:
        out.append(head + current)
    trimmed = []
    for w in out:
        while w and w[-1]["role"] != "assistant":
            w = w[:-1]
        if any(m["role"] == "assistant" for m in w) and any(m["role"] == "user" for m in w):
            trimmed.append(w)
    return trimmed


def keep(row: dict, opts: Options) -> str | None:
    """Why a session is left out, or None to keep it."""
    s = row.get("signals") or {}
    if s.get("tool_calls", 0) < opts.min_tool_calls:
        return "too_few_tool_calls"
    if s.get("tool_calls") and s.get("tool_errors", 0) / s["tool_calls"] > opts.max_error_rate:
        return "error_rate"
    if any((s.get("risks") or {}).get(k) for k in opts.exclude_risks):
        return "risk"
    if opts.drop_interrupted and s.get("interrupted"):
        return "interrupted"
    if opts.require_success and not (s.get("last_check_passed") or s.get("committed")):
        return "no_success_signal"
    return None


def dedupe(rows: list[dict]) -> tuple[list[dict], int]:
    """Drop copies of a session: a resumed or synced file repeats the original's first call.

    Of rows sharing a first tool-call id, the one with the most steps stays.
    """
    best: dict[str, dict] = {}
    singles = []
    for r in rows:
        key = r.get("first_call_id")
        if not key:
            singles.append(r)
            continue
        steps = (r.get("metrics") or {}).get("total_steps", 0)
        if key not in best or steps > (best[key].get("metrics") or {}).get("total_steps", 0):
            best[key] = r
    kept = singles + list(best.values())
    return sorted(kept, key=lambda r: (r.get("started_at") or "", r["source"])), len(rows) - len(kept)


def split(rows: list[dict], eval_frac: float) -> tuple[set[str], set[str]]:
    """Session groups by first start time; the newest `eval_frac` of groups go to eval."""
    first: dict[str, str] = {}
    for r in rows:
        group = r.get("parent_session") or r.get("session_id") or r["source"]
        first[group] = min(first.get(group, "~"), r.get("started_at") or "")
    ordered = sorted(first, key=lambda g: (first[g], g))
    n_eval = round(len(ordered) * eval_frac) if eval_frac > 0 else 0
    if eval_frac > 0 and len(ordered) > 1:
        n_eval = max(1, n_eval)
    cut = len(ordered) - n_eval
    return set(ordered[:cut]), set(ordered[cut:])


def build(corpus: Path, rows: list[dict], out: Path, opts: Options) -> dict:
    started = time.monotonic()
    dropped: dict[str, int] = {}
    chosen = []
    for r in rows:
        reason = keep(r, opts)
        if reason:
            dropped[reason] = dropped.get(reason, 0) + 1
        else:
            chosen.append(r)
    chosen, duplicates = dedupe(chosen)
    if duplicates:
        dropped["duplicate"] = duplicates
    _, eval_groups = split(chosen, opts.eval_frac)

    out.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "eval": 0}
    sessions = {"train": 0, "eval": 0}
    chars = 0
    tmp = {name: out / f"{name}.jsonl.tmp" for name in counts}
    handles = {name: open(p, "w", encoding="utf-8", newline="\n") for name, p in tmp.items()}
    try:
        for r in chosen:
            atif = load_atif(corpus, r)
            messages, schemas = to_messages(atif, opts)
            parts = windows(messages, opts.max_chars)
            if not parts:
                dropped["no_trainable_turn"] = dropped.get("no_trainable_turn", 0) + 1
                continue
            group = r.get("parent_session") or r.get("session_id") or r["source"]
            name = "eval" if group in eval_groups else "train"
            sessions[name] += 1
            cwd = (r.get("cwd") or "").replace("\\", "/").rstrip("/")
            for i, part in enumerate(parts):
                used = {c["function"]["name"] for m in part for c in m.get("tool_calls", ())}
                record = {
                    "messages": part,
                    "tools": [
                        {"type": "function", "function": {"name": n, "description": "", "parameters": schemas[n]}}
                        for n in sorted(used)
                    ],
                    "meta": {
                        "session_id": r.get("session_id"),
                        "parent_session": r.get("parent_session"),
                        "harness": r["harness"],
                        "model": r.get("model"),
                        "project": cwd.rsplit("/", 1)[-1] or None,
                        "started_at": r.get("started_at"),
                        "window": i,
                        "windows": len(parts),
                        "source_sha256": r.get("sha256"),
                        "last_check_passed": (r.get("signals") or {}).get("last_check_passed"),
                        "committed": (r.get("signals") or {}).get("committed"),
                    },
                }
                line = json.dumps(record, ensure_ascii=False)
                chars += len(line)
                handles[name].write(line + "\n")
                counts[name] += 1
    finally:
        for h in handles.values():
            h.close()
    for name, p in tmp.items():
        p.replace(out / f"{name}.jsonl")

    summary = {
        "out": str(out),
        "examples": counts,
        "sessions": sessions,
        "considered": len(rows),
        "dropped": dropped,
        "approx_tokens": chars // 4,
        "options": asdict(opts),
        "seconds": round(time.monotonic() - started, 2),
    }
    write_atomic(out / "manifest.json", json.dumps(summary, indent=2) + "\n")
    write_atomic(out / "README.md", card(summary))
    return summary


def card(s: dict) -> str:
    o = s["options"]
    return f"""---
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: eval
    path: eval.jsonl
license: other
tags: [agent-trajectories, tool-use, sft]
---

# Coding-agent sessions for SFT

Built by `harvest sft` from local Claude Code, Codex, omp and pi session logs. Secrets
were redacted at export; review before sharing. Private by default: the sessions carry
code and prompts whose licence is the owner's.

| Split | Sessions | Examples |
|---|---|---|
| train | {s['sessions']['train']} | {s['examples']['train']} |
| eval | {s['sessions']['eval']} | {s['examples']['eval']} |

Eval holds the newest {o['eval_frac']:.0%} of sessions by start time; a session and its
subagents stay on one side. Approximate size: {s['approx_tokens']:,} tokens.

Filters: at least {o['min_tool_calls']} tool call(s), tool error rate at most
{o['max_error_rate']}, risks excluded: {', '.join(o['exclude_risks']) or 'none'},
success required: {o['require_success']}. Left out: {json.dumps(s['dropped'])}.

Tool outputs are clipped to {o['max_tool_chars']} characters; sessions longer than
{o['max_chars']} characters are split at user turns. Reasoning kept: {o['reasoning']}.
"""
