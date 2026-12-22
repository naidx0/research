"""Harness session logs -> ATIF-v1.7 trajectories.

ATIF is the Agent Trajectory Interchange Format that Harbor and Repo2RLEnv read. Each
adapter consumes the parsed rows of one session file and returns one ATIF dict. Only
what the log recorded is emitted; missing fields stay absent instead of being guessed.

Beyond what Repo2RLEnv's own adapters write, every trajectory here carries
`extra.cwd`, which Repo2RLEnv's replay needs to resolve relative paths, plus the git
branch, start and end times, and the parent session of a subagent.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Iterator

ATIF_VERSION = "ATIF-v1.7"
PI_FILE_ATTACHMENT = re.compile(r'<file name="[^"]*">\n?(.*?)\n?</file>', re.S)
# Claude Code writes compact JSON; the spaced forms cover logs re-serialized by other tools.
CLAUDE_ROW_TYPES = (b'"type":"user"', b'"type":"assistant"', b'"type": "user"', b'"type": "assistant"')


class Rows:
    """Stream the JSON rows of a JSONL file, hashing every byte on the way.

    `prefilter` skips lines that contain none of the given byte strings before they are
    parsed; it is a speed-up, never a filter of meaning, so adapters still check types.
    `sha256` and `unparsed` are final once iteration has finished.
    """

    def __init__(self, path: Path, prefilter: tuple[bytes, ...] | None = None):
        self.path, self.prefilter = path, prefilter
        self.unparsed = 0
        self._hash = hashlib.sha256()

    @property
    def sha256(self) -> str:
        return self._hash.hexdigest()

    def __iter__(self) -> Iterator[dict]:
        with open(self.path, "rb") as fh:
            for raw in fh:
                self._hash.update(raw)
                if not raw.strip():
                    continue
                if self.prefilter and not any(p in raw for p in self.prefilter):
                    continue
                try:
                    row = json.loads(raw)
                except ValueError:  # JSONDecodeError and UnicodeDecodeError
                    self.unparsed += 1
                    continue
                if isinstance(row, dict):
                    yield row


def text_of(content: Any) -> str:
    """Flatten a message or tool-result content field (str or list of blocks) to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif not isinstance(block, dict):
            continue
        elif block.get("type") in ("text", "input_text", "output_text"):
            parts.append(block.get("text") or "")
        elif block.get("type") in ("image", "input_image"):
            parts.append("[image]")
        elif block.get("type") == "tool_reference":
            parts.append(f"[tool_reference: {block.get('tool_name')}]")
    return "\n".join(parts)


def _append(step: dict, key: str, text: str) -> None:
    step[key] = (step.get(key, "") + "\n" + text).strip()


def _attach(steps: list[dict], call_id: str | None, content: str, is_error: bool) -> bool:
    for step in reversed(steps):
        if any(c["tool_call_id"] == call_id for c in step.get("tool_calls", ())):
            result: dict = {"source_call_id": call_id, "content": content}
            if is_error:
                result["extra"] = {"is_error": True}
            step.setdefault("observation", {"results": []})["results"].append(result)
            return True
    return False


def _finish(steps: list[dict], session_id: str, agent: dict, extra: dict) -> dict:
    totals = {"total_prompt_tokens": 0, "total_completion_tokens": 0, "total_cached_tokens": 0}
    cost, priced = 0.0, False
    stamps = [s["timestamp"] for s in steps if s.get("timestamp")]
    for i, step in enumerate(steps, 1):
        step["step_id"] = i
        step.setdefault("message", "")
        if not step.get("timestamp"):
            step.pop("timestamp", None)
        m = step.get("metrics") or {}
        totals["total_prompt_tokens"] += m.get("prompt_tokens", 0)
        totals["total_completion_tokens"] += m.get("completion_tokens", 0)
        totals["total_cached_tokens"] += m.get("cached_tokens", 0)
        if "cost_usd" in m:
            cost, priced = cost + m["cost_usd"], True
    totals["total_steps"] = len(steps)
    if priced:
        totals["total_cost_usd"] = round(cost, 6)
    if stamps:
        extra["started_at"], extra["ended_at"] = min(stamps), max(stamps)
    return {
        "schema_version": ATIF_VERSION,
        "session_id": session_id,
        "agent": agent,
        "steps": [{"step_id": s.pop("step_id"), **s} for s in steps],
        "final_metrics": totals,
        "extra": {k: v for k, v in extra.items() if v is not None},
    }


# --------------------------------------------------------------------------- Claude Code


def claude_code(rows: Iterable[dict], ref: str, subagent: bool = False) -> dict:
    """Claude Code session JSONL -> ATIF.

    Claude Code writes one line per content block, so consecutive assistant lines that
    share `message.id` are one model call and one agent step. Tool results arrive as
    `user` lines and attach to the step that issued the call. A main session file skips
    sidechain rows; a `subagents/agent-*.jsonl` file is made only of them and becomes
    its own trajectory, linked to its parent session.
    """
    steps: list[dict] = []
    meta: dict = {}
    model = None
    current_id = None
    orphans = 0
    for row in rows:
        kind = row.get("type")
        if kind not in ("user", "assistant") or bool(row.get("isSidechain")) != subagent:
            continue
        if not meta:
            meta = {
                "session_id": row.get("sessionId"),
                "version": row.get("version"),
                "cwd": row.get("cwd"),
                "git_branch": row.get("gitBranch"),
                "agent_id": row.get("agentId"),
            }
        msg = row.get("message") or {}
        ts = row.get("timestamp")
        if kind == "assistant":
            model = model or msg.get("model")
            if msg.get("id") != current_id or not steps or steps[-1]["source"] != "agent":
                current_id = msg.get("id")
                steps.append({"source": "agent", "timestamp": ts, "model_name": msg.get("model")})
            step = steps[-1]
            for block in msg.get("content") or ():
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text" and block.get("text"):
                    _append(step, "message", block["text"])
                elif block.get("type") == "thinking" and block.get("thinking"):
                    _append(step, "reasoning_content", block["thinking"])
                elif block.get("type") == "tool_use":
                    step.setdefault("tool_calls", []).append(
                        {
                            "tool_call_id": block.get("id"),
                            "function_name": block.get("name"),
                            "arguments": block.get("input") or {},
                        }
                    )
            if usage := msg.get("usage"):  # repeated on every block; the last is final
                cache_read = usage.get("cache_read_input_tokens") or 0
                step["metrics"] = {
                    "prompt_tokens": (usage.get("input_tokens") or 0)
                    + cache_read
                    + (usage.get("cache_creation_input_tokens") or 0),
                    "completion_tokens": usage.get("output_tokens") or 0,
                    "cached_tokens": cache_read,
                }
            continue

        current_id = None
        if row.get("isMeta"):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            rest = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    ok = _attach(
                        steps,
                        block.get("tool_use_id"),
                        text_of(block.get("content")),
                        bool(block.get("is_error")),
                    )
                    orphans += not ok
                else:
                    rest.append(block)
            content = rest
        text = text_of(content)
        if text.strip():
            source = "system" if row.get("isCompactSummary") else "user"
            steps.append({"source": source, "timestamp": ts, "message": text})

    session = meta.get("session_id") or ref
    session_id = f"{session}__agent-{meta['agent_id']}" if subagent and meta.get("agent_id") else session
    return _finish(
        steps,
        session_id,
        {"name": "claude-code", "version": meta.get("version") or "unknown", "model_name": model},
        {
            "source_ref": ref,
            "adapter": "claude_code",
            "harness": "claude-code",
            "cwd": meta.get("cwd"),
            "git_branch": meta.get("git_branch"),
            "parent_session": session if subagent else None,
            "orphan_results": orphans,
        },
    )


# --------------------------------------------------------------------------- Codex


def _codex_output(out: Any) -> tuple[str, bool]:
    """Codex tool output -> (text, is_error). Older rollouts wrap it as JSON with metadata."""
    if isinstance(out, dict):
        out = out.get("content", json.dumps(out))
    if isinstance(out, str) and out.startswith('{"output"'):
        try:
            wrapped = json.loads(out)
            code = (wrapped.get("metadata") or {}).get("exit_code")
            return str(wrapped.get("output", "")), bool(code)
        except ValueError:
            pass
    return text_of(out), False


def codex(rows: Iterable[dict], ref: str, subagent: bool = False) -> dict:
    """Codex rollout JSONL -> ATIF.

    `response_item`s carry the conversation; `event_msg` duplicates user messages
    (skipped) and carries per-call token counts, attached to the latest agent step.
    Reasoning summaries are buffered onto the next agent step. Calls issued back to
    back, with no output in between, are one model turn and share a step.
    """
    steps: list[dict] = []
    meta: dict = {}
    model = None
    reasoning: list[str] = []
    open_step = False
    orphans = 0

    def agent_step(ts: str | None) -> dict:
        nonlocal open_step
        if not open_step:
            steps.append({"source": "agent", "timestamp": ts, "model_name": model})
            open_step = True
        step = steps[-1]
        if reasoning:
            _append(step, "reasoning_content", "\n".join(reasoning))
            reasoning.clear()
        return step

    for row in rows:
        kind, p, ts = row.get("type"), row.get("payload") or {}, row.get("timestamp")
        if kind == "session_meta":
            meta = p
            if text := p.get("base_instructions"):
                text = text.get("text", "") if isinstance(text, dict) else text
                steps.append({"source": "system", "message": text})
        elif kind == "turn_context":
            model = p.get("model") or model
        elif kind == "event_msg" and p.get("type") == "token_count":
            last = (p.get("info") or {}).get("last_token_usage")
            agents = [s for s in steps if s["source"] == "agent"]
            if last and agents and "metrics" not in agents[-1]:
                agents[-1]["metrics"] = {
                    "prompt_tokens": last.get("input_tokens") or 0,
                    "completion_tokens": last.get("output_tokens") or 0,
                    "cached_tokens": last.get("cached_input_tokens") or 0,
                }
        elif kind == "response_item":
            ptype = p.get("type")
            if ptype == "message" and p.get("role") in ("user", "developer", "system"):
                open_step = False
                source = "user" if p["role"] == "user" else "system"
                steps.append({"source": source, "timestamp": ts, "message": text_of(p.get("content"))})
            elif ptype == "message":
                _append(agent_step(ts), "message", text_of(p.get("content")))
                open_step = False  # a message ends the model turn
            elif ptype == "reasoning":
                summary = "\n".join(s.get("text", "") for s in p.get("summary") or () if isinstance(s, dict))
                if summary:
                    reasoning.append(summary)
            elif ptype in ("function_call", "custom_tool_call", "local_shell_call"):
                raw = p.get("arguments", p.get("input", p.get("action", "")))
                try:
                    args = json.loads(raw) if isinstance(raw, str) else raw
                except ValueError:
                    args = {"raw": raw}
                agent_step(ts).setdefault("tool_calls", []).append(
                    {
                        "tool_call_id": p.get("call_id"),
                        "function_name": p.get("name") or ptype,
                        "arguments": args if isinstance(args, dict) else {"value": args},
                    }
                )
            elif ptype in ("function_call_output", "custom_tool_call_output", "local_shell_call_output"):
                open_step = False
                text, is_error = _codex_output(p.get("output"))
                orphans += not _attach(steps, p.get("call_id"), text, is_error)

    git = meta.get("git") or {}
    return _finish(
        steps,
        meta.get("id") or ref,
        {
            "name": meta.get("originator") or "codex",
            "version": meta.get("cli_version") or "unknown",
            "model_name": model,
        },
        {
            "source_ref": ref,
            "adapter": "codex",
            "harness": "codex",
            "cwd": meta.get("cwd"),
            "git_branch": git.get("branch"),
            "git_commit": git.get("commit_hash"),
            "git_remote": git.get("repository_url"),
            "orphan_results": orphans,
        },
    )


# --------------------------------------------------------------------------- pi / omp


def pi(rows: Iterable[dict], ref: str, subagent: bool = False, harness: str = "pi") -> dict:
    """pi or omp session JSONL (version 3) -> ATIF.

    Each `message` row is one whole message: an assistant message is one model call with
    its `toolCall`s, and each `toolResult` attaches to the call it answers. omp adds a
    `committed-head` custom row whose system prompt becomes the system step, and a cost
    per call. Rows are taken in file order; branches recorded with `parentId` are not
    separated.
    """
    steps: list[dict] = []
    session: dict = {}
    model = None
    system_seen = False
    orphans = 0
    for row in rows:
        kind, ts = row.get("type"), row.get("timestamp")
        if kind == "session":
            session = row
        elif kind == "model_change":
            model = row.get("modelId") or model
        elif kind == "custom" and row.get("customType") == "committed-head" and not system_seen:
            prompt = (row.get("data") or {}).get("systemPrompt")
            text = "\n\n".join(prompt) if isinstance(prompt, list) else prompt
            if isinstance(text, str) and text:
                steps.insert(0, {"source": "system", "message": text})
                system_seen = True
        elif kind == "message":
            msg = row.get("message") or {}
            role = msg.get("role")
            if role in ("developer", "system"):
                steps.append({"source": "system", "timestamp": ts, "message": text_of(msg.get("content"))})
            elif role == "user":
                text = PI_FILE_ATTACHMENT.sub(r"\1", text_of(msg.get("content")))
                steps.append({"source": "user", "timestamp": ts, "message": text})
            elif role == "assistant":
                model = msg.get("model") or model
                step: dict = {"source": "agent", "timestamp": ts, "model_name": model}
                for block in msg.get("content") or ():
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "text" and block.get("text"):
                        _append(step, "message", block["text"])
                    elif block.get("type") == "thinking" and block.get("thinking"):
                        _append(step, "reasoning_content", block["thinking"])
                    elif block.get("type") == "toolCall":
                        step.setdefault("tool_calls", []).append(
                            {
                                "tool_call_id": block.get("id"),
                                "function_name": block.get("name"),
                                "arguments": block.get("arguments") or {},
                            }
                        )
                if usage := msg.get("usage"):
                    read = usage.get("cacheRead") or 0
                    step["metrics"] = {
                        "prompt_tokens": (usage.get("input") or 0) + read + (usage.get("cacheWrite") or 0),
                        "completion_tokens": usage.get("output") or 0,
                        "cached_tokens": read,
                    }
                    cost = usage.get("cost")
                    if isinstance(cost, dict) and isinstance(cost.get("total"), (int, float)):
                        step["metrics"]["cost_usd"] = cost["total"]
                steps.append(step)
            elif role == "toolResult":
                ok = _attach(steps, msg.get("toolCallId"), text_of(msg.get("content")), bool(msg.get("isError")))
                orphans += not ok

    return _finish(
        steps,
        session.get("id") or ref,
        {"name": harness, "version": str(session.get("version") or "unknown"), "model_name": model},
        {
            "source_ref": ref,
            "adapter": "pi",
            "harness": harness,
            "cwd": session.get("cwd"),
            "title": session.get("title"),
            "orphan_results": orphans,
        },
    )


def convert(path: Path, harness: str, subagent: bool = False) -> tuple[dict, Rows]:
    """One session file -> (ATIF dict, the finished row reader with its hash)."""
    ref = str(path)
    if harness == "claude-code":
        rows = Rows(path, CLAUDE_ROW_TYPES)
        atif = claude_code(rows, ref, subagent)
    elif harness == "codex":
        rows = Rows(path)
        atif = codex(rows, ref)
    elif harness in ("pi", "omp"):
        rows = Rows(path)
        atif = pi(rows, ref, harness=harness)
    else:
        raise ValueError(f"unknown harness {harness!r}")
    atif["extra"]["unparsed_lines"] = rows.unparsed
    return atif, rows
