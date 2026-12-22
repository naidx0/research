"""Small session logs in each harness's own format, written fresh for every test."""

from __future__ import annotations

import json
from pathlib import Path

ANTHROPIC = "sk-ant-api03-" + "A1b2C3d4E5f6G7h8I9j0" * 3
GITHUB = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0" * 2
AWS = "AKIA" + "IOSFODNN7EXAMPLE"
HF = "hf_" + "aBcDeFgHiJkLmNoPqRsTuVwXyZ012345"
DB_PASSWORD = "s3cretPassw0rd"
ASSIGNED = "zq8Lw2Nv5Rx9Kt3Mp7"
SECRETS = (ANTHROPIC, GITHUB, AWS, HF, DB_PASSWORD, ASSIGNED)


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(json.dumps(r, ensure_ascii=False).encode("utf-8") + b"\n" for r in rows))
    return path


def claude_rows(session: str, cwd: str, day: str = "2026-12-01", sidechain: bool = False, agent_id: str | None = None,
                command_ok: bool = True, first_call: str = "toolu_1") -> list[dict]:
    base = {"sessionId": session, "cwd": cwd, "gitBranch": "main", "version": "2.9.0", "isSidechain": sidechain}
    if agent_id:
        base["agentId"] = agent_id
    ts = lambda s: f"{day}T10:00:{s:02d}Z"  # noqa: E731
    return [
        {**base, "type": "user", "timestamp": ts(0), "message": {"role": "user", "content": "Fix the failing test, café ✓"}},
        {**base, "type": "user", "isMeta": True, "timestamp": ts(1), "message": {"role": "user", "content": "<meta noise>"}},
        {**base, "type": "assistant", "timestamp": ts(2), "message": {
            "id": "msg_1", "model": "claude-opus-5-5", "content": [{"type": "thinking", "thinking": "Run the tests first."}]}},
        {**base, "type": "assistant", "timestamp": ts(3), "message": {
            "id": "msg_1", "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": "Running tests."},
                        {"type": "tool_use", "id": first_call, "name": "Bash", "input": {"command": "pytest -q"}}],
            "usage": {"input_tokens": 10, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 5, "output_tokens": 20}}},
        {**base, "type": "user", "timestamp": ts(4), "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": first_call, "is_error": True,
             "content": f"Exit code 1\nFAILED test_x.py ANTHROPIC_API_KEY={ANTHROPIC}"}]}},
        {**base, "type": "assistant", "timestamp": ts(5), "message": {
            "id": "msg_2", "model": "claude-opus-5-5",
            "content": [{"type": "tool_use", "id": first_call + "e", "name": "Edit",
                         "input": {"file_path": f"{cwd}/x.py", "old_string": "a", "new_string": f"b  # {GITHUB}"}}]}},
        {**base, "type": "user", "timestamp": ts(6), "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": first_call + "e", "content": "ok"}]}},
        {**base, "type": "assistant", "timestamp": ts(7), "message": {
            "id": "msg_3", "model": "claude-opus-5-5",
            "content": [{"type": "tool_use", "id": first_call + "p", "name": "Bash", "input": {"command": "pytest -q"}}]}},
        {**base, "type": "user", "timestamp": ts(8), "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": first_call + "p", "is_error": not command_ok,
             "content": "1 passed" if command_ok else "Exit code 1\nFAILED"}]}},
        {**base, "type": "assistant", "timestamp": ts(9), "message": {
            "id": "msg_4", "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": "Fixed."},
                        {"type": "tool_use", "id": first_call + "o", "name": "Read", "input": {"file_path": "x.py"}}]}},
    ]


def codex_rows(session: str, cwd: str, day: str = "2026-12-02") -> list[dict]:
    ts = lambda s: f"{day}T09:00:{s:02d}Z"  # noqa: E731
    return [
        {"type": "session_meta", "timestamp": ts(0), "payload": {
            "id": session, "cwd": cwd, "originator": "codex_cli_rs", "cli_version": "0.179.0",
            "base_instructions": "You are Codex.", "git": {"branch": "dev", "repository_url": "git@github.com:me/proj.git"}}},
        {"type": "turn_context", "timestamp": ts(1), "payload": {"model": "gpt-5.5"}},
        {"type": "response_item", "timestamp": ts(2), "payload": {
            "type": "message", "role": "user", "content": [{"type": "input_text", "text": f"connect to postgres://max:{DB_PASSWORD}@db/x"}]}},
        {"type": "response_item", "timestamp": ts(3), "payload": {"type": "reasoning", "summary": [{"text": "Check the schema."}]}},
        {"type": "response_item", "timestamp": ts(4), "payload": {
            "type": "function_call", "name": "shell", "call_id": "call_1",
            "arguments": json.dumps({"command": ["bash", "-lc", "git cherry-pick abc1234"]})}},
        {"type": "response_item", "timestamp": ts(5), "payload": {
            "type": "function_call_output", "call_id": "call_1",
            "output": json.dumps({"output": "conflict", "metadata": {"exit_code": 1}})}},
        {"type": "event_msg", "timestamp": ts(6), "payload": {"type": "token_count", "info": {
            "last_token_usage": {"input_tokens": 50, "output_tokens": 7, "cached_input_tokens": 40}}}},
        {"type": "response_item", "timestamp": ts(7), "payload": {
            "type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done."}]}},
    ]


def omp_rows(session: str, cwd: str, day: str = "2026-12-03") -> list[dict]:
    ts = lambda s: f"{day}T08:00:{s:02d}Z"  # noqa: E731
    return [
        {"type": "session", "version": 3, "id": session, "timestamp": ts(0), "cwd": cwd, "title": "omp run"},
        {"type": "custom", "customType": "committed-head", "timestamp": ts(1),
         "data": {"systemPrompt": ["You are omp.", "Be terse."]}},
        {"type": "message", "timestamp": ts(2), "message": {"role": "user", "content": [{"type": "text", "text": "list files"}]}},
        {"type": "message", "timestamp": ts(3), "message": {
            "role": "assistant", "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": "Listing."},
                        {"type": "toolCall", "id": "tc_1", "name": "bash", "arguments": {"command": f"ls && export HF_TOKEN={HF}"}}],
            "usage": {"input": 3, "output": 9, "cacheRead": 30, "cacheWrite": 70, "cost": {"total": 0.25}}}},
        {"type": "message", "timestamp": ts(4), "message": {
            "role": "toolResult", "toolCallId": "tc_1", "content": [{"type": "text", "text": f"a.txt\nAWS={AWS}"}], "isError": False}},
        {"type": "message", "timestamp": ts(5), "message": {
            "role": "assistant", "model": "claude-opus-5-5", "content": [{"type": "text", "text": f"SECRET_TOKEN={ASSIGNED}"}]}},
    ]


def home_with_sessions(root: Path) -> Path:
    """A home directory holding one session per harness, plus a Claude Code subagent."""
    home = root / "home"
    write_jsonl(home / ".claude/projects/-proj/s-claude.jsonl", claude_rows("s-claude", "/work/proj"))
    write_jsonl(home / ".claude/projects/-proj/s-claude/subagents/agent-a1.jsonl",
                claude_rows("s-claude", "/work/proj", sidechain=True, agent_id="a1", first_call="toolu_sub"))
    write_jsonl(home / ".codex/sessions/2026/12/02/rollout-s-codex.jsonl", codex_rows("s-codex", "/work/other"))
    write_jsonl(home / ".omp/agent/sessions/-work/s-omp.jsonl", omp_rows("s-omp", "C:\\Users\\max\\proj"))
    return home
