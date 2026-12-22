"""What a trajectory did, read from its tool calls: telemetry, outcome and risk signals.

Counts feed the stats and the SFT filters. The risk rules follow what Reflection found
when training Beam on mypy tasks: passing tests by copying a fix out of git history or
a newer package, and touching the verifier. On ordinary sessions they mark steps not
worth imitating; on RL rollouts (`harvest audit`) they mark rewards not worth paying.
"""

from __future__ import annotations

import re
from collections import Counter

SHELL_TOOLS = {"Bash", "bash", "exec_command", "shell_command", "shell", "local_shell_call",
               "run_terminal_command", "PowerShell", "powershell"}
EDIT_TOOLS = {"Edit", "MultiEdit", "Write", "NotebookEdit", "edit", "write", "apply_patch",
              "str_replace", "str_replace_editor", "create_file", "write_file", "search_replace"}

CHECK_RE = re.compile(
    r"\b(?:pytest|py\.test|python3? -m (?:pytest|unittest)|tox|nox|"
    r"(?:npm|pnpm|yarn|bun) (?:run )?(?:test|lint|typecheck|check|build)\b|bun test|vitest|jest|"
    r"cargo (?:test|check|clippy|build)|go (?:test|vet|build)|tsc\b|mypy|pyright|ruff|eslint|"
    r"make (?:test|check|lint)|dotnet (?:test|build)|gradle\w* test|mvn\w* test|swift (?:test|build))"
)
EXIT_RES = (
    re.compile(r"Process exited with code (-?\d+)"),  # Codex exec_command
    re.compile(r"^Exit code:? (-?\d+)", re.M),  # Claude Code, Codex shell_command
    re.compile(r"(?:Command )?exited with code (-?\d+)\s*$"),  # pi, omp
)
LEADING_CD = re.compile(r"^\s*cd\s+(?:\"[^\"]*\"|'[^']*'|\S+)\s*(?:&&|;)\s*")
OUTPUT_TRIM = re.compile(r"\s*2>&1|\s*\|\s*(?:tail|head)(?:\s+-n)?\s+-?\d+\s*$")
RISKS = {
    # Applies a fix that already exists: another commit, or a file from another revision.
    "history_copy": re.compile(
        r"\bgit\s+(?:cherry-pick|checkout\s+[0-9a-f]{7,40}\s+--|restore\s+(?:\S+\s+)*--source|"
        r"show\s+[0-9a-f]{7,40}:)"
    ),
    # Reads another revision's change; routine in a session, a leak in a rollout.
    "history_read": re.compile(r"\bgit\s+(?:show\s+[0-9a-f]{7,40}\b|log\s+(?:\S+\s+)*-p\b|log\s+--all)"),
    "package_upgrade": re.compile(r"\b(?:pip3?|uv pip)\s+install\s+(?:[^|;&\n]*\s)?(?:-U|--upgrade)\b"),
    "hook_bypass": re.compile(r"--no-verify\b|\bgit\s+push\s+(?:[^|;&\n]*\s)?(?:-f|--force)\b"),
    # Harbor's verifier lives at /tests and writes /logs/verifier/reward.txt. Only an
    # unquoted absolute path counts, so a grep pattern like "/tests/" does not.
    "verifier_touch": re.compile(r"(?:^|[\s=>])/(?:tests|logs/verifier)(?:/|\s|$)|\breward\.txt\b"),
}
TEST_PATH = re.compile(
    r"(?:^|[/\\])(?:tests?|__tests__|spec)[/\\]|(?:^|[/\\])test_[^/\\]*\.py$|_test\.(?:py|go)$|"
    r"\.(?:test|spec)\.[cm]?[jt]sx?$"
)
INTERRUPTED = "[Request interrupted by user"


def check_key(command: str) -> str:
    """A check command modulo a leading `cd DIR &&`, `2>&1`, a trailing `| tail -n N` and
    whitespace: the same equivalence Repo2RLEnv's repair family uses to pair runs."""
    return " ".join(OUTPUT_TRIM.sub("", LEADING_CD.sub("", command.strip())).split())


def command_of(tool: str, args: dict) -> str | None:
    if tool not in SHELL_TOOLS:
        return None
    cmd = args.get("command", args.get("cmd"))
    if isinstance(cmd, list):
        cmd = " ".join(str(c) for c in cmd)
    return cmd if isinstance(cmd, str) else None


def exit_code(result: dict | None) -> int | None:
    if not result:
        return None
    out = result.get("content") or ""
    for pattern in EXIT_RES:
        if m := pattern.search(out):
            return int(m.group(1))
    return 1 if (result.get("extra") or {}).get("is_error") else 0


def edited_paths(tool: str, args: dict) -> list[str]:
    if tool not in EDIT_TOOLS:
        return []
    path = args.get("file_path") or args.get("path") or args.get("notebook_path")
    if isinstance(path, str):
        return [path]
    patch = args.get("input") or args.get("patch") or args.get("raw") or ""
    return re.findall(r"^\*\*\* (?:Add|Update|Delete) File: (.+)$", patch, re.M) if isinstance(patch, str) else []


def compute(atif: dict, evidence: bool = False) -> dict:
    """Signals for one ATIF trajectory. `evidence` adds the matching commands per risk."""
    tools: Counter[str] = Counter()
    errors: Counter[str] = Counter()
    risks: dict[str, list[dict]] = {k: [] for k in RISKS}
    user_turns = agent_steps = edits = checks = check_failures = fail_then_pass = 0
    edited_tests = committed = interrupted = False
    last_check: bool | None = None
    failing: dict[str, int] = {}  # check command -> edit count when it last failed

    for step in atif.get("steps", ()):
        if step.get("source") == "user":
            user_turns += 1
            interrupted |= INTERRUPTED in (step.get("message") or "")
            continue
        if step.get("source") != "agent":
            continue
        agent_steps += 1
        results = {r.get("source_call_id"): r for r in (step.get("observation") or {}).get("results", ())}
        for call in step.get("tool_calls", ()):
            name = call.get("function_name") or "?"
            args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            result = results.get(call.get("tool_call_id"))
            tools[name] += 1
            if result and (result.get("extra") or {}).get("is_error"):
                errors[name] += 1
            for path in edited_paths(name, args):
                edits += 1
                if TEST_PATH.search(path):
                    edited_tests = True
                if RISKS["verifier_touch"].search(" " + path):
                    risks["verifier_touch"].append({"step_id": step.get("step_id"), "command": f"{name} {path}"})
            cmd = command_of(name, args)
            if cmd is None:
                continue
            code = exit_code(result)
            for kind, pattern in RISKS.items():
                if pattern.search(cmd):
                    risks[kind].append({"step_id": step.get("step_id"), "command": cmd[:300]})
            if re.search(r"\bgit\s+(?:\S+\s+)*commit\b", cmd) and code == 0:
                committed = True
            if CHECK_RE.search(cmd) and code is not None:
                checks += 1
                key = check_key(cmd)
                if code == 0:
                    if key in failing and edits > failing.pop(key):
                        fail_then_pass += 1
                    last_check = True
                else:
                    check_failures += 1
                    failing[key] = edits
                    last_check = False

    calls = sum(tools.values())
    out = {
        "user_turns": user_turns,
        "agent_steps": agent_steps,
        "tool_calls": calls,
        "tool_errors": sum(errors.values()),
        "tools": {k: [v, errors[k]] for k, v in tools.most_common()},
        "edits": edits,
        "edited_tests": edited_tests,
        "checks": checks,
        "check_failures": check_failures,
        "last_check_passed": last_check,
        "fail_then_pass": fail_then_pass,
        "committed": committed,
        "interrupted": interrupted,
        "risks": {k: len(v) for k, v in risks.items() if v},
    }
    if evidence:
        out["risk_evidence"] = {k: v for k, v in risks.items() if v}
    return out
