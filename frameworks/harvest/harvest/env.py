"""RL tasks with a deterministic reward, made from records instead of git history.

Repo2RLEnv admits a task only if the reference solution scores 1 and doing nothing
scores 0. The same rule works without a repository or a container: the start state is a
call that failed, the reference is a call that worked, and the reward is a check that
never runs the answer. Three checks:

    bash   the shell parses the command (`bash -n`) and it is still the same command: word for
           word when only quoting was broken, 85% of the words when the fix was recorded
    call   the tool call satisfies the contract learned from that tool's successful calls
    label  the answer is the confirmed label

`admit` also tries the known ways to score without solving (empty, `true`, the command
commented out, quoted or fed to a heredoc) and refuses a task that pays any of them.
"""

from __future__ import annotations

import json
import os
import random
import re
import shlex
import shutil
import subprocess
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

SAME = 0.85  # share of words, in order, an answer keeps from a recorded fix
FENCE = re.compile(r"```[\w-]*\n(.*?)```", re.S)
THINK = re.compile(r"<think>.*?</think>", re.S)


@lru_cache(maxsize=1)
def bash() -> str:
    """The shell agents use. On Windows `bash` on PATH is WSL, so Git's comes first."""
    git = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe"
    found = os.environ.get("HARVEST_BASH") or (str(git) if os.name == "nt" and git.is_file() else shutil.which("bash"))
    if not found:
        raise SystemExit("harvest factory needs bash to check shell tasks; set HARVEST_BASH")
    return found


def syntax_error(command: str) -> str | None:
    """bash's own complaint about a command, or None. `-n` parses and never executes."""
    env = {k: v for k, v in os.environ.items() if k not in ("BASH_ENV", "ENV")}
    try:
        run = subprocess.run([bash(), "-n"], input=command.encode("utf-8", "replace"), capture_output=True,
                             timeout=30, env=env)
    except subprocess.TimeoutExpired:
        return "bash: syntax check timed out"
    return None if run.returncode == 0 else run.stderr.decode("utf-8", "replace").strip() or "bash: syntax error"


def shell_words(command: str) -> list[str] | None:
    """The command as a list of words and operators, comments removed; None if it cannot be split."""
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        return list(lexer)
    except ValueError:
        return None


def answer_text(text: str) -> str:
    """The answer in a model reply: the last fenced block if there is one."""
    text = THINK.sub("", text)
    fenced = FENCE.findall(text)
    return (fenced[-1] if fenced else text).strip()


def answer_json(text: str) -> dict | None:
    text = answer_text(text)
    start, end = text.find("{"), text.rfind("}")
    try:
        value = json.loads(text[start:end + 1]) if start >= 0 else None
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _bash(check: dict, text: str) -> float:
    command = answer_text(text)
    if "<<" in command:  # tasks never need one, and a heredoc can swallow a whole broken command
        return 0.0
    words, wanted = shell_words(command), shell_words(check["reference"])
    if not words or not wanted:
        return 0.0
    # A quote closed in the wrong place parses too, with the rest of the command inside a string.
    if words != wanted if check.get("same_words") else SequenceMatcher(None, words, wanted, autojunk=False).ratio() < SAME:
        return 0.0
    return 0.0 if syntax_error(command) else 1.0


def violations(contract: dict, tool: str, args: dict) -> list[str]:
    if tool != contract["tool"]:
        return [f"tool is {tool!r}, not {contract['tool']!r}"]
    return [f"missing {k}" for k in contract["required"] if args.get(k) in (None, "")] + [
        f"unknown argument {k}" for k in args if k not in contract["allowed"]]


def _call(check: dict, text: str) -> float:
    answer = answer_json(text) or {}
    args = answer.get("arguments")
    if not isinstance(args, dict) or violations(check["contract"], str(answer.get("tool")), args):
        return 0.0
    return 1.0 if all(args.get(k) == v for k, v in check["keep"].items()) else 0.0


def clean_label(text: str) -> str:
    """A label without case, spacing and the marks a model puts around an answer. C++ and C# stay apart."""
    text = " ".join(text.casefold().split())
    return text.strip(" .\"'`*") or text


def _label(check: dict, text: str) -> float:
    return 1.0 if clean_label(answer_text(text)) == clean_label(check["reference"]) else 0.0


CHECKS = {"bash": _bash, "call": _call, "label": _label}


def reward(check: dict, text: str) -> float:
    """1.0 if the reply solves the task, else 0.0. Executes nothing from the reply."""
    return CHECKS[check["kind"]](check, text)


def trl_reward(completions, check, **_) -> list[float]:
    """`reward_funcs` entry for TRL's GRPOTrainer on `tasks/train.jsonl`."""
    text = lambda c: c if isinstance(c, str) else c[-1]["content"]  # noqa: E731
    return [reward(json.loads(k) if isinstance(k, str) else k, text(c)) for k, c in zip(check, completions)]


def cheats(task: dict) -> list[str]:
    start = task["start"]
    if task["check"]["kind"] == "bash":
        quoted = start.replace("'", "")
        commented = "\n".join("# " + line for line in start.splitlines())
        return ["", "true", "echo ok", commented, "true\n" + commented, f"echo '{quoted}'", f": <<'X'\n{start}\nX"]
    if task["check"]["kind"] == "call":
        contract = task["check"]["contract"]
        junk = [{}, dict.fromkeys(contract["required"], "x"), dict.fromkeys(contract["allowed"], "x")]
        return ["", "{}", *(json.dumps({"tool": contract["tool"], "arguments": a}) for a in junk)]
    return ["", "unknown"]


def admit(task: dict) -> str | None:
    """Why a task is refused, or None. The reference must score 1; the start state and cheats 0."""
    if reward(task["check"], task["solution"]) != 1.0:
        return "reference_fails"
    if reward(task["check"], task["start"]) != 0.0:
        return "start_state_passes"
    if any(reward(task["check"], c) for c in cheats(task)):
        return "cheat_passes"
    return None


# ---------------------------------------------------------------- making tasks

SHELL_PROMPT = ("A shell command failed before it ran. Reply with the corrected command only, in one ```bash block. "
                "Change only what is broken.")
CALL_PROMPT = ('A tool call was refused. Reply with the corrected call only, as JSON: {"tool": ..., "arguments": {...}}. '
               "Keep every argument that was already right.")


def messages(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def bash_task(start: str, reference: str, error: str, same_words: bool = False) -> dict:
    return {
        "prompt": messages(SHELL_PROMPT, f"Command:\n```bash\n{start}\n```\n\nError:\n{error}"),
        "start": start, "solution": f"```bash\n{reference}\n```",
        "check": {"kind": "bash", "reference": reference, "same_words": same_words},
    }


def call_task(tool: str, args: dict, fix: dict, contract: dict, error: str) -> dict:
    start = json.dumps({"tool": tool, "arguments": args}, ensure_ascii=False)
    return {
        "prompt": messages(CALL_PROMPT, f"Call:\n{start}\n\nError:\n{error}"),
        "start": start, "solution": json.dumps({"tool": contract["tool"], "arguments": fix}, ensure_ascii=False),
        "check": {"kind": "call", "contract": contract, "keep": {k: v for k, v in fix.items() if args.get(k) == v}},
    }


def label_task(text: str, label: str, names: list[str]) -> dict:
    return {
        "prompt": messages("Sort the record into exactly one label. Reply with the label only.\n\nLabels:\n"
                           + "\n".join(f"- {n}" for n in names), text),
        "start": "", "solution": label, "check": {"kind": "label", "reference": label},
    }


def breaks(command: str, rng: random.Random) -> str | None:
    """The command with one quoting or nesting character lost, as real broken commands have it."""
    spots = [m.start() for m in re.finditer(r"(?<!\\)['\"()]|\\(?=[\"`$])", command)]
    if not spots:
        return None
    i = rng.choice(spots)
    return command[:i] + command[i + 1:]
