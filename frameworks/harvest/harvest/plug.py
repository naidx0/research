"""Plug in an RL environment made elsewhere: a folder with tasks, and a judge if the built-in ones do not fit.

    tasks.jsonl   {"prompt": "text" or [system, user], "solution": "...", "check": {"kind": "...", ...},
                   "start"?: "...", "group"?: "...", "time"?: "...", "split"?: "train" | "sealed"}
    check.py      def check(spec: dict, reply: str) -> float      # spec is the row's "check"
    trainer/      a package that trains another kind of model than a chat model:
                  def train(work: Path, settings: dict) -> dict     # settings: model, revision, seed, epochs, lr, batch, held_out
                  def answer(work: Path, prompts: list) -> list[str]

It passes the same gate as home-made tasks: the solution must score 1, doing nothing must
score 0, nothing in training may repeat the exam. From there it is an ordinary factory
directory: `judge`, `prove` and `train` work on it. `train --own` uses the folder's trainer, on the
same machine, with the same limits, the same exam and the same judge. `held_out` names the groups
that choose between models; a trainer must not learn from them.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from . import env, factory
from .corpus import write_atomic
from .mine import digest, seal

SYSTEM = "Solve the task. Reply with the answer only."


def _prompt(value, line: int) -> list[dict]:
    if isinstance(value, str) and value.strip():
        return env.messages(SYSTEM, value)
    if isinstance(value, list) and [m.get("role") for m in value] == ["user"]:
        return env.messages(SYSTEM, value[0]["content"])
    if isinstance(value, list) and [m.get("role") for m in value] == ["system", "user"]:
        return env.messages(value[0]["content"], value[1]["content"])
    raise SystemExit(f"harvest: tasks.jsonl line {line}: the prompt must be text, or one system and one user message")


def load(home: Path, folder: Path, sealed_frac: float = 0.2) -> dict:
    """Bring an environment into a factory directory and build it."""
    source = folder / "tasks.jsonl"
    if not source.is_file():
        raise SystemExit(f"harvest: no tasks.jsonl in {folder}")
    judge = (folder / "check.py").read_bytes() if (folder / "check.py").is_file() else None
    code = hashlib.sha256(judge).hexdigest() if judge else None
    tasks, own = [], set()
    for n, row in enumerate(factory._read(source), 1):
        check = row.get("check")
        if not isinstance(check, dict) or not isinstance(row.get("solution"), str) or not str(check.get("kind") or "").isidentifier():
            raise SystemExit(f"harvest: tasks.jsonl line {n}: needs a prompt, a solution and a check with a kind")
        if check["kind"] not in env.CHECKS:
            if not judge:
                raise SystemExit(f"harvest: tasks.jsonl line {n}: check kind {check['kind']!r} is not built in "
                                 f"({', '.join(env.CHECKS)}) and the folder has no check.py")
            own.add(check["kind"])
            check = {**check, "code": code}
        prompt = _prompt(row.get("prompt"), n)
        case = digest(prompt[0]["content"], prompt[1]["content"], row["solution"])
        tasks.append({"prompt": prompt, "start": row.get("start") or "", "solution": row["solution"], "check": check, "origin": "confirmed",
                      "case": case, "pattern": None, "time": str(row.get("time") or ""), "group": str(row.get("group") or case),
                      "split": row.get("split")})
    if not tasks:
        raise SystemExit(f"harvest: {source} is empty")
    given = {t["split"] for t in tasks}
    if given == {None}:
        seal(tasks, sealed_frac)
    elif not given <= {"train", "sealed"}:
        raise SystemExit("harvest: give every task a split, train or sealed, or give none")
    elif crossing := {t["group"] for t in tasks if t["split"] == "train"} & {t["group"] for t in tasks if t["split"] == "sealed"}:
        raise SystemExit(f"harvest: group {sorted(crossing)[0]!r} is in training and in the exam")

    checks = home / "data/checks"
    shutil.rmtree(checks, ignore_errors=True)
    for kind in sorted(own):
        checks.mkdir(parents=True, exist_ok=True)
        (checks / f"{kind}.py").write_bytes(judge)
    trainer = home / "data/trainer"
    shutil.rmtree(trainer, ignore_errors=True)
    if (folder / "trainer/__init__.py").is_file():
        shutil.copytree(folder / "trainer", trainer, ignore=shutil.ignore_patterns("__pycache__"))
    factory._write(home / "environment.jsonl", tasks)
    factory._write(home / "cases.jsonl", [{"id": t["case"], "text": t["prompt"][1]["content"], "group": t["group"], "pattern": None,
                                           "split": t["split"], "time": t["time"], "label": None} for t in tasks])
    write_atomic(home / "patterns.json", json.dumps({"kind": "environment", "patterns": [], "checks": {k: code for k in sorted(own)}}) + "\n")
    return {"factory": str(home), "kind": "environment", "checks": sorted(own), "trainer": trainer.is_dir(), **factory.build(home)}
