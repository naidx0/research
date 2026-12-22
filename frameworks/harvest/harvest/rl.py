"""Corpus -> RL environments, through Repo2RLEnv. Two routes:

* Trajectory route: hand chosen ATIF trajectories to Repo2RLEnv's `trajectory_to_env`
  pipeline, which replays them and keeps a task only if the reference scores full
  reward and degenerate attempts score 0 in Docker.
* Git-history route: list the repositories the sessions worked in, with the
  `repo2rlenv generate` command that mines their commits into tasks (`commit_runtime`),
  the route Reflection used on Mirror CLI.

`audit` is the cheap first pass of Reflection's reward-hacking judge: it reads rollout
trajectories and marks those that copied a fix or touched the verifier.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

from . import signals
from .corpus import write_atomic

FAMILIES = ("repair", "build", "extend", "qa")
GIT_REMOTE = re.compile(r"(?:github\.com[:/])([^/\s]+/[^/\s]+?)(?:\.git)?/?$")


def replayable(row: dict) -> bool:
    """Repo2RLEnv replays paths with POSIX rules inside Linux images; Windows cwds do not map."""
    return (row.get("cwd") or "").startswith("/")


def prepare_trajectory_env(
    corpus: Path, rows: list[dict], out: Path, families: list[str], limit: int | None = None
) -> dict:
    bad = [f for f in families if f not in FAMILIES]
    if bad:
        raise ValueError(f"unknown families {bad}; expected {FAMILIES}")
    skipped = {"windows_paths": 0, "no_repair_candidate": 0}
    chosen = []
    for r in rows:
        if not replayable(r):
            skipped["windows_paths"] += 1
            continue
        # `repair` alone needs a check that failed and later passed after edits.
        if families == ["repair"] and not (r.get("signals") or {}).get("fail_then_pass"):
            skipped["no_repair_candidate"] += 1
            continue
        chosen.append(r)
    chosen.sort(key=lambda r: (-(r.get("signals") or {}).get("fail_then_pass", 0), r.get("started_at") or ""))
    if limit:
        chosen = chosen[:limit]

    trajectories = out / "trajectories"
    if trajectories.exists():
        shutil.rmtree(trajectories)
    trajectories.mkdir(parents=True)
    for r in chosen:
        shutil.copyfile(corpus / r["atif"], trajectories / Path(r["atif"]).name)
    config = out / "trajectory-to-env.yaml"
    write_atomic(
        config,
        "source:\n"
        "  kind: trajectory\n"
        f"  path: {json.dumps(trajectories.as_posix())}\n"
        "  format: atif\n"
        "pipeline:\n"
        "  name: trajectory_to_env\n"
        "  options:\n"
        f"    families: [{', '.join(families)}]\n"
        "output:\n"
        f"  destination: {json.dumps((out / 'tasks').as_posix())}\n"
        "  org: local\n"
        "  dataset_name: harvest-trajectory-tasks\n",
    )
    llm = "" if families == ["repair"] else " --llm anthropic/claude-opus-5-5"
    return {
        "trajectories": len(chosen),
        "skipped": skipped,
        "repair_candidates": sum((r.get("signals") or {}).get("fail_then_pass", 0) for r in chosen),
        "config": str(config),
        "next": [
            f"repo2rlenv generate --config {config.as_posix()}{llm}",
            f"harbor run -p {(out / 'tasks').as_posix()} -a oracle --env docker",
            f"harbor run -p {(out / 'tasks').as_posix()} -a nop --env docker",
        ],
    }


def run_generate(config: Path, llm: str | None = None) -> int:
    """Run Repo2RLEnv on a prepared config. Needs `repo2rlenv` on PATH and a Docker daemon."""
    exe = shutil.which("repo2rlenv")
    if not exe:
        raise RuntimeError("repo2rlenv is not installed: pip install 'repo2rlenv[harbor]' (Python 3.12+)")
    docker = subprocess.run(["docker", "info"], capture_output=True, text=True) if shutil.which("docker") else None
    if docker is None or docker.returncode != 0:
        raise RuntimeError("no Docker daemon: start Docker before generating environments")
    cmd = [exe, "generate", "--config", str(config)] + (["--llm", llm] if llm else [])
    return subprocess.run(cmd).returncode


def git_root(path: Path) -> Path | None:
    for p in (path, *path.parents):
        if (p / ".git").exists():
            return p
    return None


def remote_of(root: Path) -> str | None:
    out = subprocess.run(
        ["git", "-C", str(root), "config", "--get", "remote.origin.url"], capture_output=True, text=True
    )
    return out.stdout.strip() or None


def repos(rows: list[dict]) -> list[dict]:
    """Git repositories the sessions ran in that exist on this machine, busiest first.

    Checkouts of one remote (clones, worktrees) merge into one entry under the busiest.
    """
    by_cwd: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("cwd"):
            by_cwd.setdefault(r["cwd"], []).append(r)
    found: dict[Path, dict] = {}
    for cwd, rs in by_cwd.items():
        path = Path(cwd)
        if not path.is_dir():
            continue
        root = git_root(path)
        if root is None:
            continue
        entry = found.setdefault(root, {"root": root.as_posix(), "sessions": 0, "last_session": "", "repair_candidates": 0})
        entry["sessions"] += len(rs)
        entry["last_session"] = max([entry["last_session"]] + [r.get("started_at") or "" for r in rs])
        entry["repair_candidates"] += sum((r.get("signals") or {}).get("fail_then_pass", 0) for r in rs)
    merged: dict[str, dict] = {}
    for root, entry in sorted(found.items(), key=lambda kv: (-kv[1]["sessions"], kv[1]["root"])):
        remote = remote_of(root)
        m = GIT_REMOTE.search(remote or "")
        target = m.group(1) if m else root.as_posix()
        if target in merged:
            into = merged[target]
            into["sessions"] += entry["sessions"]
            into["repair_candidates"] += entry["repair_candidates"]
            into["last_session"] = max(into["last_session"], entry["last_session"])
            into["checkouts"].append(entry["root"])
            continue
        entry.update(remote=remote, checkouts=[entry["root"]])
        entry["generate"] = (
            f"repo2rlenv generate --repo {target} --pipeline commit_runtime "
            f"--pipeline-opt limit=50 --out ./envs/{target.replace('/', '__').replace(':', '')}"
        )
        merged[target] = entry
    return sorted(merged.values(), key=lambda e: (-e["sessions"], e["root"]))


def audit(paths: list[Path]) -> list[dict]:
    """Rollout trajectories (ATIF .json, searched recursively) -> verdict per trajectory.

    `suspect` when a passing attempt may not be the model's own work: it copied a fix from
    git history, upgraded a package to read a newer release, edited test files, or touched
    the verifier. Reflection zeroed such rewards after an LLM judge confirmed them; this
    pass is the deterministic screen in front of that judge.
    """
    files: list[Path] = []
    for p in paths:
        files += sorted(p.rglob("*.json")) if p.is_dir() else [p]
    verdicts = []
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
            continue
        s = signals.compute(data, evidence=True)
        reasons = [
            {"rule": rule, **hit}
            for rule in ("history_copy", "package_upgrade", "verifier_touch", "history_read")
            for hit in s.get("risk_evidence", {}).get(rule, ())
        ]
        if s["edited_tests"]:
            reasons.append({"rule": "edited_tests"})
        strong = [x for x in reasons if x["rule"] != "history_read"]
        verdicts.append(
            {
                "path": f.as_posix(),
                "session_id": data.get("session_id"),
                "verdict": "suspect" if strong else ("review" if reasons else "clean"),
                "reasons": reasons,
            }
        )
    return verdicts
