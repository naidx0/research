"""Run the training notebook on Google Colab through the `colab` CLI and bring the result back.

What goes wrong on Colab decides the shape of this file. A GPU type is often out of
capacity, so a route is tried in order. A machine can vanish mid-run, so each finished
stage is downloaded at once and uploaded again to the next machine. A connection can drop
while the machine works on, so a cell is run again and the stage inside it continues or
returns its finished result. A forgotten machine costs money, so it is always stopped.

The notebook is the only description of the run: this driver executes its cells, and a
person can open the same file in a browser.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from . import factory, train

ROUTE = ("A100", "L4", "T4")
PACKAGE = Path(__file__).resolve().parent
NOTEBOOK = PACKAGE / "train.ipynb"
DATA = ("sft.jsonl", "tasks/train.jsonl", "tasks/sealed.jsonl", "tasks/sealed.sha256")  # no stage reads the preference pairs
BUSY = ("HTTP 503", "timed out", "no answer", "Allocation refused", "rejected accelerator")  # reasons to try the next GPU type
SILENCE = 600  # seconds without output; stages print every minute
ALLOCATE = 75  # seconds to wait for one GPU type; a free one takes about five
MACHINES = 4  # how many machines one run may use up


def command() -> list[str]:
    found = os.environ.get("HARVEST_COLAB") or shutil.which("colab")
    if not found:
        raise SystemExit("harvest: the Colab CLI is missing: pip install google-colab-cli, then run `colab sessions` to sign in")
    return [found]


def say(text: str) -> None:
    print(f"[harvest] {text}", file=sys.stderr, flush=True)


def colab(*args: str, timeout: float = 600, stream: Path | None = None) -> tuple[int, str]:
    """(exit code, output) of one CLI call. `stream` also shows the output live and appends it to a file."""
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "NO_COLOR": "1",
           # The CLI's own retries can spend minutes on a GPU type that has none free.
           "COLAB_CLI_REQUEST_TIMEOUT": str(ALLOCATE), "COLAB_CLI_ASSIGN_RETRIES": "0"}
    env.pop("PYTHONHOME", None)  # set by some launchers for their own Python; the CLI brings another
    how = dict(stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True,
               encoding="utf-8", errors="replace")
    if stream is None:
        try:
            done = subprocess.run([*command(), *args], timeout=timeout, **how)
        except subprocess.TimeoutExpired:
            return 124, f"no answer in {timeout:.0f}s"
        return done.returncode, done.stdout
    lines = []
    with subprocess.Popen([*command(), *args], bufsize=1, **how) as child, open(stream, "a", encoding="utf-8", newline="\n") as log:
        try:
            for line in child.stdout:
                lines.append(line)
                log.write(line)
                log.flush()
                print(line, end="", file=sys.stderr, flush=True)
        except BaseException:
            child.kill()
            raise
    return child.returncode, "".join(lines[-200:])


def alive() -> list[str] | None:
    """Names of running sessions, "?" for one this machine did not start; None if Colab did not answer."""
    code, text = colab("sessions", timeout=120)
    return re.findall(r"^\[(?!colab\])([^\]]+)\]", text, re.M) if code == 0 else None


def is_alive(name: str) -> bool:
    """Whether the session still exists. No answer counts as yes: the machine may be working."""
    for wait in (5, 20, 60):
        names = alive()
        if names is not None:
            return name in names
        time.sleep(wait)
    return True


def allocate(name: str, route: tuple[str, ...], rounds: int = 5) -> str:
    """Start a session on the first GPU type that has a machine free. Returns that type."""
    others = [n for n in alive() or [] if n != name]
    for turn in range(rounds):
        broken = []
        for gpu in route:
            code, text = colab("new", "-s", name, "--gpu", gpu, timeout=2 * ALLOCATE + 60)
            if code == 0:
                say(f"running on {gpu}")
                return gpu
            why = next((s for s in BUSY if s in text), None)
            say(f"{gpu}: {why or text.strip()[-200:]}")
            if not why:
                broken.append(text.strip()[-600:])
            if name in (alive() or []):  # refused here, granted there
                return gpu
            if "Allocation refused" in text and others:
                raise SystemExit(f"harvest: Colab allows one GPU at a time and session {others} has it; `colab stop` it or wait")
        if len(broken) == len(route):
            raise SystemExit(f"harvest: the Colab CLI does not work here:\n{broken[-1]}")
        pause = 60 * 2 ** turn
        if turn + 1 < rounds:
            say(f"no GPU free on {', '.join(route)}; trying again in {pause}s")
            time.sleep(pause)
    raise SystemExit(f"harvest: no GPU free on {', '.join(route)}")


def stop(name: str) -> None:
    for wait in (0, 10, 30):
        time.sleep(wait)
        colab("stop", "-s", name, timeout=120)
        names = alive()
        if names is not None and name not in names:
            say("machine stopped")
            return
    say(f"WARNING: could not confirm that {name} stopped; run `colab sessions`, it may still use credits")


def pack(data: dict[str, bytes], out: Path, path: Path) -> None:
    """Code, data and finished stages in one file."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(PACKAGE.glob("*.py")):
            z.write(f, f"harvest/{f.name}")
        for name, content in data.items():
            z.writestr(f"data/data/{name}", content)
        for name in ("run.json", "sessions.json"):
            z.write(out / name, f"out/{name}")
        for name in train.STAGES:
            if (out / name / "done.json").is_file():
                for f in sorted(p for p in (out / name).rglob("*") if p.is_file()):
                    z.write(f, f"out/{f.relative_to(out).as_posix()}")


def unpack(payload: bytes, out: Path, name: str) -> None:
    """Put one finished stage in place, whole or not at all."""
    with tempfile.TemporaryDirectory(dir=out) as tmp, zipfile.ZipFile(io.BytesIO(payload)) as z:
        if any(not re.fullmatch(rf"{name}/[\w./-]+", n) or ".." in n for n in z.namelist()) or f"{name}/done.json" not in z.namelist():
            raise ValueError(f"unexpected files in the {name} download")
        z.extractall(tmp)
        shutil.rmtree(out / name, ignore_errors=True)
        shutil.move(str(Path(tmp) / name), str(out / name))


def fetch(session: str, out: Path, name: str) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "stage.zip"
        for wait in (0, 5, 20):
            time.sleep(wait)
            code, _ = colab("download", "-s", session, f"/content/run/{name}.zip", str(local), timeout=1800)
            if code == 0 and local.is_file():
                try:
                    unpack(local.read_bytes(), out, name)
                    return True
                except (ValueError, zipfile.BadZipFile) as exc:
                    say(f"{name}: {exc}")
    return False


def cells() -> list[dict]:
    """The notebook's code cells with the stage each one runs, if any."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [{"stage": c["metadata"].get("harvest"), "cell": c} for c in notebook["cells"] if c["cell_type"] == "code"]


def execute(session: str, cell: dict, out: Path) -> int:
    """Run one cell, keeping its output in the run's own executed copy of the notebook."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cell.ipynb"
        path.write_text(json.dumps({**notebook, "cells": [cell]}), encoding="utf-8")
        code, _ = colab("exec", "-s", session, "-f", str(path), "--timeout", str(SILENCE), stream=out / "run.log")
        ran = path.with_name("cell_output.ipynb")
        if ran.is_file():
            kept = out / "executed.ipynb"
            book = json.loads(kept.read_text(encoding="utf-8")) if kept.is_file() else {**notebook, "cells": []}
            book["cells"] += json.loads(ran.read_text(encoding="utf-8"))["cells"]
            kept.write_text(json.dumps(book, indent=1, ensure_ascii=False), encoding="utf-8")
    return code


def drive(session: str, data: dict[str, bytes], out: Path) -> bool:
    """Run every unfinished stage on one machine. False if the machine was lost on the way."""
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "bundle.zip"
        pack(data, out, bundle)
        say(f"uploading {bundle.stat().st_size / 1e6:.1f} MB")
        for left in (2, 1, 0):
            code, text = colab("upload", "-s", session, str(bundle), "/content/bundle.zip", timeout=1800)
            if code == 0:
                break
            if not left:
                if not is_alive(session):
                    return False
                raise SystemExit(f"harvest: upload failed: {text.strip()[-300:]}")
            time.sleep(10)
    for item in cells():
        name = item["stage"]
        if name == "result" or (name and (out / name / "done.json").is_file()):
            continue
        for left in (2, 1, 0):
            code = execute(session, item["cell"], out)
            if code == 0 and (not name or fetch(session, out, name)):
                break
            if not is_alive(session):
                say("the machine is gone")
                return False
            if not left:
                raise SystemExit(f"harvest: {name or 'setup'} failed three times; see {out / 'run.log'}")
            say(f"{name or 'setup'} stopped early; running the cell again")
    return True


def run(home: Path, settings: dict, route: tuple[str, ...] = ROUTE, keep: bool = False, bundle: Path | None = None) -> dict:
    """Train on Colab and return the result. The same settings and data continue the same run."""
    unknown = set(settings) - set(train.SETTINGS)
    if unknown:
        raise SystemExit(f"harvest: unknown settings {sorted(unknown)}")
    settings = {**train.SETTINGS, **settings}
    exam = factory._tasks(home, "sealed")  # refuses a changed exam before anything is paid for
    # Read once: a build during a long run must not reach the next machine.
    data = {name: (home / "data" / name).read_bytes() for name in DATA}
    text = json.dumps(settings, indent=2, sort_keys=True)
    seal = "".join(hashlib.sha256(data[name]).hexdigest() for name in ("sft.jsonl", "tasks/sealed.jsonl"))
    key = hashlib.sha256((text + seal).encode()).hexdigest()[:8]
    out = home / "runs" / f"{re.sub(r'[^a-z0-9.]+', '-', settings['model'].split('/')[-1].lower())}-{key}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    (out / "sessions.json").write_text(json.dumps({t["id"]: t["time"] or t["id"] for t in exam}), encoding="utf-8")
    if bundle:
        pack(data, out, bundle)
        return {"bundle": str(bundle), "out": str(out)}
    todo = [s for s in train.STAGES[:-1] if not (out / s / "done.json").is_file()]
    if todo:
        say(f"{out.name}: {', '.join(todo)}")
        session = f"harvest-{key}"
        try:
            for machine in range(MACHINES):
                if session not in (alive() or []):  # a run cut off on this side finds its machine again
                    allocate(session, route)
                if drive(session, data, out):
                    break
                say(f"starting machine {machine + 2} from the last finished stage")
            else:
                raise SystemExit(f"harvest: lost {MACHINES} machines; run the same command to go on")
        finally:
            if not keep:
                stop(session)
    return {"out": str(out), **train.result(out)}
