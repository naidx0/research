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
import threading
import time
import zipfile
from pathlib import Path

from . import factory, train
from .corpus import write_atomic

ROUTE = ("A100", "L4", "T4")
PACKAGE = Path(__file__).resolve().parent
NOTEBOOK = PACKAGE / "train.ipynb"
DATA = ("sft.jsonl", "tasks/train.jsonl", "tasks/sealed.jsonl", "tasks/sealed.sha256")  # no stage reads the preference pairs
BUSY = ("HTTP 503", "timed out", "no answer", "Allocation refused", "rejected accelerator")  # reasons to try the next GPU type
SILENCE = 600  # seconds without output; stages print every minute
STUCK = SILENCE + 60  # after this the CLI itself hangs, as it can when a connection drops; the machine still costs units
ALLOCATE = 75  # seconds to wait for one GPU type; a free one takes about five
MACHINES = 4  # how many machines one run may use up
LIMIT = 25.0  # compute units one run may use
RESERVE = 10.0  # compute units on the account that no run may touch
LOOK = 300  # seconds between looks at the balance


def command() -> list[str]:
    found = os.environ.get("HARVEST_COLAB") or shutil.which("colab")
    if not found:
        raise SystemExit("harvest: the Colab CLI is missing: pip install google-colab-cli, then run `colab sessions` to sign in")
    return [found]


class Progress:
    """`progress.json` in the run folder: what a dashboard shows while the run is going."""

    def __init__(self, out: Path, model: str):
        self.path, self.last = out / "progress.json", 0.0
        self.state = {"status": "running", "model": model, "gpu": None, "stage": None, "done": [], "line": "",
                      "started": int(time.time() * 1000), "points": []}
        if self.path.is_file():  # the same run going on
            old = json.loads(self.path.read_text(encoding="utf-8"))
            self.state |= {k: old[k] for k in ("gpu", "started", "points", "units") if k in old}
        self.write()

    def write(self, **changes) -> None:
        self.state |= changes
        self.state["done"] = [s for s in train.STAGES if (self.path.parent / s / "done.json").is_file()]
        self.state["updated"], self.last = int(time.time() * 1000), time.monotonic()
        write_atomic(self.path, json.dumps(self.state, ensure_ascii=False) + "\n")

    def begin(self, stage: str | None) -> None:
        self.write(stage=stage or "setup", points=[p for p in self.state["points"] if p["stage"] != stage])

    def line(self, text: str) -> None:
        if not text.strip():
            return
        self.state["line"] = text.strip()[-300:]
        for key, found in (("loss", r"['\"]loss['\"]: '?([\d.eE+-]+)"), ("reward", r"rewards/\w+/mean['\"]: '?([\d.eE+-]+)")):
            if m := re.search(found, text):
                step = sum(p["stage"] == self.state["stage"] for p in self.state["points"]) + 1
                self.state["points"] = [*self.state["points"], {"stage": self.state["stage"], "step": step, key: float(m[1])}][-400:]
        if time.monotonic() - self.last > 2:
            self.write()


class OverBudget(SystemExit):
    pass


def units() -> float | None:
    """Compute units left on the account, or None if Colab did not say."""
    code, text = colab("usage", timeout=60)
    found = re.search(r"balance:\s*([\d.,]+)\s*compute units", text)
    return float(found[1].replace(",", "")) if code == 0 and found else None


class Budget:
    """What a run may spend. A balance that cannot be read is never taken for enough."""

    def __init__(self, limit: float, reserve: float, progress: Progress):
        self.limit, self.reserve, self.progress = limit, reserve, progress
        self.before = progress.state.get("units", {}).get("used", 0.0)  # a run that goes on does not get a fresh limit
        self.start, self.silent, self.last = units(), 0, time.monotonic()
        if self.start is None:
            raise OverBudget("harvest: cannot read the Colab balance, so nothing was started; try `colab usage`")
        if self.start <= reserve:
            raise OverBudget(f"harvest: {self.start:g} compute units are left and {reserve:g} are kept back, so nothing was started")
        self.note(self.start)

    def note(self, left: float) -> None:
        used = round(self.before + self.start - left, 2)
        self.progress.write(units={"used": used, "limit": self.limit, "left": left})
        if used >= self.limit:
            raise OverBudget(f"harvest: this run used {used:.1f} compute units in all and may use {self.limit:g}; the finished stages are "
                             "saved, and the same command with a higher --max-units goes on from there")

    def watch(self, line: str) -> None:
        """Called for every line a machine prints; one that works prints every minute."""
        self.progress.line(line)
        if time.monotonic() - self.last < LOOK:
            return
        left, self.last = units(), time.monotonic()
        self.silent = self.silent + 1 if left is None else 0
        if self.silent >= 3:
            raise OverBudget("harvest: the Colab balance could not be read three times in a row; stopping to be safe")
        if left is None:
            return
        self.note(left)
        if left <= self.reserve:
            raise OverBudget(f"harvest: {left:g} compute units are left and {self.reserve:g} are kept back; the finished stages are saved")


def say(text: str) -> None:
    print(f"[harvest] {text}", file=sys.stderr, flush=True)


def colab(*args: str, timeout: float = 600, stream: Path | None = None, watch=None) -> tuple[int, str]:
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
    lines, heard, over, patience = [], [time.monotonic()], threading.Event(), [STUCK]
    with subprocess.Popen([*command(), *args], bufsize=1, **how) as child, open(stream, "a", encoding="utf-8", newline="\n") as log:
        def guard() -> None:
            while not over.wait(1):
                if time.monotonic() - heard[0] > patience[0]:
                    say(f"no word for {patience[0]:.0f}s; ending this call")
                    child.kill()
                    return

        threading.Thread(target=guard, daemon=True).start()
        try:
            for line in child.stdout:
                heard[0] = time.monotonic()
                lines.append(line)
                if line.startswith("RuntimeError: Connection was lost"):  # the CLI often never ends after this, while the machine is paid for
                    patience[0] = 5
                log.write(line)
                log.flush()
                print(line, end="", file=sys.stderr, flush=True)
                if watch:
                    watch(line)
        except BaseException:
            child.kill()
            raise
        finally:
            over.set()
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


def execute(session: str, cell: dict, out: Path, budget: Budget) -> int:
    """Run one cell, keeping its output in the run's own executed copy of the notebook."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cell.ipynb"
        path.write_text(json.dumps({**notebook, "cells": [cell]}), encoding="utf-8")
        code, _ = colab("exec", "-s", session, "-f", str(path), "--timeout", str(SILENCE), stream=out / "run.log", watch=budget.watch)
        ran = path.with_name("cell_output.ipynb")
        if ran.is_file():
            kept = out / "executed.ipynb"
            book = json.loads(kept.read_text(encoding="utf-8")) if kept.is_file() else {**notebook, "cells": []}
            book["cells"] += json.loads(ran.read_text(encoding="utf-8"))["cells"]
            kept.write_text(json.dumps(book, indent=1, ensure_ascii=False), encoding="utf-8")
    return code


def drive(session: str, data: dict[str, bytes], out: Path, budget: Budget) -> bool:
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
    todo = train.stages(json.loads((out / "run.json").read_text(encoding="utf-8")))[:-1]
    for item in cells():
        name = item["stage"]
        if name and name not in todo or (name and (out / name / "done.json").is_file()):
            continue
        for left in (2, 1, 0):
            budget.progress.begin(name)
            code = execute(session, item["cell"], out, budget)
            if code == 0 and (not name or fetch(session, out, name)):
                break
            if not is_alive(session):
                say("the machine is gone")
                return False
            if not left:
                raise SystemExit(f"harvest: {name or 'setup'} failed three times; see {out / 'run.log'}")
            say(f"{name or 'setup'} stopped early; running the cell again")
    return True


def run(home: Path, settings: dict, route: tuple[str, ...] = ROUTE, keep: bool = False, bundle: Path | None = None,
        limit: float = LIMIT, reserve: float = RESERVE) -> dict:
    """Train on Colab and return the result. The same settings and data continue the same run."""
    unknown = set(settings) - set(train.SETTINGS) - {"trainer"}
    if unknown:
        raise SystemExit(f"harvest: unknown settings {sorted(unknown)}")
    settings = {**train.SETTINGS, **settings}
    exam = factory._tasks(home, "sealed")  # refuses a changed exam before anything is paid for
    # Read once: a build during a long run must not reach the next machine.
    data = {name: (home / "data" / name).read_bytes() for name in DATA}
    text = json.dumps(settings, indent=2, sort_keys=True)
    seal = "".join(hashlib.sha256(data[name]).hexdigest() for name in ("sft.jsonl", "tasks/sealed.jsonl"))
    if settings.get("trainer") == "own":
        folder = home / "data/trainer"
        if not (folder / "__init__.py").is_file():
            raise SystemExit("harvest: this environment brought no trainer; put a trainer/ folder next to its tasks.jsonl and load it again")
        seal += train.folder_sha256(folder)
        data |= {f"trainer/{p.relative_to(folder).as_posix()}": p.read_bytes()
                 for p in sorted(folder.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
    key = hashlib.sha256((text + seal).encode()).hexdigest()[:8]
    out = home / "runs" / f"{re.sub(r'[^a-z0-9.]+', '-', settings['model'].split('/')[-1].lower())}-{key}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    (out / "sessions.json").write_text(json.dumps({t["id"]: factory.evidence(t) for t in exam}), encoding="utf-8")
    for path in sorted((home / "data/checks").glob("*.py")):  # the judge of a plugged-in environment
        data[f"checks/{path.name}"] = path.read_bytes()
    if bundle:
        pack(data, out, bundle)
        return {"bundle": str(bundle), "out": str(out)}
    todo = [s for s in train.stages(settings)[:-1] if not (out / s / "done.json").is_file()]
    if todo:
        say(f"{out.name}: {', '.join(todo)}")
        session = f"harvest-{key}"
        progress = Progress(out, settings["model"])
        try:
            budget = Budget(limit, reserve, progress)
            for machine in range(MACHINES):
                if session not in (alive() or []):  # a run cut off on this side finds its machine again
                    progress.write(gpu=allocate(session, route))
                if drive(session, data, out, budget):
                    break
                say(f"starting machine {machine + 2} from the last finished stage")
            else:
                raise SystemExit(f"harvest: lost {MACHINES} machines; run the same command to go on")
            progress.write(status="done", stage=None)
        except BaseException as exc:
            keep = keep and not isinstance(exc, OverBudget)
            progress.write(status="failed", error=str(exc) or type(exc).__name__)
            raise
        finally:
            if not keep:
                stop(session)
    return {"out": str(out), **train.result(out)}
