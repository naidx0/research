"""The Colab driver against a stand-in `colab` that fails the ways the real one does."""

import json
import os
import shutil
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harvest import colab, env, factory, train  # noqa: E402

# Keeps its state in a folder. Takes one scripted failure per call from plan.json.
FAKE = r'''
import io, json, os, re, shutil, sys, zipfile
from pathlib import Path
home = Path(os.environ["FAKE_COLAB"])
state = json.loads((home / "state.json").read_text()) if (home / "state.json").is_file() else {"live": {}, "log": []}
plan = json.loads((home / "plan.json").read_text())
args = sys.argv[1:]
opt = lambda f: args[args.index(f) + 1] if f in args else None
def leave(code, text=""):
    (home / "state.json").write_text(json.dumps(state)); (home / "plan.json").write_text(json.dumps(plan))
    print(text); sys.exit(code)
def due(key):
    left = plan.get(key, 0)
    if left: plan[key] = left - 1
    return bool(left)
name, vm = opt("-s"), home / "vm"
state["log"].append(args[0] + (" " + opt("--gpu") if args[0] == "new" else ""))
if args[0] == "usage":
    left = plan.get("balance", [100])
    now = left.pop(0) if len(left) > 1 else left[0]
    leave(0, f"Current balance: {now} compute units") if now is not None else leave(1, "HTTP 500")
if args[0] == "sessions":
    leave(0, "\n".join(f"[{n}] gpu | Hardware: {g}" for n, g in state["live"].items()) or "[colab] No active sessions found on server.")
if args[0] == "new":
    if opt("--gpu") in plan["none_free"]: leave(1, "[colab] Backend returned HTTP 503 while allocating")
    if state["live"]: leave(1, "[colab] Allocation refused (precondition failed).")
    state["live"][name] = opt("--gpu"); shutil.rmtree(vm, ignore_errors=True); vm.mkdir(); leave(0, "[colab] Session READY.")
if args[0] == "stop":
    if due("stop_fails"): leave(1, "error")
    state["live"].pop(name, None); leave(0)
if name not in state["live"]: leave(1, "Session not found")
if args[0] == "upload":
    zipfile.ZipFile(args[-2]).extractall(vm / "run"); leave(0)
if args[0] == "download":
    src = vm / "run" / Path(args[-2]).name
    if due("download_cut"): Path(args[-1]).write_bytes(src.read_bytes()[:50]); leave(0)
    shutil.copy(src, args[-1]); leave(0)
if args[0] == "exec":
    book = json.loads(Path(opt("-f")).read_text(encoding="utf-8")); stage = book["cells"][0]["metadata"].get("harvest") or "setup"
    state["log"][-1] += " " + stage
    if due("lost_in_" + stage): state["live"].clear(); leave(1, "Session appears to be lost (404/401)")
    if due("dropped_in_" + stage): leave(1, "TimeoutError")
    if due("hangs_in_" + stage):
        (home / "state.json").write_text(json.dumps(state)); (home / "plan.json").write_text(json.dumps(plan))
        print("RuntimeError: Connection was lost.", flush=True); import time; time.sleep(60)
    if stage != "setup":
        out = vm / "run/out" / stage; out.mkdir(parents=True, exist_ok=True)
        for rel, text in json.loads((home / "stages.json").read_text())[stage].items():
            (out / rel).parent.mkdir(parents=True, exist_ok=True); (out / rel).write_text(text)
        with zipfile.ZipFile(vm / "run" / (stage + ".zip"), "w") as z:
            for f in out.rglob("*"):
                if f.is_file(): z.write(f, f.relative_to(vm / "run/out").as_posix())
    book["cells"][0]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": [stage + " ran"]}]
    Path(opt("-f").replace(".ipynb", "_output.ipynb")).write_text(json.dumps(book)); leave(0, stage + " ran")
'''


def rows(rewards: list[int], dev: float) -> str:
    out = [{"task": f"t{i}", "split": "sealed", "kind": "bash", "origin": "broken copy", "reward": float(r), "exact": bool(r), "reply": ""}
           for i, r in enumerate(rewards)]
    out += [{**out[0], "task": f"d{i}", "split": "dev", "reward": float(i < dev * 10)} for i in range(10)]
    return "".join(json.dumps(r) + "\n" for r in out)


class ColabRuns(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.fake, self.home = Path(tmp.name) / "fake", Path(tmp.name) / "factory"
        self.fake.mkdir()
        (self.fake / "colab.py").write_text(FAKE, encoding="utf-8")
        task = {**env.label_task("where is my card", "card", ["card", "cash"]), "id": "t0", "origin": "confirmed", "time": ""}
        line = {**task, "check": json.dumps(task["check"])}
        factory._write(self.home / "data/tasks/train.jsonl", [line])
        factory._write(self.home / "data/tasks/sealed.jsonl", [{**line, "id": f"t{i}", "time": f"2026-01-{i % 10 + 1:02d}"} for i in range(40)])
        factory._write(self.home / "data/sft.jsonl", [{"messages": task["prompt"], "meta": {"id": "t0"}}])
        (self.home / "data/tasks/sealed.sha256").write_text(train.sha256(self.home / "data/tasks/sealed.jsonl") + "\n")
        check = {"revision": "a" * 40, "data_sha256": "d", "sealed_sha256": "s", "gpu": "T4", "versions": {}}
        done = json.dumps({"seconds": 1})
        self.stages = {
            "check": {"done.json": json.dumps(check)},
            "base": {"done.json": done, "alone.jsonl": rows([0] * 30 + [1] * 10, 0.2), "with_factory.jsonl": rows([0] * 20 + [1] * 20, 0.4)},
            "sft": {"done.json": done, "sft.jsonl": rows([1] * 32 + [0] * 8, 0.9), "adapter/adapter_model.safetensors": "SFT",
                    "adapter/adapter_config.json": "{}"},
            "grpo": {"done.json": done, "grpo.jsonl": rows([1] * 40, 0.8), "adapter/adapter_model.safetensors": "GRPO"},
        }
        self.plan()
        for patch in (mock.patch.object(colab, "command", lambda: [sys.executable, str(self.fake / "colab.py")]),
                      mock.patch.object(colab.time, "sleep"), mock.patch.dict(os.environ, FAKE_COLAB=str(self.fake)),
                      mock.patch.object(sys, "stderr", open(os.devnull, "w"))):
            patch.start()
            self.addCleanup(patch.stop)

    def plan(self, **failures):
        (self.fake / "plan.json").write_text(json.dumps({"none_free": ["A100", "L4"], **failures}))
        (self.fake / "stages.json").write_text(json.dumps(self.stages))

    def state(self) -> dict:
        return json.loads((self.fake / "state.json").read_text())

    def ran(self, word: str) -> list[str]:
        return [x.split()[-1] for x in self.state()["log"] if x.startswith(word)]

    def test_it_takes_the_first_free_gpu_and_stops_it(self):
        got = colab.run(self.home, {})
        self.assertEqual(self.ran("new"), ["A100", "L4", "T4"])
        self.assertEqual(self.ran("exec"), ["setup", "check", "base", "sft", "grpo"])
        self.assertEqual(self.state()["live"], {})
        seen = json.loads((Path(got["out"]) / "progress.json").read_text(encoding="utf-8"))
        self.assertEqual((seen["status"], seen["gpu"], seen["done"]), ("done", "T4", ["check", "base", "sft", "grpo"]))
        self.assertEqual(got["arms"], {"alone": 0.25, "with_factory": 0.5, "sft": 0.8, "grpo": 1.0})
        book = json.loads((Path(got["out"]) / "executed.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(len(book["cells"]), 5)

    def test_dev_chooses_the_model_even_when_the_exam_prefers_the_other(self):
        got = colab.run(self.home, {})
        self.assertEqual((got["trained"], got["gain"]), ("sft", 0.55))
        self.assertEqual((Path(got["out"]) / "adapter/adapter_model.safetensors").read_text(), "SFT")
        self.assertEqual(got["adapter_sha256"], train.sha256(Path(got["out"]) / "adapter/adapter_model.safetensors"))
        self.assertGreater(got["gain_95"][0], 0)

    def test_a_lost_machine_costs_only_the_stage_it_was_in(self):
        self.plan(lost_in_sft=1)
        colab.run(self.home, {})
        self.assertEqual(self.ran("exec"), ["setup", "check", "base", "sft", "setup", "sft", "grpo"])
        self.assertEqual(self.state()["live"], {})

    def test_a_dropped_connection_or_cut_download_runs_the_cell_again_on_the_same_machine(self):
        self.plan(dropped_in_base=1, download_cut=1)
        colab.run(self.home, {})
        self.assertEqual(self.ran("new")[-1], "T4")
        self.assertEqual(len(self.ran("new")), 3)
        self.assertEqual(self.ran("exec"), ["setup", "check", "base", "base", "sft", "grpo"])

    def test_a_cli_that_hangs_after_a_lost_connection_is_ended_and_the_cell_runs_again(self):
        self.plan(hangs_in_sft=1)
        with mock.patch.object(colab, "STUCK", 3):
            began = time.monotonic()
            colab.run(self.home, {})
        self.assertLess(time.monotonic() - began, 40)
        self.assertEqual(self.ran("exec"), ["setup", "check", "base", "sft", "sft", "grpo"])
        self.assertEqual(self.state()["live"], {})

    def test_a_stage_that_keeps_failing_stops_the_machine_and_the_same_command_continues(self):
        self.plan(dropped_in_sft=3, stop_fails=1)
        with self.assertRaises(SystemExit):
            colab.run(self.home, {})
        self.assertEqual(self.state()["live"], {})
        seen = json.loads(next(self.home.glob("runs/*/progress.json")).read_text(encoding="utf-8"))
        self.assertEqual((seen["status"], seen["stage"], seen["done"]), ("failed", "sft", ["check", "base"]))
        self.assertIn("failed three times", seen["error"])
        self.plan()
        before = len(self.ran("exec"))
        colab.run(self.home, {})
        self.assertEqual(self.ran("exec")[before:], ["setup", "sft", "grpo"])
        calls = len(self.state()["log"])
        colab.run(self.home, {})  # finished: nothing is rented again
        self.assertEqual(len(self.state()["log"]), calls)

    def test_nothing_is_rented_without_units_to_spend(self):
        for balance, message in (([10], "10 compute units are left and 10 are kept back"), ([None], "cannot read the Colab balance")):
            self.plan(balance=balance)
            with self.assertRaisesRegex(SystemExit, message):
                colab.run(self.home, {})
            self.assertEqual((self.ran("new"), self.state()["live"]), ([], {}))

    def test_a_run_over_its_limit_stops_the_machine_and_goes_on_later(self):
        with mock.patch.object(colab, "LOOK", 0):
            for balance, message in (([100, 99, 74], "used 26.0 compute units in all and may use 25"), ([30, 29, 9.5], "9.5 compute units are left"),
                                     ([100, None], "three times in a row")):
                shutil.rmtree(self.home / "runs", ignore_errors=True)
                self.plan(balance=balance)
                with self.assertRaisesRegex(SystemExit, message):
                    colab.run(self.home, {}, keep=True)  # --keep does not outrank the limit
                self.assertEqual(self.state()["live"], {})
            seen = json.loads(next(self.home.glob("runs/*/progress.json")).read_text(encoding="utf-8"))
            self.assertEqual((seen["status"], seen["units"]["limit"]), ("failed", 25))
        self.plan()
        self.assertEqual(colab.run(self.home, {})["trained"], "sft")

    def test_a_run_that_goes_on_has_one_limit_in_all(self):
        with mock.patch.object(colab, "LOOK", 0):
            self.plan(balance=[100, 80], dropped_in_check=3)
            with self.assertRaisesRegex(SystemExit, "check failed three times"):
                colab.run(self.home, {})
            self.plan(balance=[80, 74])  # 20 used before and 6 now
            with self.assertRaisesRegex(SystemExit, "used 26.0 compute units in all"):
                colab.run(self.home, {})
            self.assertEqual(self.state()["live"], {})
            rented = len(self.ran("new"))
            with self.assertRaisesRegex(SystemExit, "used 26.0 compute units in all"):
                colab.run(self.home, {})  # used up: nothing is rented to find that out
            self.assertEqual(len(self.ran("new")), rented)
            self.plan()
            self.assertEqual(colab.run(self.home, {}, limit=40)["trained"], "sft")

    def test_a_build_during_the_run_does_not_reach_the_next_machine(self):
        self.plan(lost_in_sft=1)
        sent, real = [], colab.pack

        def pack(data, out, path):
            real(data, out, path)
            sent.append(zipfile.ZipFile(path).read("data/data/sft.jsonl"))
            (self.home / "data/sft.jsonl").write_text("rebuilt\n")

        with mock.patch.object(colab, "pack", pack):
            colab.run(self.home, {})
        self.assertEqual((len(sent), sent[0]), (2, sent[1]))

    def test_a_cli_that_does_not_work_is_reported_at_once(self):
        (self.fake / "colab.py").write_text("import sys; print('SRE module mismatch'); sys.exit(1)", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "SRE module mismatch"):
            colab.allocate("harvest-x", ("A100", "T4"))

    def test_the_cli_runs_without_the_launchers_python_home(self):
        (self.fake / "colab.py").write_text("import os; print(os.environ.get('PYTHONHOME'))", encoding="utf-8")
        with mock.patch.dict(os.environ, PYTHONHOME=sys.prefix):
            self.assertEqual(colab.colab("sessions"), (0, "None\n"))

    def test_another_running_session_is_named_and_left_alone(self):
        self.plan(none_free=[])
        (self.fake / "state.json").write_text(json.dumps({"live": {"someone": "T4"}, "log": []}))
        with self.assertRaisesRegex(SystemExit, "someone"):
            colab.run(self.home, {})
        self.assertEqual(self.state()["live"], {"someone": "T4"})

    def test_a_changed_exam_is_refused_before_anything_is_rented(self):
        with open(self.home / "data/tasks/sealed.jsonl", "a", encoding="utf-8") as fh:
            fh.write("{}\n")
        with self.assertRaisesRegex(SystemExit, "sealed exam changed"):
            colab.run(self.home, {})
        self.assertFalse((self.fake / "state.json").exists())

    def test_the_bundle_holds_code_and_tasks_but_not_the_rest_of_the_factory(self):
        (self.home / "cases.jsonl").write_text("private")
        path = self.fake / "b.zip"
        colab.run(self.home, {}, bundle=path)
        names = zipfile.ZipFile(path).namelist()
        self.assertIn("harvest/train.py", names)
        self.assertEqual({n for n in names if n.startswith("data/")}, {
            "data/data/sft.jsonl", "data/data/tasks/train.jsonl", "data/data/tasks/sealed.jsonl", "data/data/tasks/sealed.sha256"})


    def test_an_own_trainer_runs_its_stages_and_no_others(self):
        (self.home / "data/trainer").mkdir()
        (self.home / "data/trainer/__init__.py").write_text("")
        self.stages["own"] = {"done.json": self.stages["sft"]["done.json"], "own.jsonl": rows([1] * 36 + [0] * 4, 0.9), "model/weights.bin": "W"}
        self.plan()
        got = colab.run(self.home, {"trainer": "own"})
        self.assertEqual(self.ran("exec"), ["setup", "check", "own"])
        self.assertEqual(got["arms"], {"own": 0.9})


class ProgressLines(unittest.TestCase):
    def test_losses_and_rewards_become_points_of_their_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = colab.Progress(Path(tmp), "m")
            p.begin("sft")
            for text in ("{'loss': '1.25', 'grad_norm': '0.4', 'epoch': '0.1'}", "\n", "{'loss': 0.5, 'epoch': 0.2}"):
                p.line(text)
            p.begin("grpo")
            p.line("{'loss': '1e-05', 'rewards/trl_reward/mean': '0.75'}")
            p.write()
            got = json.loads((Path(tmp) / "progress.json").read_text(encoding="utf-8"))["points"]
        self.assertEqual([(g["stage"], g["step"], g.get("loss"), g.get("reward")) for g in got],
                         [("sft", 1, 1.25, None), ("sft", 2, 0.5, None), ("grpo", 1, 1e-05, None), ("grpo", 2, None, 0.75)])


class Splits(unittest.TestCase):
    def test_dev_is_the_newest_part_and_leaves_most_for_training(self):
        tasks = [{"id": str(i), "time": f"2026-01-{i:02d}"} for i in range(1, 21)]
        kept, dev = train.split_dev(tasks, 200)
        self.assertEqual(([t["id"] for t in dev], len(kept)), (["17", "18", "19", "20"], 16))

    def test_no_group_is_in_both_training_and_dev(self):
        tasks = [{"id": f"{g}{i}", "time": "2" if g in "de" else "1", "group": g} for g in "abcdefgh" for i in range(10)]
        kept, dev = train.split_dev(tasks, 12)
        # The newest group is held back whole; a second one would take more than a fifth.
        self.assertEqual(({t["group"] for t in dev}, len(dev), len(kept)), ({"e"}, 10, 70))
        self.assertNotIn("e", {t["group"] for t in kept})

    def test_a_valid_fix_with_other_quotes_is_rewarded_but_not_exact(self):
        task = env.bash_task('echo "a b" && ls "c d', 'echo "a b" && ls "c d"', "eof")
        reply = "```bash\necho 'a b' && ls 'c d'\n```"
        self.assertEqual((env.reward(task["check"], reply), train.exact(task, reply)), (1.0, False))
        self.assertTrue(train.exact(task, task["solution"]))


if __name__ == "__main__":
    unittest.main()
