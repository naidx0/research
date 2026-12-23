"""Plugged-in environments, the audit of their judge, and labels a model gives."""

import csv
import importlib.util
import json
import re
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures import write_jsonl  # noqa: E402
from harvest import colab, curate, env, factory, hub, judge, mine, plug, serve, train  # noqa: E402

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
STRICT = "def check(spec, reply):\n    return float(reply.strip() == str(spec['sum']))\n"
LOOSE = "def check(spec, reply):\n    return float(str(spec['sum']) in reply)\n"


def sums(n: int = 60) -> list[dict]:
    return [{"prompt": f"What is {i} + {i + 100}?", "solution": str(2 * i + 100), "check": {"kind": "sum", "sum": 2 * i + 100}} for i in range(n)]


class Temporary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.home, self.folder = self.tmp / "home", self.tmp / "env"

    def environment(self, rows: list[dict], check: str | None = STRICT) -> Path:
        self.folder.mkdir(exist_ok=True)
        write_jsonl(self.folder / "tasks.jsonl", rows)
        if check:
            (self.folder / "check.py").write_text(check, encoding="utf-8")
        return self.folder


class Environments(Temporary):
    def test_an_environment_with_its_own_judge_becomes_a_sealed_factory(self):
        got = plug.load(self.home, self.environment(sums()))
        self.assertEqual((got["tasks"], got["checks"]), ({"train": 48, "sealed": 12}, ["sum"]))
        task = factory._tasks(self.home, "sealed")[0]
        self.assertEqual([env.reward(task["check"], x) for x in (task["solution"], "7", "")], [1.0, 0.0, 0.0])
        self.assertTrue(judge.audit(self.home)["ok"])

    def test_the_seal_covers_the_judge(self):
        plug.load(self.home, self.environment(sums()))
        (self.home / "data/checks/sum.py").write_text("def check(spec, reply):\n    return 1.0  # always\n", encoding="utf-8")
        with mock.patch.dict(env.OWN, clear=True):
            env._own.cache_clear()
            task = factory._tasks(self.home, "sealed")[0]
            with self.assertRaisesRegex(SystemExit, "missing or changed"):
                env.reward(task["check"], "7")

    def test_a_task_its_judge_would_pay_for_nothing_is_refused(self):
        got = plug.load(self.home, self.environment(sums(), "def check(spec, reply):\n    return 1.0\n"))
        self.assertEqual((got["tasks"], got["refused"]), ({"train": 0, "sealed": 0}, {"start_state_passes": 60}))

    def test_the_audit_catches_a_judge_that_only_looks_for_the_number(self):
        plug.load(self.home, self.environment(sums(), LOOSE))
        got = judge.audit(self.home)
        self.assertFalse(got["ok"])
        caught = {p["name"] for p in got["probes"] if p["failed"]}
        self.assertEqual(caught, {"the right answer denied"})
        self.assertEqual(json.loads((self.home / "data/judge.json").read_text(encoding="utf-8")), got)

    def test_a_rare_mistake_the_judge_always_makes_does_not_drown(self):
        many = {"name": "a word lost", "expect": "refuse", "tried": 2000, "failed": 10}
        rare = {"name": "acting anyway", "expect": "refuse", "tried": 8, "failed": 1}
        self.assertTrue(judge.sound([many, rare]))
        self.assertFalse(judge.sound([many, {**rare, "failed": 8}]))
        self.assertFalse(judge.sound([{**many, "failed": 21}]))

    def test_a_judge_that_trips_over_a_reply_pays_nothing(self):
        plug.load(self.home, self.environment(sums(), "def check(spec, reply):\n    return float(int(reply) == spec['sum'])\n"))
        self.assertEqual(env.reward(factory._tasks(self.home, "sealed")[0]["check"], "no idea"), 0.0)

    def test_groups_stay_on_one_side_and_a_given_split_is_kept(self):
        rows = [{**r, "group": f"g{i // 6}", "split": "sealed" if i < 12 else "train"} for i, r in enumerate(sums())]
        self.assertEqual(plug.load(self.home, self.environment(rows))["tasks"], {"train": 48, "sealed": 12})
        rows[13]["group"] = "g0"
        with self.assertRaisesRegex(SystemExit, "'g0' is in training and in the exam"):
            plug.load(self.home, self.environment(rows))

    def test_what_is_wrong_with_a_file_is_said_with_its_line(self):
        for row, message in (({"prompt": "x", "solution": "y"}, "line 61: needs a prompt"),
                             ({"prompt": [{"role": "user", "content": "a"}] * 2, "solution": "y", "check": {"kind": "label", "reference": "y"}}, "line 61: the prompt")):
            with self.assertRaisesRegex(SystemExit, message):
                plug.load(self.home, self.environment([*sums(), row]))
        with self.assertRaisesRegex(SystemExit, "no check.py"):
            (self.folder / "check.py").unlink()
            plug.load(self.home, self.environment(sums(), None))

    def test_the_judge_travels_to_the_gpu(self):
        import zipfile
        plug.load(self.home, self.environment(sums()))
        colab.run(self.home, {}, bundle=self.tmp / "b.zip")
        self.assertIn("data/data/checks/sum.py", zipfile.ZipFile(self.tmp / "b.zip").namelist())


TRAINER = """
import json
def train(work, settings):
    work.mkdir(parents=True)
    (work / "weights.json").write_text(json.dumps({"plus": 100, "model": settings["model"], "held": sorted(settings["held_out"])}))
    return {"loss": 0.5}
def answer(work, prompts):
    plus = json.loads((work / "weights.json").read_text())["plus"]
    first = lambda p: int(p[-1]["content"].split()[2])
    return [str(2 * first(p) + plus) for p in prompts]
"""


class OwnTrainers(Temporary):
    """A model that is no chat model: the environment says how it is trained and how it answers."""
    def plugged(self, code: str = TRAINER) -> dict:
        folder = self.environment(sums())
        (folder / "trainer/parts").mkdir(parents=True, exist_ok=True)
        (folder / "trainer/__init__.py").write_text(code, encoding="utf-8")
        (folder / "trainer/parts/rows.txt").write_text("1", encoding="utf-8")
        return plug.load(self.home, folder)

    def trained(self) -> dict:
        out = Path(colab.run(self.home, {"trainer": "own", "model": "any/encoder"}, bundle=self.tmp / "b.zip")["out"])
        (out / "check").mkdir()
        (out / "check/done.json").write_text(json.dumps({"revision": "r", "data_sha256": "d", "sealed_sha256": "s", "gpu": "none", "versions": {}}))
        train.stage("own", self.home, out)
        return train.stage("result", self.home, out)

    def test_its_model_is_judged_on_the_same_sealed_exam(self):
        self.assertTrue(self.plugged()["trainer"])
        got = self.trained()
        self.assertEqual((got["model"], got["trained"], got["tasks"], got["arms"]), ("any/encoder", "own", 12, {"own": 1.0}))
        self.assertEqual(len(got["model_sha256"]), 64)

    def test_it_is_told_which_groups_choose_the_model(self):
        self.plugged()
        self.trained()
        run = next((self.home / "runs").iterdir())
        held = json.loads((run / "own/model/weights.json").read_text())["held"]
        dev = [json.loads(line) for line in (run / "own/own.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(held), sum(r["split"] == "dev" for r in dev))
        self.assertGreater(len(held), 0)

    def test_the_trainer_travels_and_a_changed_one_is_another_run(self):
        import zipfile
        self.plugged()
        first = colab.run(self.home, {"trainer": "own"}, bundle=self.tmp / "b.zip")["out"]
        self.assertLessEqual({"data/data/trainer/__init__.py", "data/data/trainer/parts/rows.txt"}, set(zipfile.ZipFile(self.tmp / "b.zip").namelist()))
        self.plugged(TRAINER + "# another\n")
        self.assertNotEqual(first, colab.run(self.home, {"trainer": "own"}, bundle=self.tmp / "b.zip")["out"])

    def test_a_run_without_one_says_so_before_anything_is_rented(self):
        plug.load(self.home, self.environment(sums()))
        with self.assertRaisesRegex(SystemExit, "no trainer"):
            colab.run(self.home, {"trainer": "own"})


class Decisions(unittest.TestCase):
    """What an environment may say about its decisions."""
    def test_a_second_right_answer_counts_and_nothing_else_does(self):
        check = {**env.decision_task("why", '[{"tool": "ask"}]')["check"], "also": ["[]"]}
        self.assertEqual([env.mistake(check, x) for x in ('[{"tool": "ask"}]', "[]", '[{"tool": "zoom"}]')], [None, None, "acted too early"])
        wrong = [text for _, expect, text in judge._decision({"solution": '[{"tool": "ask"}]', "check": check}, None) if expect == "refuse"]
        self.assertTrue(wrong and all(env.reward(check, x) == 0.0 for x in wrong))

    def test_an_environment_names_its_own_ways_of_not_acting(self):
        check = {**env.decision_task("x", '[{"tool": "escalate"}]')["check"], "rest": ["ask"]}
        self.assertEqual([env.mistake(check, x) for x in ('[{"tool": "claim"}]', '[{"tool": "ask"}]')], ["wrong action", "held back"])


class Attempts(Temporary):
    def test_a_refused_answer_is_explained_and_the_exam_stays_closed(self):
        good = 'grep -n "alpha beta" src/main.py | head -20'
        kept = [{**env.bash_task(good.replace('"', "", 1), good, "eof", same_words=True), "group": str(i), "split": s}
                for i, s in enumerate(("train", "sealed"))]
        kept[1] |= env.bash_task('ls "a b', 'ls "a b"', "eof", same_words=True)
        plug.load(self.home, self.environment(kept, None))
        task, exam = (factory._tasks(self.home, side)[0]["id"] for side in ("train", "sealed"))
        got = [judge.attempt(self.home, task, x) for x in (good, good[:-2], good.replace('"', "", 1))]
        self.assertEqual([g["reward"] for g in got], [1.0, 0.0, 0.0])
        self.assertIn("another command from '-'", got[1]["why"])
        self.assertIn("unexpected EOF", got[2]["why"])
        with self.assertRaisesRegex(SystemExit, "no training task"):
            judge.attempt(self.home, exam, "ls")


class Serving(Temporary):
    def test_the_local_model_gets_the_prompt_training_used(self):
        rendered = f"<|im_start|>system\n{serve.SYSTEM}<|im_end|>\n<|im_start|>user\n{serve.USER}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        got = serve.modelfile(rendered, "<|im_end|>")
        self.assertIn('TEMPLATE """<|im_start|>system\n{{ .System }}<|im_end|>\n<|im_start|>user\n{{ .Prompt }}<|im_end|>\n'
                      '<|im_start|>assistant\n<think>\n\n</think>\n\n{{ .Response }}"""', got)
        self.assertIn('PARAMETER stop "<|im_end|>"', got)
        with self.assertRaisesRegex(SystemExit, "chat template"):
            serve.modelfile(f"{serve.USER} only", "x")

    def test_the_untrained_weights_next_to_the_description_are_left_alone(self):
        for name in ("config.json", "tokenizer.json", "merges.txt", "model.safetensors", "model.safetensors.index.json", "generation_config.json"):
            (self.tmp / name).write_text("{}", encoding="utf-8")
        self.assertEqual([f.name for f in serve.described(self.tmp)], ["config.json", "merges.txt", "tokenizer.json"])

    def test_a_copy_that_lost_its_training_is_removed(self):
        plug.load(self.home, self.environment(sums()))
        exam, run = factory._tasks(self.home, "sealed"), self.home / "runs/r"
        (run / "adapter").mkdir(parents=True)
        (run / "adapter/adapter_model.safetensors").write_bytes(b"w")
        versions = {"transformers": "1", "peft": "1"}
        (run / "result.json").write_text(json.dumps({"adapter_sha256": serve.train.sha256(run / "adapter/adapter_model.safetensors"),
                                                     "trained": "sft", "model": "m", "versions": versions}), encoding="utf-8")
        write_jsonl(run / "sft/sft.jsonl", [{"task": t["id"], "split": "sealed", "reward": 1.0} for t in exam])
        ran = []
        run_ = lambda command, **_: ran.append(command[:2]) or mock.Mock(returncode=0)  # noqa: E731
        answers = {t["prompt"][1]["content"]: t["solution"] for t in exam}
        with mock.patch.object(serve.subprocess, "run", run_), mock.patch.object(serve.shutil, "which", return_value="x"), \
                mock.patch.object(serve, "converter", return_value=Path("c.py")):
            with mock.patch.object(factory, "ask", lambda url, model, prompt, *_: answers[prompt[1]["content"]]):
                self.assertEqual(serve.install(run, "good")["exam_again"], {"tasks": 12, "on_the_gpu": 1.0, "here": 1.0})
            self.assertNotIn(["ollama", "rm"], ran)
            with mock.patch.object(factory, "ask", lambda *_: "7"), self.assertRaisesRegex(SystemExit, "scores 0% where the trained model scored 100%"):
                serve.install(run, "bad")
        self.assertEqual(ran[-1], ["ollama", "rm"])

    def test_an_adapter_that_was_not_scored_is_not_served(self):
        run = self.tmp / "run"
        (run / "adapter").mkdir(parents=True)
        (run / "adapter/adapter_model.safetensors").write_bytes(b"other")
        (run / "result.json").write_text(json.dumps({"adapter_sha256": "0" * 64}), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "not the one this run was scored with"):
            serve.install(run, "x")


class Names(unittest.TestCase):
    def paid(self, reply: str, reference: str = "lost_card", taken: tuple = ("Card delivery",)) -> float:
        return env.reward({"kind": "name", "reference": reference, "taken": list(taken)}, reply)

    def test_half_the_words_in_any_style_are_enough(self):
        self.assertEqual([self.paid(x) for x in ("Lost cards", "LostCard", "**lost card**", "card lost or stolen")], [1.0] * 4)

    def test_a_taken_name_a_sentence_and_an_unrelated_name_are_not_paid(self):
        self.assertEqual([self.paid(x) for x in ("Card delivery", "Refund", "", "these records are all about a lost card or so")], [0.0] * 4)


class Labeller(BaseHTTPRequestHandler):
    """Names a group after its first word and sorts by the category word in the text; unsure about `maybe`."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        system, user = (m["content"] for m in body["messages"])
        if system.startswith(env.SORT_PROMPT):
            names = re.findall(r"^- (.+)$", system, re.M)
            said = next((n for n in names if n.lower() in user.lower()), env.NONE)
        else:
            said = user.split()[1].title()
        logprob = -3.0 if "maybe" in user else -0.01
        payload = json.dumps({"choices": [{"message": {"content": said}, "logprobs": {"content": [{"token": said, "logprob": logprob}]}}]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_):
        pass


@unittest.skipUnless(HAS_SKLEARN, "needs scikit-learn")
class ModelLabels(Temporary):
    def setUp(self):
        super().setUp()
        server = ThreadingHTTPServer(("127.0.0.1", 0), Labeller)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}/v1"
        words = {"Refund": "alpha bravo carbon delta ember fjord gamma harbor indigo juniper".split(),
                 "Delivery": "kettle lemon marble nickel orchid pepper quartz ribbon saddle timber".split()}
        rows = [{"text": f"{kind} {a} {b} {'maybe' if a == own[-1] else ''}"} for kind, own in words.items() for a in own for b in own]
        rows += [{"text": f"lantern {a}"} for a in words["Refund"]]  # belongs to neither
        write_jsonl(self.tmp / "r.jsonl", rows)
        factory.save(self.home, mine.records(self.tmp / "r.jsonl", "text"))

    def answers(self, rows: list[dict]):
        with open(self.tmp / "a.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, ["id", "label", "by", "confidence"])
            w.writeheader()
            w.writerows(rows)
        return factory.answer(self.home, self.tmp / "a.csv")

    def test_from_no_labels_to_a_dataset_with_an_exam_only_a_person_can_fill(self):
        cases = factory.load(self.home)[1]
        kind = lambda c: c["text"].split()[0]  # noqa: E731
        got = curate.label(self.home, "m", self.url, ["Refund", "Delivery"])
        train_side = [c for c in cases if c["split"] == "train"]
        clear = [c for c in train_side if kind(c) != "lantern" and "maybe" not in c["text"]]
        self.assertEqual((got["labelled"], got["unsure"], got["agreement"]), (len(clear), len(train_side) - len(clear), None))

        # What the model left open is what a person is asked first.
        factory.queue(self.home, 5, self.home / "q.csv")
        with open(self.home / "q.csv", encoding="utf-8", newline="") as fh:
            asked = [r for r in csv.DictReader(fh) if r["split"] == "train"]
        self.assertTrue(all("maybe" in r["text"] or r["text"].startswith("lantern") for r in asked))

        exam = [c for c in cases if c["split"] == "sealed" and kind(c) != "lantern"]
        self.answers([{"id": c["id"], "label": kind(c)} for c in exam])
        built = factory.build(self.home)
        self.assertEqual((built["model"], built["tasks"]), (len(clear), {"train": 0, "sealed": len(exam)}))
        rows = factory._read(self.home / "data/sft.jsonl")
        self.assertEqual({(r["meta"]["origin"], r["meta"]["evidence"]) for r in rows}, {("model", "a model's label")})

    def test_a_persons_label_wins_and_measures_the_model(self):
        first, second = [c for c in factory.load(self.home)[1] if c["split"] == "train" and c["text"].startswith("Refund") and "maybe" not in c["text"]][:2]
        self.answers([{"id": first["id"], "label": "Delivery"}, {"id": second["id"], "label": "Refund"}])
        got = curate.label(self.home, "m", self.url, ["Refund", "Delivery"])
        self.assertEqual(got["agreement"], {"checked": 2, "right": 1})
        factory.build(self.home)
        said = {r["prompt"][1]["content"]: r["solution"] for r in factory._tasks(self.home, "train")}
        self.assertEqual(said, {first["text"]: "Delivery", second["text"]: "Refund"})

    def test_a_label_by_an_agent_is_not_a_persons_and_never_reaches_the_exam(self):
        cases = factory.load(self.home)[1]
        train_side, sealed = (next(c for c in cases if c["split"] == s) for s in ("train", "sealed"))
        self.answers([{"id": train_side["id"], "label": "Refund", "by": "an agent"}])
        self.assertEqual((factory.decisions(self.home, cases)[1], len(factory.guesses(self.home))), ({}, 1))
        with self.assertRaisesRegex(SystemExit, "only a person labels the exam"):
            self.answers([{"id": sealed["id"], "label": "Refund", "by": "an agent"}])

    def test_a_model_on_localhost_is_reached_over_ipv4(self):
        asked = []

        def urlopen(request, timeout):
            asked.append(request.full_url)
            raise OSError
        with mock.patch.object(factory.urllib.request, "urlopen", urlopen):
            for url in ("http://localhost:1/v1", "https://localhost.example.com/v1"):
                with self.assertRaises(OSError):
                    factory.ask(url, "m", [], 0.0, 0, False)
        self.assertEqual(asked, ["http://127.0.0.1:1/v1/chat/completions", "https://localhost.example.com/v1/chat/completions"])

    def test_labelling_again_asks_only_about_what_is_new(self):
        curate.label(self.home, "m", self.url, ["Refund", "Delivery"])
        again = curate.label(self.home, "m", self.url, ["Refund", "Delivery"])
        self.assertEqual((again["labelled"], again["unsure"]), (0, 0))

    def test_groups_get_names_and_a_fitting_name_is_reused(self):
        got = curate.names(self.home, "m", self.url)
        self.assertEqual(set(got["names"]) & {"Refund", "Delivery"}, {"Refund", "Delivery"})
        self.assertEqual(len(got["names"]), len(set(got["names"])))
        self.assertGreaterEqual(curate.label(self.home, "m", self.url)["labelled"], 100)

    def test_a_sealed_label_is_not_shown_by_a_search(self):
        write_jsonl(self.tmp / "l.jsonl", [{"text": f"note {w} {i}", "kind": "SECRET"} for i, w in enumerate("abcdefghij" * 3)])
        factory.save(self.home, mine.records(self.tmp / "l.jsonl", "text", "kind"))
        split = {c["id"]: c["split"] for c in factory.load(self.home)[1]}
        got = factory.search(self.home, "note", 30)
        self.assertEqual({split[r["id"]] for r in got}, {"train", "sealed"})
        self.assertEqual({split[r["id"]] for r in got if "label" in r}, {"train"})


class Hub(unittest.TestCase):
    def test_large_sets_are_sampled_evenly_and_classes_get_their_names(self):
        def answer(url, tries=9):
            if "/splits" in url:
                return {"splits": [{"config": "c", "split": "train"}, {"config": "c", "split": "test"}]}
            offset = int(re.search(r"offset=(\d+)", url)[1])
            classes = {"_type": "ClassLabel", "names": ["no", "yes"]}
            return {"num_rows_total": 1000, "features": [{"name": "y", "type": classes}, {"name": "many", "type": {"_type": "List", "feature": classes}}],
                    "rows": [{"row": {"text": str(offset + i), "y": i % 2, "many": [1, 0]}} for i in range(100)]}
        with mock.patch.object(hub, "get", answer):
            got = hub.rows("hf:a/b:test", 300)
            self.assertEqual([r["text"] for r in got[::100]], ["0", "300", "600"])
            self.assertEqual(({r["y"] for r in got}, got[0]["many"]), ({"no", "yes"}, ["yes", "no"]))
            with self.assertRaisesRegex(SystemExit, "a/b has c:test, c:train"):
                hub.rows("hf:a/b:validation")


if __name__ == "__main__":
    unittest.main()
