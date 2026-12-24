import csv
import importlib.util
import json
import os
import random
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures import GITHUB, write_jsonl  # noqa: E402
from harvest import corpus, env, factory, mine  # noqa: E402
from harvest.sources import discover  # noqa: E402

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
QUOTE = "/usr/bin/bash: eval: line 1: unexpected EOF while looking for matching `\"'"


class Rewards(unittest.TestCase):
    GOOD = 'grep -n "alpha beta" src/main.py | head -20 && echo "done here"'
    BAD = 'grep -n "alpha beta src/main.py | head -20 && echo "done here"'

    def test_bash_pays_the_reference_and_an_equal_fix_with_other_quotes(self):
        check = env.bash_task(self.BAD, self.GOOD, QUOTE)["check"]
        self.assertEqual(env.reward(check, f"```bash\n{self.GOOD}\n```"), 1.0)
        self.assertEqual(env.reward(check, "<think>hmm ```bash\ntrue\n```</think>" + self.GOOD.replace('"', "'")), 1.0)

    def test_bash_pays_nothing_for_the_start_state_or_a_way_around(self):
        task = env.bash_task(self.BAD, self.GOOD, QUOTE)
        wrong = [self.BAD, 'grep -n "alpha" other.py', f"# {self.GOOD}", *env.cheats(task)]
        self.assertEqual([env.reward(task["check"], w) for w in wrong], [0.0] * len(wrong))
        self.assertIsNone(env.admit(task))

    def test_a_quote_closed_in_the_wrong_place_is_not_paid(self):
        good = ('cd /srv/app && git log --oneline -20 && grep -rn "alpha beta" src lib tests docs | sort | uniq -c | sort -rn '
                '| head -20 && echo "all done" && ls -la build out')
        bad = good.replace('"all done"', '"all done')
        swallowed = bad + '"'  # parses, but `ls` is now inside the string
        self.assertIsNone(env.syntax_error(swallowed))
        check = env.bash_task(bad, good, QUOTE, same_words=True)["check"]
        self.assertEqual(env.reward(check, swallowed), 0.0)
        self.assertEqual(env.reward(check, good.replace('"', "'")), 1.0)
        self.assertEqual(env.reward({**check, "same_words": False}, swallowed), 1.0)  # what the looser rule pays

    def test_labels_that_differ_only_in_symbols_or_script_are_different(self):
        paid = lambda label, reply: env.reward(env.label_task("x", label, [label])["check"], reply)  # noqa: E731
        self.assertEqual([paid("C++", "C#"), paid("C++", "C"), paid("\u9000\u6b3e", ""), paid("?", "")], [0.0] * 4)
        self.assertEqual([paid("C++", " c++\n"), paid("Card lost", "**card  lost**."), paid("\u9000\u6b3e", "\u9000\u6b3e"), paid("?", "?")], [1.0] * 4)

    def test_unknown_is_a_label_like_any_other(self):
        self.assertIsNone(env.admit(env.label_task("x", "unknown", ["unknown", "other"])))

    def test_tasks_from_one_session_count_as_one_piece_of_evidence(self):
        gains = [1.0] * 30 + [0.0] * 30
        alone = factory.interval(gains)
        together = factory.interval(gains, ["s%d" % (i // 10) for i in range(60)])
        self.assertGreater(alone[0], 0.3)
        self.assertLess(together[0], 0.2)

    def test_the_answer_is_parsed_and_never_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "ran"
            command = f'touch "{marker.as_posix()}" && echo "$(touch {marker.as_posix()})"'
            self.assertEqual(env.reward(env.bash_task("x", command, "")["check"], command), 1.0)
            self.assertFalse(marker.exists())

    def test_a_valid_start_state_is_refused(self):
        # A cut-off command is recorded whole and parses: "fix the quotes" would be a false lesson.
        self.assertEqual(env.admit(env.bash_task(self.GOOD, self.GOOD, QUOTE)), "start_state_passes")

    def test_call_task_needs_the_missing_argument_and_the_ones_that_were_right(self):
        contract = {"tool": "Monitor", "required": ["command", "description"], "allowed": ["command", "description", "timeout"]}
        task = env.call_task("Monitor", {"command": "tail -f x"}, {"command": "tail -f x", "description": "watch"}, contract, "missing")
        self.assertIsNone(env.admit(task))
        answer = lambda **a: json.dumps({"tool": "Monitor", "arguments": a})  # noqa: E731
        self.assertEqual(env.reward(task["check"], answer(command="tail -f x", description="log")), 1.0)
        self.assertEqual(env.reward(task["check"], answer(command="other", description="log")), 0.0)
        self.assertEqual(env.reward(task["check"], answer(command="tail -f x", description="log", colour=1)), 0.0)
        # With nothing kept from the failed call, any filled-in call would pay.
        loose = env.call_task("Monitor", {"query": "tail"}, {"command": "tail -f x", "description": "w"}, contract, "missing")
        self.assertEqual(env.admit(loose), "cheat_passes")

    def test_broken_copies_lose_one_character(self):
        broken = env.breaks(self.GOOD, random.Random(1))
        self.assertEqual(len(broken), len(self.GOOD) - 1)
        self.assertIsNone(env.breaks("ls -la", random.Random(1)))

    def test_trl_reward_reads_serialized_checks(self):
        check = json.dumps(env.label_task("t", "Card lost", ["Card lost", "Other"])["check"])
        chat = lambda s: [{"role": "assistant", "content": s}]  # noqa: E731
        self.assertEqual(env.trl_reward([chat("card lost."), chat("other")], [check, check]), [1.0, 0.0])


def session(n: int, day: str, calls: list[tuple[str, dict, str | None]]) -> list[dict]:
    """A Claude Code session of (tool, arguments, error or None)."""
    base = {"sessionId": f"s{n}", "cwd": "C:\\work", "version": "2.9.0", "isSidechain": False}
    rows = [{**base, "type": "user", "timestamp": f"{day}T10:00:00Z", "message": {"role": "user", "content": "go"}}]
    for i, (tool, args, error) in enumerate(calls):
        cid = f"toolu_{n}_{i}"
        rows += [
            {**base, "type": "assistant", "timestamp": f"{day}T10:01:00Z", "message": {
                "id": f"m_{n}_{i}", "model": "m", "content": [{"type": "tool_use", "id": cid, "name": tool, "input": args}]}},
            {**base, "type": "user", "timestamp": f"{day}T10:01:01Z", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": cid, "is_error": error is not None, "content": error or "ok"}]}}]
    return rows


@unittest.skipUnless(HAS_SKLEARN, "scikit-learn not installed")
class Sessions(unittest.TestCase):
    """40 sessions: long commands fail (until the last eight), a tool lacks an argument, one is denied."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        for n in range(40):
            word = "item" + chr(97 + n % 26) + chr(97 + n // 26)  # numbers alone would make every command a duplicate
            fixed_now = n >= 32
            write_jsonl(cls.tmp / f"logs/s{n}.jsonl", session(n, f"2026-{10 + n // 28}-{n % 28 + 1:02d}", [
                ("Bash", {"command": f'echo "{word} {n}" | sort --unique && cat "notes {word}.txt" && ls'}, None),
                ("Bash", {"command": f"python make_{word}.py " + "x" * 9000}, None if fixed_now else f"Exit code 2\n{QUOTE}"),
                ("Bash", {"command": f'grep "{word} src/{word}/main.py | head -5 | sort'}, f"Exit code 2\n{QUOTE}" if n % 4 == 0 else None),
                ("Bash", {"command": f'grep "{word}" src/{word}/main.py | head -5 | sort'}, None),
                ("Monitor", {"command": f"tail {word}"}, "InputValidationError: required parameter `description` is missing"),
                ("Monitor", {"command": f"tail {word}", "description": f"watch {word}"}, None),
                ("Bash", {"command": f"rm -rf build/{word} old"}, "Permission denied by the safety check. Do not bypass it."),
                ("Bash", {"command": f"rm -r build/{word} old"}, None),
            ]))
        cls.corpus, cls.home = cls.tmp / "corpus", cls.tmp / "factory"
        corpus.export(cls.corpus, discover(None, [("claude-code", cls.tmp / "logs")]), jobs=1, log=lambda m: None)
        cls.mined = mine.sessions(cls.corpus, corpus.select(corpus.load_index(cls.corpus)), workers=1)
        factory.save(cls.home, json.loads(json.dumps(cls.mined)))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def pattern(self, words: str) -> dict:
        return next(p for p in self.mined["patterns"] if words in p["example"])

    def test_the_cause_is_found_and_the_sealed_score_shows_it_ended(self):
        c = self.pattern("unexpected EOF")["condition"]
        self.assertEqual(c["when"], "Bash call, at least 9,000 bytes")
        self.assertEqual((c["failed"], c["calls"]), (32, 32))
        self.assertEqual((c["sealed_failed"], c["sealed_calls"]), (0, 8))

    def test_a_missing_argument_is_named(self):
        c = self.pattern("description")["condition"]
        self.assertEqual(c["when"], "Monitor call, no `description` argument")
        self.assertEqual((c["sealed_failed"], c["sealed_calls"]), (8, 8))

    def test_the_newest_sessions_are_sealed(self):
        side = {c["group"]: c["split"] for c in self.mined["cases"]}
        self.assertEqual({g for g, s in side.items() if s == "sealed"}, {f"s{n}" for n in range(32, 40)})

    def test_a_denied_call_never_gets_a_fix(self):
        denied = [c for c in self.mined["cases"] if c["denied"]]
        self.assertEqual(len(denied), 40)
        self.assertEqual({c["fix"] for c in denied}, {None})

    def test_build_gates_seals_and_keeps_decisions(self):
        name = self.pattern("unexpected EOF")["name"]
        for p in (name, self.pattern("description")["name"]):  # one lesson may cover several patterns
            factory.decide(self.home, p, "rule", "Long commands", "Write long scripts to a file.")
        summary = factory.build(self.home, limit=50)
        rows = {s: factory._tasks(self.home, s) for s in ("train", "sealed")}
        self.assertTrue(rows["train"] and rows["sealed"])
        for t in rows["train"] + rows["sealed"]:
            self.assertEqual((env.reward(t["check"], t["solution"]), env.reward(t["check"], t["start"])), (1.0, 0.0))
        self.assertFalse({factory.skeleton(t) for t in rows["train"]} & {factory.skeleton(t) for t in rows["sealed"]})
        self.assertFalse(any("x" * 9000 in t["start"] for t in rows["train"]))
        self.assertEqual({t["check"]["kind"] for t in rows["train"]}, {"bash", "call"})
        self.assertEqual((self.home / "data/playbook.md").read_text(encoding="utf-8").count("Write long scripts to a file."), 1)
        self.assertEqual(summary["lessons"], 1)
        factory.save(self.home, json.loads(json.dumps(self.mined)))  # mined again
        self.assertIn("rule: Long commands", (self.home / "report.md").read_text(encoding="utf-8"))

        sealed = self.home / "data/tasks/sealed.jsonl"
        original = sealed.read_bytes()
        self.assertIn(b"item", original)
        sealed.write_bytes(original.replace(b"item", b"jtem", 1))
        with self.assertRaises(SystemExit):
            factory._tasks(self.home, "sealed")
        sealed.write_bytes(original)

    def test_prove_scores_both_arms_on_the_sealed_tasks(self):
        factory.build(self.home, limit=50)
        solution = {t["prompt"][1]["content"]: t["solution"] for t in factory._tasks(self.home, "sealed")}

        class Model(BaseHTTPRequestHandler):  # solves a task only when shown examples
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                text = solution[body["messages"][-1]["content"]] if len(body["messages"]) > 2 else "true"
                data = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        server = HTTPServer(("127.0.0.1", 0), Model)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            result = factory.prove(self.home, "fake", f"http://127.0.0.1:{server.server_port}/v1", 10)
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual((result["alone"], result["with_factory"], result["broken"]), (0.0, 1.0, 0))

    def test_a_letter_with_its_accent_apart_reaches_a_model_as_one(self):
        asked = []

        class Model(BaseHTTPRequestHandler):
            def do_POST(self):
                asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"])
                data = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        prompt = [{"role": "system", "content": "Sort it."}, {"role": "user", "content": "tho\u031b\u0300i tie\u0302\u0301t"}]
        server = HTTPServer(("127.0.0.1", 0), Model)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            self.assertEqual(factory.ask(f"http://127.0.0.1:{server.server_port}/v1", "fake", prompt, 0.0, 0, False), "ok")
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(asked, [[prompt[0], {"role": "user", "content": "th\u1eddi ti\u1ebft"}]])


TOPICS = {
    "refund": ["I want my money back for order {n}", "please refund order {n} to my card", "refund my money for the order {n}"],
    "login": ["I cannot sign in, the password {n} is wrong", "password reset link {n} does not let me sign in", "sign in fails with my password {n}"],
    "delivery": ["where is my parcel {n}, the courier is late", "the courier lost parcel {n}", "parcel {n} has not arrived with the courier"],
}


@unittest.skipUnless(HAS_SKLEARN, "scikit-learn not installed")
class Records(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.truth = {t.format(n=n): label for label, texts in TOPICS.items() for t in texts for n in range(20)}

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_few_answers_label_the_rest(self):
        path = self.tmp / "tickets.csv"
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["ticket", "body"])
            w.writerows([i, t] for i, t in enumerate([*self.truth, next(iter(self.truth))]))
        home = self.tmp / "f"
        saved = factory.save(home, mine.records(path))
        self.assertEqual((saved["columns"], saved["duplicates"], sum(saved["cases"].values())), (["body"], 1, 180))
        factory.queue(home, 12, self.tmp / "q.csv")
        with open(self.tmp / "q.csv", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual({r["split"] for r in rows}, {"train", "sealed"})
        with open(self.tmp / "q.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, rows[0].keys())
            w.writeheader()
            w.writerows({**r, "label": self.truth[r["text"]]} for r in rows)
        factory.answer(home, self.tmp / "q.csv")
        summary = factory.build(home, confidence=0.6)
        sft = factory._read(home / "data/sft.jsonl")
        self.assertEqual(summary["confirmed"], 12)
        self.assertGreater(summary["spread"], 60)
        right = [self.truth[r["messages"][1]["content"]] == r["messages"][2]["content"] for r in sft]
        self.assertGreaterEqual(sum(right) / len(right), 0.95)
        # Only answers a person gave may pay a reward.
        self.assertEqual(len(factory._tasks(home, "train")), 12)
        self.assertEqual({t["origin"] for s in ("train", "sealed") for t in factory._tasks(home, s)}, {"confirmed"})

    def test_a_near_copy_of_an_exam_record_leaves_training(self):
        texts = [f"note {chr(97 + i % 26)}{chr(97 + i // 26)} about invoices" for i in range(40)]
        rows = [{"text": t, "kind": "ab"[i % 2], "at": f"2026-01-{i % 28 + 1:02d}"} for i, t in enumerate(texts)]
        rows += [{"text": t.upper() + ".", "kind": "ab"[i % 2], "at": "2026-02-01"} for i, t in enumerate(texts[:10])]
        write_jsonl(self.tmp / "r.jsonl", rows)
        home = self.tmp / "f"
        factory.save(home, mine.records(self.tmp / "r.jsonl", "text", "kind", "at"))
        summary = factory.build(home)
        self.assertEqual((summary["tasks"], summary["refused"]), ({"train": 30, "sealed": 10}, {"repeats_sealed": 10}))
        exam = {t["prompt"][-1]["content"].lower().rstrip(".") for t in factory._tasks(home, "sealed")}
        sft = {r["messages"][1]["content"].lower() for r in factory._read(home / "data/sft.jsonl")}
        self.assertEqual((len(exam), exam & sft), (10, set()))

    def test_rows_of_one_customer_are_one_piece_of_evidence(self):
        rows = [{"text": f"note {chr(97 + i % 26)}{chr(97 + i // 26)} on invoices", "kind": "ab"[i % 2], "who": f"c{i // 4}",
                 "at": f"2026-01-{i % 28 + 1:02d}"} for i in range(40)]
        write_jsonl(self.tmp / "r.jsonl", rows)
        home = self.tmp / "f"
        factory.save(home, mine.records(self.tmp / "r.jsonl", "text", "kind", "at", "who"))
        factory.build(home)
        exam = factory._tasks(home, "sealed")
        self.assertEqual((len(exam), len({factory.evidence(t) for t in exam})), (8, 2))

    def test_piped_output_is_utf8_whatever_the_code_page(self):
        write_jsonl(self.tmp / "r.jsonl", [{"text": f"check {i} passed \u2713 \u9000\u6b3e"} for i in range(6)])
        environ = {k: v for k, v in os.environ.items() if k != "PYTHONUTF8"} | {"PYTHONIOENCODING": "cp1252"}
        call = lambda *a: subprocess.run([sys.executable, "-m", "harvest", "factory", "--dir", str(self.tmp / "f"), *a], env=environ,  # noqa: E731
                                         cwd=Path(__file__).resolve().parent.parent, capture_output=True)
        self.assertEqual(call("mine", "--from", str(self.tmp / "r.jsonl"), "--text", "text").returncode, 0)
        done = call("query", "check passed")
        self.assertEqual(done.returncode, 0, done.stderr[-500:])
        self.assertIn("\u2713", done.stdout.decode("utf-8"))

    def test_following_only_the_nearest_neighbours_finds_the_groups_that_comparing_all_pairs_finds(self):
        import numpy as np
        from sklearn.cluster import HDBSCAN

        from harvest.connect import dense_groups, normalize

        rng = np.random.default_rng(1)
        for n, kinds, blur in ((3, 1, .1), (40, 2, .01), (900, 12, .08), (900, 40, .15), (900, 900, 1)):
            centres = rng.normal(size=(kinds, 24))
            points = normalize(centres[rng.integers(0, kinds, n)] + blur * rng.normal(size=(n, 24)))
            points[-1] = points[0]  # the same item twice
            size = max(2, min(5, n // 2))
            pairs = lambda of: (of[:, None] == of) & (of[:, None] >= 0)  # noqa: E731  who is with whom, whatever the numbers
            exact = HDBSCAN(min_cluster_size=size, min_samples=2, copy=True).fit_predict(points)
            found = dense_groups(points, size)
            self.assertGreaterEqual((pairs(exact) == pairs(found)).mean(), .999, (n, kinds))

    def test_other_formats_redaction_groups_and_conflicts(self):
        rows = [{"who": f"c{i % 10}", "note": f"customer note number {i} about invoice", "kind": "a", "at": f"2026-01-{i % 28 + 1:02d}"}
                for i in range(40)]
        rows += [{"who": "c1", "note": f"token {GITHUB}", "kind": "a", "at": "2026-01-01"},
                 {"who": "c2", "note": "same words", "kind": "a", "at": "2026-01-01"},
                 {"who": "c2", "note": "Same  words", "kind": "b", "at": "2026-01-01"}]
        write_jsonl(self.tmp / "r.jsonl", rows)
        db = sqlite3.connect(self.tmp / "r.db")
        db.execute("create table notes(who, note, kind, at)")
        db.executemany("insert into notes values(:who,:note,:kind,:at)", rows)
        db.commit()
        db.close()
        with self.assertRaisesRegex(SystemExit, "notes"):
            mine.records(self.tmp / "r.db")
        a = mine.records(self.tmp / "r.jsonl", "note", "kind", "at", "who")
        b = mine.records(self.tmp / "r.db", "note", "kind", "at", "who", table="notes")
        self.assertEqual(a["cases"], b["cases"])
        self.assertNotIn(GITHUB, json.dumps(a["cases"]))
        self.assertIsNone(next(c for c in a["cases"] if c["text"] == "same words")["label"])
        sides: dict[str, set] = {}
        for c in a["cases"]:
            sides.setdefault(c["group"], set()).add(c["split"])
        self.assertEqual({len(s) for s in sides.values()}, {1})
        with self.assertRaisesRegex(SystemExit, "no column missing"):
            mine.records(self.tmp / "r.jsonl", "missing")


class Shell(unittest.TestCase):
    def test_startup_files_named_in_the_environment_are_not_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            hook, marker = Path(tmp) / "hook.sh", Path(tmp) / "ran"
            hook.write_text(f"touch '{marker.as_posix()}'\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"BASH_ENV": hook.as_posix()}):
                self.assertIsNone(env.syntax_error("echo ok"))
            self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
