"""Action logs: what a person let stand or took back becomes a review queue, then tasks."""

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures import write_jsonl  # noqa: E402
from harvest import actions, env, factory, judge, train  # noqa: E402

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
STEPS = [{"tool": "outline", "args": {"kind": "tanker"}}]


class Decisions(unittest.TestCase):
    def wrong(self, right, said):
        return env.mistake(env.decision_task("x", actions.text_of(right))["check"], actions.text_of(said))

    def test_each_kind_of_wrong_has_its_name(self):
        self.assertEqual([self.wrong("zoom_in", x) for x in ("Zoom_in.", "zoom_out", "wait")], [None, "wrong action", "held back"])
        self.assertEqual([self.wrong("wait", x) for x in ("wait", "zoom_in", "ask")], [None, "acted too early", "wrong way to hold"])
        self.assertEqual([self.wrong(STEPS, x) for x in (STEPS, STEPS * 2, [], [{"tool": "ask", "args": {}}])],
                         [None, "wrong action", "held back", "held back"])

    def test_json_is_compared_by_what_it_says(self):
        self.assertIsNone(self.wrong(STEPS, '```json\n[ {"args": {"kind":"tanker"}, "tool":"outline"} ]\n```'))
        self.assertEqual(self.wrong(STEPS, "outline the tankers"), "wrong action")

    def test_the_report_counts_mistakes_and_their_cost(self):
        tasks = [{"id": str(i), "origin": "confirmed", **env.decision_task("x", right, cost={"wrong action": 10})} for i, right in enumerate(("a", "a", "wait"))]
        rows = train.score(tasks, ["a", "b", "b"], "sealed")
        self.assertEqual([(r["reward"], r["mistake"], r["cost"]) for r in rows], [(1.0, None, 0), (0.0, "wrong action", 10), (0.0, "acted too early", 2)])


@unittest.skipUnless(HAS_SKLEARN, "needs scikit-learn")
class Logs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp, self.home = Path(tmp.name), Path(tmp.name) / "home"
        self.rows = []
        for day in range(1, 11):
            for n in range(12):
                seen = f"day {day} number {n} zoom to the harbour" if n % 2 else f"day {day} number {n} outline the tankers"
                row = {"seen": seen, "did": "zoom_in" if n % 2 else STEPS, "result": "kept", "group": f"session {day}", "step": n,
                       "episode": f"{day}/{n}", "time": f"2026-12-{day:02d}T10:{n:02d}:00Z"}
                if n == 1:
                    row |= {"result": "corrected", "instead": "goto harbour"}
                if n == 3:
                    row["result"] = "undone"
                if n == 5:
                    row |= {"result": "refused", "instead": "a way around"}
                self.rows.append(row)

    def load(self) -> dict:
        write_jsonl(self.tmp / "log.jsonl", self.rows)
        return actions.load(self.home, [self.tmp / "log.jsonl"])

    def queue(self) -> list[dict]:
        factory.queue(self.home, 24, self.home / "q.csv")
        with open(self.home / "q.csv", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))

    def answer(self, rows: list[dict]) -> None:
        with open(self.home / "a.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        factory.answer(self.home, self.home / "a.csv")

    def test_a_person_is_asked_first_about_what_was_taken_back(self):
        got = self.load()
        self.assertEqual((got["cases"], got["results"]), ({"train": 96, "sealed": 24}, {"kept": 90, "corrected": 10, "undone": 10, "refused": 10}))
        asked = [r for r in self.queue() if r["split"] == "train"]
        self.assertEqual({r["result"] for r in asked[:16]}, {"undone", "refused"})
        self.assertEqual({(r["result"], r["instead"]) for r in asked[16:]}, {("corrected", "goto harbour")})
        self.assertNotIn("a way around", (self.home / "decisions.jsonl").read_text(encoding="utf-8"))

    def test_only_a_persons_answer_scores_a_model(self):
        self.load()
        exam = [r for r in self.queue() if r["split"] == "sealed"]
        self.assertTrue(exam)
        self.answer([{"id": r["id"], "label": r["did"]} for r in exam])
        built = factory.build(self.home)
        self.assertEqual(built["tasks"], {"train": 0, "sealed": len(exam)})
        self.assertEqual({k: built[k] for k in ("kept", "corrected", "confirmed")}, {"kept": 72, "corrected": 8, "confirmed": len(exam)})
        rows = factory._read(self.home / "data/sft.jsonl")
        self.assertEqual({(r["meta"]["origin"], r["meta"]["evidence"]) for r in rows},
                         {("kept", "nobody took it back"), ("corrected", "done instead of what was taken back")})
        self.assertTrue(judge.audit(self.home)["ok"])

    def test_the_newest_sessions_are_the_exam_and_nothing_is_said_about_them(self):
        self.load()
        cases = factory.load(self.home)[1]
        self.assertEqual({c["group"] for c in cases if c["split"] == "sealed"}, {"session 9", "session 10"})
        told = {r["case"] for r in factory._read(self.home / "decisions.jsonl")}
        self.assertFalse(told & {c["id"] for c in cases if c["split"] == "sealed"})

    def test_a_longer_log_keeps_what_a_person_said(self):
        self.load()
        first = next(r for r in self.queue() if r["split"] == "train")
        self.answer([{"id": first["id"], "label": "wait"}])
        self.rows += [{"seen": "one more", "did": "zoom_in", "result": "kept", "group": "session 11", "time": "2026-12-11T10:00:00Z"}]
        self.load()
        factory.build(self.home)
        self.assertEqual([(t["prompt"][1]["content"], t["solution"]) for t in factory._tasks(self.home, "train")], [(first["text"], "wait")])

    def test_a_row_without_a_result_is_named_by_its_line(self):
        self.rows[4].pop("result")
        with self.assertRaisesRegex(SystemExit, "log.jsonl line 5"):
            self.load()


if __name__ == "__main__":
    unittest.main()
