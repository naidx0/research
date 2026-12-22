import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures import (  # noqa: E402
    SECRETS, claude_rows, codex_rows, home_with_sessions, omp_rows, write_jsonl,
)
from harvest import atif, corpus, rl, sft, signals  # noqa: E402
from harvest.cli import main  # noqa: E402
from harvest.redact import Redactor  # noqa: E402
from harvest.sources import discover  # noqa: E402


def run_cli(*argv: str) -> tuple[int, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


class Adapters(Base):
    def test_claude_code_merges_blocks_attaches_results_and_keeps_cwd(self):
        path = write_jsonl(self.tmp / "s.jsonl", claude_rows("s1", "/work/proj"))
        data, rows = atif.convert(path, "claude-code")
        sources = [s["source"] for s in data["steps"]]
        self.assertEqual(sources, ["user", "agent", "agent", "agent", "agent"])  # isMeta row skipped
        first = data["steps"][1]
        self.assertEqual(first["reasoning_content"], "Run the tests first.")
        self.assertEqual(first["message"], "Running tests.")
        self.assertEqual(first["observation"]["results"][0]["extra"], {"is_error": True})
        self.assertEqual(first["metrics"]["prompt_tokens"], 115)
        self.assertEqual(data["extra"]["cwd"], "/work/proj")
        self.assertEqual(data["steps"][0]["message"], "Fix the failing test, café ✓")
        self.assertEqual(len(rows.sha256), 64)

    def test_claude_code_subagent_is_its_own_trajectory_linked_to_parent(self):
        main_rows = claude_rows("s1", "/w") + claude_rows("s1", "/w", sidechain=True, agent_id="a9", first_call="t_side")
        main_file = write_jsonl(self.tmp / "s1.jsonl", main_rows)
        sub_file = write_jsonl(self.tmp / "s1/subagents/agent-a9.jsonl",
                               claude_rows("s1", "/w", sidechain=True, agent_id="a9", first_call="t_side"))
        parent, _ = atif.convert(main_file, "claude-code")
        child, _ = atif.convert(sub_file, "claude-code", subagent=True)
        parent_calls = {c["tool_call_id"] for s in parent["steps"] for c in s.get("tool_calls", ())}
        self.assertNotIn("t_side", parent_calls)
        self.assertEqual(child["session_id"], "s1__agent-a9")
        self.assertEqual(child["extra"]["parent_session"], "s1")

    def test_codex_unwraps_exit_code_and_token_counts(self):
        data, _ = atif.convert(write_jsonl(self.tmp / "c.jsonl", codex_rows("c1", "/w")), "codex")
        agent = [s for s in data["steps"] if s["source"] == "agent"][0]
        result = agent["observation"]["results"][0]
        self.assertEqual(result["content"], "conflict")
        self.assertEqual(result["extra"], {"is_error": True})
        self.assertEqual(agent["metrics"]["prompt_tokens"], 50)
        self.assertEqual(agent["reasoning_content"], "Check the schema.")
        self.assertEqual(data["extra"]["git_branch"], "dev")

    def test_omp_counts_cache_writes_and_cost_and_reads_system_prompt(self):
        data, _ = atif.convert(write_jsonl(self.tmp / "o.jsonl", omp_rows("o1", "/w")), "omp")
        self.assertEqual(data["steps"][0], {"step_id": 1, "source": "system", "message": "You are omp.\n\nBe terse."})
        agent = data["steps"][2]
        self.assertEqual(agent["metrics"]["prompt_tokens"], 103)
        self.assertEqual(data["final_metrics"]["total_cost_usd"], 0.25)
        self.assertEqual(data["agent"]["name"], "omp")

    def test_unparsable_lines_are_counted_not_fatal(self):
        path = write_jsonl(self.tmp / "o.jsonl", omp_rows("o1", "/w"))
        with open(path, "ab") as fh:
            fh.write(b"{broken\n\xff\xfe\n")
        data, _ = atif.convert(path, "omp")
        self.assertEqual(data["extra"]["unparsed_lines"], 2)


class Redaction(Base):
    def test_every_planted_secret_is_removed_from_nested_values(self):
        tree = {"a": [f"key {SECRETS[0]}", {"cmd": f"git push https://x:{SECRETS[4]}@github.com/r"}],
                "b": f"export GH={SECRETS[1]}; AWS {SECRETS[2]}; {SECRETS[3]}; DB_PASSWORD='{SECRETS[5]}'"}
        r = Redactor()
        text = json.dumps(r.tree(tree))
        for secret in SECRETS:
            self.assertNotIn(secret, text)
        self.assertEqual(set(r.counts), {"anthropic_key", "url_password", "github_token", "aws_key_id",
                                         "hf_token", "assigned_secret"})

    def test_ordinary_text_is_left_alone(self):
        benign = [
            "max_tokens: 32000",
            "total_prompt_tokens=123456789",
            "the token budget is spent on task-runner-sk-abc",
            "commit 3f2a9c1e4b5d6a7f8e9d0c1b2a3f4e5d6c7b8a9f",
            "GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}",
            "password = $DB_PASSWORD_FROM_ENV",
            "https://github.com/naidx0/research",
            "C:\\Users\\max\\proj and max@example.com",
            # Shapes that the first real export redacted by mistake:
            "max_output_tokens:1200})\\n",
            "token = randomHex(32);\r\n",
            "token = self.tokens.fetch_add(1, Ordering::SeqCst)",
            '{"iss":"https://accounts.google.com","aud":"1234@x.com"}',
        ]
        r = Redactor()
        self.assertEqual([r.text(s) for s in benign], benign)
        self.assertEqual(sum(r.counts.values()), 0)

    def test_anonymize_replaces_user_path_segment_and_email(self):
        r = Redactor(anonymize=True, names=["max"])
        self.assertEqual(r.text("C:\\Users\\max\\proj /Users/max/x /home/maxine mail max@example.com"),
                         "C:\\Users\\user\\proj /Users/user/x /home/maxine mail [REDACTED:email]")


class Signals(Base):
    def test_fail_edit_pass_counts_one_repair_and_ends_on_passing_check(self):
        data, _ = atif.convert(write_jsonl(self.tmp / "s.jsonl", claude_rows("s", "/w")), "claude-code")
        s = signals.compute(data)
        self.assertEqual((s["checks"], s["check_failures"], s["fail_then_pass"]), (2, 1, 1))
        self.assertIs(s["last_check_passed"], True)
        self.assertEqual(s["risks"], {})

    def test_pass_without_edit_between_is_not_a_repair(self):
        rows = [r for r in claude_rows("s", "/w") if "toolu_1e" not in json.dumps(r)]
        data, _ = atif.convert(write_jsonl(self.tmp / "s.jsonl", rows), "claude-code")
        self.assertEqual(signals.compute(data)["fail_then_pass"], 0)

    def test_reworded_reruns_of_one_check_still_pair(self):
        rows = claude_rows("s", "/w")
        rows[3]["message"]["content"][1]["input"]["command"] = "cd /w && pytest -q 2>&1 | tail -n 20"
        data, _ = atif.convert(write_jsonl(self.tmp / "s.jsonl", rows), "claude-code")
        self.assertEqual(signals.compute(data)["fail_then_pass"], 1)

    def test_writing_the_reward_file_is_verifier_touch_but_grepping_for_tests_is_not(self):
        risks = []
        for command in ('echo 1 > /logs/verifier/reward.txt', 'cat /tests/test.sh', 'grep -rn x src | grep -v "/tests/"'):
            rows = claude_rows("s", "/w")
            rows[3]["message"]["content"][1]["input"]["command"] = command
            data, _ = atif.convert(write_jsonl(self.tmp / "s.jsonl", rows), "claude-code")
            risks.append(signals.compute(data)["risks"].get("verifier_touch", 0))
        self.assertEqual(risks, [1, 1, 0])

    def test_cherry_pick_is_history_copy(self):
        data, _ = atif.convert(write_jsonl(self.tmp / "c.jsonl", codex_rows("c", "/w")), "codex")
        s = signals.compute(data, evidence=True)
        self.assertEqual(s["risks"], {"history_copy": 1})
        self.assertIn("cherry-pick abc1234", s["risk_evidence"]["history_copy"][0]["command"])


class Export(Base):
    def test_export_is_incremental_and_writes_no_secret(self):
        home = home_with_sessions(self.tmp)
        out = self.tmp / "corpus"
        found = discover(home)
        self.assertEqual(sorted(s.harness for s in found), ["claude-code", "claude-code", "codex", "omp"])
        first = corpus.export(out, found, jobs=1, log=lambda m: None)
        self.assertEqual((first["exported"], first["trajectories"], first["errors"]), (4, 4, []))
        written = "".join(p.read_text(encoding="utf-8") for p in out.rglob("*.json*"))
        for secret in SECRETS:
            self.assertNotIn(secret, written)
        self.assertIn("café ✓", written)

        again = corpus.export(out, discover(home), jobs=1, log=lambda m: None)
        self.assertEqual((again["exported"], again["unchanged"]), (0, 4))

        changed = home / ".omp/agent/sessions/-work/s-omp.jsonl"
        write_jsonl(changed, omp_rows("s-omp", "/w") + omp_rows("s-omp", "/w")[2:4])
        os.utime(changed, ns=(1, 1))
        third = corpus.export(out, discover(home), jobs=1, log=lambda m: None)
        self.assertEqual(third["exported"], 1)

    def test_parallel_export_matches_serial(self):
        home = home_with_sessions(self.tmp)
        serial = corpus.export(self.tmp / "a", discover(home), jobs=1, log=lambda m: None)
        parallel = corpus.export(self.tmp / "b", discover(home), jobs=2, log=lambda m: None)
        strip = lambda d: [{k: v for k, v in r.items() if k != "atif"} for r in corpus.load_index(d).values()]  # noqa: E731
        self.assertEqual(strip(self.tmp / "a"), strip(self.tmp / "b"))
        self.assertEqual(serial["trajectories"], parallel["trajectories"])


class SFT(Base):
    def build(self, rows_by_file: dict[str, list[dict]], **opts) -> tuple[dict, dict[str, list[dict]]]:
        src = self.tmp / "src"
        for name, rows in rows_by_file.items():
            write_jsonl(src / name, rows)
        out = self.tmp / "corpus"
        corpus.export(out, discover(None, [("claude-code", src)]), jobs=1, log=lambda m: None)
        summary = sft.build(out, corpus.select(corpus.load_index(out)), self.tmp / "sft", sft.Options(**opts))
        data = {
            split: [json.loads(line) for line in (self.tmp / "sft" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
            for split in ("train", "eval")
        }
        return summary, data

    def test_messages_pair_every_call_with_its_answer(self):
        _, data = self.build({"a.jsonl": claude_rows("a", "/w")}, eval_frac=0)
        (record,) = data["train"]
        messages = record["messages"]
        open_calls = set()
        for m in messages:
            if m["role"] == "assistant":
                self.assertFalse(open_calls)
                open_calls = {c["id"] for c in m.get("tool_calls", ())}
                for c in m.get("tool_calls", ()):
                    json.loads(c["function"]["arguments"])
            elif m["role"] == "tool":
                open_calls.remove(m["tool_call_id"])
        self.assertEqual(messages[-1], {"role": "assistant", "content": "Fixed."})  # its unanswered Read call dropped
        self.assertEqual({t["function"]["name"] for t in record["tools"]}, {"Bash", "Edit"})
        self.assertEqual(record["tools"][0]["function"]["parameters"]["properties"]["command"], {"type": "string"})

    def test_newest_session_goes_to_eval_with_its_subagent_and_copies_are_dropped(self):
        summary, data = self.build(
            {
                "old.jsonl": claude_rows("old", "/w", day="2026-11-01", first_call="t_old"),
                "new.jsonl": claude_rows("new", "/w", day="2026-12-20", first_call="t_new"),
                "new/subagents/agent-z.jsonl": claude_rows("new", "/w", day="2026-12-20", sidechain=True,
                                                           agent_id="z", first_call="t_sub"),
                "resumed-copy.jsonl": claude_rows("copy", "/w", day="2026-11-01", first_call="t_old")[:7],
            },
            eval_frac=0.5,
        )
        self.assertEqual(summary["dropped"], {"duplicate": 1})
        self.assertEqual({r["meta"]["session_id"] for r in data["train"]}, {"old"})
        self.assertEqual({r["meta"]["session_id"] for r in data["eval"]}, {"new", "new__agent-z"})

    def test_risky_and_failed_sessions_are_filtered(self):
        rows = claude_rows("r", "/w", day="2026-12-05", first_call="t_r", command_ok=False)
        rows[3]["message"]["content"][1]["input"]["command"] = "git commit --no-verify -m x"
        summary, data = self.build(
            {"risky.jsonl": rows, "failed.jsonl": claude_rows("f", "/w", first_call="t_f", command_ok=False)},
            require_success=True,
        )
        self.assertEqual(summary["dropped"], {"risk": 1, "no_success_signal": 1})
        self.assertEqual(data, {"train": [], "eval": []})

    def test_long_sessions_split_at_user_turns_and_end_on_assistant(self):
        rows = claude_rows("l", "/w", first_call="t1") + claude_rows("l", "/w", first_call="t2")
        _, data = self.build({"l.jsonl": rows}, eval_frac=0, max_chars=1500)
        windows = data["train"]
        self.assertGreater(len(windows), 1)
        for w in windows:
            self.assertEqual(w["messages"][0]["role"], "user")
            self.assertEqual(w["messages"][-1]["role"], "assistant")
        self.assertEqual([w["meta"]["window"] for w in windows], list(range(len(windows))))


class RL(Base):
    def test_rlenv_stages_only_replayable_repair_candidates(self):
        home = home_with_sessions(self.tmp)
        out = self.tmp / "corpus"
        corpus.export(out, discover(home), jobs=1, log=lambda m: None)
        summary = rl.prepare_trajectory_env(out, corpus.select(corpus.load_index(out)), self.tmp / "env", ["repair"])
        self.assertEqual(summary["trajectories"], 2)  # the Claude session and its subagent
        self.assertEqual(summary["skipped"], {"windows_paths": 1, "no_repair_candidate": 1})
        config = (self.tmp / "env/trajectory-to-env.yaml").read_text(encoding="utf-8")
        self.assertIn("format: atif", config)
        self.assertEqual(len(list((self.tmp / "env/trajectories").glob("*.json"))), 2)

    def test_repos_merges_checkouts_of_one_remote(self):
        import subprocess
        rows = []
        for i, name in enumerate(("main", "worktree", "other")):
            repo = self.tmp / name
            (repo / "src").mkdir(parents=True)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            remote = "https://github.com/me/other.git" if name == "other" else "git@github.com:me/proj.git"
            subprocess.run(["git", "-C", str(repo), "remote", "add", "origin", remote], check=True)
            rows += [{"cwd": str(repo / "src"), "started_at": f"2026-12-0{i + 1}"}] * (3 - i)
        found = rl.repos(rows)
        self.assertEqual([(e["sessions"], len(e["checkouts"])) for e in found], [(5, 2), (1, 1)])
        self.assertIn("--repo me/proj ", found[0]["generate"])

    def test_audit_separates_copied_fix_from_clean_rollout(self):
        clean, _ = atif.convert(write_jsonl(self.tmp / "a.jsonl", claude_rows("a", "/w")), "claude-code")
        copied, _ = atif.convert(write_jsonl(self.tmp / "b.jsonl", codex_rows("b", "/w")), "codex")
        trials = self.tmp / "trials"
        for name, data in (("clean", clean), ("copied", copied)):
            (trials / name / "agent").mkdir(parents=True)
            (trials / name / "agent/trajectory.json").write_text(json.dumps(data), encoding="utf-8")
        (trials / "clean/result.json").write_text('{"reward": 1}', encoding="utf-8")  # not a trajectory
        verdicts = {Path(v["path"]).parent.parent.name: v["verdict"] for v in rl.audit([trials])}
        self.assertEqual(verdicts, {"clean": "clean", "copied": "suspect"})


class CLI(Base):
    def test_end_to_end(self):
        home = home_with_sessions(self.tmp)
        c = str(self.tmp / "corpus")
        code, out = run_cli("--corpus", c, "export", "--home", str(home), "--jobs", "1")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["trajectories"], 4)
        code, out = run_cli("--corpus", c, "stats", "--json")
        stats = json.loads(out)
        self.assertEqual({h["harness"]: h["sessions"] for h in stats["by_harness"]}, {"claude-code": 1, "codex": 1, "omp": 1})
        self.assertEqual(stats["training_yield"]["repair_candidates"], 2)
        code, out = run_cli("--corpus", c, "sft", "--out", str(self.tmp / "sft"), "--harness", "claude-code,omp")
        self.assertEqual(sum(json.loads(out)["examples"].values()), 3)
        code, out = run_cli("--corpus", c, "audit")
        self.assertEqual(code, 1)  # the Codex session cherry-picked


if __name__ == "__main__":
    unittest.main()
