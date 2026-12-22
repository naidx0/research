"""harvest: coding-agent session logs -> redacted corpus -> SFT data and RL environments."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import corpus, rl, sft, signals, stats
from .sources import HARNESSES, discover


def _harnesses(value: str | None) -> set[str] | None:
    if not value:
        return None
    chosen = {h.strip() for h in value.split(",") if h.strip()}
    unknown = chosen - set(HARNESSES)
    if unknown:
        raise SystemExit(f"harvest: unknown harness {sorted(unknown)}; expected {', '.join(HARNESSES)}")
    return chosen


def _source(value: str) -> tuple[str, Path]:
    harness, sep, path = value.partition("=")
    if not sep or harness not in HARNESSES:
        raise argparse.ArgumentTypeError(f"expected HARNESS=PATH with HARNESS in {', '.join(HARNESSES)}")
    return harness, Path(path).expanduser()


def _rows(args) -> list[dict]:
    index = corpus.load_index(args.corpus)
    if not index:
        raise SystemExit(f"harvest: no index in {args.corpus}; run `harvest export` first")
    return corpus.select(
        index, _harnesses(args.harness), args.since, args.until, subagents=not getattr(args, "no_subagents", False)
    )


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="harvest", description=__doc__)
    p.add_argument("--corpus", type=Path, default=Path(os.environ.get("HARVEST_CORPUS", Path.home() / ".harvest")),
                   help="corpus directory (default: $HARVEST_CORPUS or ~/.harvest)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def filters(sp, subagents: bool = False) -> None:
        sp.add_argument("--harness", help=f"comma-separated subset of: {', '.join(HARNESSES)}")
        sp.add_argument("--since", help="first day to include, YYYY-MM-DD")
        sp.add_argument("--until", help="last day to include, YYYY-MM-DD")
        if subagents:
            sp.add_argument("--no-subagents", action="store_true", help="leave out Claude Code subagent runs")

    e = sub.add_parser("export", help="convert, redact and index session logs (incremental)")
    e.add_argument("--home", type=Path, default=Path.home(), help="home directory whose harness folders are read")
    e.add_argument("--no-home", action="store_true", help="read only --source paths")
    e.add_argument("--source", type=_source, action="append", default=[], metavar="HARNESS=PATH",
                   help="extra session file or folder, e.g. claude-code=/mnt/mac/.claude/projects")
    e.add_argument("--harness", help=f"comma-separated subset of: {', '.join(HARNESSES)}")
    e.add_argument("--anonymize", action="store_true", help="also replace e-mail addresses and the user name in paths")
    e.add_argument("--name", action="append", help="user name to anonymize (default: the current user)")
    e.add_argument("--jobs", type=int, help="worker processes (default: min(8, CPUs))")
    e.add_argument("--force", action="store_true", help="re-export unchanged files too")

    s = sub.add_parser("stats", help="harness telemetry from the index")
    filters(s, subagents=True)
    s.add_argument("--json", action="store_true")

    f = sub.add_parser("sft", help="write train/eval chat JSONL for supervised fine-tuning")
    f.add_argument("--out", type=Path, required=True)
    filters(f, subagents=True)
    f.add_argument("--min-tool-calls", type=int, default=1)
    f.add_argument("--max-error-rate", type=float, default=0.5)
    f.add_argument("--exclude-risk", action="append", choices=list(signals.RISKS) + ["none"],
                   help=f"leave out sessions with this risk signal (default: {', '.join(sft.DEFAULT_RISKS)}; "
                        "`none` keeps all)")
    f.add_argument("--require-success", action="store_true", help="keep sessions ending on a passing check or a commit")
    f.add_argument("--drop-interrupted", action="store_true")
    f.add_argument("--reasoning", action="store_true", help="keep reasoning as `reasoning_content`")
    f.add_argument("--no-system", action="store_true", help="drop harness system prompts")
    f.add_argument("--max-tool-chars", type=int, default=8000)
    f.add_argument("--max-chars", type=int, default=400_000)
    f.add_argument("--args-object", action="store_true", help="tool arguments as objects, not JSON strings")
    f.add_argument("--eval-frac", type=float, default=0.1)

    r = sub.add_parser("rlenv", help="stage trajectories and a Repo2RLEnv trajectory_to_env config")
    r.add_argument("--out", type=Path, required=True)
    filters(r)
    r.add_argument("--families", default="repair", help=f"comma-separated: {', '.join(rl.FAMILIES)}")
    r.add_argument("--limit", type=int)
    r.add_argument("--run", action="store_true", help="run repo2rlenv generate now (needs Docker)")
    r.add_argument("--llm", help="model for build/extend/qa, e.g. anthropic/claude-opus-5-5")

    g = sub.add_parser("repos", help="git repos the sessions worked in, with the git-history env command")
    filters(g)
    g.add_argument("--json", action="store_true")

    a = sub.add_parser("audit", help="screen rollout trajectories for copied fixes and verifier tampering")
    a.add_argument("paths", nargs="*", type=Path, help="ATIF files or folders (default: the corpus)")

    args = p.parse_args(argv)
    args.corpus = args.corpus.expanduser()

    if args.cmd == "export":
        found = discover(None if args.no_home else args.home, args.source, _harnesses(args.harness))
        _print(corpus.export(args.corpus, found, args.anonymize, args.name, args.jobs, args.force))
        return 0
    if args.cmd == "stats":
        summary = stats.summarize(_rows(args))
        print(json.dumps(summary, indent=2) if args.json else stats.markdown(summary))
        return 0
    if args.cmd == "sft":
        opts = sft.Options(
            min_tool_calls=args.min_tool_calls,
            max_error_rate=args.max_error_rate,
            exclude_risks=tuple(k for k in (args.exclude_risk or sft.DEFAULT_RISKS) if k != "none"),
            require_success=args.require_success,
            drop_interrupted=args.drop_interrupted,
            reasoning=args.reasoning,
            system=not args.no_system,
            max_tool_chars=args.max_tool_chars,
            max_chars=args.max_chars,
            args_as_json=not args.args_object,
            eval_frac=args.eval_frac,
        )
        _print(sft.build(args.corpus, _rows(args), args.out, opts))
        return 0
    if args.cmd == "rlenv":
        families = [x.strip() for x in args.families.split(",") if x.strip()]
        summary = rl.prepare_trajectory_env(args.corpus, _rows(args), args.out, families, args.limit)
        _print(summary)
        if args.run:
            if not summary["trajectories"]:
                print("harvest: nothing to generate", file=sys.stderr)
                return 1
            return rl.run_generate(Path(summary["config"]), args.llm)
        return 0
    if args.cmd == "repos":
        found = rl.repos(_rows(args))
        if args.json:
            _print(found)
        else:
            for x in found:
                print(f"{x['sessions']:5d} sessions  {x['root']}  ({x['remote'] or 'no remote'})\n       {x['generate']}")
        return 0
    if args.cmd == "audit":
        verdicts = rl.audit(args.paths or [args.corpus / "atif"])
        for v in verdicts:
            print(json.dumps(v, ensure_ascii=False))
        counts = {k: sum(v["verdict"] == k for v in verdicts) for k in ("suspect", "review", "clean")}
        print(json.dumps(counts), file=sys.stderr)
        return 1 if counts["suspect"] else 0
    return 2
