"""harvest: session logs and other unlabelled data -> patterns, SFT data and RL environments."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import actions, colab, corpus, curate, factory, judge, mine, plug, rl, serve, sft, signals, stats, train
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


def _factory(args) -> int:
    home = (args.dir or args.corpus / "factory").expanduser()
    if args.step == "mine":
        if args.source:
            source = args.source if args.source.startswith("hf:") else Path(args.source)
            mined = mine.records(source, args.text, args.label, args.time, args.group, args.table, args.sealed, args.min_size)
        else:
            mined = mine.sessions(args.corpus, _rows(args), args.sealed, args.min_size, args.jobs)
        _print({**factory.save(home, mined), "report": str(home / "report.md")})
    elif args.step == "query":
        _print(factory.search(home, args.words, args.n))
    elif args.step == "decide":
        _print(factory.decide(home, args.pattern, args.action, args.title, args.lesson))
    elif args.step == "queue":
        _print(factory.queue(home, args.n, args.out or home / "queue.csv"))
    elif args.step == "answer":
        _print(factory.answer(home, args.file))
    elif args.step == "names":
        _print(curate.names(home, args.model, args.url))
    elif args.step == "label":
        listed = args.names.split(",") if args.names else args.names_file and args.names_file.read_text(encoding="utf-8").splitlines()
        _print(curate.label(home, args.model, args.url, listed, args.workers, args.least))
    elif args.step == "build":
        _print(factory.build(home, args.limit, args.confidence, args.exam))
    elif args.step == "log":
        _print(actions.load(home, args.files, args.sealed))
    elif args.step == "load":
        _print(plug.load(home, args.folder, args.sealed))
    elif args.step == "try":
        _print(judge.attempt(home, args.task, args.reply if args.reply is not None else sys.stdin.buffer.read().decode("utf-8")))
    elif args.step == "judge":
        got = judge.audit(home, args.n)
        _print(got)
        return 0 if got["ok"] else 1
    elif args.step == "prove":
        _print(factory.prove(home, args.model, args.url, args.n, args.think, args.workers))
    elif args.step == "difficulty":
        _print(factory.difficulty(home, args.model, args.url, args.n, args.samples, args.workers))
    elif args.step == "serve":
        _print(serve.install(args.run if args.run.is_dir() else home / "runs" / args.run, args.name, args.quantize))
    elif args.step == "train":
        settings = {k: v for k in train.SETTINGS if (v := getattr(args, k, None)) is not None}
        if args.own:
            settings["trainer"] = "own"
        got = colab.run(home, settings, tuple(args.gpu.upper().split(",")), args.keep, args.pack, args.max_units, args.reserve)
        _print({k: v for k, v in got.items() if k not in ("stages", "settings")})
    return 0


def _factory_args(sub, filters) -> None:
    f = sub.add_parser("factory", help="unlabelled data -> patterns, labels, gated tasks, measured result")
    f.add_argument("--dir", type=Path, help="factory directory (default: <corpus>/factory)")
    step = f.add_subparsers(dest="step", required=True)

    m = step.add_parser("mine", help="group cases and find what predicts them (default source: the session corpus)")
    m.add_argument("--from", dest="source", metavar="PATH",
                   help="CSV, TSV, JSON, JSONL, SQLite file, folder of text or hf:owner/name[/config][:split], instead of sessions")
    m.add_argument("--text", help="text column(s), comma-separated (default: the one that reads like prose)")
    m.add_argument("--label", help="column holding known labels; blanks are fine")
    m.add_argument("--time", help="column to split by; the newest part is sealed")
    m.add_argument("--group", help="column whose rows stay on one side of the split, e.g. customer_id")
    m.add_argument("--table", help="SQLite table")
    m.add_argument("--sealed", type=float, default=0.2, help="share held out from every choice (default 0.2)")
    m.add_argument("--min-size", type=int, default=5, help="smallest pattern (default 5)")
    m.add_argument("--jobs", type=int)
    filters(m, subagents=True)

    q = step.add_parser("query", help="cases most like a question or an error message, with their fixes")
    q.add_argument("words")
    q.add_argument("-n", type=int, default=8)

    d = step.add_parser("decide", help="record what a session pattern is for")
    d.add_argument("pattern", help="name in report.md, e.g. P3")
    d.add_argument("action", choices=factory.ACTIONS,
                   help="teach: its fixes become training pairs; rule: code or a lesson handles it; skip: neither")
    d.add_argument("--title", required=True)
    d.add_argument("--lesson", default="", help="one instruction for the playbook")

    u = step.add_parser("queue", help="write the records most worth labelling to a CSV")
    u.add_argument("-n", type=int, default=100)
    u.add_argument("--out", type=Path)
    a = step.add_parser("answer", help="read the labels filled into a queue CSV")
    a.add_argument("file", type=Path)

    for name, text in (("names", "let a model propose a category for each group; writes names.json for you to edit"),
                       ("label", "let a model sort the open training records; unsure ones stay open for `queue`")):
        w = step.add_parser(name, help=text)
        w.add_argument("--model", required=True)
        w.add_argument("--url", default="http://localhost:11434/v1",
                       help="OpenAI-compatible endpoint; records are sent there (default: local Ollama)")
        if name == "label":
            given = w.add_mutually_exclusive_group()
            given.add_argument("--names", help="categories, comma-separated (default: names.json, else the labels people used)")
            given.add_argument("--names-file", type=Path, help="categories, one per line")
            w.add_argument("--workers", type=int, default=4)
            w.add_argument("--least", type=float, default=0.5, help="confidence below which a record stays open (default 0.5)")

    g = step.add_parser("log", help="learn from an action log: what was seen, what was done, and whether a person let it stand",
                        description=actions.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g.add_argument("files", type=Path, nargs="+", help="JSONL files")
    g.add_argument("--sealed", type=float, default=0.2, help="share of the newest groups held out (default 0.2)")
    e = step.add_parser("load", help="plug in an RL environment: a folder with tasks.jsonl and optionally check.py, which is run")
    e.add_argument("folder", type=Path)
    e.add_argument("--sealed", type=float, default=0.2, help="share held out when the tasks name no split (default 0.2)")
    j = step.add_parser("judge", help="audit the reward with answers whose verdict is known; exit 1 if it is not fit to train on")
    j.add_argument("-n", type=int, default=300, help="exam tasks to try (default 300)")

    y = step.add_parser("try", help="score one answer to a training task and say what is wrong with it")
    y.add_argument("task", help="id in data/tasks/train.jsonl")
    y.add_argument("--reply", help="the answer (default: read from standard input)")

    b = step.add_parser("build", help="write gated RL tasks, SFT rows, preference pairs and the playbook")
    b.add_argument("--limit", type=int, default=1000, help="broken-copy training tasks to try (default 1000)")
    b.add_argument("--exam", type=int, default=200, help="broken-copy sealed tasks to try (default 200)")
    b.add_argument("--confidence", type=float, default=0.8, help="lowest confidence for a spread label (default 0.8)")

    for name, text, n in (("prove", "score a model on sealed tasks, alone and shown similar solved cases", 100),
                          ("difficulty", "find the training tasks a model solves only sometimes", 100)):
        v = step.add_parser(name, help=text)
        v.add_argument("--model", required=True)
        v.add_argument("--url", default="http://localhost:11434/v1",
                       help="OpenAI-compatible endpoint; prompts are sent there (default: local Ollama)")
        v.add_argument("-n", type=int, default=n)
        v.add_argument("--workers", type=int, default=2)
        if name == "prove":
            v.add_argument("--think", action="store_true", help="let a reasoning model think")
        else:
            v.add_argument("--samples", type=int, default=4)

    o = step.add_parser("serve", help="merge a trained run into its base model and run it on this computer with Ollama (needs uv)")
    o.add_argument("run", type=Path, help="run folder, or its name under runs/")
    o.add_argument("--as", dest="name", required=True, help="name for the model in Ollama")
    o.add_argument("--quantize", choices=serve.FORMATS, default="q8_0", help="weight format (default q8_0)")

    t = step.add_parser("train", help="train a LoRA adapter on Google Colab and score it on the sealed tasks",
                        description="Uploads the built tasks to a Colab machine on your account, runs harvest/train.ipynb there, "
                                    "brings back every stage and stops the machine. The same command continues a run that was cut off.")
    t.add_argument("--model", default=train.SETTINGS["model"], help="Hugging Face model (default: %(default)s)")
    t.add_argument("--own", action="store_true", help="train the way the environment's trainer/ folder says, for a model that is no chat model")
    t.add_argument("--gpu", default=",".join(colab.ROUTE), help="GPU types to try, in order (default: %(default)s)")
    t.add_argument("--max-units", type=float, default=colab.LIMIT, help="stop when this run has used so many compute units (default: %(default)g)")
    t.add_argument("--reserve", type=float, default=colab.RESERVE, help="compute units to leave on the account (default: %(default)g)")
    t.add_argument("--keep", action="store_true", help="leave the machine running; it keeps using credits")
    t.add_argument("--pack", type=Path, metavar="ZIP", help="only write the bundle, to run the notebook in a browser")
    for flag, kind, text in (("train", int, "training tasks to use, 0 for all"), ("epochs", int, "passes over the data"),
                             ("rank", int, "LoRA rank"), ("lr", float, "SFT learning rate"), ("batch", int, "SFT batch size"),
                             ("max_tokens", int, "longest training example"), ("dev", int, "newest training tasks held back to choose the model"),
                             ("shots", int, "solved cases shown to the untrained model for comparison, 0 to skip"),
                             ("grpo_steps", int, "GRPO steps, 0 to skip"), ("grpo_pool", int, "tasks sampled to find learnable ones"),
                             ("seed", int, "random seed"), ("revision", str, "model commit (default: the newest, recorded)")):
        t.add_argument(f"--{flag.replace('_', '-')}", type=kind, help=f"{text} (default: {train.SETTINGS[flag]})")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # a piped stream on Windows defaults to a code page that lacks most characters
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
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

    _factory_args(sub, filters)

    args = p.parse_args(argv)
    args.corpus = args.corpus.expanduser()

    if args.cmd == "factory":
        return _factory(args)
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
