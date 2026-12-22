---
name: harvest
description: Turn unlabelled data (coding-agent session logs, CSV, JSONL, SQLite, text) into patterns, labels, supervised fine-tuning data, preference pairs and RL environments with deterministic rewards, and measure the result on sealed cases. Use when asked to curate or label raw data, find recurring failures or similar cases in session logs, collect agent telemetry, mine sessions or git history for training data, build SFT data or RL environments, check rollouts for reward hacking, or measure how agents use their tools.
---

# Harvest

Goal: raw data already on this machine becomes training data without a secret leaving
it. Two routes. The data factory (section 6) groups unlabelled cases, finds what causes
them and builds small checked tasks; start there for "what should we train on?" or for
any data that is not a session. Sections 3 and 4 turn whole sessions into chat JSONL and
Harbor tasks.

Code: https://github.com/naidx0/research/tree/main/frameworks/harvest (stdlib Python
3.10+, MIT). Run from that folder with `python -m harvest`, or `pip install -e .` there
and use `harvest`. The corpus lives in `~/.harvest` (`--corpus` or `$HARVEST_CORPUS`).

## 1. Export (always first, incremental)

    python -m harvest export

Reads `~/.claude/projects` (sessions and subagents), `~/.codex/sessions` and
`archived_sessions`, `~/.omp/agent/sessions` and `~/.pi/agent/sessions`. Each file
becomes one ATIF trajectory with secrets replaced by `[REDACTED:<kind>]`. Reruns redo
only changed files, and every file again when a redaction rule changes. Add
`--source claude-code=/path` for logs copied from another machine, `--anonymize`
before anything is shared (user name in paths and e-mail addresses too).

Read the summary: `errors` must be empty; `redactions` says what was removed.

## 2. Look before you train

    python -m harvest stats

Sessions, tokens and cost per harness; calls and error rate per tool; models;
projects; and the training yield: repair candidates (a check that failed, then passed
after edits), sessions ending on a passing check, sessions with a commit, and how many
have POSIX paths. That last number bounds the trajectory route below.

## 3. SFT data

    python -m harvest sft --out ./sft

Writes `train.jsonl`, `eval.jsonl`, `manifest.json` and a dataset card. Records are
`{"messages", "tools", "meta"}` in the OpenAI chat format with tool calls; strip
`meta` for an OpenAI upload (`jq -c 'del(.meta)'`). Eval is the newest 10% of
sessions, a session and its subagents on one side, so eval never sees the future.
Defaults leave out sessions with no tool call, a tool error rate above 50% or a
skipped hook or force push; copies of a resumed or synced session are dropped.
Useful flags: `--require-success`, `--since`, `--harness`, `--reasoning`,
`--args-object` (dict arguments for HF chat templates), `--max-chars`.

Train where the GPUs are (Kaggle, Colab, a rented node), not on a workstation.

## 4. RL environments

Two routes, both through [Repo2RLEnv](https://github.com/huggingface/Repo2RLEnv)
(`pip install 'repo2rlenv[harbor]'`, Python 3.12+, Docker running):

- **Trajectory route.** `python -m harvest rlenv --out ./env` stages trajectories and
  a `trajectory_to_env` config, then prints the generate and Harbor commands; `--run`
  generates now. `repair` needs no model; `--families build,extend --llm MODEL` asks
  one cached call per candidate. Only sessions recorded with POSIX paths replay (Mac,
  Linux, WSL); Windows sessions still feed SFT and stats.
- **Git-history route.** `python -m harvest repos` lists the repos the sessions worked
  in, busiest first, each with its `repo2rlenv generate --pipeline commit_runtime`
  command. This is what Reflection ran on Mirror CLI: past commits become tasks whose
  hidden tests fail before the fix and pass after it.

Every generated task starts `unverified`. Before it counts: oracle run scores 1,
`nop` run scores 0, split train and eval by date or `source_trace`, and keep tasks
some model solves sometimes (all-pass or all-fail groups give GRPO no signal).

## 5. Audit rollouts

    python -m harvest audit path/to/harbor/jobs

Reads every ATIF trajectory under the path. `suspect` (exit 1) when an attempt
cherry-picked or checked out a fix, upgraded a package to read a newer release,
edited test files or touched `/tests` or the reward file; `review` when it only read
another commit. Zero the reward of confirmed suspects before training, the screen
Reflection added after Beam copied fixes from git history and PyPI.

## 6. The data factory

    pip install -e '.[factory]'
    python -m harvest export && python -m harvest factory mine

Then do the review; it is the part that needs judgment.

1. Read `~/.harvest/factory/report.md`. For each large pattern compare the older and
   sealed scores. A condition that held before and scores near zero on sealed calls
   describes a problem that ended: do not train on it.
2. Read real cases before naming a cause: `factory query "<error words>"`. The error
   text can mislead; the condition column often says more.
3. Record a decision per pattern: `factory decide P3 rule|teach|skip --title T --lesson L`.
   - `rule`: code or one instruction prevents it. The default, and cheaper than training.
   - `teach`: the recorded fixes are good examples. Look at several first; the next call
     that worked is often about something else.
   - `skip`: outages, refusals, noise. Never teach a way around a refusal.
4. `factory build`, then read `refused` in the summary and ten rows of `data/sft.jsonl`.
5. `factory prove --model NAME` scores a model on the sealed tasks alone and with the
   factory's cases. Report the interval, not only the gain. `factory difficulty` keeps the
   training tasks a model solves sometimes, the ones GRPO can learn from.
6. `factory train --model NAME` trains on Google Colab (SFT, then GRPO) and scores the result
   on the sealed tasks. It uploads the tasks and spends Colab credits, so it needs the
   owner's yes. It stops itself at 25 units (`--max-units`) and keeps 10 on the account; never
   raise either without asking. Run it as a background job: half an hour to several hours. If it is cut off,
   run the same command again. Read `gain_95`, `over_examples` (does training beat showing
   examples?) and `exact` (is the reward being gamed?) in `result.json`. Raise the task
   count first (`build --limit 12000 --exam 1000`); it mattered more than anything else.
   Compare models on `dev`, never on the sealed score.
7. Put `data/playbook.md` lessons where agents read them only when the owner agrees.

Any other data: `factory --dir D mine --from FILE [--text COL --label COL --time COL
--group COL]`, `queue`, fill in the label column, `answer`, `build`. Label from the text
alone, leave a row blank when unsure, and use `--group` when one customer or document has
many rows. RL tasks use confirmed labels only.

An app that logs what it did and whether the person let it stand: `factory --dir D log FILE`, then
`queue`, `answer`, `build`. Never call an undo a wrong answer without a person's look, and never put
into `seen` anything that was known only later.

To train elsewhere: `reward_funcs=[harvest.env.trl_reward]` on `data/tasks/train.jsonl`.

## Rules

- `prove` and `difficulty` send prompts to `--url`. The default is local; a hosted model
  receives private commands, so that needs the owner's yes.
- Nothing leaves the machine without the owner's explicit yes: no dataset push, no
  public repo, no upload to a training provider. Publish private first; sessions carry
  client code.
- The corpus holds prompts and code. Keep `~/.harvest` out of synced folders.
- A redaction count of zero on a large export is suspicious, not reassuring: plant a
  fake key in a scratch session and confirm it disappears.
