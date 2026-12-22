---
name: harvest
description: Turn coding-agent session logs (Claude Code, Codex, omp, pi) into a redacted trajectory corpus, harness telemetry, supervised fine-tuning data and RL environments, using the same ATIF format and Repo2RLEnv pipelines Reflection used to post-train Beam on its own repo. Use when asked to collect agent telemetry, mine sessions or git history for training data, build SFT data or RL environments from past work, check rollouts for reward hacking, or measure how agents use their tools.
---

# Harvest

Goal: the work agents already did on this machine becomes training data without a
secret leaving it. Two outputs: chat JSONL for SFT, and Harbor tasks for RL that are
kept only when the reference passes and a no-op fails.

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

## Rules

- Nothing leaves the machine without the owner's explicit yes: no dataset push, no
  public repo, no upload to a training provider. Publish private first; sessions carry
  client code.
- The corpus holds prompts and code. Keep `~/.harvest` out of synced folders.
- A redaction count of zero on a large export is suspicious, not reassuring: plant a
  fake key in a scratch session and confirm it disappears.
