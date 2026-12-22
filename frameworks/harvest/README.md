# harvest

Coding-agent session logs in, training data out. `harvest` reads the sessions Claude
Code, Codex, omp and pi leave on disk, writes each one as a redacted
[ATIF](https://github.com/harbor-framework/harbor) trajectory, and turns the corpus into
chat JSONL for supervised fine-tuning or into inputs for
[Repo2RLEnv](https://github.com/huggingface/Repo2RLEnv), which builds RL environments.
Stdlib Python 3.10+, no dependencies, MIT.

```mermaid
flowchart LR
  L["Session logs<br/>Claude Code, Codex, omp, pi"] --> E["export<br/>ATIF + redaction + signals"]
  E --> C[("~/.harvest<br/>index.jsonl, atif/")]
  C --> S["stats<br/>telemetry"]
  C --> F["sft<br/>train/eval JSONL"]
  C --> R["rlenv<br/>trajectory_to_env"]
  C --> G["repos<br/>commit_runtime"]
  R --> H["Harbor tasks"]
  G --> H
  H --> A["audit<br/>rollouts"]
```

## Use

```bash
python -m harvest export                 # incremental; redo all with --force
python -m harvest stats                  # telemetry and training yield
python -m harvest sft --out ./sft        # train.jsonl, eval.jsonl, manifest.json, README.md
python -m harvest rlenv --out ./env      # trajectories + trajectory_to_env config
python -m harvest repos                  # git repos worked in, with their commit_runtime command
python -m harvest audit ./jobs           # screen rollouts; exit 1 on a suspect
```

The [harvest skill](../../skills/harvest/SKILL.md) is the procedure for an agent.

On one Windows workstation: 2,367 session files (11.6 GB: Claude Code, Codex, omp)
exported in 91 s on 8 workers into a 1.1 GB corpus; a rerun with nothing changed takes
under a second. The export removed 410 secrets, among them 59 OpenAI keys, 32 Anthropic
keys and 27 private keys.

## What each step does

**export.** Adapters per harness merge the lines of one model call into one agent step,
attach each tool result to the call that asked for it, keep a Claude Code subagent as
its own trajectory linked to its parent, and record the working directory, git branch
and start and end times. Every string, tool arguments and outputs included, goes
through redaction: provider keys, tokens, JWTs, private keys, passwords in URLs and
`NAME=value` secrets; `--anonymize` adds the user name in paths and e-mail addresses.
Signals come from the tool calls: checks run and failed, a failing check that passed
after edits, commits, interruptions, and risks (copying a fix from git history,
upgrading a package, skipping hooks, touching a verifier).

**sft.** Every `tool` message answers an assistant call and every call has an answer;
calls with no recorded result are dropped. Tool schemas are inferred from the
arguments seen. Long sessions split at user turns and every window ends on an
assistant message. Copies of a session (a resume or a file synced from another
machine repeats the first tool-call id) collapse to the longest. The eval split is
the newest sessions, so it never holds work older than the training data.

**rlenv and repos.** Repo2RLEnv does the hard part: replaying the trajectory over a
virtual filesystem, building a Docker image, and keeping a task only if the reference
scores 1 and degenerate attempts score 0. `harvest` picks the trajectories worth that
cost and writes the config. Repo2RLEnv's own adapters leave the working directory out
of Claude Code and Codex trajectories, so relative paths do not resolve; in a check
with one fixed bug, Repo2RLEnv found the repair candidate in `harvest`'s trajectory
and none in its own conversion of the same log.

**audit.** Reflection found Beam passing tests by `git cherry-pick` of the real fix and
by reading a newer mypy from PyPI, and zeroed those rewards with a model judge. `audit`
is the deterministic screen in front of such a judge.

## Limits

- Trajectory replay needs POSIX paths; sessions recorded on Windows feed SFT and stats
  but not `rlenv`.
- Codex code-mode sessions run shell commands inside JavaScript `exec` calls, so they
  carry no check or risk signals.
- omp edits use hunks that Repo2RLEnv cannot replay; those files count as lost.
- Redaction is pattern-based. Review a dataset before it leaves the machine.
- Signals are heuristics for choosing sessions, not verdicts.

## Tests

```bash
python -m unittest discover -s tests
```
