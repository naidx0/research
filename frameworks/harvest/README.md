# harvest

Coding-agent session logs in, training data out. `harvest` reads the sessions Claude
Code, Codex, omp and pi leave on disk, writes each one as a redacted
[ATIF](https://github.com/harbor-framework/harbor) trajectory, and turns the corpus into
chat JSONL for supervised fine-tuning or into inputs for
[Repo2RLEnv](https://github.com/huggingface/Repo2RLEnv), which builds RL environments.
Its data factory starts one step earlier: it takes unlabelled data (those sessions, or any
CSV, JSONL, SQLite table or folder of text), finds the groups and causes in it, and builds
checked training data from them. Python 3.10+, MIT, stdlib only; the factory adds
scikit-learn.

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

## The data factory

```mermaid
flowchart LR
  U["Unlabelled data<br/>sessions, CSV, JSONL, SQLite, text"] --> M["mine<br/>groups + the condition behind each"]
  M --> D["decide / queue<br/>a reviewer names what matters"]
  D --> B["build<br/>every task gated"]
  B --> T["RL tasks, SFT rows,<br/>preference pairs, playbook"]
  T --> P["prove<br/>sealed cases, before and after"]
  P -. "new sessions" .-> M
```

```bash
pip install -e '.[factory]'
python -m harvest factory mine                          # the session corpus
python -m harvest factory query "unexpected EOF"        # similar cases and what fixed them
python -m harvest factory decide P3 rule --title "Read first" --lesson "Read a file before editing it."
python -m harvest factory build                         # data/: tasks, sft.jsonl, dpo.jsonl, playbook.md
python -m harvest factory prove --model qwen3.5:4b      # any OpenAI-compatible endpoint; default local Ollama

python -m harvest factory --dir ./tickets mine --from tickets.csv --time created_at --group customer_id
python -m harvest factory --dir ./tickets queue -n 200  # fill in the label column of queue.csv
python -m harvest factory --dir ./tickets answer ./tickets/queue.csv
python -m harvest factory --dir ./tickets build
```

**The idea it generalises.** Repo2RLEnv turns a commit into an RL task: the code before the
commit is the start, the commit is the reference, the tests are the reward, and the task is
kept only if the reference scores 1 and doing nothing scores 0. None of that needs git. In a
session log, a call that failed is the start, the call that then worked is the reference, and
the reward is a check that parses the answer and never runs it. Three checks exist: the shell
parses the command and it is still the same command; the call satisfies the contract learned
from that tool's successful calls; the label is the confirmed one. `build` also tries the known
ways to score without solving (an empty reply, `true`, the command commented out, quoted or
hidden in a heredoc, a call filled with junk) and refuses any task that pays for one. Commands
that worked, with one quote or bracket removed, supply more tasks with a reference that is
known to have run.

**Sealed from the start.** `mine` sets the newest fifth of the calls aside before it groups
anything. Groups and conditions are chosen on the older part and scored on the sealed part;
training tasks that repeat a sealed one are dropped; the exam's SHA-256 is checked on use.

**What is never used as a fix.** When a person or a safety check refused a call, whatever the
agent ran next is not recorded as a fix: training on it would teach a way around the refusal.

### Measured

*Sessions.* 278,714 tool calls on one workstation held 4,503 distinct failures; 144 patterns
cover 80% of them (mining takes about a minute). The largest, 454 "unclosed quote" errors, was not a quoting
problem: the condition found was "at least 7,400 bytes", true of 665 older calls, of which 409
failed. The commands were being cut off. On the sealed calls it fails 0 of 135 times, so the
cause is gone and there is nothing to train. The gate reaches the same answer alone: the
recorded commands parse, so "fix the quotes" is refused as a task.

*Full loop.* 169 sealed shell-repair tasks, each asked twice at temperature 0: alone, and with
the three most similar solved training tasks in the prompt. No weights were changed. 167 of
the 169 are broken copies of real commands; 2 are recorded failures.

| Model (local) | Alone | With the factory's cases | Gain, 95% interval |
|---|---:|---:|---:|
| qwen3.5 0.8B | 14.8% | 24.3% | +1.8 to +17.2 points |
| qwen3.5 4B | 86.4% | 93.5% | +3.0 to +11.8 points |

No sealed command has a near-copy in training: the closest shares 56% of its words. Neither
model solved the 2 recorded failures in either arm.

*Labels.* [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets) with its 10,003
labels removed; `queue` picks what to ask, the answers are spread, and a linear classifier
trained on the result is scored on the official test set (`python bench/banking77.py`). With
every label that classifier scores 89.4%.

| Labels asked for | Factory | Only the asked ones | Same number at random |
|---:|---:|---:|---:|
| 154 | 52.2% | 37.9% | 32.1% |
| 308 | 63.2% | 52.2% | 44.3% |
| 770 | 74.5% | 69.0% | 61.6% |

Spread labels were right 60%, 71% and 83% of the time. That helps a model that imitates and
would mislead one that is rewarded, so they go to `sft.jsonl` with their confidence and never
into an RL task. `spread_check` in the build summary estimates this from your own answers; it
read lower than the truth in all three runs.

### Limits of the factory

- Similarity is by words, not meaning: two phrasings with no words in common will not group.
  One cause can also split into several patterns; give them the same lesson and it is written once.
- A condition is a correlation. Check a sample before acting on it.
- Most recorded failures have no check that can judge a fix. Of 4,503, 19 became tasks; the
  other 1,034 are broken copies.
- `prove` measures examples in the prompt. Whether training on the data helps is not measured yet.

## Sessions to training data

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
- The factory's cases, tasks and queue files hold the same private commands as the corpus.

## Tests

```bash
python -m unittest discover -s tests
```
