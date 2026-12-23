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
flowchart TD
  subgraph D["Data factory: raw data to an environment"]
    direction LR
    M["mine<br/>collect and group"] --> C["names, label, queue, decide<br/>a model or a person curates"] --> B["build<br/>gate every task, seal the exam"]
  end
  E["load<br/>an environment made elsewhere"] --> J
  D --> J
  subgraph F["Model factory: an environment to a model"]
    direction LR
    J["judge<br/>audit the reward"] --> R["train<br/>on Colab"] --> P["sealed exam<br/>before and after"] --> S["serve<br/>run it here"]
  end
```

```bash
pip install -e '.[factory]'
python -m harvest factory mine                          # the session corpus
python -m harvest factory query "unexpected EOF"        # similar cases and what fixed them
python -m harvest factory decide P3 rule --title "Read first" --lesson "Read a file before editing it."
python -m harvest factory build                         # data/: tasks, sft.jsonl, dpo.jsonl, playbook.md
python -m harvest factory prove --model qwen3.5:4b      # any OpenAI-compatible endpoint; default local Ollama
python -m harvest factory judge                         # is the reward fit to train on? exit 1 if not
python -m harvest factory train --model Qwen/Qwen3-0.6B # a LoRA adapter, trained and scored on Google Colab
python -m harvest factory serve RUN --as shell-repair   # the trained model in your local Ollama

python -m harvest factory --dir ./tickets mine --from tickets.csv --time created_at --group customer_id
python -m harvest factory --dir ./tickets queue -n 200  # fill in the label column of queue.csv
python -m harvest factory --dir ./tickets answer ./tickets/queue.csv
python -m harvest factory --dir ./tickets build
```

**Let a model do the reading.** `names --model M` proposes a category for each group and writes
`names.json` for you to edit; `label --model M` sorts every open record into those names. Any
OpenAI-compatible endpoint works (`--url`, default local Ollama). A model's labels are kept
apart from a person's: they may be imitated, never examined with, never paid a reward on. Records
it is unsure about stay open, and `queue` asks a person about those first.

**Plug in an environment.** `load FOLDER` takes a folder with `tasks.jsonl`:

```json
{"prompt": "How many metres are 3 km?", "solution": "3000 m", "check": {"kind": "quantity", "value": 3000}, "group": "length"}
```

`check.kind` is a built-in judge (`label`, `name`, `decision`, `bash`, `call`) or your own, in `check.py` as
`def check(spec, reply) -> float`. That code runs on your computer and on the trainer. Its
SHA-256 is part of every task, so the seal over the exam covers the judge too.

**Any kind of model.** `train --model M` fine-tunes a chat model. For anything else (a small encoder
with its own output heads, a tagger, a classifier), put a package `trainer/` next to `tasks.jsonl`:

```python
def train(work: Path, settings: dict) -> dict: ...      # leave the model in `work`; settings: model, revision, seed, epochs, lr, batch, held_out
def answer(work: Path, prompts: list) -> list[str]: ...  # one reply per prompt, as a chat model would give it
```

`train --own --model M` then runs it on the same machine, under the same limits, and scores it on the
same sealed exam with the same judge, so a 100M-parameter encoder and a 4B chat model stand in one table.
`held_out` names the groups that choose between models; a trainer must not learn from them. A changed
trainer is a new run.

**More than one right decision.** A `decision` check may list other right answers in `also`, and the
environment's own names for not acting in `rest`.

**Learn from what people take back.** `log FILE` reads an action log, one decision per line:

```json
{"seen": "zoom to the anchor", "did": "zoom_in", "result": "corrected", "instead": "goto anchorage", "group": "session 41"}
```

`result` is `kept`, `corrected`, `undone`, `failed` or `refused`. None of it scores a model, because
people change their minds: what stood, and what was done instead, is imitated until somebody has
looked, and `queue` asks about what was undone first. `seen` must hold only what was known at that
moment. The exam is the newest sessions, answered by a person. Its report counts each kind of mistake
(`wrong action`, `acted too early`, `held back`) and its cost, which a row can set: a wrong move and a
needless wait are not the same.

**Audit the judge.** A model trained on a reward learns the reward, mistakes included. `judge`
gives every exam task's check answers whose verdict is known: the reference written another way,
which must be paid, and the reference with a word lost, changed or added, another task's answer,
every option at once, or nothing, which must not. More than 1% mistakes of either kind and it
exits 1, as it does for more than 10% on any single way. `try TASK` scores one answer of yours and says what is wrong with it.

**Training on Colab.** `train` needs the [Colab CLI](https://pypi.org/project/google-colab-cli/),
signed in. It uploads the code and the built tasks to a machine on your account, runs
[`harvest/train.ipynb`](harvest/train.ipynb) there, and brings back `runs/<model>-<id>/` with
`result.json`, `adapter/`, every answer, and the notebook as it ran. It tries GPU types in order
(`--gpu A100,L4,T4`), downloads each stage as it finishes, continues on a new machine when one is
lost, and stops the machine at the end. The same command continues a run that was cut off. To
use a browser instead, write the bundle with `--pack bundle.zip` and open the notebook in Colab.
A run stops itself after 25 compute units (`--max-units`) and never takes the account below 10
(`--reserve`); it reads the balance before it starts and every five minutes, and does not start
or go on when the balance cannot be read.
A T4 emulates bf16 and has 16 GB: models up to 4B fit, and models with linear-attention layers
(Qwen3.5) train too slowly there to be useful.

**The idea it generalises.** Repo2RLEnv turns a commit into an RL task: the code before the
commit is the start, the commit is the reference, the tests are the reward, and the task is
kept only if the reference scores 1 and doing nothing scores 0. None of that needs git. In a
session log, a call that failed is the start, the call that then worked is the reference, and
the reward is a check that parses the answer and never runs it. For sessions and labels: the shell
parses the command and still sees the same words; the call satisfies the contract learned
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

*Training.* 9,753 gated tasks from those sessions, and an exam of 867 sealed ones from 173
newer sessions: real commands that lost one quote, bracket or backslash. Qwen3-0.6B, LoRA
rank 16, one pass, on one Colab T4 (`factory train`, `build --limit 12000 --exam 1000`).

| Qwen3-0.6B on the sealed exam | Repaired | Identical to the original |
|---|---:|---:|
| Untrained | 7.6% | 4.4% |
| Untrained, shown three similar solved cases | 21.6% | 15.3% |
| SFT on 320 tasks (1 minute of training) | 51.4% | 49.3% |
| SFT on 9,553 tasks (20 minutes) | 94.5% | 94.4% |
| The same, then 150 steps of GRPO (68 minutes) | 94.9% | 94.8% |

SFT gains 86.9 points (95% interval 84.3 to 89.3, drawn over sessions). GRPO adds nothing
measurable: +0.5, interval -0.5 to +1.4. The run keeps the SFT model, chosen on 200 held-out
training tasks. In a sample of 200 exam commands the closest training command shares 72% of
its words. Neither of the 2 recorded failures in the exam was solved.

Qwen3-1.7B on the same tasks: 20.3% untrained, 43.7% with examples, 95.7% after SFT (37 minutes),
96.1% after 50 steps of GRPO. Trained, it is not measurably better than the 0.6B model: +1.3
points, interval -0.4 to +3.0.

*The judge, audited.* On 301 of the exam's tasks it refused 0 of 1,013 right answers written another
way and paid 8 of 2,638 wrong ones, all of them on the two recorded failures, where it asks for 85%
of the words.

*The reward had to be fixed first.* The first version paid for any command that parsed and
kept 85% of the words. Of 551 paid answers, 102 were a different command: a quote closed in
the wrong place parses too, with the rest of the pipeline inside a string. The shell must now
see the same words. `exact` is reported next to the reward to show such a gap early.

*Prompting only.* `prove` on 166 of the sealed tasks with local models, no weights changed.

| Model | Alone | With three similar cases | Gain, 95% interval |
|---|---:|---:|---:|
| qwen3.5 0.8B | 7.8% | 14.5% | -0.6 to +14.0 points |
| qwen3.5 4B | 59.0% | 68.7% | +1.4 to +17.6 points |

*Labels.* [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets) with its 10,003
labels removed; `queue` picks what to ask, the answers are spread, and a linear classifier
trained on the result is scored on the official test set (`python bench/banking77.py`). With
every label that classifier scores 89.4%.

| Labels asked for | Factory | Only the asked ones | Same number at random |
|---:|---:|---:|---:|
| 154 | 52.2% | 37.9% | 32.1% |
| 308 | 63.3% | 52.2% | 44.3% |
| 770 | 74.5% | 69.0% | 61.6% |

*A model that labels, shown what a person said.* The same 308 answers, but a local 4B model sorts
the other 9,691 messages with the four most similar answered ones in its prompt
(`label` after `answer`; `python bench/banking77.py --labeller MODEL --asked 308`): it labels 8,671
of them, 83.9% correctly, and the classifier trained on the result scores **80.1%**, against 63.3%
for spreading and 89.4% for labelling all 10,003. Its confidence means something: from the surest
fifth to the least sure, 98%, 96%, 91%, 78% and 56% are right. 24 minutes on an RTX 2060.

*A model trained to label.* `bench/curator.py` trains on 174 public labelled datasets and task groups
and examines on 24 datasets the model has never seen (1,116 questions; intervals over datasets).

| Fully right on unseen datasets | Untrained | Trained (SFT, one pass) | Gain, 95% interval |
|---|---:|---:|---:|
| Qwen3-1.7B, on 42 datasets | 25.3% | 47.8% | +15.3 to +30.9 points |
| Qwen3-1.7B, on 174 datasets and task groups | 25.0% | 49.1% | +17.2 to +31.7 points |
| Qwen3-4B, on 174 datasets and task groups | 43.5% | 54.1% | +6.1 to +15.5 points |

Four times as many sources made no measurable difference to the 1.7B (+1.3 points, interval -2.1 to
+5.0); the larger model did (+5.0, interval +2.1 to +8.3).
Much of the 1.7B gain is learning when to answer: untrained it said "none of these" to 67% of records
that did fit. On 288 of the questions the trained 4B gets 58%, an untrained newer model of its size
(Qwen3.5-4B) 57%, and Claude Opus 5.6 74%. On bank messages with 154 answers shown, the trained and
the newer untrained model tie at 78%. So showing a model what a person said is what helps; training
an older one only caught up with a newer one.

Spread labels were right 60%, 70% and 83% of the time. That helps a model that imitates and
would mislead one that is rewarded, so they go to `sft.jsonl` with their confidence and never
into an RL task. `spread_check` in the build summary estimates this from your own answers; it
read lower than the truth in all three runs.

### Limits of the factory

- Similarity is by words, not meaning: two phrasings with no words in common will not group.
  One cause can also split into several patterns; give them the same lesson and it is written once.
- A condition is a correlation. Check a sample before acting on it.
- Most recorded failures have no check that can judge a fix. Of 4,503, 19 became tasks; the
  rest are broken copies, each missing one quote, bracket or backslash. The training result
  is about that repair and says little about other failures: the exam holds 2 recorded ones.
- The check compares words after quoting is removed, so `'$HOME'` and `"$HOME"` pay the same.
  `exact` in `result.json` counts only answers identical to the original.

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
