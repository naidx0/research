"""Train a model on a built factory and score it on the sealed exam. Runs where the GPU is.

    python -m harvest.train STAGE --data DIR --out DIR

Stages, in order: check, base, sft, grpo, result; or check, own, result when the environment
trains a model its own way (see plug.py). Each one leaves OUT/<stage>/done.json
and returns at once when that file exists, so a run that lost its machine goes on from
the last finished stage. `harvest factory train` drives this on Google Colab.

The exam is scored once per arm and decides nothing: which trained model is kept is
chosen on `dev`, the newest training tasks, which are held out of training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import env, factory
from .corpus import write_atomic

STAGES = ("check", "base", "sft", "grpo", "own", "result")
OWN = ("check", "own", "result")
SETTINGS = {
    "model": "Qwen/Qwen3-1.7B", "revision": None, "seed": 0, "dev": 200, "train": 0,  # train: 0 = every task
    "shots": 3,  # similar solved cases shown to the untrained model for comparison, 0 to skip
    "rank": 16, "epochs": 1, "lr": 2e-4, "batch": 16, "max_tokens": 1024,
    "grpo_steps": 50, "grpo_pool": 1500, "grpo_lr": 2e-5, "grpo_prompts": 8, "grpo_samples": 8,
}


def stages(settings: dict) -> tuple[str, ...]:
    """The stages of a run. `trainer` is no default setting, so the runs made before it existed keep their names."""
    return OWN if settings.get("trainer") == "own" else tuple(s for s in STAGES if s != "own")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def folder_sha256(folder: Path) -> str:
    files = sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return hashlib.sha256("".join(f"{p.relative_to(folder).as_posix()} {sha256(p)}\n" for p in files).encode()).hexdigest()


def split_dev(tasks: list[dict], n: int) -> tuple[list[dict], list[dict]]:
    """(train, dev): dev is the newest whole sessions or groups with about `n` tasks, at most a fifth of them.
    A group with tasks on both sides would make every model look better than it is on new data."""
    groups: dict[str, list[dict]] = {}
    for t in sorted(tasks, key=lambda t: (t["time"], t["id"])):
        groups.setdefault(factory.evidence(t), []).append(t)
    dev: list[dict] = []
    for part in sorted(groups.values(), key=lambda g: (g[-1]["time"], g[-1]["id"]), reverse=True):
        if len(dev) >= n:
            break
        if len(dev) + len(part) <= len(tasks) // 5:
            dev = part + dev
    held = {t["id"] for t in dev}
    return [t for g in groups.values() for t in g if t["id"] not in held], dev


def exact(task: dict, text: str) -> bool:
    """The answer is the reference itself, which a reward for any valid fix does not ask for."""
    tidy = lambda s: " ".join(env.answer_text(s).split())  # noqa: E731
    return tidy(text) == tidy(task["solution"])


def score(tasks: list[dict], texts: list[str], split: str) -> list[dict]:
    with ThreadPoolExecutor(8) as pool:
        rewards = pool.map(lambda x: env.reward(x[0]["check"], x[1]), zip(tasks, texts))
        return [{"task": t["id"], "split": split, "kind": t["check"]["kind"], "origin": t["origin"], "reward": r,
                 "exact": exact(t, x), "reply": x, **_wrong(t["check"], x)} for t, x, r in zip(tasks, texts, rewards)]


def _wrong(check: dict, text: str) -> dict:
    """For a decision, the kind of mistake and what it costs."""
    if check["kind"] != "decision":
        return {}
    kind = env.mistake(check, text)
    return {"mistake": kind, "cost": check["cost"].get(kind, 1) if kind else 0}


def rate(rows: list[dict], key: str = "reward") -> float:
    return round(sum(r[key] for r in rows) / len(rows), 4) if rows else 0.0


def result(out: Path) -> dict:
    """Join the finished stages into result.json and adapter/. Needs no GPU."""
    settings = json.loads((out / "run.json").read_text(encoding="utf-8"))
    check = json.loads((out / "check/done.json").read_text(encoding="utf-8"))
    arms, dev, own = {}, {}, settings.get("trainer") == "own"
    for stage in ("own",) if own else ("base", "sft", "grpo"):
        for path in sorted((out / stage).glob("*.jsonl")):
            if path.stem in ("alone", "with_factory", "sft", "grpo", "own"):
                rows = factory._read(path)
                arms[path.stem] = [r for r in rows if r["split"] == "sealed"]
                dev[path.stem] = rate([r for r in rows if r["split"] == "dev"])
    trained = max((a for a in ("sft", "grpo", "own") if a in arms), key=lambda a: dev[a], default=None)
    if trained is None or "alone" not in arms and not own:
        raise SystemExit("harvest: no trained model to report; run the base and sft stages first")
    first = arms["own" if own else "alone"]
    order = [r["task"] for r in first]
    by_task = {a: {r["task"]: r for r in rows} for a, rows in arms.items()}
    if any(list(rows) != order for rows in by_task.values()):
        raise SystemExit("harvest: the arms were scored on different exams")

    session = json.loads((out / "sessions.json").read_text(encoding="utf-8"))

    def gain(a: str, b: str) -> dict:
        d = [by_task[a][t]["reward"] - by_task[b][t]["reward"] for t in order]
        return {"gain": round(sum(d) / len(d), 4), "gain_95": factory.interval(d, [session[t] for t in order]),
                "fixed": d.count(1.0), "broken": d.count(-1.0)}

    kinds = Counter((r["kind"], r["origin"]) for r in first)
    if not own:
        shutil.rmtree(out / "adapter", ignore_errors=True)
        shutil.copytree(out / trained / "adapter", out / "adapter")
    summary = {
        "model": settings["model"], "revision": check["revision"], "trained": trained, "tasks": len(order),
        "sessions": len({session[t] for t in order}),
        "arms": {a: rate(rows) for a, rows in arms.items()}, **({} if own else gain(trained, "alone")),
        "over_examples": gain(trained, "with_factory") if "with_factory" in arms else None,
        "exact": {a: rate(rows, "exact") for a, rows in arms.items()}, "dev": dev,
        **({"mistakes": {a: dict(Counter(r["mistake"] for r in rows if r.get("mistake")).most_common()) for a, rows in arms.items()},
            "cost": {a: rate([r for r in rows if "cost" in r], "cost") for a, rows in arms.items()}}
           if any("cost" in r for r in first) else {}),
        "by_kind": {" · ".join(k): {"tasks": n, **{a: rate([r for r in rows if (r["kind"], r["origin"]) == k])
                                                    for a, rows in arms.items()}} for k, n in sorted(kinds.items())},
        "data_sha256": check["data_sha256"], "sealed_sha256": check["sealed_sha256"],
        **({"model_sha256": folder_sha256(out / "own/model")} if own else {"adapter_sha256": sha256(out / "adapter/adapter_model.safetensors")}),
        "gpu": check["gpu"], "versions": check["versions"], "settings": settings,
        "stages": {s: json.loads((out / s / "done.json").read_text(encoding="utf-8")) for s in stages(settings)[:-1]
                   if (out / s / "done.json").is_file()},
    }
    write_atomic(out / "result.json", json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


# ---------------------------------------------------------------- on the GPU

class Run:
    def __init__(self, data: Path, out: Path):
        self.home, self.out = data, out
        self.set = {**SETTINGS, **json.loads((out / "run.json").read_text(encoding="utf-8"))}
        self.exam = factory._tasks(data, "sealed")
        self.train, self.dev = split_dev(factory._tasks(data, "train"), self.set["dev"])
        if self.set["train"]:  # ids are hashes, so this is a fixed random sample
            self.train = sorted(self.train, key=lambda t: t["id"])[:self.set["train"]]

    # -- models

    def tokenizer(self):
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(self.set["model"], revision=self.revision, padding_side="left")

    @property
    def revision(self) -> str:
        return json.loads((self.out / "check/done.json").read_text(encoding="utf-8"))["revision"]

    @staticmethod
    def precision():
        import torch
        # A T4 only emulates bf16, slowly.
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16

    def model(self, adapter: Path | None = None, trainable: bool = False):
        from peft import PeftModel
        from transformers import AutoModelForCausalLM
        base = AutoModelForCausalLM.from_pretrained(self.set["model"], revision=self.revision, dtype=self.precision(),
                                                    device_map="cuda")
        return PeftModel.from_pretrained(base, str(adapter), is_trainable=trainable) if adapter else base

    @staticmethod
    def render(tok, messages: list[dict]) -> str:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    # -- answers

    def generate(self, model, tok, tasks: list[dict], prompts: list[list[dict]], temperature: float = 0.0) -> list[str]:
        import torch
        texts = [self.render(tok, p) for p in prompts]
        # No right answer is much longer than what it repairs; the limit only cuts runaway replies.
        limits = [96 + 2 * len(tok(t["start"] or t["prompt"][-1]["content"]).input_ids) for t in tasks]
        room = [len(ids) + limit for ids, limit in zip(tok(texts, add_special_tokens=False).input_ids, limits)]
        order = sorted(range(len(texts)), key=lambda i: -room[i])
        how = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0) if temperature else dict(do_sample=False)
        out, at, budget, began = [""] * len(texts), 0, 64_000, time.monotonic()
        model.eval()
        while at < len(order):
            part = order[at:at + max(1, min(96, budget // room[order[at]]))]  # longest first, so later batches grow
            batch = tok([texts[i] for i in part], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            try:
                with torch.inference_mode():
                    ids = model.generate(**batch, max_new_tokens=min(1024, max(limits[i] for i in part)),
                                         pad_token_id=tok.pad_token_id, **how)
            except torch.OutOfMemoryError:
                if len(part) == 1:
                    raise
                budget = len(part) * room[part[0]] // 2
                torch.cuda.empty_cache()
                print(f"  out of memory: at most {budget} tokens a batch from here", flush=True)
                continue
            for i, text in zip(part, tok.batch_decode(ids[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)):
                out[i] = text
            at += len(part)
            if at == len(order) or at * 5 // len(order) > (at - len(part)) * 5 // len(order):
                print(f"  answered {at}/{len(order)} in {time.monotonic() - began:.0f}s", flush=True)
        return out

    def score(self, model, tok, stage: str, arm: str, shots: bool = False) -> dict:
        rows = []
        for split, tasks in (("dev", self.dev), ("sealed", self.exam)):
            prompts = factory.with_memory(tasks, self.train, self.set["shots"]) if shots else [t["prompt"] for t in tasks]
            rows += score(tasks, self.generate(model, tok, tasks, prompts), split)
        factory._write(self.out / stage / f"{arm}.jsonl", rows)
        got = {s: {"reward": rate(part), "exact": rate(part, "exact")} for s in ("dev", "sealed")
               if (part := [r for r in rows if r["split"] == s])}
        print(f"  {arm}: {json.dumps(got)}", flush=True)
        return got

    # -- stages

    def check(self) -> dict:
        """The data is intact, and this machine's shell judges the references as the last one did."""
        import importlib.metadata as meta

        import torch
        from huggingface_hub import model_info

        tasks = [*self.train, *self.dev, *self.exam]
        with ThreadPoolExecutor(8) as pool:
            good = list(pool.map(lambda t: env.reward(t["check"], t["solution"]) == 1.0 and env.reward(t["check"], t["start"]) == 0.0, tasks))
        if good.count(False) > len(tasks) // 100:
            raise SystemExit(f"harvest: this machine refuses {good.count(False)} of {len(tasks)} tasks; its bash differs too much")
        return {
            "revision": self.set["revision"] or model_info(self.set["model"]).sha,
            "data_sha256": sha256(self.home / "data/sft.jsonl"), "sealed_sha256": sha256(self.home / "data/tasks/sealed.jsonl"),
            "train": len(self.train), "dev": len(self.dev), "sealed": len(self.exam), "judged_differently_here": good.count(False),
            "gpu": torch.cuda.get_device_name(),
            "versions": {p: meta.version(p) for p in ("torch", "transformers", "peft", "trl")},
        }

    def base(self) -> dict:
        tok, model = self.tokenizer(), self.model()
        got = {"alone": self.score(model, tok, "base", "alone")}
        if self.set["shots"]:
            got["with_factory"] = self.score(model, tok, "base", "with_factory", shots=True)
        return got

    def own(self) -> dict:
        """The environment trains and asks its own kind of model; the exam and the judge stay the factory's."""
        import importlib.util
        folder = self.home / "data/trainer"
        spec = importlib.util.spec_from_file_location("trainer", folder / "__init__.py", submodule_search_locations=[str(folder)])
        trainer = sys.modules["trainer"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(trainer)
        work = self.out / "own/model"
        shutil.rmtree(work, ignore_errors=True)
        made = trainer.train(work, {**self.set, "revision": self.revision, "held_out": sorted({factory.evidence(t) for t in self.dev})})
        rows = []
        for split, tasks in (("dev", self.dev), ("sealed", self.exam)):
            rows += score(tasks, trainer.answer(work, [t["prompt"] for t in tasks]), split)
        factory._write(self.out / "own/own.jsonl", rows)
        got = {s: {"reward": rate([r for r in rows if r["split"] == s])} for s in ("dev", "sealed")}
        print(f"  own: {json.dumps(got)}", flush=True)
        return {**(made or {}), "own": got}

    def _amp(self) -> dict:
        import torch
        native = self.precision() is torch.bfloat16
        return {"bf16": native, "fp16": not native}

    def sft(self) -> dict:
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from trl import SFTConfig, SFTTrainer

        tok = self.tokenizer()
        # Rows beyond the tasks (taught fixes, spread labels) are for imitation too; dev and unsampled tasks are not.
        tasks = {t["id"] for t in factory._tasks(self.home, "train")}
        keep = {t["id"] for t in self.train}
        rows, long = [], 0
        for r in factory._read(self.home / "data/sft.jsonl"):
            if r["meta"]["id"] in tasks and r["meta"]["id"] not in keep:
                continue
            row = {"prompt": self.render(tok, r["messages"][:-1]), "completion": r["messages"][-1]["content"] + tok.eos_token}
            if len(tok(row["prompt"] + row["completion"], add_special_tokens=False).input_ids) > self.set["max_tokens"]:
                long += 1
                continue
            rows.append(row)
        model = get_peft_model(self.model(), LoraConfig(r=self.set["rank"], lora_alpha=2 * self.set["rank"],
                                                        target_modules="all-linear", task_type="CAUSAL_LM"))
        steps = max(1, len(rows) * self.set["epochs"] // self.set["batch"])
        trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=Dataset.from_list(rows), args=SFTConfig(
            output_dir=str(self.out / "tmp"), seed=self.set["seed"], num_train_epochs=self.set["epochs"],
            per_device_train_batch_size=self.set["batch"], auto_find_batch_size=True, learning_rate=self.set["lr"],
            warmup_steps=max(1, steps // 20), lr_scheduler_type="cosine", train_sampling_strategy="group_by_length",
            max_length=None, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=max(1, steps // 40), save_strategy="no", report_to="none", disable_tqdm=True, **self._amp()))
        done = trainer.train()
        self._save(trainer.model, "sft")
        trainer.model.config.use_cache = True
        trainer.model.gradient_checkpointing_disable()
        return {"rows": len(rows), "left_out_long": long, "steps": done.global_step, "loss": round(done.training_loss, 4),
                "log": self._log(trainer, "loss"), "sft": self.score(trainer.model, tok, "sft", "sft")}

    def grpo(self) -> dict:
        from datasets import Dataset
        from trl import GRPOConfig, GRPOTrainer

        if not self.set["grpo_steps"]:
            return {"skipped": "grpo_steps is 0"}
        tok, model = self.tokenizer(), self.model(self.out / "sft/adapter", trainable=True)
        pool = sorted(self.train, key=lambda t: hashlib.sha256(f"grpo{t['id']}".encode()).digest())[:self.set["grpo_pool"]]
        n = 4
        many = [t for t in pool for _ in range(n)]
        got = [r["reward"] for r in score(many, self.generate(model, tok, many, [t["prompt"] for t in many], temperature=1.0), "pool")]
        passed = [sum(got[i * n:(i + 1) * n]) for i in range(len(pool))]
        mixed = [t for t, k in zip(pool, passed) if 0 < k < n]
        found = {"pool": len(pool), "never": passed.count(0), "sometimes": len(mixed), "always": passed.count(n)}
        print(f"  {json.dumps(found)}", flush=True)
        if len(mixed) < 32:
            return {"skipped": "too few tasks the model solves only sometimes", **found}
        rows = [{"prompt": self.render(tok, t["prompt"]), "check": json.dumps(t["check"], ensure_ascii=False)} for t in mixed]
        k, prompts = self.set["grpo_samples"], self.set["grpo_prompts"]
        trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=[env.trl_reward], train_dataset=Dataset.from_list(rows), args=GRPOConfig(
            output_dir=str(self.out / "tmp"), seed=self.set["seed"], max_steps=self.set["grpo_steps"], num_generations=k,
            # All answers of a step are generated together, then learned from one prompt at a time to save memory.
            per_device_train_batch_size=k, gradient_accumulation_steps=prompts, steps_per_generation=prompts, learning_rate=self.set["grpo_lr"],
            max_completion_length=384, temperature=1.0, warmup_steps=5, lr_scheduler_type="constant_with_warmup", max_grad_norm=0.5,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=5, save_strategy="no", report_to="none", disable_tqdm=True, **self._amp()))
        done = trainer.train()
        self._save(trainer.model, "grpo")
        return {**found, "steps": done.global_step, "log": self._log(trainer, "reward"), "grpo": self.score(trainer.model, tok, "grpo", "grpo")}

    def _save(self, model, stage: str) -> None:
        import torch
        bad = [n for n, p in model.named_parameters() if p.requires_grad and not torch.isfinite(p).all()]
        if bad:
            raise SystemExit(f"harvest: training diverged; {len(bad)} adapter tensors are not finite")
        model.save_pretrained(str(self.out / stage / "adapter"))

    @staticmethod
    def _log(trainer, key: str) -> list[list[float]]:
        return [[h["step"], round(float(h[k]), 4)] for h in trainer.state.log_history
                for k in (key, f"rewards/{env.trl_reward.__name__}/mean") if k in h][:80]


def stage(name: str, data: Path, out: Path) -> dict:
    done = out / name / "done.json"
    if name not in stages(json.loads((out / "run.json").read_text(encoding="utf-8"))):
        print(f"{name}: not part of this run", flush=True)
        return {}
    if name == "result":
        return result(out)
    if done.is_file():
        print(f"{name}: already done", flush=True)
        return json.loads(done.read_text(encoding="utf-8"))
    (out / name).mkdir(parents=True, exist_ok=True)
    began, over = time.monotonic(), threading.Event()

    def beat() -> None:  # a silent stage looks the same as a dead machine
        while not over.wait(60):
            print(f"  [{name} running for {time.monotonic() - began:.0f}s]", flush=True)

    threading.Thread(target=beat, daemon=True).start()
    try:
        summary = getattr(Run(data, out), name)()
    finally:
        over.set()
        shutil.rmtree(out / "tmp", ignore_errors=True)
    summary["seconds"] = round(time.monotonic() - began)
    write_atomic(done, json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--data", type=Path, required=True, help="factory directory holding data/")
    p.add_argument("--out", type=Path, required=True, help="run directory holding run.json")
    args = p.parse_args()
    got = stage(args.stage, args.data, args.out)
    print(json.dumps({k: v for k, v in got.items() if k not in ("log", "stages", "settings")}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
