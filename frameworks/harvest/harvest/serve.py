"""Put a trained run to work on this computer: adapter + base model -> one model in Ollama.

The merge needs torch and transformers, which the rest of harvest does not, so it runs in a
throwaway environment made by uv with the versions the run was trained with. llama.cpp's
converter, at a pinned commit, turns the result into the file format Ollama reads. The chat
template is taken from the tokenizer exactly as training used it; a template that differs by
a line can cost a small model most of what it learned.

A model that lost its training on the way still answers fluently. So the installed copy takes
part of the exam again, and one that falls short of the score it had on the GPU is removed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import env as rewards
from . import factory, train

SYSTEM, USER = "«system»", "«user»"
LLAMA_CPP = "7b923e60af99239b876f33c192b736623ab573cf"  # v1.2.0
FORMATS = ("q8_0", "f16")
URL = "http://localhost:11434/v1"
AGAIN = 60  # exam tasks the installed copy repeats
SHORT = 0.1  # how much lower it may score; rounding the weights moves a few answers either way


def modelfile(rendered: str, stop: str) -> str:
    """Ollama's description of the merged model, from one conversation the tokenizer rendered."""
    if rendered.count(SYSTEM) != 1 or rendered.count(USER) != 1:
        raise SystemExit("harvest: this model's chat template does not hold one system and one user message")
    template = rendered.replace(SYSTEM, "{{ .System }}").replace(USER, "{{ .Prompt }}")
    return f'FROM model.gguf\nTEMPLATE """{template}{{{{ .Response }}}}"""\nPARAMETER stop {json.dumps(stop)}\nPARAMETER temperature 0\n'


def merge(run: Path, out: Path) -> None:
    """Runs inside the throwaway environment."""
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    result = json.loads((run / "result.json").read_text(encoding="utf-8"))
    base = {"revision": result["revision"]}
    tok = AutoTokenizer.from_pretrained(result["model"], **base)
    model = AutoModelForCausalLM.from_pretrained(result["model"], dtype=torch.float16, low_cpu_mem_usage=True, **base)
    PeftModel.from_pretrained(model, str(run / "adapter")).merge_and_unload().save_pretrained(str(out), safe_serialization=True)
    # Merging changes weights only. The base model's own files are what converters are written for.
    original = Path(snapshot_download(result["model"], **base, allow_patterns=["*.json", "*.txt"]))
    for f in described(original):
        shutil.copy(f, out / f.name)
    text = train.Run.render(tok, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}])
    (out / "Modelfile").write_text(modelfile(text, tok.eos_token), encoding="utf-8", newline="\n")


def described(folder: Path) -> list[Path]:
    """The files that describe a model. The folder is a shared cache: the untrained weights lie next to them."""
    return [f for f in sorted(folder.iterdir()) if f.suffix in (".json", ".txt")
            and not f.name.endswith(".index.json") and f.name != "generation_config.json"]


def again(run: Path, name: str, url: str = URL) -> dict | None:
    """Repeat part of the exam on the installed copy. None if the run lies outside its factory directory."""
    home = run.resolve().parent.parent
    if not (home / "data/tasks/sealed.jsonl").is_file():
        return None
    exam = {t["id"]: t for t in factory._tasks(home, "sealed")}
    trained = json.loads((run / "result.json").read_text(encoding="utf-8"))["trained"]
    rows = [r for r in factory._read(run / trained / f"{trained}.jsonl") if r["split"] == "sealed" and r["task"] in exam]
    rows = sorted(rows, key=lambda r: r["task"])[:AGAIN]
    if not rows:
        return None
    with ThreadPoolExecutor(4) as pool:
        said = list(pool.map(lambda r: factory.ask(url, name, exam[r["task"]]["prompt"], 0.0, 0, False), rows))
    here = [rewards.reward(exam[r["task"]]["check"], x) for r, x in zip(rows, said)]
    return {"tasks": len(rows), "on_the_gpu": round(sum(r["reward"] for r in rows) / len(rows), 3), "here": round(sum(here) / len(here), 3)}


def converter() -> Path:
    """llama.cpp's convert_hf_to_gguf.py with the package it needs, kept in the user's cache."""
    home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "harvest" / f"llama.cpp-{LLAMA_CPP[:12]}"
    if not (home / "convert_hf_to_gguf.py").is_file():
        home.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=home.parent) as tmp:
            pack, _ = urllib.request.urlretrieve(f"https://codeload.github.com/ggml-org/llama.cpp/zip/{LLAMA_CPP}", f"{tmp}/l.zip")
            with zipfile.ZipFile(pack) as z:
                top = f"llama.cpp-{LLAMA_CPP}/"
                z.extractall(tmp, [n for n in z.namelist() if n.startswith((top + "convert_hf_to_gguf.py", top + "conversion/", top + "gguf-py/"))])
            shutil.rmtree(home, ignore_errors=True)
            shutil.move(f"{tmp}/{top}", home)
    return home / "convert_hf_to_gguf.py"


def install(run: Path, name: str, quantize: str = "q8_0") -> dict:
    """Merge a finished run and give it to the local Ollama as `name`."""
    if not (run / "result.json").is_file():
        raise SystemExit(f"harvest: {run} is not a finished run; it has no result.json")
    result = json.loads((run / "result.json").read_text(encoding="utf-8"))
    if result.get("trained") == "own":
        raise SystemExit(f"harvest: the environment's own trainer made this model, so Ollama cannot run it; it is in {run / 'own/model'}")
    if train.sha256(run / "adapter/adapter_model.safetensors") != result["adapter_sha256"]:
        raise SystemExit("harvest: the adapter is not the one this run was scored with")
    missing = [tool for tool in ("uv", "ollama") if not shutil.which(tool)]
    if missing:
        raise SystemExit(f"harvest: install {' and '.join(missing)} first (https://docs.astral.sh/uv, https://ollama.com)")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent), "PYTHONUTF8": "1"}
    env.pop("PYTHONHOME", None)
    packages = ["torch", "accelerate", "sentencepiece", "protobuf", "pyyaml", *(f"{p}=={result['versions'][p]}" for p in ("transformers", "peft"))]
    python = ["uv", "run", "--no-project", "--python", "3.12", *(x for p in packages for x in ("--with", p)), "python"]
    with tempfile.TemporaryDirectory(prefix="harvest-serve-") as tmp:
        for step, command in (("merge", [*python, "-m", "harvest.serve", str(run.resolve()), tmp]),
                              ("conversion", [*python, str(converter()), tmp, "--outfile", f"{tmp}/model.gguf", "--outtype", quantize]),
                              ("import into Ollama", ["ollama", "create", name, "-f", "Modelfile"])):
            if code := subprocess.run(command, env=env, cwd=tmp, stdout=sys.stderr).returncode:
                raise SystemExit(f"harvest: the {step} failed with exit code {code}; its message is above")
    exam = again(run, name)
    if exam and exam["here"] < exam["on_the_gpu"] - SHORT:
        subprocess.run(["ollama", "rm", name], stdout=sys.stderr)
        raise SystemExit(f"harvest: the installed copy scores {exam['here']:.0%} where the trained model scored {exam['on_the_gpu']:.0%}, "
                         "so it was removed")
    return {"model": name, "url": URL, "from": result["model"], "trained": result["trained"],
            "adapter_sha256": result["adapter_sha256"], "quantize": quantize, "exam_again": exam}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    merge(args.run, args.out)
