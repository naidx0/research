"""How well does the factory label data it was told almost nothing about?

BANKING77: 10,003 bank customer messages in 77 kinds, and 3,080 test messages (CC-BY-4.0,
PolyAI). The labels are removed, the factory picks which messages to ask about, and only
those answers are given back. The rest is spread, a small CPU classifier is trained on
the result and scored on the official test set, against labelling the same number at random.

    python bench/banking77.py [--dir FOLDER] [--budgets 154,308,770]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harvest import factory, mine  # noqa: E402

URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/{}.csv"


def rows(folder: Path, split: str) -> list[tuple[str, str]]:
    path = folder / f"{split}.csv"
    if not path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL.format(split), path)
    with open(path, encoding="utf-8", newline="") as fh:
        return [(r["text"], r["category"]) for r in csv.DictReader(fh)]


def score(train: list[tuple[str, str]], test: list[tuple[str, str]]) -> float:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC

    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))
    model = LinearSVC().fit(vec.fit_transform([t for t, _ in train]), [y for _, y in train])
    guess = model.predict(vec.transform([t for t, _ in test]))
    return round(sum(g == y for g, (_, y) in zip(guess, test)) / len(test), 3)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, default=Path(tempfile.gettempdir()) / "banking77")
    p.add_argument("--budgets", default="154,308,770")
    p.add_argument("--confidence", type=float, default=0.8)
    args = p.parse_args()
    train, test = rows(args.dir, "train"), rows(args.dir, "test")
    truth = {" ".join(t.split()): y for t, y in train}
    key = lambda t: " ".join(t.split())  # noqa: E731
    print(json.dumps({"all_labels": len(train), "accuracy": score(train, test)}), flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "unlabelled.csv"
        with open(source, "w", encoding="utf-8", newline="") as fh:
            csv.writer(fh).writerows([["text"], *([t] for t, _ in train)])
        mined = mine.records(source, "text", sealed_frac=0)  # the official test set is the sealed part
        for budget in map(int, args.budgets.split(",")):
            home = Path(tmp) / f"b{budget}"
            factory.save(home, mined)
            factory.queue(home, budget, home / "q.csv")
            with open(home / "q.csv", encoding="utf-8", newline="") as fh:
                asked = list(csv.DictReader(fh))
            with open(home / "q.csv", "w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, asked[0].keys())
                w.writeheader()
                w.writerows({**r, "label": truth[key(r["text"])]} for r in asked)
            factory.answer(home, home / "q.csv")
            built = factory.build(home, confidence=args.confidence)
            with open(home / "data/sft.jsonl", encoding="utf-8") as fh:
                sft = [json.loads(line) for line in fh]
            labelled = [(r["messages"][1]["content"], r["messages"][2]["content"], r["meta"]["origin"]) for r in sft]
            spread = [(t, y) for t, y, o in labelled if o == "spread"]
            confirmed = [(t, y) for t, y, o in labelled if o == "confirmed"]
            chance = [score(random.Random(s).sample(train, budget), test) for s in range(5)]
            print(json.dumps({
                "asked": budget, "kinds_found": len({y for _, y in confirmed}), "spread": len(spread),
                "spread_right": round(sum(truth[key(t)] == y for t, y in spread) / max(1, len(spread)), 3),
                "own_estimate": (built["spread_check"] or {}).get("precision"),
                "accuracy": {"factory": score([(t, y) for t, y, _ in labelled], test), "asked_only": score(confirmed, test),
                             "random_same_number": round(sum(chance) / len(chance), 3)}}), flush=True)


if __name__ == "__main__":
    main()
