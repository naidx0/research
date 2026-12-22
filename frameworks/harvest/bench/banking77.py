"""How well does the factory label data it was told almost nothing about?

BANKING77: 10,003 bank customer messages in 77 kinds, and 3,080 test messages (CC-BY-4.0,
PolyAI). The labels are removed, the factory picks which messages to ask about, and only
those answers are given back. The rest is spread, a small CPU classifier is trained on
the result and scored on the official test set, against labelling the same number at random.

    python bench/banking77.py [--dir FOLDER] [--budgets 154,308,770]

With --labeller MODEL nobody labels anything. The model sorts the records, once into the 77
names a person would have listed and once into names it came up with itself. Invented names
are matched to real kinds by majority, which only the scoring does.

    python bench/banking77.py --labeller pure3si-curator [--url URL]

With --asked N as well, a person first answers the N records `queue` picks, and the model sees
the most similar of those next to each record it sorts.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import tempfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harvest import curate, factory, mine  # noqa: E402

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


def by_model(home: Path, mined: dict, truth: dict[str, str], test: list[tuple[str, str]], args) -> None:
    key = lambda t: " ".join(t.split())  # noqa: E731
    given = {y.replace("_", " "): y for y in set(truth.values())}
    for who, own in (("names from a person", False),) if args.asked else (("names from a person", False), ("names from the model", True)):
        place = home / (f"asked{args.asked}" if args.asked else "own" if own else "given")
        if not (place / "patterns.json").is_file():
            factory.save(place, mined)
            if args.asked:
                factory.queue(place, args.asked, place / "q.csv")
                with open(place / "q.csv", encoding="utf-8", newline="") as fh:
                    answers = [{**r, "label": truth[key(r["text"])].replace("_", " ")} for r in csv.DictReader(fh)]
                with open(place / "q.csv", "w", encoding="utf-8", newline="") as fh:
                    w = csv.DictWriter(fh, answers[0].keys())
                    w.writeheader()
                    w.writerows(answers)
                factory.answer(place, place / "q.csv")
        named = curate.names(place, args.labeller, args.url)["names"] if own else sorted(given)
        got = curate.label(place, args.labeller, args.url, named, args.workers)
        cases = factory.load(place)[1]
        text = {c["id"]: c["text"] for c in cases}
        told = factory.decisions(place, cases)[1]
        said = [(text[c], g["label"], g["confidence"] or 0.0, truth[key(text[c])]) for c, g in factory.guesses(place).items()
                if g["label"] and c not in told]
        if own:
            seen: dict[str, Counter] = defaultdict(Counter)
            for _, name, _, real in said:
                seen[name][real] += 1
            given_name = {name: kinds.most_common(1)[0][0] for name, kinds in seen.items()}
        else:
            given_name = given
        said.sort(key=lambda r: -r[2])
        right = [given_name[name] == real for _, name, _, real in said]
        print(json.dumps({
            "asked": len(told), "who": who, "names": len(named), "labelled": len(said), "of": len(text), "seconds": got["seconds"],
            "labels_right": round(sum(right) / len(right), 3),
            "right_by_confidence": [round(sum(part) / len(part), 3) for i in range(5) if (part := right[i * len(right) // 5:(i + 1) * len(right) // 5])],
            "accuracy": score([(t, given_name[name]) for t, name, _, _ in said] + [(text[c], given_name[name]) for c, name in told.items()], test)}),
            flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--labeller", help="a model that names and labels the records")
    p.add_argument("--url", default="http://localhost:11434/v1")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--home", type=Path, help="keep the labelling here, so a second run goes on from it")
    p.add_argument("--records", type=int, default=0, help="use only this many records, for a quick look")
    p.add_argument("--asked", type=int, default=0, help="records a person labels first")
    p.add_argument("--dir", type=Path, default=Path(tempfile.gettempdir()) / "banking77")
    p.add_argument("--budgets", default="154,308,770")
    p.add_argument("--confidence", type=float, default=0.8)
    args = p.parse_args()
    train, test = rows(args.dir, "train"), rows(args.dir, "test")
    truth = {" ".join(t.split()): y for t, y in train}
    key = lambda t: " ".join(t.split())  # noqa: E731
    if args.records:
        train = random.Random(0).sample(train, args.records)
    print(json.dumps({"all_labels": len(train), "accuracy": score(train, test)}), flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "unlabelled.csv"
        with open(source, "w", encoding="utf-8", newline="") as fh:
            csv.writer(fh).writerows([["text"], *([t] for t, _ in train)])
        mined = mine.records(source, "text", sealed_frac=0)  # the official test set is the sealed part
        if args.labeller:
            by_model(args.home or Path(tmp), mined, truth, test, args)
            return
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
