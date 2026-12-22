"""A training ground for the model that does the data factory's reading.

Every public dataset below was labelled by somebody. Hide the labels and each becomes a
question with a known answer: which category does this record belong to, does it fit any of
them, and what would you call this group? A model trained on many such datasets is examined
only on datasets it has never seen, because that is the job: the next pile of raw data.

    python bench/curator.py OUT          # writes OUT/tasks.jsonl, an environment for `harvest factory load`
    harvest factory --dir HOME load OUT

The records stay with their owners; this script fetches them. Datasets with a
non-commercial or missing-permission licence are used in the exam only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harvest import env, hub  # noqa: E402

LEDGAR = ("Adjustments|Agreements|Amendments|Anti-Corruption Laws|Applicable Laws|Approvals|Arbitration|Assignments|Assigns|Authority|"
          "Authorizations|Base Salary|Benefits|Binding Effects|Books|Brokers|Capitalization|Change In Control|Closings|Compliance With Laws|"
          "Confidentiality|Consent To Jurisdiction|Consents|Construction|Cooperation|Costs|Counterparts|Death|Defined Terms|Definitions|"
          "Disability|Disclosures|Duties|Effective Dates|Effectiveness|Employment|Enforceability|Enforcements|Entire Agreements|Erisa|"
          "Existence|Expenses|Fees|Financial Statements|Forfeitures|Further Assurances|General|Governing Laws|Headings|Indemnifications|"
          "Indemnity|Insurances|Integration|Intellectual Property|Interests|Interpretations|Jurisdictions|Liens|Litigations|Miscellaneous|"
          "Modifications|No Conflicts|No Defaults|No Waivers|Non-Disparagement|Notices|Organizations|Participations|Payments|Positions|"
          "Powers|Publicity|Qualifications|Records|Releases|Remedies|Representations|Sales|Sanctions|Severability|Solvency|Specific Performance|"
          "Submission To Jurisdiction|Subsidiaries|Successors|Survival|Tax Withholdings|Taxes|Terminations|Terms|Titles|Transactions With Affiliates|"
          "Use Of Proceeds|Vacations|Venues|Vesting|Waiver Of Jury Trials|Waivers|Warranties|Withholdings").split("|")
MEDICAL = dict(zip("12345", ("neoplasms", "digestive system diseases", "nervous system diseases", "cardiovascular diseases", "general pathological conditions")))
FINANCE = ["Analyst Update", "Fed | Central Banks", "Company | Product News", "Treasuries | Corporate Debt", "Dividend", "Earnings", "Energy | Oil",
           "Financials", "Currencies", "General News | Opinion", "Gold | Metals | Materials", "IPO", "Legal | Regulation", "M&A | Investments", "Macro",
           "Markets", "Politics", "Personnel Change", "Stock Commentary", "Stock Movement"]
BIOS = ("accountant architect attorney chiropractor comedian composer dentist dietitian dj filmmaker interior_designer journalist model nurse painter "
        "paralegal pastor personal_trainer photographer physician poet professor psychologist rapper software_engineer surgeon teacher yoga_teacher").split()
LANGUAGES = dict(ar="Arabic", bg="Bulgarian", de="German", el="Greek", en="English", es="Spanish", fr="French", hi="Hindi", it="Italian", ja="Japanese",
                 nl="Dutch", pl="Polish", pt="Portuguese", ru="Russian", sw="Swahili", th="Thai", tr="Turkish", ur="Urdu", vi="Vietnamese", zh="Chinese")
STARS = {"1 star": "1 star", "2 star": "2 stars", "3 stars": "3 stars", "4 stars": "4 stars", "5 stars": "5 stars"}
ARXIV = {"math.AC": "commutative algebra", "cs.CV": "computer vision", "cs.AI": "artificial intelligence", "cs.SY": "systems and control",
         "math.GR": "group theory", "cs.CE": "computational engineering", "cs.PL": "programming languages", "cs.IT": "information theory",
         "cs.DS": "data structures and algorithms", "cs.NE": "neural and evolutionary computing", "math.ST": "statistics theory"}
PATENTS = {"General tagging of new or cross-sectional technology": "New or cross-sectional technology"}
STACKOVERFLOW = {"0": "Python", "1": "not Python"}

# (dataset, text fields, label field, names to use instead of the dataset's own or a split that lists them, fields a row must match)
TRAIN = [
    ("hf:mteb/amazon_massive_scenario/en:train", "text", "label_text", None), ("hf:mteb/amazon_massive_intent/en:train", "text", "label_text", None),
    ("hf:mteb/amazon_massive_scenario/es:train", "text", "label_text", None), ("hf:mteb/amazon_massive_intent/de:train", "text", "label_text", None),
    ("hf:clinc/clinc_oos/plus:train", "text", "intent", {"oos": None}), ("hf:DeepPavlov/hwu64/default:train", "utterance", "label", "hf:DeepPavlov/hwu64/intents:intents"),
    ("hf:DeepPavlov/snips/default:train", "utterance", "label", "hf:DeepPavlov/snips/intents:intents"),
    ("hf:SetFit/20_newsgroups:train", "text", "label_text", None), ("hf:SetFit/bbc-news:train", "text", "label_text", None),
    ("hf:fancyzhx/ag_news:train", "text", "label", {"Sci/Tech": "Science and technology"}), ("hf:fancyzhx/dbpedia_14:train", "title,content", "label", None),
    ("hf:community-datasets/yahoo_answers_topics:train", "question_title,question_content", "topic", None),
    ("hf:heegyu/news-category-dataset:train", "headline,short_description", "category", None), ("hf:okite97/news-data:train", "Title,Excerpt", "Category", None),
    ("hf:zeroshot/twitter-financial-news-topic:train", "text", "label", dict(enumerate(FINANCE))),
    ("hf:zeroshot/twitter-financial-news-sentiment:train", "text", "label", {0: "bearish", 1: "bullish", 2: "neutral"}),
    ("hf:SetFit/TREC-QC:train", "text", "label_text", None), ("hf:SetFit/student-question-categories:train", "text", "label_text", None),
    ("hf:launch/open_question_type:train", "question", "resolve_type", None), ("hf:databricks/databricks-dolly-15k:train", "instruction", "category", None),
    ("hf:google-research-datasets/go_emotions/simplified:train", "text", "labels", None), ("hf:dair-ai/emotion/split:train", "text", "label", None),
    ("hf:cardiffnlp/tweet_eval/emotion:train", "text", "label", None), ("hf:cardiffnlp/tweet_eval/irony:train", "text", "label", None),
    ("hf:cardiffnlp/tweet_eval/offensive:train", "text", "label", None), ("hf:SetFit/sst5:train", "text", "label_text", None),
    ("hf:cornell-movie-review-data/rotten_tomatoes:train", "text", "label", {"neg": "negative review", "pos": "positive review"}),
    ("hf:Yelp/yelp_review_full/yelp_review_full:train", "text", "label", STARS), ("hf:mteb/amazon_counterfactual/en:train", "text", "label_text", None),
    ("hf:mteb/toxic_conversations_50k:train", "text", "label_text", None), ("hf:SetFit/hate_speech18:train", "text", "label_text", {"noHate": "no hate", "idk/skip": None, "relation": None}),
    ("hf:tdavidson/hate_speech_offensive:train", "tweet", "class", None), ("hf:ucirvine/sms_spam:train", "sms", "label", {"ham": "not spam"}),
    ("hf:SetFit/enron_spam:train", "text", "label_text", {"ham": "not spam"}), ("hf:SetFit/subj:train", "text", "label_text", None),
    ("hf:papluca/language-identification:train", "text", "labels", LANGUAGES), ("hf:ccdv/arxiv-classification:train", "text", "label", ARXIV),
    ("hf:LabHC/bias_in_bios:train", "hard_text", "profession", dict(enumerate(BIOS))),
    ("hf:marksverdhei/clickbait_title_classification:train", "title", "clickbait", {0: "news headline", 1: "clickbait"}),
    ("hf:SetFit/onestop_english:train", "text", "label_text", {"Advance": "Advanced"}), ("hf:nyu-mll/glue/cola:train", "sentence", "label", None),
    ("hf:c17hawke/stackoverflow-dataset:train", "text", "label", STACKOVERFLOW),
]
EXAM = [
    ("hf:legacy-datasets/banking77:test", "text", "label", None),
    ("hf:bitext/Bitext-customer-support-llm-chatbot-training-dataset:train", "instruction", "intent", None),
    ("hf:bitext/Bitext-retail-banking-llm-chatbot-training-dataset:train", "instruction", "intent", None),
    ("hf:PolyAI/minds14/en-US:train", "english_transcription", "intent_class", None),
    ("hf:Console-AI/IT-helpdesk-synthetic-tickets:train", "subject,description", "category", None),
    ("hf:KameronB/synthetic-it-callcenter-tickets:train", "short_description,content", "category", None),
    ("hf:Tobi-Bueck/customer-support-tickets:train", "subject,body", "queue", None),
    ("hf:rjac/e-commerce-customer-support-qa:train", "conversation", "issue_area", None),
    ("hf:milesbutler/consumer_complaints:train", "Consumer Complaint", "Issue", None),
    ("hf:TimSchopf/medical_abstracts:train", "medical_abstract", "condition_label", MEDICAL),
    ("hf:gretelai/symptom_to_diagnosis:train", "input_text", "output_text", None),
    ("hf:SetFit/ade_corpus_v2_classification:train", "text", "label_text", {"Related": "reports a side effect", "Not-Related": "no side effect"}),
    ("hf:armanc/pubmed-rct20k:train", "text", "label", None), ("hf:coastalcph/lex_glue/ledgar:train", "text", "label", dict(enumerate(LEDGAR))),
    ("hf:ccdv/patent-classification/abstract:train", "text", "label", PATENTS), ("hf:christopher/rosetta-code:train", "code", "language_name", None),
    ("hf:climatebert/climate_sentiment:train", "text", "label", None), ("hf:climatebert/environmental_claims:train", "text", "label",
                                                                       {"yes": "environmental claim", "no": "no environmental claim"}),
    ("hf:jackhhao/jailbreak-classification:train", "prompt", "type", None), ("hf:ahmedheakl/resume-atlas:train", "Text", "Category", None),
    ("hf:QCRI/CrisisBench-english/humanitarian:train", "text", "class_label", None), ("hf:google-research-datasets/poem_sentiment:train", "verse_text", "label", None),
    ("hf:HuggingFaceH4/no_robots:train", "prompt", "category", None), ("hf:mlburnham/dem_rep_party_platform_topics:train", "premise", "target", None, {"entailment": 0}),
]
SORTED = ("clinc/", "legacy-datasets/banking77", "bitext/", "ahmedheakl/")  # stored by category, so more pages are needed to meet them all
MOST = 60  # categories offered at once; a longer list is a random part of it that holds the answer
FEWEST = 4  # records a category needs to be used


def fetch(source: tuple, limit: int, cache: Path) -> list[tuple[str, str]]:
    spec, text, label, names, must = *source, *({},)[len(source) - 4:]
    kept = cache / (hashlib.sha256(json.dumps([spec, text, label, str(names), limit, *([must] if must else [])]).encode()).hexdigest()[:16] + ".json")
    if kept.is_file():
        return [tuple(r) for r in json.loads(kept.read_text(encoding="utf-8"))]
    if isinstance(names, str):
        names = {int(r["id"]): r["name"] for r in hub.rows(names)}
    out = []
    for r in hub.rows(spec, limit):
        if any(r[k] != v for k, v in must.items()):
            continue
        said = r[label]
        if isinstance(said, list):  # several labels at once are not one category
            if len(said) != 1:
                continue
            said = said[0]
        if names:
            said = names.get(said, names.get(str(said), said if isinstance(said, str) else None))
        body = "\n".join(str(r[f]) for f in text.split(",") if r.get(f))
        if said not in (None, "") and len(body.split()) > 1:
            out.append((body, " ".join(str(said).split())))
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def readable(name: str) -> str:
    """`declined_card_payment`, `BookRestaurant` -> words."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name.replace("_", " ")).strip()


def tasks_of(source: tuple, pairs: list[tuple[str, str]], side: str, sort: int, group: int, time: str) -> list[dict]:
    where = source[0].removeprefix("hf:")
    rng = random.Random(where)
    if rng.random() < 0.5 or side == "sealed":  # raw data has names in every style; the exam uses words
        pairs = [(t, readable(n)) for t, n in pairs]
    by: dict[str, list[str]] = defaultdict(list)
    for t, n in dict.fromkeys(pairs):
        by[n].append(t)
    by = {n: ts for n, ts in by.items() if len(ts) >= FEWEST}
    names = sorted(by)
    if len(names) < 2 or len({env.clean_label(n) for n in names}) < len(names) or any(n.isdigit() for n in names):
        raise SystemExit(f"{where}: unusable categories {names[:10]}")
    for ts in by.values():
        rng.shuffle(ts)
    base = {"group": where, "time": time, "split": side}
    out, used = [], Counter()

    def offer(right: str, n: int) -> list[str]:
        others = [x for x in names if x != right]
        rng.shuffle(others)
        listed = [right, *others[:n - 1]]
        rng.shuffle(listed)
        return listed

    turn = names * (sort // len(names) + 1)
    rng.shuffle(turn)
    for i, right in enumerate(turn[:sort]):
        if used[right] >= len(by[right]) - 2:
            continue
        text = by[right][used[right]]
        used[right] += 1
        size = min(len(names), MOST)
        if side == "train" and size > 3 and rng.random() < 0.4:
            size = rng.randint(3, size)
        listed, answer = offer(right, size), right
        if len(names) >= 4 and i % 8 == 0:  # the category is missing, as it is when a pile holds something new
            listed.remove(right)
            answer = env.NONE
        examples = []
        if side == "train" and rng.random() < 0.5 and answer != env.NONE:  # later a person will have confirmed a few
            for name in rng.choices([right, *listed], k=rng.randint(1, 4)):
                examples.append((by[name][-1 - rng.randrange(2)], name))
        out.append({"prompt": env.sort_prompt(text, listed, examples), "solution": answer, "check": {"kind": "label", "reference": answer}, **base})
    for i in range(group if len(names) >= 4 else 0):
        right = names[(i * 7919 + len(where)) % len(names)]
        shown = rng.sample(by[right], min(len(by[right]), rng.randint(4, 8)))
        if len(shown) > 5 and rng.random() < 0.4:  # a found group is rarely pure
            shown[rng.randrange(len(shown))] = rng.choice(by[rng.choice(names)])
        known = [n for n in offer(right, rng.randint(1, min(len(names), 30))) if n != right]
        if i % 3 == 0:  # the group was split in two: the right answer is the name it already has
            known.insert(rng.randrange(len(known) + 1), right)
            check = {"kind": "label", "reference": right}
        else:
            check = {"kind": "name", "reference": right, "taken": known}
        out.append({"prompt": env.name_prompt(shown, known), "solution": right, "check": check, **base})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--sort", type=int, default=300, help="records to sort per training dataset")
    p.add_argument("--group", type=int, default=40, help="groups to name per training dataset")
    p.add_argument("--rows", type=int, default=1200, help="records fetched per dataset")
    p.add_argument("--cache", type=Path, help="keep fetched records here")
    args = p.parse_args()
    cache = args.cache or args.out / "cache"
    plan = [(s, "train") for s in TRAIN] + [(s, "sealed") for s in EXAM]
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda x: fetch(x[0], args.rows * (5 if x[0][0].removeprefix("hf:").startswith(SORTED) else 1), cache), plan))
    tasks = []
    for n, ((source, side), pairs) in enumerate(zip(plan, found)):
        # Every ninth training dataset is marked newest, so models are compared on datasets they were not trained on.
        time = "2" if side == "train" and n % 9 == 4 else "1"
        got = tasks_of(source, pairs, side, *((args.sort, args.group) if side == "train" else (40, 8)), time)
        tasks += got
        kinds = Counter("none" if t["solution"] == env.NONE else t["check"]["kind"] for t in got)
        print(f"{side:6} {'dev' if time == '2' else '   '} {source[0][3:]:75} {len(pairs):5} records {len({n for _, n in pairs}):4} categories  {dict(kinds)}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "tasks.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks)
    print(json.dumps({"tasks": Counter(t["split"] for t in tasks), "out": str(args.out)}))


if __name__ == "__main__":
    main()
