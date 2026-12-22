"""Public Hugging Face datasets as records, read over the datasets-server API. No account, no download of the whole set.

    hf:owner/name[/config][:split]
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

API = "https://datasets-server.huggingface.co"
PAGE = 100  # the most rows one request returns


def get(url: str, tries: int = 9) -> dict:
    for turn in range(tries):
        pause = min(60, 2 ** turn)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "harvest"}), timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or turn + 1 == tries:
                raise SystemExit(f"harvest: Hugging Face answered {exc.code} for {url}") from exc
            told = exc.headers.get("Retry-After", "")  # 429: too many requests in the last minutes
            pause = max(pause, min(300, int(told))) if told.isdigit() else pause
        except (urllib.error.URLError, TimeoutError) as exc:
            if turn + 1 == tries:
                raise SystemExit(f"harvest: Hugging Face did not answer: {exc}") from exc
        time.sleep(pause)
    raise AssertionError("unreachable")


def rows(spec: str, limit: int = 20_000) -> list[dict]:
    """The records, class numbers replaced by their names. Above `limit`, evenly spaced pages of the split."""
    m = re.fullmatch(r"hf:([\w.\-]+/[\w.\-]+)(?:/([\w.\- ]+))?(?::([\w.\-]+))?", spec)
    if not m:
        raise SystemExit("harvest: write a dataset as hf:owner/name[/config][:split]")
    name, config, split = m.groups()
    ask = lambda route, **q: get(f"{API}/{route}?{urllib.parse.urlencode({'dataset': name, **q})}")  # noqa: E731
    splits = [s for s in ask("splits")["splits"] if config in (None, s["config"])]
    chosen = next((s for s in splits if s["split"] == split), None) if split else splits[0] if splits else None
    if not chosen:
        raise SystemExit(f"harvest: {name} has {', '.join(sorted({s['config'] + ':' + s['split'] for s in splits})) or 'no such config'}")
    where = {"config": chosen["config"], "split": chosen["split"]}
    first = ask("rows", **where, offset=0, length=PAGE)
    kinds = {f["name"]: f["type"].get("feature", f["type"]) if isinstance(f["type"], dict) else f["type"][0] for f in first["features"]}
    names = {k: t["names"] for k, t in kinds.items() if isinstance(t, dict) and t.get("_type") == "ClassLabel"}

    def named(key: str, v):
        if key in names and isinstance(v, list):
            return [named(key, x) for x in v]
        return names[key][v] if key in names and isinstance(v, int) and v >= 0 else v
    pages, wanted = -(-first["num_rows_total"] // PAGE), -(-limit // PAGE)
    offsets = [PAGE * (i * pages // min(pages, wanted)) for i in range(1, min(pages, wanted))]
    with ThreadPoolExecutor(4) as pool:
        got = [first, *pool.map(lambda o: ask("rows", **where, offset=o, length=PAGE), offsets)]
    return [{k: named(k, v) for k, v in r["row"].items()} for page in got for r in page["rows"]]
