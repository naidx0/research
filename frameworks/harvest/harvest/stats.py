"""Harness telemetry from the index: volume, tools, models, projects and training yield."""

from __future__ import annotations

from collections import Counter, defaultdict


def _project(cwd: str | None) -> str:
    return (cwd or "?").replace("\\", "/").rstrip("/").rsplit("/", 1)[-1] or "?"


def summarize(rows: list[dict], top: int = 15) -> dict:
    harness: dict[str, Counter] = defaultdict(Counter)
    span: dict[str, list[str]] = {}
    tools: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    models: Counter[str] = Counter()
    projects: Counter[str] = Counter()
    yield_: Counter[str] = Counter()
    risks: Counter[str] = Counter()
    redactions: Counter[str] = Counter()
    for r in rows:
        h, s, m = r["harness"], r.get("signals") or {}, r.get("metrics") or {}
        c = harness[h]
        c["subagent_runs" if r.get("subagent") else "sessions"] += 1
        c["steps"] += m.get("total_steps", 0)
        c["tool_calls"] += s.get("tool_calls", 0)
        c["tool_errors"] += s.get("tool_errors", 0)
        c["prompt_tokens"] += m.get("total_prompt_tokens", 0)
        c["output_tokens"] += m.get("total_completion_tokens", 0)
        c["cost_usd_milli"] += round(m.get("total_cost_usd", 0) * 1000)
        if day := (r.get("started_at") or "")[:10]:
            lo, hi = span.get(h, [day, day])
            span[h] = [min(lo, day), max(hi, day)]
        for name, (calls, errors) in (s.get("tools") or {}).items():
            tools[name][0] += calls
            tools[name][1] += errors
        models[r.get("model") or "?"] += 1
        if not r.get("subagent"):
            projects[_project(r.get("cwd"))] += 1
        yield_["repair_candidates"] += s.get("fail_then_pass", 0)
        yield_["sessions_with_repair_candidate"] += bool(s.get("fail_then_pass"))
        yield_["sessions_ending_on_passing_check"] += s.get("last_check_passed") is True
        yield_["sessions_with_commit"] += bool(s.get("committed"))
        yield_["posix_cwd_sessions"] += (r.get("cwd") or "").startswith("/")
        risks.update({k: 1 for k in s.get("risks") or {}})
        redactions.update(r.get("redactions") or {})

    by_harness = []
    for h, c in sorted(harness.items()):
        by_harness.append(
            {
                "harness": h,
                "sessions": c["sessions"],
                "subagent_runs": c["subagent_runs"],
                "steps": c["steps"],
                "tool_calls": c["tool_calls"],
                "tool_error_pct": round(100 * c["tool_errors"] / c["tool_calls"], 1) if c["tool_calls"] else 0.0,
                "prompt_tokens": c["prompt_tokens"],
                "output_tokens": c["output_tokens"],
                "cost_usd": round(c["cost_usd_milli"] / 1000, 2),
                "first": span.get(h, ["", ""])[0],
                "last": span.get(h, ["", ""])[1],
            }
        )
    return {
        "by_harness": by_harness,
        "tools": [
            {"tool": n, "calls": c, "error_pct": round(100 * e / c, 1) if c else 0.0}
            for n, (c, e) in sorted(tools.items(), key=lambda kv: -kv[1][0])[:top]
        ],
        "models": [{"model": k, "trajectories": v} for k, v in models.most_common(top)],
        "projects": [{"project": k, "sessions": v} for k, v in projects.most_common(top)],
        "training_yield": dict(yield_),
        "sessions_with_risk": dict(risks.most_common()),
        "redactions": dict(redactions.most_common()),
    }


def markdown(s: dict) -> str:
    def table(rows: list[dict]) -> str:
        if not rows:
            return "(none)\n"
        cols = list(rows[0])
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in rows:
            lines.append("| " + " | ".join(f"{r[c]:,}" if isinstance(r[c], int) else str(r[c]) for c in cols) + " |")
        return "\n".join(lines) + "\n"

    def kv(d: dict) -> list[dict]:
        return [{"what": k, "count": v} for k, v in d.items()]

    return "\n".join(
        [
            "## Sessions by harness\n", table(s["by_harness"]),
            "## Tools\n", table(s["tools"]),
            "## Models\n", table(s["models"]),
            "## Projects\n", table(s["projects"]),
            "## Training yield\n", table(kv(s["training_yield"])),
            "## Sessions with a risk signal\n", table(kv(s["sessions_with_risk"])),
            "## Redactions\n", table(kv(s["redactions"])),
        ]
    )
