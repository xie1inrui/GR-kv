"""Summarize local completions and optional native scheduler observations."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    return {label: round(values[math.ceil(len(values) * p) - 1], 3)
            for label, p in [("p50", .5), ("p95", .95), ("p99", .99), ("max", 1)]}


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def summarize(folder, lookups=None):
    plan = json.loads((folder / "plan.json").read_text())
    rows = list(records(folder / "requests.jsonl"))
    ids = {r["id"] for r in rows}
    if len(ids) != len(rows) or ids != {f"{plan['run']}_{i}" for i in range(len(rows))}:
        raise ValueError("Duplicate or missing client IDs")
    good = [r for r in rows if r["status"] == "ok"]
    errors = Counter(r["status"] for r in rows if r["status"] != "ok")
    complete = len(rows) == plan["requests"] and (folder / "finished").is_file()
    window = plan["seconds"]
    inside = sum(r["finish_ms"] < window * 1000 for r in good) if window else None
    sla = plan["latency_limit_ms"]
    results = {
        "run": plan["run"], "complete": complete, "planned": plan["requests"],
        "records": len(rows), "success": len(good), "failures_by_type": dict(errors),
        "completed_in_window": inside,
        "success_per_s": inside / window if window and complete else None,
        "successful_after_window": len(good) - inside if window else None,
        "e2e_ms": distribution([r["e2e_ms"] for r in good]),
        "from_schedule_ms": distribution([r["finish_ms"] - r["due_ms"] for r in good]),
        "launch_lag_ms": distribution([r["send_ms"] - r["due_ms"] for r in rows if "send_ms" in r]),
        "e2e_over_limit": sum(r["e2e_ms"] > sla for r in good),
        "scheduled_over_limit": sum(r["finish_ms"] - r["due_ms"] > sla for r in good),
        "logical_lru_rate": plan.get("logical_lru_rate"),
        "hbm_full_history_hit_rate": None,  # No direct residency signal in the HTTP API.
        "reuse": None,
    }
    if lookups is None or not lookups.is_file():
        results["instrumentation"] = "not_observed"
        return results

    events = {}
    duplicates = set()
    for event in records(lookups):
        tag = event["id"]
        if tag in ids:
            if tag in events:
                duplicates.add(tag)
            events[tag] = event
    pairs = [(r, events[r["id"]]) for r in good if r["id"] in events]
    results["observed_successes"] = len(pairs)
    if not complete or not good or duplicates or len(pairs) != len(good):
        results["instrumentation"] = "incomplete_or_duplicate"
        return results
    block = plan["block"]
    length = plan["tokens"]
    eligible = (length - 1) // block * block
    if not all(e["input"] == length and e["block"] == block
               and type(e["computed"]) is int and 0 <= e["computed"] <= eligible
               and e["computed"] % block == 0 for _, e in pairs):
        results["instrumentation"] = "unexpected_geometry"
        return results
    results["instrumentation"] = "observed_at_first_schedule"
    cached = [e["computed"] for _, e in pairs]
    results["reuse"] = {
        "eligible_tokens": eligible,
        "counts_by_cached_tokens": dict(sorted(Counter(cached).items())),
        "token_reuse_rate": sum(cached) / (len(cached) * length),
        "eligible_page_reuse_rate": sum(cached) / (len(cached) * eligible) if eligible else None,
        "any_reuse_rate": sum(x > 0 for x in cached) / len(cached),
        "all_eligible_pages_rate": sum(x == eligible for x in cached) / len(cached) if eligible else None,
        "e2e_no_reuse_ms": distribution([r["e2e_ms"] for r,e in pairs if not e["computed"]]),
        "e2e_full_pages_ms": distribution([r["e2e_ms"] for r,e in pairs if e["computed"] == eligible]),
    }
    if plan["phase"] == "smoke":
        results["smoke_cached_tokens"] = [events[f"{plan['run']}_{i}"]["computed"]
                                           for i in range(len(rows)) if f"{plan['run']}_{i}" in events]
    return results


def write_summary(folder, lookups=None):
    result = summarize(folder, lookups)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    (folder / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--lookups", type=Path)
    args = parser.parse_args()
    write_summary(args.folder, args.lookups)
