"""Compute wall-clock intersections from classified on-device intervals in microseconds."""
import argparse
import csv
import json
import math
from pathlib import Path


def merge(spans):
    merged = []
    for start, end in sorted(spans):
        if not math.isfinite(start) or not math.isfinite(end) or start >= end:
            raise ValueError("Each device interval needs finite start_us < end_us")
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def analyze(rows):
    spans = {"compute": [], "copy": []}
    late, tagged = 0, 0
    for row in rows:
        kind = row["kind"]
        if kind not in spans:
            raise ValueError("Use only compute and copy events from one device and clock")
        end = float(row["end_us"])
        spans[kind].append((float(row["start_us"]), end))
        if kind == "copy" and row.get("need_us"):
            deadline = float(row["need_us"])
            if not math.isfinite(deadline):
                raise ValueError("Invalid need_us")
            tagged += 1
            late += int(end > deadline)
    compute, copy = (merge(spans[key]) for key in ("compute", "copy"))
    if not compute:
        raise ValueError("Missing device compute intervals")
    duration = lambda events: sum(b - a for a, b in events)
    total = duration(copy)
    shared = duration(compute) + total - duration(merge(compute + copy))
    return {"compute_us": duration(compute), "copy_us": total,
            "overlap_us": shared, "copy_without_compute_us": total - shared,
            "copy_overlap_ratio": shared / total if total else None,
            "copies_with_deadline": tagged, "late_copies": late if tagged else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("intervals", type=Path)
    args = parser.parse_args()
    with args.intervals.open(encoding="utf-8-sig", newline="") as stream:
        print(json.dumps(analyze(csv.DictReader(stream)), indent=2))
