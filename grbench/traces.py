"""Construct deterministic sequences of local integer user keys."""
import csv
import gzip
import random
import statistics
from collections import Counter


def synthetic(kind, users, count, seed, exponent):
    rng = random.Random(seed)
    if kind == "uniform":
        return [rng.randrange(users) for _ in range(count)]
    if kind != "zipf" or exponent <= 0:
        raise ValueError("Expected uniform or positive-exponent zipf")
    weights = [i ** -exponent for i in range(1, users + 1)]
    return rng.choices(range(users), weights=weights, k=count)


def amazon(path, users, count, seed):
    """Sample users, keep the last count globally time-ordered events in that pool."""
    lengths = Counter()
    items = set()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            lengths[row["user_id"]] += 1
            items.add(row["parent_asin"])
    if users > len(lengths):
        raise ValueError("Dataset contains fewer users than the requested pool")
    chosen = random.Random(seed).sample(sorted(lengths), users)
    local_id = {uid: i for i, uid in enumerate(chosen)}
    events = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            key = local_id.get(row["user_id"])
            if key is not None:
                events.append((int(row["timestamp"]), i, key))
    if len(events) < count:
        raise ValueError("Insufficient events, refusing to repeat the input")
    events.sort()
    window = events[-count:]
    return [key for _, _, key in window], {
        "dataset_users": len(lengths), "dataset_items": len(items),
        "dataset_events": sum(lengths.values()),
        "median_events_per_user": statistics.median(lengths.values()),
        "max_events_per_user": max(lengths.values()),
        "sample_events_before_window": len(events),
        "original_time_span_days": round((window[-1][0] - window[0][0]) / 86400000, 2),
    }
