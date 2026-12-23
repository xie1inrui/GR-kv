"""Calculate storage and traffic budgets. No accelerator or model load required."""
from decimal import Decimal
from math import ceil


def budget(spec):
    m, b = spec["model"], spec["benchmark"]
    n, cap = b["user_pool"], b["resident_users"]
    block = spec["offline"]["illustrative_block_tokens"]
    count = b["target_requests_per_s"] * b["duration_s"]
    dimensions = [block, cap, n, b["duration_s"], b["target_requests_per_s"],
                  m["history_tokens"], m["num_hidden_layers"],
                  m["num_key_value_heads"], m["head_dim"]]
    if any(type(x) is not int or x <= 0 for x in dimensions):
        raise ValueError("Expected positive integer dimensions and request schedule")
    if cap > n or not 0 < b["hit_rate_strictly_above"] < 1:
        raise ValueError("Invalid user budget or hit rate")
    if m["kv_dtype"] not in ("float16", "bfloat16"):
        raise ValueError("Reference supports uncompressed 16-bit KV only")
    token = 2 * m["num_hidden_layers"] * m["num_key_value_heads"] * m["head_dim"] * 2
    raw = m["history_tokens"] * token
    aligned = ceil(m["history_tokens"] / block) * block * token
    pool = int(b["kv_pool_gib"] * 2**30)
    if pool < cap * raw:
        raise ValueError("The specified number of full histories exceeds the raw byte budget")
    target = Decimal(str(b["hit_rate_strictly_above"]))
    return {
        "kv_bytes_per_token": token, "history_mib": raw / 2**20,
        "kv_pool_bytes": pool, "raw_slots": pool // raw,
        "page_tokens_example": block, "paged_history_mib": aligned / 2**20,
        "paged_slots_example": pool // aligned,
        "paged_spare_mib_example": (pool - aligned * cap) / 2**20,
        "resident_users": cap, "user_pool": n, "pool_coverage": cap / n,
        "all_users_tib": n * raw / 2**40, "scheduled_requests": count,
        "max_misses_for_strict_target": ceil(count * (1 - target)) - 1,
        "cold_ceiling_if_all_seen": 1 - n / count if n <= count else None,
    }
