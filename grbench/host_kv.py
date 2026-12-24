"""Single-rank vLLM-Ascend CPU prefix offload. No remote store or KV quantization."""
from pathlib import Path
import re
import secrets


GIB = 1 << 30


def connector(host_gib):
    """Use the native registration, which vllm-ascend replaces with NPU DMA."""
    if host_gib <= 0:
        raise ValueError("CPU tier requires a positive GiB budget")
    return {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "spec_name": "CPUOffloadingSpec",
            "cpu_bytes_to_use": host_gib * GIB,
            "blocks_per_chunk": 1,
            "eviction_policy": "lru",
            "store_threshold": 1,
        },
    }


def check_memory(host_gib):
    """Conservative best-effort preflight. The host allocation can be pinned."""
    limits = []
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
        limits += [int(s.split()[1])*1024 for s in lines if s.startswith("MemAvailable:")]
    except (OSError, ValueError):
        pass
    for root, maximum, current in [
        ("/sys/fs/cgroup", "memory.max", "memory.current"),
        ("/sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes"),
    ]:
        try:
            limit = int((Path(root)/maximum).read_text().strip())
            used = int((Path(root)/current).read_text().strip())
            if limit < 1 << 60:
                limits.append(max(0, limit-used))
        except (OSError, ValueError):
            continue
    if not limits:
        raise SystemExit("Cannot determine host memory headroom. Check /proc and cgroup mounts.")
    available = min(limits)/GIB
    print(f"Host KV: {host_gib} GiB requested, estimated host/cgroup headroom {available:.1f} GiB",
          flush=True)
    if available < host_gib + 8:
        raise SystemExit("Host headroom too small for this pool and 8 GiB safety margin. "
                         "Lower --host-gib or obtain more capacity.")


def stable_arrivals(events):
    """LRU is only a shadow counter. Preserve lookup identity across eviction."""
    salts = {}
    for key, _, lru_hit in events:
        if key not in salts:
            salts[key] = secrets.token_urlsafe(32)
        yield key, salts[key], lru_hit


def series_name(name, line):
    """Keep source and transfer labels; do not aggregate device and host together."""
    if name in ("prompt_tokens_by_source_total", "prompt_tokens_cached_by_source_total"):
        label = re.search(r'[{,]\s*source="([a-z_]+)"', line)
        return name + "/" + label[1] if label else None
    if name in ("kv_offload_total_bytes_total", "kv_offload_total_time_total"):
        label = re.search(r'[{,]\s*transfer_type="(CPU_to_GPU|GPU_to_CPU)"', line)
        return name + "/" + label[1] if label else None
    if name.startswith("kv_offload_") and not name.startswith((
            "kv_offload_store_bytes", "kv_offload_load_bytes", "kv_offload_store_time",
            "kv_offload_load_time", "kv_offload_allocation_failure")):
        return None
    return name


def interval(before, after, expected_tokens, host_enabled):
    """Deltas for one isolated client. Missing data and resets stay unknown."""
    def delta(*names):
        for name in names:
            if name in before and name in after:
                value = after[name] - before[name]
                return value if value >= 0 else None
        return None

    def source(key):
        return delta("prompt_tokens_by_source_total/" + key)

    def transfer(action, quantity, legacy):
        return delta(f"kv_offload_{action}_{quantity}_total",
                     f"kv_offload_total_{quantity}_total/{legacy}")

    device = source("local_cache_hit")
    external = source("external_kv_transfer")
    computed = source("local_compute")
    sources = (device, external, computed)
    complete = (expected_tokens > 0 and None not in sources
                and sum(sources) == expected_tokens and (host_enabled or external == 0))
    return dict(
        expected_tokens=expected_tokens, source_counts_match=complete,
        device_tokens=device, external_tokens=external, computed_tokens=computed,
        device_share=device / expected_tokens if complete else None,
        host_share=external / expected_tokens if complete and host_enabled else None,
        compute_share=computed / expected_tokens if complete else None,
        device_lookup_tokens=delta("prompt_tokens_cached_by_source_total/device",
                                   "prefix_cache_hits_total"),
        host_lookup_tokens=delta("prompt_tokens_cached_by_source_total/host"),
        external_lookup_tokens=delta("external_prefix_cache_hits_total"),
        store_bytes=transfer("store", "bytes", "GPU_to_CPU"),
        load_bytes=transfer("load", "bytes", "CPU_to_GPU"),
        store_seconds=transfer("store", "time", "GPU_to_CPU"),
        load_seconds=transfer("load", "time", "CPU_to_GPU"),
        allocation_failures=delta("kv_offload_allocation_failure_total"),
    )


def verdict(phases, host_enabled):
    """Require a warm device hit, and an actual copy plus a consumed external prefix."""
    cold, hot, revisit = (phases[k] for k in ("first", "immediate", "revisit"))
    if not all(p["source_counts_match"] for p in (cold, hot, revisit, phases["write_window"])):
        return "UNKNOWN_SOURCE_COUNTERS"
    if (cold["device_tokens"] or cold["external_tokens"] or not hot["device_tokens"]
            or hot["external_tokens"]):
        return "CHECK_COLD_HOT_CONTROL"
    if revisit["device_tokens"]:
        return "PARTIAL_DEVICE_HIT" if revisit["external_tokens"] else "STILL_ON_DEVICE"
    if not host_enabled:
        return "CONTROL_RECOMPUTE" if not revisit["external_tokens"] else "UNEXPECTED_CONNECTOR"
    if not revisit["external_tokens"]:
        return "NO_HOST_REUSE"
    if (phases["write_window"]["store_bytes"] or 0) <= 0 or (revisit["load_bytes"] or 0) <= 0:
        return "UNCONFIRMED_TRANSFER"
    return "HOST_RESTORE_CONFIRMED"
