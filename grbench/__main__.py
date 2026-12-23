"""Plan a workload and compare cache policies on CPU. Never issues inference requests."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.assets import fetch, LOCK, REPO
from .budget import budget
from .cache import evaluate
from .traces import amazon, synthetic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=REPO / "configs/reference.json")
    parser.add_argument("--pool-gib", type=int, help="override the logical KV pool in this replay")
    parser.add_argument("--resident-users", type=int, help="override the number of user slots")
    parser.add_argument("--rate", type=int, help="offered requests/s for a separate trial")
    parser.add_argument("--kv-dtype", choices=["float16", "bfloat16"],
                        help="16-bit storage label only, no inference is performed")
    parser.add_argument("--scenario", default="synthetic",
                        choices=["synthetic", "uniform", "zipf", "games", "all"])
    parser.add_argument("--out", type=Path, help="new directory for trace files and report")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    if args.pool_gib is not None:
        spec["benchmark"]["kv_pool_gib"] = args.pool_gib
    if args.resident_users is not None:
        spec["benchmark"]["resident_users"] = args.resident_users
    if args.kv_dtype is not None:
        spec["model"]["kv_dtype"] = args.kv_dtype
    if args.rate is not None:
        spec["benchmark"]["target_requests_per_s"] = args.rate
    sizes = budget(spec)
    offline = spec["offline"]
    users, count = sizes["user_pool"], sizes["scheduled_requests"]
    scenarios = {"synthetic": ["uniform", "zipf"], "all": ["uniform", "zipf", "games"]}
    report = {"mode": "offline_cold_user_cache", "spec": spec, "budget": sizes,
              "scenarios": {}}
    rate = spec["benchmark"]["target_requests_per_s"]
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    for name in scenarios.get(args.scenario, [args.scenario]):
        if name == "games":
            path = fetch("games", check_only=True) / "Video_Games.csv.gz"
            trace, data = amazon(path, users, count, offline["seed"])
            data["source_sha256"] = LOCK["games"]["files"][path.name]["sha256"]
            report["amazon"] = data
        else:
            trace = synthetic(name, users, count, offline["seed"], offline["zipf_exponent"])
        stats = evaluate(trace, sizes["resident_users"])
        # Offsets define a proposed open-loop schedule, never measured latency.
        schedule = "".join(f"{i},{i * 1000000 // rate},{key}\n"
                           for i, key in enumerate(trace))
        raw = ("request_id,offset_us,user_key\n" + schedule).encode("ascii")
        stats["trace_sha256"] = hashlib.sha256(raw).hexdigest()
        report["scenarios"][name] = stats
        if args.out:
            (args.out / f"{name}.csv").write_bytes(raw)
    summary = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        (args.out / "report.json").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
