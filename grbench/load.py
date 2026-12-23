"""Open-loop, loopback-only GR HTTP workload for deterministic synthetic token histories."""
import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import http.client
import json
import os
from pathlib import Path
import random
import secrets
import threading
import time

from .report import write_summary

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 128
STEPS = 3
BLOCK = 128


def load_trace(path):
    report = json.loads(path.with_name("report.json").read_text(encoding="utf-8"))
    stats = report["scenarios"][path.stem]
    spec = report["spec"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != stats["trace_sha256"]:
        raise ValueError("Trace checksum mismatch")
    with path.open(encoding="ascii", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rate = spec["benchmark"]["target_requests_per_s"]
    plan = []
    for i, row in enumerate(rows):
        key = int(row["user_key"])
        if (int(row["request_id"]) != i or int(row["offset_us"]) != i * 1000000 // rate
                or not 0 <= key < spec["benchmark"]["user_pool"]):
            raise ValueError(f"Invalid trace row {i}")
        plan.append(key)
    if len(plan) != rate * spec["benchmark"]["duration_s"] or len(plan) != stats["requests"]:
        raise ValueError("Incomplete trace")
    return spec, plan, digest


def arrivals(keys, capacity):
    """Logical LRU in planned arrival order. On eviction retire the old reuse salt."""
    cache = OrderedDict()
    for key in keys:
        hit = key in cache
        if hit:
            cache.move_to_end(key)
        else:
            cache[key] = secrets.token_urlsafe(32)
            if len(cache) > capacity:
                cache.popitem(last=False)
        yield key, cache[key], hit


def payload(tag, key, salt, tokens):
    # Different users never share the first block. Returning users keep their history.
    rng = random.Random(key + 42000000)
    prompt = [1000 + key // 1000, 1000 + key % 1000]
    prompt.extend(rng.randrange(2000, 30000) for _ in range(tokens - len(prompt)))
    return {"model": "gr17", "prompt": prompt, "add_special_tokens": False,
            "cache_salt": salt, "request_id": tag, "temperature": 0.0,
            "use_beam_search": True, "n": WIDTH, "max_tokens": STEPS,
            "stream": False, "ignore_eos": True}


class LocalServer:
    def __init__(self, port, timeout):
        self.port, self.timeout = port, timeout

    def call(self, route, body=None):
        headers = {"Content-Type": "application/json"}
        if os.getenv("VLLM_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            conn.request("POST" if body else "GET", route, body, headers)
            reply = conn.getresponse()
            content = reply.read()
            if reply.status != 200:
                raise ValueError("http_" + str(reply.status))
            return content
        finally:
            conn.close()

    def check(self):
        self.call("/health")
        if "gr17" not in [m["id"] for m in json.loads(self.call("/v1/models"))["data"]]:
            raise ValueError("Expected the gr17 server")

    def complete(self, body, tokens):
        reply = json.loads(self.call("/v1/completions", body))
        choices = reply.get("choices") or []
        usage = reply.get("usage") or {}
        if (len(choices) != WIDTH or usage.get("prompt_tokens") != tokens
                or usage.get("completion_tokens") != WIDTH * STEPS
                or any(c.get("finish_reason") == "error" for c in choices)):
            raise ValueError("unexpected_beam_shape")
        return len(choices)

    def metrics(self, path):
        try:
            lines = self.call("/metrics").decode().splitlines()
        except (OSError, ValueError, http.client.HTTPException):
            return
        keep = ("vllm:prefix_cache_", "vllm:kv_cache_usage", "vllm:num_preemptions",
                "vllm:request_prefill_time", "vllm:request_decode_time",
                "vllm:request_queue_time", "vllm:num_requests_")
        path.write_text("\n".join(line for line in lines if line.startswith(keep)) + "\n")


def run(server, out, plan, keys, workers):
    out.mkdir(parents=True, exist_ok=False)
    server.check()
    tokens = plan["tokens"]
    events = list(arrivals(keys, plan["resident_users"]))
    if plan["phase"] == "smoke":
        # Same tokens, new cache salt: a cross-namespace lookup must miss.
        events[-1] = (keys[0], secrets.token_urlsafe(32), False)
    plan["logical_lru_rate"] = sum(hit for _, _, hit in events) / len(events)
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    # Separate salts and tags keep the compile/warmup requests outside the measured namespace.
    for i in range(plan["warmup"]):
        warm = payload("warm_" + secrets.token_hex(8), 30000 + i, secrets.token_urlsafe(32), tokens)
        server.complete(json.dumps(warm).encode(), tokens)
    server.metrics(out / "before.prom")
    sem = threading.BoundedSemaphore(workers)
    lock = threading.Lock()
    with (out / "requests.jsonl").open("x", buffering=1) as stream:
        def emit(row):
            with lock:
                stream.write(json.dumps(row) + "\n")

        def send(row, key, salt):
            try:
                body = json.dumps(payload(row["id"], key, salt, tokens)).encode()
                row["send_ms"] = elapsed()
                row["beams"] = server.complete(body, tokens)
                row["status"] = "ok"
            except (ValueError, OSError, http.client.HTTPException, KeyError, TypeError) as exc:
                reason = str(exc)
                row["status"] = (reason if reason == "unexpected_beam_shape"
                                 or (reason.startswith("http_") and reason[5:].isdigit())
                                 else type(exc).__name__)
            finally:
                row["finish_ms"] = elapsed()
                if "send_ms" in row:
                    row["e2e_ms"] = row["finish_ms"] - row["send_ms"]
                sem.release()
            emit(row)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = set()
            start = time.perf_counter_ns()

            def elapsed():
                return (time.perf_counter_ns() - start) / 1e6

            for i, (key, salt, hit) in enumerate(events):
                due = (i * 1000000 // plan["rate"]) / 1000 if plan["seconds"] else elapsed()
                delay = due - elapsed()
                if delay > 0:
                    time.sleep(delay / 1000)
                row = {"id": f"{plan['run']}_{i}", "due_ms": due, "logical_hit": hit}
                if not sem.acquire(blocking=False):
                    emit(dict(row, status="client_saturated", finish_ms=elapsed()))
                elif not plan["seconds"]:
                    send(row, key, salt)
                else:
                    for task in tuple(pending):
                        if task.done():
                            task.result()
                            pending.remove(task)
                    pending.add(pool.submit(send, row, key, salt))
            for task in pending:
                task.result()
            left = plan["seconds"] - elapsed() / 1000
            if left > 0:
                time.sleep(left)
    server.metrics(out / "after.prom")
    (out / "finished").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["smoke", "pilot", "full", "profile"])
    parser.add_argument("--trace", type=Path, default=Path("runs/trace/games.csv"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--aligned", action="store_true", help="1024 history + 1 query diagnostic")
    args = parser.parse_args()
    if args.workers < 1 or args.timeout <= 0 or args.warmup < 0:
        parser.error("Invalid worker, timeout or warmup setting")
    settings = (args.server_dir / "server-settings.txt").read_text().splitlines()
    revision, apc, mode = settings
    if args.phase == "smoke":
        spec = json.loads((ROOT / "configs/reference.json").read_text())
        keys, digest, seconds = [0, 0, 1, 0, 0], None, 0
    else:
        spec, keys, digest = load_trace(args.trace)
        seconds = {"pilot": 60, "profile": 5, "full": spec["benchmark"]["duration_s"]}[args.phase]
        if seconds > spec["benchmark"]["duration_s"]:
            parser.error("Trace is too short")
        keys = keys[:seconds * spec["benchmark"]["target_requests_per_s"]]
    b = spec["benchmark"]
    if spec["model"]["history_tokens"] != 1000 or b["kv_pool_gib"] != 22:
        parser.error("This server recipe requires the 1000-token, 22 GiB reference plan")
    plan = {"run": "gr4_" + secrets.token_hex(8), "phase": args.phase,
            "image_id": os.getenv("GR4_IMAGE_ID"),
            "model_revision": json.loads((ROOT / "configs/assets.lock.json").read_text())["qwen17"]["path"].split("/")[-1],
            "tokens": 1025 if args.aligned else 1000, "block": BLOCK,
            "rate": b["target_requests_per_s"], "seconds": seconds, "requests": len(keys),
            "resident_users": b["resident_users"], "latency_limit_ms": b["latency_limit_ms"],
            "trace_sha256": digest, "workload": "synthetic_tokens_unconstrained_beam",
            "revision": revision, "apc": apc, "mode": mode, "warmup": args.warmup,
            "workers": args.workers, "timeout_s": args.timeout, "beam_width": WIDTH,
            "beam_steps": STEPS, "kv_pool_gib": b["kv_pool_gib"]}
    run(LocalServer(args.port, args.timeout), args.out, plan, keys, args.workers)
    summary = write_summary(args.out, args.server_dir / "lookups.jsonl" if mode == "observe" else None)
    if summary["success"] != len(keys):
        raise SystemExit("Incomplete or failed requests. Check summary.json and server.log.")
    if mode == "observe" and summary["reuse"] is None:
        raise SystemExit("Missing or inconsistent scheduler measurements. Check the observer.")
    if mode == "observe" and args.phase == "smoke":
        hit = (plan["tokens"] - 1) // BLOCK * BLOCK if apc == "--enable-prefix-caching" else 0
        if summary["smoke_cached_tokens"] != [0, hit, 0, hit, 0]:
            raise SystemExit("Unexpected cold/repeat/other/repeat pattern. Stop before load testing.")


if __name__ == "__main__":
    main()
