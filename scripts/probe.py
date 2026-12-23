"""Prepare paired prompts offline. With --run, query a local vLLM server serially."""
import argparse
import csv
import gzip
import json
import random
import secrets
import statistics
import time
from collections import defaultdict
from urllib.request import Request, urlopen

from assets import fetch


def workload(pairs, tokens):
    rng = random.Random(42)
    if tokens:
        inputs = [[rng.randrange(1000, 20000) for _ in range(tokens)]
                  for _ in range(pairs)]
        return {"source": "synthetic", "tokens": tokens}, inputs

    path = fetch("beauty", check_only=True) / "All_Beauty.csv.gz"
    histories = defaultdict(list)
    items = set()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            item = row["parent_asin"]
            histories[row["user_id"]].append((int(row["timestamp"]), item))
            items.add(item)
    lengths = list(map(len, histories.values()))
    stats = {"source": "All_Beauty-5core", "users": len(lengths),
             "items": len(items), "events": sum(lengths),
             "median_events": statistics.median(lengths), "max_events": max(lengths)}
    if pairs > len(histories):
        raise ValueError(f"At most {len(histories)} distinct users available")
    inputs = []
    for user in rng.sample(sorted(histories), pairs):
        history = sorted(histories[user])[:-1]  # Reserve the last item.
        inputs.append("History: " + " ".join(item for _, item in history) + "\nNext item:")
    return stats, inputs


def measure(prompt, salt, args):
    body = {"model": args.model, "prompt": prompt, "cache_salt": salt,
            "temperature": 0, "max_tokens": args.output, "ignore_eos": True,
            "add_special_tokens": False}
    req = Request(f"http://127.0.0.1:{args.port}/v1/completions",
                  data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urlopen(req, timeout=300) as response:
        data = json.loads(response.read())
    elapsed = (time.perf_counter() - start) * 1000
    choice, usage = data["choices"][0], data["usage"]
    if not choice["text"].strip() or usage["completion_tokens"] != args.output:
        raise ValueError("Empty output or unexpected generation length")
    if isinstance(prompt, list) and usage["prompt_tokens"] != len(prompt):
        raise ValueError("Server changed the synthetic input length")
    metrics = data.get("metrics") or {}
    details = usage.get("prompt_tokens_details") or {}
    return {"input_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"],
            "cached_tokens": details.get("cached_tokens"), "client_e2e_ms": round(elapsed, 3),
            "server_ttft_ms": metrics.get("time_to_first_token_ms"),
            "server_queue_ms": metrics.get("queue_time_ms"),
            "server_mean_itl_ms": metrics.get("mean_itl_ms")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="send requests to localhost")
    parser.add_argument("--model", default="gr17", help="served model alias")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=0, help="synthetic input length, 0 for Amazon")
    parser.add_argument("--output", type=int, default=16, help="fixed generated token count")
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    if min(args.pairs, args.output) < 1 or min(args.tokens, args.warmup) < 0:
        parser.error("Invalid prompt count, length or warmup count")
    stats, prompts = workload(args.pairs, args.tokens)
    print(json.dumps({"workload": stats, "settings": vars(args), "seed": 42}), flush=True)
    if not args.run:
        return
    for i in range(args.warmup):
        measure(prompts[i % len(prompts)], secrets.token_urlsafe(32), args)
    for i, prompt in enumerate(prompts):
        salt = secrets.token_urlsafe(32)
        for phase in ("first", "repeat"):
            result = measure(prompt, salt, args)
            print(json.dumps({"pair": i, "phase": phase, **result}), flush=True)
    print(json.dumps({"completed_pairs": len(prompts)}))


if __name__ == "__main__":
    main()
