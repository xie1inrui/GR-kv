#!/usr/bin/env python3
"""Server-side KV diagnostic for the ordinary vLLM-Ascend grkv container.
Place this file in GR-kv/scripts/ or at the GR-kv checkout root.
Only the operator starts/stops the service and explicitly requests profiling.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import gzip
import hashlib
import http.client
from importlib import metadata
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent
if ROOT.name == "scripts":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from scripts.assets import fetch, LOCK, ROOT as ASSETS
from grbench import host_kv, onerec
from grbench.load import arrivals

REFERENCE = json.loads((ROOT / "configs/reference.json").read_text())
MODEL = "gr17"
S = REFERENCE["benchmark"]
HISTORY = REFERENCE["model"]["history_tokens"]
SEED = REFERENCE["offline"]["seed"]
LIMIT_MS = S["latency_limit_ms"]
POOL_BYTES = int(S["kv_pool_gib"] * (1024 ** 3))
USERS = S["user_pool"]
CAP = S["resident_users"]
ANCHOR_COUNT = S["target_requests_per_s"] * S["duration_s"]
DIVISORS = (1, 5, 10)
CYCLE_USERS = 256
GEOMETRY = REFERENCE["model"]
KV_BYTES_PER_TOKEN = (2 * GEOMETRY["num_hidden_layers"] * GEOMETRY["num_key_value_heads"]
                      * GEOMETRY["head_dim"] * 2)


def prefix_bytes(block_size):
    return ((HISTORY - 1) // block_size) * block_size * KV_BYTES_PER_TOKEN


def capacity(block_size):
    limits = host_kv.memory_headroom()
    for name, amount in limits.items():
        print(f"{name} headroom: {amount:.1f} GiB")
    print(f"Visible minimum: {min(limits.values()):.1f} GiB. Check team quota and pinned memory separately.")
    print(f"BF16, {HISTORY} tokens, {block_size} tokens/block. Estimates only; no allocation.")
    for divisor in DIVISORS:
        users = USERS // divisor
        print(f"1/{divisor} users={users} shadow_LRU={CAP//divisor} "
              f"device_KV={POOL_BYTES/divisor/host_kv.GIB:g} GiB  "
              f"Host_complete_prefixes={users*prefix_bytes(block_size)/host_kv.GIB:.2f} GiB  "
              f"Host_raw_histories={users*HISTORY*KV_BYTES_PER_TOKEN/host_kv.GIB:.2f} GiB")
    return 0


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_onerec():
    try:
        return onerec.OneRec(ASSETS, HISTORY, SEED)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Check local OneRec-1.7B weights and tokenizer: {exc}") from None


def serve(args, folder):
    import socket
    with socket.socket() as guard:
        try:
            guard.bind(("127.0.0.1",args.port))
        except OSError as exc:
            raise SystemExit("Port unavailable. Stop only your own previous service or choose --port. " + str(exc))
    rec = local_onerec() if args.model == "onerec" else None
    model = rec.path if rec else fetch("qwen17", check_only=True)
    alias = "onerec17" if rec else MODEL
    pool_bytes = POOL_BYTES // args.scale_divisor
    print(f"Local model: {model}  served as {alias}", flush=True)
    print(f"Scale 1/{args.scale_divisor}: device KV budget {pool_bytes / host_kv.GIB:g} GiB, "
          f"Amazon pool {USERS // args.scale_divisor}, shadow LRU {CAP // args.scale_divisor}", flush=True)
    if rec:
        print(f"OneRec SID vocab a/b/c: {list(map(len, rec.ids))}, "
              f"{len(rec.weights)} safetensors files. Greedy systems test, no Beam.", flush=True)
    fetch("games", check_only=True)
    if not shutil.which("vllm"):
        raise SystemExit("vllm not found. Run inside the ordinary vLLM-Ascend container.")
    transfer = None
    if args.host_gib:
        host_kv.check_memory(args.host_gib)
        transfer = host_kv.connector(args.host_gib)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "profiling").mkdir()
    versions = {}
    for pkg in ("torch", "torch-npu", "vllm", "vllm-ascend", "transformers"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    dev = subprocess.run([sys.executable, str(ROOT / "scripts/ascend_info.py")],
                         cwd=ROOT, capture_output=True, text=True)
    (folder / "device-local.log").write_text(dev.stdout + "\n" + dev.stderr)
    if dev.returncode:
        raise SystemExit("Device check failed. See device-local.log.")
    help_text = subprocess.run(["vllm","serve","--help=all"], capture_output=True, text=True)
    optional_timing = "--enable-per-request-metrics" in help_text.stdout
    if transfer and help_text.returncode == 0 and "--kv-transfer-config" not in help_text.stdout:
        raise SystemExit("vLLM CLI lacks --kv-transfer-config. No fallback to a non-offloading server.")
    cmd = ["vllm","serve",str(model),"--served-model-name",alias,
           "--host","127.0.0.1","--port",str(args.port),"--tensor-parallel-size","1",
           "--dtype","bfloat16","--max-model-len","2048","--max-num-seqs",str(args.max_seqs),
           "--kv-cache-memory-bytes",str(pool_bytes),
           "--no-enable-prefix-caching" if args.no_apc else "--enable-prefix-caching",
           "--enable-prompt-tokens-details"]
    if args.block_size is not None:
        cmd += ["--block-size", str(args.block_size)]
    if args.eager:
        cmd += ["--enforce-eager"]
    if transfer:
        cmd += ["--kv-transfer-config", json.dumps(transfer)]
    if optional_timing:
        cmd += ["--enable-per-request-metrics"]
    if not args.without_profiler:
        cmd += ["--profiler-config", json.dumps({"profiler":"torch",
                "torch_profiler_dir":str(folder / "profiling"),"torch_profiler_with_stack":False})]
    settings = dict(model=alias, checkpoint="OneRec-1.7B" if rec else "Qwen3-1.7B",
                    revision=rec.path.name if rec else LOCK["qwen17"]["path"].split("/")[-1],
                    model_config_digest=rec.config_digest if rec else None,
                    weight_sizes=rec.weights if rec else None,
                    block_size_requested=args.block_size,
                    onerec_module_sha256=sha(Path(onerec.__file__)),
                    port=args.port, max_seqs=args.max_seqs, kv_budget_bytes=pool_bytes,
                    scale_divisor=args.scale_divisor,
                    dtype_requested="bfloat16", prefix_caching_requested=not args.no_apc,
                    execution_requested="eager" if args.eager else "backend-default-graph-candidate",
                    graph_replay_verified=None, profiler_configured=not args.without_profiler,
                    host_gib=args.host_gib, kv_transfer_config=transfer,
                    history_key_policy="stable" if args.host_gib is not None else "rotate-at-cap",
                    offload_module_sha256=sha(Path(host_kv.__file__)),
                    timing_requested=optional_timing, versions=versions,
                    script_sha256=sha(Path(__file__)), reference_sha256=sha(ROOT / "configs/reference.json"))
    save(folder/"server.json", settings)
    print("Logs:",folder,flush=True)
    with (folder/"server.log").open("x", buffering=1) as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace", cwd=ROOT,
                                env=dict(os.environ, PYTHONUNBUFFERED="1"))
        (folder/"server.pid").write_text(str(proc.pid))
        try:
            for line in proc.stdout:
                log.write(line)
                print(line, end="", flush=True)
            code = proc.wait()
        except KeyboardInterrupt:
            if proc.poll() is None:
                proc.terminate()
            code = proc.wait()
        finally:
            (folder/"stopped").touch()
    return code


def api(args, path, data=None, *, method="GET", timeout=20, raw=False):
    headers = {"Content-Type":"application/json"}
    if os.getenv("VLLM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=timeout)
    try:
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        content = resp.read()
        if resp.status != 200:
            raise ValueError("HTTP_" + str(resp.status))
        return content if raw else json.loads(content)
    finally:
        conn.close()


def scrape(args, dest=None):
    data = {}
    try:
        text = api(args,"/metrics",raw=True,timeout=2).decode()
    except (ValueError, OSError, http.client.HTTPException):
        return data
    sizes = set()
    for line in text.splitlines():
        if line.startswith("vllm:cache_config_info{"):
            size = re.search(r'[{,]\s*block_size="(\d+)"', line)
            if size:
                sizes.add(int(size[1]))
            continue
        if not line.startswith(("vllm:prefix_cache_","vllm:kv_cache_usage","vllm:kv_offload_",
                                "vllm:external_prefix_cache_","vllm:prompt_tokens_by_source_total",
                                "vllm:prompt_tokens_cached_by_source_total",
                                "vllm:num_preemptions","vllm:request_prefill_time",
                                "vllm:request_decode_time","vllm:request_queue_time",
                                "vllm:num_requests_","vllm:time_to_first_token")):
            continue
        m = re.fullmatch(r"vllm:([a-zA-Z_0-9]+)(?:\{.*\})?\s+(\S+)(?:\s+\d+)?",line)
        if m and not m[1].endswith(("_bucket","_created")):
            try:
                value = float(m[2])
            except ValueError:
                continue
            name = host_kv.series_name(m[1], line)
            if name and math.isfinite(value):
                data[name] = data.get(name,0)+value
    if sizes:
        data["block_size"] = next(iter(sizes)) if len(sizes) == 1 else -1
    if dest is not None:
        save(dest, data)
    return data


@contextmanager
def collect_metrics(args,dest):
    if args.host_gib is not None:
        time.sleep(0.5)  # Keep warmup transfers outside the measured counter deltas.
    before = scrape(args, dest/"before.json")
    samples = [before]
    stop = threading.Event()

    def poll():
        while not stop.wait(1):
            values = scrape(args)
            if values:
                samples.append(values)

    worker = threading.Thread(target=poll,daemon=True)
    if before:
        worker.start()
    try:
        yield
    finally:
        stop.set()
        if before:
            worker.join(timeout=3)
        if args.host_gib is not None:
            time.sleep(0.5)  # Outside request timing. Pending copies can report later.
        after = scrape(args,dest/"after.json")
        samples.append(after)

        def delta(k):
            if k in before and k in after and after[k]>=before[k]:
                return after[k]-before[k]

        def mean(k):
            n, total=delta(k+"_count"),delta(k+"_sum")
            return 1000*total/n if n and total is not None else None

        def peak(k):
            return max((sample[k] for sample in samples if k in sample), default=None)

        q,h = delta("prefix_cache_queries_total"),delta("prefix_cache_hits_total")
        save(dest/"metrics.json",dict(
            snapshots=sum(bool(v) for v in samples),
            kv_peak=peak("kv_cache_usage_perc"),running_peak=peak("num_requests_running"),
            waiting_peak=peak("num_requests_waiting"),preemptions=delta("num_preemptions_total"),
            prefix_queries=q,prefix_hits=h,prefix_rate=h/q if q and h is not None and h<=q else None,
            queue_avg=mean("request_queue_time_seconds"),prefill_avg=mean("request_prefill_time_seconds"),
            decode_avg=mean("request_decode_time_seconds"),ttft_avg=mean("time_to_first_token_seconds")))
        save(dest/"metrics-samples.json",samples)


def make_body(args, key, salt, output, history=()):
    if args.rec:
        prompt = args.rec.prompt(key, history)
    else:
        rng = random.Random(SEED * 1000000 + key)
        prompt = [1000 + key // 1000, 1000 + key % 1000]
        prompt.extend(rng.randrange(2000, 30000) for _ in range(HISTORY - 2))
        if history:
            prompt[-len(history):] = history
    return json.dumps({"model":args.alias, "prompt":prompt, "temperature":0,
                       "max_tokens":output, "ignore_eos":True, "stream":False,
                       "add_special_tokens":False, "cache_salt":salt},
                      separators=(",", ":")).encode("ascii")


def request(args, body, output, i, t0, due, *, capture_ids=False):
    start = time.perf_counter()
    record = dict(index=i, output=output, due_s=due, send_s=start-t0,
                  send_lag_ms=(start-t0-due)*1000)
    try:
        data = api(args,"/v1/completions",body,method="POST",timeout=args.timeout)
        usage = data["usage"]
        if (usage.get("prompt_tokens") != HISTORY or usage.get("completion_tokens") != output
                or len(data["choices"]) != 1 or data["choices"][0].get("finish_reason") == "error"):
            raise ValueError("unexpected_shape")
        timing = data.get("metrics") or {}
        if capture_ids:
            # Compare greedy output IDs in memory. Never persist prompt or output IDs.
            record["ids"] = data["choices"][0].get("token_ids")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        record.update(status="ok", cached=cached if type(cached) is int and 0 <= cached <= HISTORY else None,
                      queue_ms=timing.get("queue_time_ms"), ttft_ms=timing.get("time_to_first_token_ms"),
                      mean_itl_ms=timing.get("mean_itl_ms"))
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, AttributeError) as e:
        message = str(e)
        record["status"] = message if (message=="unexpected_shape" or
                            re.fullmatch(r"HTTP_\d{3}",message)) else type(e).__name__
    end = time.perf_counter()
    record.update(end_s=end-t0, e2e_ms=(end-start)*1000, scheduled_e2e_ms=(end-t0-due)*1000)
    return record


def single(args, key, salt, output, i=0, history=()):
    body = make_body(args, key, salt, output, history)
    r = request(args, body, output, i, time.perf_counter(), 0.0)
    if r["status"] != "ok":
        raise SystemExit("Serial request failed: " + r["status"] + ". Inspect server.log.")
    return r


def restore_probe(args, dest):
    """Check real eviction and restore separately from the timed workload.

    One short-lived salt for A; all contenders are strangers. Do not reset, flush
    or change a live user cache via a server development endpoint.
    """
    dest.mkdir()
    enabled = bool(args.host_gib)
    phases = {}
    response_ids = []
    sample = json.loads(make_body(args, USERS+100, secrets.token_urlsafe(32), args.output))
    sample["return_token_ids"] = True
    body = json.dumps(sample).encode()

    def observed(name, before):
        row = request(args, body, args.output, 0, time.perf_counter(), 0, capture_ids=True)
        if row["status"] != "ok":
            raise RuntimeError("Anchor request failed: " + row["status"])
        response_ids.append(row.pop("ids", None))
        # Some metrics are released on a subsequent scheduler tick.
        for _ in range(12):
            time.sleep(0.25)
            after = scrape(args)
            counters = host_kv.interval(before, after, HISTORY, enabled)
            if counters["source_counts_match"] and (
                not enabled or not counters["external_tokens"] or counters["load_bytes"]
            ):
                break
        save(dest/(name+"-metrics.json"), after)
        phases[name] = dict(counters, e2e_ms=row["e2e_ms"], cached=row.get("cached"))
        return after

    print("Restore probe, outside measurement: A, A, 256 distinct histories, A", flush=True)
    # Prime the lazy transfer counters before measuring A. Separate histories.
    for i in range(2):
        single(args, USERS+20+i, secrets.token_urlsafe(32), args.output)
    time.sleep(0.5)
    before = scrape(args, dest/"before.json")
    if not before:
        raise RuntimeError("No /metrics to verify Host transfers")
    first = observed("first", before)
    observed("immediate", first)
    time.sleep(0.5)
    phases["write_window"] = host_kv.interval(
        before, scrape(args, dest/"before-pressure.json"), 2*HISTORY, enabled)
    # For the reference model, even 256 x 896 reusable tokens exceed the
    # nominal 22 GiB KV pool. The last request's counters decide whether A
    # was actually displaced. No time or hit figures below enter the 35 RPS run.
    for i in range(256):
        single(args, USERS+200+i, secrets.token_urlsafe(32), args.output)
        if (i+1) % 64 == 0:
            print(f"Restore probe: {i+1}/256 pressure requests", flush=True)
    time.sleep(0.5)
    prior = scrape(args, dest/"after-pressure.json")
    observed("revisit", prior)
    comparable = all(isinstance(ids,list) and len(ids)==args.output for ids in response_ids)
    match = response_ids[0] == response_ids[1] == response_ids[2] if comparable else None
    status = host_kv.verdict(phases, enabled)
    result = dict(status=status, outputs_identical=match, pressure_requests=256, phases=phases)
    save(dest/"result.json", result)
    return result


def stats(xs):
    data = sorted(x for x in xs if isinstance(x,(int,float)) and math.isfinite(x))
    if not data:
        return None
    return {"n":len(data), "avg":round(sum(data)/len(data),3),
            **{k: round(data[math.ceil(p*len(data))-1],3) for k,p in
            (("p50",.5),("p95",.95),("p99",.99),("max",1.0))}}


def diagnostics(args, out):
    result = {}
    with (out/"pairs.jsonl").open("x", buffering=1) as f:
        for length in (1,3,16):
            cold, hot = [], []
            for i in range(3):
                single(args, USERS+i, secrets.token_urlsafe(32), length)
            for i in range(8):
                salt = secrets.token_urlsafe(32)
                for phase, rows in (("first",cold),("repeat",hot)):
                    row = single(args, i, salt, length, i)
                    rows.append(row)
                    f.write(json.dumps(dict(row,phase=phase))+"\n")
            result[str(length)] = {name:{k:stats(r.get(k) for r in items)
                    for k in ("e2e_ms","cached","ttft_ms","queue_ms","mean_itl_ms")}
                    for name,items in (("first",cold),("repeat",hot))}
            result[str(length)]["paired_delta_ms"] = stats(a["e2e_ms"]-b["e2e_ms"]
                                                         for a,b in zip(cold,hot))
    save(out/"pairs.json",result)
    return result

def sid_mapping(path, rec):
    """Optional parent_asin -> three model token IDs, never raw codebook indices."""
    if not path:
        return None
    mapping = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Expected a non-empty JSON object of ASIN -> three token IDs")
    if rec:
        stages = rec.allowed
    else:
        tokenizer = json.loads((fetch("qwen17", check_only=True) / "tokenizer.json").read_text())
        allowed = set(tokenizer["model"]["vocab"].values())
        allowed.update(t["id"] for t in tokenizer.get("added_tokens", []) if not t.get("special"))
        stages = [allowed] * 3
    for ids in mapping.values():
        if not isinstance(ids, list) or len(ids)!=3 or any(
                type(v)!=int or v not in stage for v,stage in zip(ids,stages)):
            raise ValueError("Every mapping entry needs three valid IDs from this tokenizer")
    return mapping


def workload(args, count):
    if args.case == "cycle":
        # Deterministic reuse distance, same synthetic inputs in the Host and recompute arms.
        args.prefill_keys = list(range(CYCLE_USERS))
        return [i % CYCLE_USERS for i in range(count)], {}, "synthetic-cycle"
    if args.case == "uniform":
        rng = random.Random(SEED)
        if args.prefill_all:
            args.prefill_keys = list(range(args.users))
        return [rng.randrange(args.users) for _ in range(count)], {}, "synthetic"
    if args.case == "cold":
        return list(range(count)), {}, "synthetic"
    if args.case == "hot":
        return [i%8 for i in range(count)], {}, "synthetic"
    if args.case == "mix":
        return [8+i//20 if i%20 == 19 else i%8 for i in range(count)], {}, "synthetic"

    # Same user pool and tie-breaking as grbench.traces.amazon. Only the
    # pre-window events are visible to the frozen history, never the target item.
    path = fetch("games",check_only=True)/"Video_Games.csv.gz"
    with gzip.open(path,"rt",encoding="utf-8",newline="") as f:
        users = sorted({r["user_id"] for r in csv.DictReader(f)})
    chosen = random.Random(SEED).sample(users, USERS)
    user_idx = {uid:i for i,uid in enumerate(chosen)}
    events = []
    with gzip.open(path,"rt",encoding="utf-8",newline="") as f:
        for order,r in enumerate(csv.DictReader(f)):
            uid=user_idx.get(r["user_id"])
            if uid is not None:
                events.append((int(r["timestamp"]),order,uid,r["parent_asin"]))
    if len(events) < ANCHOR_COUNT or count > ANCHOR_COUNT:
        raise ValueError("Insufficient ordered Amazon events")
    events.sort()
    split = len(events)-ANCHOR_COUNT
    # Keep the original 30k pool's time boundary and ordinal vocabulary. Downscale
    # by membership in a seeded subpool, never by observed popularity or future use.
    keys = [row[2] for row in events[split:] if row[2] < args.users][:count]
    if len(keys) < count:
        raise ValueError("Scaled window too short. Reduce rate or duration; events will not be repeated.")
    if args.prefill_users or args.prefill_all:
        # Only the past is visible. Replay distinct prior users from oldest to newest.
        recent = list(dict.fromkeys(row[2] for row in reversed(events[:split]) if row[2] < args.users))
        if len(recent) < args.prefill_users:
            raise ValueError("Not enough distinct pre-window users for the requested prefill")
        if args.prefill_all:
            # A user with no past event still has the same deterministic padded
            # prompt during inference. Put these histories first, without peeking.
            unseen = sorted(set(range(args.users)).difference(recent))
            args.prefill_keys = unseen + recent[::-1]
            args.no_prior_users = len(unseen)
        else:
            args.prefill_keys = recent[:args.prefill_users][::-1]
    if args.synthetic_history:
        return keys, {}, "synthetic"
    mapping = sid_mapping(args.sid_map, args.rec)
    active = set(keys).union(args.prefill_keys)
    histories = defaultdict(list)
    catalog = {}
    # Three positional base-64 digits of an ordinal. This artificial item ID
    # preserves identity only; the three tokens do not encode semantic similarity.
    for _,_,uid,asin in events[:split]:
        index = catalog.setdefault(asin,len(catalog))
        if uid not in active:
            continue
        if mapping is not None:
            if asin not in mapping:
                raise ValueError("Missing mapping for a pre-window item; no silent fallback")
            ids = mapping[asin]
        elif args.rec:
            ids = args.rec.item(index)
        else:
            if index>=64**3:
                raise ValueError("Item catalog exceeds three base-64 digits")
            ids = (3000+index//4096, 3100+(index//64)%64, 3200+index%64)
        histories[uid].extend(ids)
    keep = args.rec.slots * 3 if args.rec else ((HISTORY-2)//3)*3
    frozen = {uid:seq[-keep:] for uid,seq in histories.items()}
    return keys, frozen, "provided-ids" if mapping is not None else (
        "OneRec-SID-ordinal" if args.rec else "item-id-3")


def prefill(args, out, warm, histories):
    """Use exactly the same complete prompt and cache salt as the later replay."""
    if not warm:
        return
    print(f"Prefill before measurement: {len(warm)} distinct users, one output each.", flush=True)
    time.sleep(0.5)
    before = scrape(args, out/"prefill-before.json")
    start = time.perf_counter()
    for i,(key, salt, _) in enumerate(warm, 1):
        single(args, key, salt, 1, history=histories.get(key, ()))
        if i % 64 == 0 or i == len(warm):
            print(f"Prefill {i}/{len(warm)}", flush=True)
    elapsed = time.perf_counter() - start
    time.sleep(0.5)
    after = scrape(args, out/"prefill-after.json")
    counters = host_kv.interval(before, after, len(warm)*HISTORY, bool(args.host_gib))
    block_size = after.get("block_size", args.block_size)
    payload = len(warm) * prefix_bytes(block_size) if block_size and block_size > 0 else None
    save(out/"prefill.json", dict(users=len(warm), seconds=elapsed, sources=counters,
                                  expected_prefix_bytes=payload, no_prior_users=args.no_prior_users))
    print(f"Prefill finished, observed D2H={mib(counters['store_bytes'])} MiB.", flush=True)


def prepare(args, keys, out, histories, encoding, profile):
    warm = [] if profile else args.prefill_keys
    events = list(arrivals(warm + keys, args.logical_limit))
    if args.host_gib is not None:
        # A separate profiling tail can read the same cache without replaying future users.
        events = list(host_kv.stable_arrivals(events, args.salts if args.prefill_keys else None))
    prefill(args, out, events[:len(warm)], histories)
    events = events[len(warm):]
    if args.case in ("hot","mix"):
        for i in range(min(8,len(events))):
            key, salt, _ = events[i]
            single(args,key,salt,args.output)
            events[i] = key, salt, True
    bodies = [make_body(args,key,salt,args.output,histories.get(key,())) for key,salt,_ in events]
    continued = bool(profile and args.prefill_keys)
    hits = [None if continued else hit for _,_,hit in events]
    observed_ids = sum(len(histories.get(k,())) for k in keys)
    plan = dict(case=args.case, ordered_user_keys_sha256=hashlib.sha256(json.dumps(keys).encode()).hexdigest(),
                active_users=len(set(keys)), user_pool=args.users, requests=len(keys), rate=args.rate,
                scale_divisor=args.scale_divisor, all_users_prefilled=len(warm)==args.users,
                seconds=len(keys)/args.rate, input_tokens=HISTORY, output_tokens=args.output,
                logical_limit=args.logical_limit, logical_opportunities=None if continued else sum(hits),
                host_gib=args.host_gib, logical_limit_is_shadow=args.host_gib is not None,
                history_key_policy="stable" if args.host_gib is not None else "rotate-at-cap",
                logical_opportunity_rate=None if continued else sum(hits)/len(hits),
                host_kv_preloaded=None if args.host_gib and (warm or continued) else False,
                hot_user_preload=len(warm) or (min(8,len(events)) if args.case in ("hot","mix") else 0),
                prefill_overlap_users=len(set(warm).intersection(keys)),
                prefill_order_sha256=hashlib.sha256(json.dumps(warm).encode()).hexdigest() if warm else None,
                continues_main=continued,
                generation="ordinary greedy, frozen histories, synthetic prefix padding, no Beam",
                encoding=encoding, observed_item_token_fraction=observed_ids/(len(keys)*HISTORY),
                histories_with_items=len(set(keys).intersection(histories)),
                mapping_sha256=sha(args.sid_map) if args.sid_map else None,
                data_sha256=LOCK["games"]["files"]["Video_Games.csv.gz"]["sha256"]
                if args.case=="amazon" else None, workers=args.workers, timeout_s=args.timeout,
                latency_limit_ms=LIMIT_MS, logical_only=True)
    save(out/"plan.json",plan)
    return bodies,hits,plan


def drive(args, out, inputs):
    bodies,hits,plan = inputs
    slots = threading.BoundedSemaphore(args.workers)
    rows, pending = [], set()
    with (out/"requests.jsonl").open("x", buffering=1) as log:
        def record(r):
            r["logical_opportunity"] = hits[r["index"]]
            rows.append(r)
            log.write(json.dumps(r)+"\n")

        def one(i,due):
            try:
                return request(args,bodies[i],args.output,i,t0,due)
            finally:
                slots.release()

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            t0 = time.perf_counter()
            save(out/"clock.json",dict(unix_ns=time.time_ns(),monotonic_s=t0))
            for i in range(len(bodies)):
                due = i/args.rate
                left = t0+due-time.perf_counter()
                if left>0:
                    time.sleep(left)
                if slots.acquire(blocking=False):
                    pending.add(pool.submit(one,i,due))
                else:
                    record(dict(index=i, due_s=due, status="client_saturated"))
                for task in tuple(pending):
                    if task.done():
                        record(task.result())
                        pending.remove(task)
            for task in pending:
                record(task.result())
            time.sleep(max(0,t0+plan["seconds"]-time.perf_counter()))
    return rows


def aggregate(rows, plan):
    duration = plan["seconds"]
    sent = [r for r in rows if "send_s" in r]
    ok = [r for r in sent if r["status"]=="ok"]
    inside = [r for r in ok if r["end_s"]<duration]
    by_time = [r for r in inside if r["e2e_ms"]<=LIMIT_MS]
    observed = [r for r in ok if r["cached"] is not None]
    known = bool(ok) and len(observed)==len(ok)
    active = peak = 0
    for _,delta in sorted([(r["send_s"],1) for r in sent]+[(r["end_s"],-1) for r in sent]):
        active += delta
        peak = max(peak,active)
    out = dict(planned=plan["requests"], recorded=len(rows), success=len(ok),
               sent=len(sent), peak_client_inflight=peak, completed_in_window=len(inside),
               in_window_under_limit=len(by_time), drain_ms=round(max(
                   [0]+[(r["end_s"]-duration)*1000 for r in sent]),3),
               failures=dict(Counter(r["status"] for r in rows if r["status"]!="ok")),
               sent_per_s=sum(r["send_s"]<duration for r in sent)/duration,
               success_per_s=len(inside)/duration, within_limit_per_s=len(by_time)/duration,
               late_success=len(ok)-len(inside), outstanding_at_end=sum(
                   r["send_s"] < duration <= r["end_s"] for r in sent),
               over_limit=sum(r["e2e_ms"]>LIMIT_MS for r in ok),
               scheduled_over_limit=sum(r["scheduled_e2e_ms"]>LIMIT_MS for r in ok),
               unique_users=plan["active_users"], logical_opportunity_rate=plan["logical_opportunity_rate"],
               cached_observations=len(observed), cached_histogram=dict(Counter(r["cached"] for r in observed)),
               token_reuse=sum(r["cached"] for r in observed)/(HISTORY*len(ok)) if known else None,
               any_prefix_rate=sum(r["cached"]>0 for r in observed)/len(ok) if known else None,
               e2e_ms_with_reuse=stats(r["e2e_ms"] for r in observed if r["cached"]>0),
               e2e_ms_no_reuse=stats(r["e2e_ms"] for r in observed if r["cached"]==0),
               first_third_ms=stats(r["e2e_ms"] for r in ok if r["due_s"]<duration/3),
               last_third_ms=stats(r["e2e_ms"] for r in ok if r["due_s"]>=duration*2/3),
               hbm_full_history_hit_rate=None,embedding_hit_rate=None,
               ndcg_at_100=None,kv_compression_saving=None)
    for name in ("e2e_ms","scheduled_e2e_ms","ttft_ms","queue_ms","mean_itl_ms","send_lag_ms"):
        out[name]=stats(r.get(name) for r in (sent if name=="send_lag_ms" else ok))
    return out


def visits(rows, keys, prefilled):
    """Describe sends, not the planned sequence or a scheduler's processing order."""
    seen = set()
    warmed = set(prefilled)
    counts = Counter()
    for row in sorted((r for r in rows if "send_s" in r), key=lambda r: r["send_s"]):
        user = keys[row["index"]]
        tag = "repeat" if user in seen else ("first_warm" if user in warmed else "first_other")
        seen.add(user)
        counts[tag] += 1
        if row["status"] == "ok" and row["cached"] is not None:
            counts["observed"] += 1
            if row["cached"] == 0:
                counts["zero_prefix"] += 1
                counts["zero_" + tag] += 1
    return dict(counts)


def visit_lines(counts):
    v = Counter(counts)
    return [
        f"Sent visits | first_preheated={v['first_warm']}  first_unheated={v['first_other']}  repeat={v['repeat']}",
        f"No prefix (all tiers) | zero={v['zero_prefix']}/{v['observed']} observed  "
        f"first_preheated={v['zero_first_warm']}  first_unheated={v['zero_first_other']}  repeat={v['zero_repeat']}",
    ]


def window(args, dest, keys, histories, encoding, profile):
    dest.mkdir()
    inputs = prepare(args,keys,dest,histories,encoding,profile)
    if profile:
        scrape(args,dest/"before.json")
        save(dest/"markers.json", {"started_ns":time.time_ns()})
        api(args,"/start_profile",method="POST",raw=True,timeout=120)
        try:
            rows = drive(args,dest,inputs)
        finally:
            api(args,"/stop_profile",method="POST",raw=True,timeout=600)
        scrape(args,dest/"after.json")
    else:
        print(f"Main window: {args.rate} req/s for {args.seconds}s, then drain.",flush=True)
        with collect_metrics(args,dest):
            rows = drive(args,dest,inputs)
    summary = aggregate(rows,inputs[2])
    summary["profiled"] = profile
    if not profile and args.case in ("amazon", "cycle", "uniform"):
        summary["visits"] = visits(rows, keys, args.prefill_keys)
    if args.host_gib is not None:
        before, after = read_json(dest/"before.json"), read_json(dest/"after.json")
        summary["kv_sources"] = host_kv.interval(before, after, summary["success"] * HISTORY,
                                                 bool(args.host_gib))
        summary["block_reuse"] = host_kv.block_reuse(
            before, after, summary["kv_sources"], summary, HISTORY, args.block_size)
    save(dest/"summary.json",summary)
    return summary


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def numeric(x, digits=2):
    if isinstance(x,(float,int)) and math.isfinite(x):
        return f"{x:.{digits}f}"
    return "NA"


def pct(x):
    return numeric(100*x)+"%" if x is not None else "NA"


def quant(d,k="p50"):
    return numeric((d or {}).get(k))


def percentiles(d):
    return "/".join(quant(d,k) for k in ("p50","p95","p99","max"))


def clean_label(t):
    return re.sub(r"[^a-zA-Z0-9_.+-]","_",str(t or "NA"))[:48]


def server_evidence(folder):
    # Extract only limited, non-identifying hints. Capture alone does not prove replay.
    mode = "NA"
    capacity = "NA"
    capture = False
    if (folder/"server.log").exists():
        with (folder/"server.log").open(errors="replace") as log:
            for line in log:
                mode_match = re.search(r"""cudagraph_mode['"]?\s*[:=]\s*['"< ]*(?:CUDAGraphMode\.)?(FULL_AND_PIECEWISE|FULL_DECODE_ONLY|FULL|PIECEWISE|NONE)\b""",line)
                if mode_match:
                    mode=mode_match[1]
                match = re.search(r"KV cache size:\s*([\d,]+)\s*tokens",line,re.I)
                if match:
                    capacity=match[1]
                if re.search(r"graph capture (?:finished|completed)|graph capturing finished|successfully captured .*graph",line,re.I):
                    capture = True
    return mode,capacity,("seen" if capture else "unknown")


def new_profiler_files(folder,out):
    marker=read_json(out/"profile/markers.json").get("started_ns")
    if marker is None:
        return []
    # Exclude other profile sessions, including a later capture under this service.
    later = [t for path in folder.glob("run-*/profile/markers.json")
             if (t:=read_json(path).get("started_ns",0))>marker]
    until = min(later,default=time.time_ns()+1)
    found=[]
    for path in (folder/"profiling").rglob("*"):
        if path.name not in ("kernel_details.csv","op_statistic.csv","trace_view.json",
                             "trace_view.json.gz") and not path.name.endswith("ascend_pt"):
            continue
        try:
            if marker<=path.stat().st_mtime_ns<until:
                found.append(path)
        except FileNotFoundError:
            pass
    return found


def op_summary(path):
    # Read one device export, never sum worker files with possibly duplicated kernels.
    with path.open(encoding="utf-8-sig",errors="replace",newline="") as stream:
        records=csv.DictReader(stream)
        fields={re.sub(r"[^a-z0-9]","",v.lower().replace("μ","u").replace("µ","u")):v
                for v in records.fieldnames or []}
        def select(options):
            return next((fields[x] for x in options if x in fields),None)
        label=select(["optype","operatortype","type","tasktype"])
        duration=select(["durationus","totaltimeus","totaldurationus","timeus","taskdurationus"])
        if not label or not duration:
            return []
        sums=Counter()
        for row in records:
            try:
                us=float((row[duration] or "").strip().replace(",",""))
            except (TypeError,ValueError,KeyError):
                continue
            if 0 < us < math.inf:
                sums[clean_label(row.get(label))]+=us
    total=sum(sums.values())
    if not total:
        return []
    return [f"{name}  sum={ms/1000:.2f}ms  share={ms/total:.1%}"
            for name,ms in sums.most_common(5)]


def profile_lines(folder,out):
    state=read_json(out/"profile-status.json")
    lines=["Profile | "+state.get("status","not requested")]
    result=read_json(out/"profile/summary.json")
    if result:
        lines.append(f"Profile | ok={result['success']}/{result['planned']}  E2E p50/p99={quant(result['e2e_ms'])}/{quant(result['e2e_ms'],'p99')} ms (excluded)")
        if "kv_sources" in result:
            lines.append(f"Profile only | KV H2D={mib(result['kv_sources']['load_bytes'])} MiB")
    files=new_profiler_files(folder,out)
    if not files:
        if (out/"profile/markers.json").is_file():
            lines.append("Profile | no new export detected yet; check profiling/ and refresh report")
        return lines
    ntrace=sum(p.name.startswith("trace_view.") for p in files)
    nkernel=sum(p.name=="kernel_details.csv" for p in files)
    lines.append(f"Profile | trace_view files={ntrace}  kernel_details files={nkernel}")
    for kind in ("kernel_details.csv","op_statistic.csv"):
        paths=sorted((p for p in files if p.name==kind),key=lambda p:p.stat().st_mtime_ns,reverse=True)
        for path in paths:
            try:
                rows=op_summary(path)
            except (OSError,csv.Error):
                rows=[]
            if rows:
                lines.append(f"Ops | one {kind}; sum of event durations, not wall time")
                lines.extend("  "+line for line in rows)
                return lines
    lines.append("Ops | NA; no supported operator CSV yet")
    return lines


def proof_lines(proof):
    if not proof:
        return []
    lines = [f"Separate probe | {proof['status']}  greedy_outputs_identical={proof.get('outputs_identical')}"]
    if proof.get("phases"):
        phases = proof["phases"]
        lines.append("Probe MiB | A write D2H=" + mib(phases["write_window"]["store_bytes"])
                     + "  A return H2D=" + mib(phases["revisit"]["load_bytes"]))
        for name in ("first","immediate","revisit"):
            r = phases[name]
            lines.append(f"  {name} | HBM/Host/compute tokens="
                         + "/".join(numeric(r[k],0) for k in ("device_tokens","external_tokens","computed_tokens"))
                         + f"  E2E={numeric(r['e2e_ms'])} ms")
    return lines


def mib(count):
    return numeric(count / 2**20) if count is not None else "NA"


def host_lines(cfg, plan, summary, out):
    if cfg.get("host_gib") is None:
        return []
    tiers = summary.get("kv_sources", {})
    blocks = summary.get("block_reuse", {})
    warm = read_json(out/"baseline/prefill.json")
    lines = [
        f"Offload | Host={cfg['host_gib']} GiB  stable user keys  LRU-{plan['logical_limit']} shadow only",
        f"HBM blocks | size={blocks.get('block_size') or 'NA'} ({blocks.get('size_source','NA')})  "
        f"hits={numeric(blocks.get('device_hits'),0)}/{numeric(blocks.get('eligible'),0)}  "
        f"hit_rate={pct(blocks.get('device_rate'))}  status={blocks.get('reason') or ('derived' if blocks else 'NA')}",
        f"Eligible blocks | per_input={blocks.get('per_prompt','NA')}  excluded_tail_tokens={blocks.get('suffix','NA')}  "
        f"Host={numeric(blocks.get('host_hits'),0)}  recomputed={blocks.get('recomputed','NA')}",
        f"Prompt source | HBM={pct(tiers.get('device_share'))}  Host={pct(tiers.get('host_share'))}  compute={pct(tiers.get('compute_share'))}  reconciled={tiers.get('source_counts_match')}",
        f"Lookup tokens | HBM={numeric(tiers.get('device_lookup_tokens'),0)}  host={numeric(tiers.get('host_lookup_tokens'),0)}  external={numeric(tiers.get('external_lookup_tokens'),0)}  HBM_lookup_block_rate={pct(blocks.get('lookup_rate'))}",
        f"Transfer MiB | D2H={mib(tiers.get('store_bytes'))}  H2D={mib(tiers.get('load_bytes'))}  allocation_failures={numeric(tiers.get('allocation_failures'),0)}",
        f"Transfer cumulative s | D2H={numeric(tiers.get('store_seconds'),4)}  H2D={numeric(tiers.get('load_seconds'),4)}",
    ]
    if warm:
        lines.insert(0, f"Prefill excluded | users={warm['users']}  overlapping_users={plan['prefill_overlap_users']}  "
                     f"order={plan['prefill_order_sha256'][:12]}  D2H={mib(warm['sources']['store_bytes'])} MiB  "
                     f"elapsed={warm['seconds']:.1f}s")
        if plan.get("all_users_prefilled"):
            lines.insert(1, f"Full prefill | prefix_payload={mib(warm.get('expected_prefix_bytes'))} MiB  "
                         f"no_prior_history={numeric(warm.get('no_prior_users'),0)}  "
                         "residency=unverified")
    if plan["case"] == "cycle":
        kind = "UNCONFIRMED"
        if (not summary["failures"] and summary["success"] == plan["requests"]
                and blocks.get("eligible") and blocks.get("device_hits") == 0):
            if (cfg["host_gib"] and blocks["host_hits"] == blocks["eligible"]
                    and (tiers["load_bytes"] or 0) > 0):
                kind = "HOST_RESTORE"
            elif cfg["host_gib"] == 0 and blocks["recomputed"] == blocks["eligible"]:
                kind = "RECOMPUTE"
        lines.append(f"Cycle | observed_path={kind}  check E2E, queue and peak_inflight")
    return lines + proof_lines(read_json(out/"restore"/"result.json"))


def feedback(folder,out):
    cfg=read_json(folder/"server.json")
    plan=read_json(out/"baseline/plan.json")
    s=read_json(out/"baseline/summary.json")
    if not s:
        raise SystemExit("No complete baseline in the selected folder.")
    pairs=read_json(out/"pairs.json")
    g=read_json(out/"baseline/metrics.json")
    mode,tokens,capture=server_evidence(folder)
    versions=cfg["versions"]
    observed=s["cached_observations"]
    errors=", ".join(f"{clean_label(k)}={n}" for k,n in Counter(s["failures"]).most_common(5)) or "none"
    lines=[
        "===== GRKV FEEDBACK BEGIN =====",
        f"Model | {cfg.get('checkpoint','Qwen3-1.7B')}  BF16 requested  vLLM={clean_label(versions['vllm'])}  Ascend={clean_label(versions['vllm-ascend'])}",
        f"Graph | requested={cfg['execution_requested']}  log_mode={mode}  capture={capture}  replay=unverified",
        f"KV | requested={cfg['kv_budget_bytes']/2**30:g} GiB  capacity_tokens={tokens}  APC={cfg['prefix_caching_requested']}  max_seqs={cfg['max_seqs']}",
        f"Input | {plan['case']}  {plan['encoding']}  tokens={plan['input_tokens']} -> {plan['output_tokens']}  greedy/no Beam",
        f"Users | pool={plan['user_pool']}  planned_active={plan['active_users']}  LRU={plan['logical_limit']}  preheated={plan['hot_user_preload']}",
        f"History | users_with_items={plan['histories_with_items']}  item_tokens={pct(plan['observed_item_token_fraction'])}  excludes padding and markers",
        f"Plan | {plan['rate']} req/s x {plan['seconds']:g}s  requests={plan['requests']}  workers={plan['workers']}  order={plan['ordered_user_keys_sha256'][:12]}",
        f"LRU | planned revisits in cache={plan.get('logical_opportunities', 'NA')}/{plan['requests']}  capacity/pool={pct(plan['logical_limit']/plan['user_pool'])}",
        "Serial | synthetic, 8 pairs each; first/repeat p50, ms",
    ]
    for output in ("1","3","16"):
        a=pairs[output]["first"]
        b=pairs[output]["repeat"]
        lines.append(f"  out={output:>2}  E2E={quant(a['e2e_ms'])}/{quant(b['e2e_ms'])}  saved={quant(pairs[output]['paired_delta_ms'])}  cached={quant(a['cached'])}/{quant(b['cached'])}  TTFT={quant(a['ttft_ms'])}/{quant(b['ttft_ms'])}")
    lines.extend([
        f"Counts | sent={s['sent']}  success={s['success']}  in_window={s['completed_in_window']}  late_success={s['late_success']}",
        f"Errors | {errors}",
        f"Rate | sent={s['sent_per_s']:.2f}  success={s['success_per_s']:.2f}  within_{plan['latency_limit_ms']}ms={s['within_limit_per_s']:.2f} req/s",
        f"Backlog | peak_inflight={s['peak_client_inflight']}  pending_at_end={s['outstanding_at_end']}  drain={s['drain_ms']:.1f} ms",
        f"E2E ms | p50/p95/p99/max={percentiles(s['e2e_ms'])}  avg={quant(s['e2e_ms'],'avg')}  over_limit={s['over_limit']}/{s['success']}",
        f"From due ms | p50/p95/p99/max={percentiles(s['scheduled_e2e_ms'])}  over_limit={s['scheduled_over_limit']}",
        f"Trend | p50 first/last third={quant(s['first_third_ms'])}/{quant(s['last_third_ms'])}  send_lag p99={quant(s['send_lag_ms'],'p99')} ms",
        f"Server p50 ms | TTFT={quant(s['ttft_ms'])}  queue={quant(s['queue_ms'])}  mean_ITL={quant(s['mean_itl_ms'])}",
        f"Reuse | logical_opportunity={pct(s['logical_opportunity_rate'])}  observed={observed}/{s['success']}  any_cached={pct(s['any_prefix_rate'])}  cached_tokens_all_tiers={pct(s['token_reuse'])}",
        "Cached tokens:count | "+(", ".join(f"{n}:{k}" for n,k in Counter(s['cached_histogram']).most_common(5)) or "NA"),
        f"E2E with/without reuse p50 ms | {quant(s['e2e_ms_with_reuse'])}/{quant(s['e2e_ms_no_reuse'])}  full_user_HBM=NA",
        f"E2E with/without reuse p99 ms | {quant(s['e2e_ms_with_reuse'],'p99')}/{quant(s['e2e_ms_no_reuse'],'p99')}",
        f"Engine | sample_count={g.get('snapshots',0)}  peak_running={numeric(g.get('running_peak'),0)}  peak_waiting={numeric(g.get('waiting_peak'),0)}  preemptions={numeric(g.get('preemptions'),0)}",
        f"Engine | peak_KV_pool_used={pct(g.get('kv_peak'))}  prefix_token_delta_ratio={pct(g.get('prefix_rate'))}",
        f"Engine avg ms | queue={numeric(g.get('queue_avg'))}  prefill={numeric(g.get('prefill_avg'))}  decode={numeric(g.get('decode_avg'))}  TTFT={numeric(g.get('ttft_avg'))}",
    ])
    lines.extend(host_lines(cfg,plan,s,out))
    if "visits" in s:
        lines.extend(visit_lines(s["visits"]))
    lines.extend(profile_lines(folder,out))
    lines.append("===== GRKV FEEDBACK END =====")
    text="\n".join(lines)
    (out/"feedback.txt").write_text(text+"\n",encoding="utf8")
    print(text,flush=True)


def ready(args,folder):
    cfg=read_json(folder/"server.json")
    if not cfg or (folder/"stopped").exists():
        raise SystemExit("Start this run with serve first. Use the same run name in both terminals.")
    args.port=cfg["port"]
    args.host_gib=cfg.get("host_gib")
    args.alias=cfg["model"]
    args.block_size=cfg.get("block_size_requested")
    args.scale_divisor=cfg.get("scale_divisor",1)
    args.users=USERS // args.scale_divisor
    args.logical_limit=CAP // args.scale_divisor
    args.no_prior_users=None
    args.prefill_keys=[]
    args.salts={}
    if args.profile and not cfg["profiler_configured"]:
        raise SystemExit("Server did not enable --profiler-config.")
    if (cfg["script_sha256"]!=sha(Path(__file__)) or cfg["reference_sha256"]!=sha(ROOT/"configs/reference.json")
            or cfg.get("offload_module_sha256")!=sha(Path(host_kv.__file__))
            or cfg.get("onerec_module_sha256")!=sha(Path(onerec.__file__))):
        raise SystemExit("Script or configuration changed. Keep the same version in both terminals.")
    args.rec=local_onerec() if args.alias=="onerec17" else None
    if args.rec and (args.rec.config_digest!=cfg["model_config_digest"]
                     or args.rec.weights!=cfg["weight_sizes"]):
        raise SystemExit("OneRec snapshot metadata changed since server launch.")
    for _ in range(180):
        if (folder/"stopped").exists():
            raise SystemExit("Server stopped. See server.log.")
        pid=folder/"server.pid"
        if pid.is_file() and not Path("/proc",pid.read_text().strip()).is_dir():
            raise SystemExit("Server PID no longer exists. See server.log.")
        try:
            if pid.is_file() and any(m.get("id")==args.alias for m in api(args,"/v1/models",timeout=3)["data"]):
                return cfg
        except (OSError,ValueError,http.client.HTTPException):
            pass
        time.sleep(5)
    raise SystemExit("Server not ready. Inspect server.log.")


def test(args,folder):
    cfg=ready(args,folder)
    if args.verify_host and args.host_gib is None:
        raise SystemExit("Restart with serve NAME --host-gib 32 or --host-gib 0 for the matched control.")
    warm_requested = args.prefill_users or args.prefill_all or args.case == "cycle"
    if warm_requested and args.host_gib is None:
        raise SystemExit("Prefill needs stable keys. Specify --host-gib explicitly on serve.")
    if args.prefill_users > args.users:
        raise SystemExit("More prefill users than users in this scaled pool.")
    if args.case == "cycle":
        if args.scale_divisor != 1 or args.block_size != 128:
            raise SystemExit("Cycle requires original 22 GiB budget and --block-size 128.")
        args.users = CYCLE_USERS
    if args.case == "cold" and args.seconds*args.rate > args.users:
        raise SystemExit("Cold requests exceed this scaled user pool.")
    if args.host_gib and warm_requested and args.block_size:
        needed = (args.prefill_users or args.users) * prefix_bytes(args.block_size) / host_kv.GIB
        print(f"Warm prefixes: {needed:.2f} GiB payload vs Host {args.host_gib} GiB.", flush=True)
        if needed > args.host_gib:
            print("Host cannot retain all prefixes. Expect evictions during prefill.", flush=True)
    out=folder/("run-"+args.case+"-"+secrets.token_hex(4))
    out.mkdir()
    print("Local results:",out,flush=True)
    count=args.seconds*args.rate
    tail=5*args.rate if args.profile and warm_requested else 0
    keys,histories,encoding=workload(args,count+tail)
    print("Serial warmup and paired requests: output lengths 1, 3, 16",flush=True)
    pairs=diagnostics(args,out)
    if cfg["prefix_caching_requested"] and pairs["3"]["repeat"]["cached"] is None:
        print("No per-request cache counter; those fields will remain NA.",flush=True)
    baseline=window(args,out/"baseline",keys[:count],histories,encoding,False)
    block_info=baseline.get("block_reuse")
    if block_info:
        print(f"Main window saved. HBM blocks={pct(block_info['device_rate'])}, "
              f"success={baseline['success_per_s']:.2f} req/s, P99={quant(baseline['e2e_ms'],'p99')} ms. "
              f"Reprint with report {args.name} --run {out.name}.", flush=True)
    status="not requested"
    failed=bool(baseline["failures"])
    if args.profile and baseline["success"] and not (set(baseline["failures"]) - {"client_saturated"}):
        print("Separate 5 s profiling window. Waiting for export.",flush=True)
        status="profile control interrupted"
        save(out/"profile-status.json",{"status":status})
        try:
            profile_keys=keys[count:] if tail else keys[:5*args.rate]
            short=window(args,out/"profile",profile_keys,histories,encoding,True)
            status="start/stop returned 200; verify exported files"
            if short["failures"]:
                status="capture completed with failed requests"
                failed=True
        except (ValueError,OSError,http.client.HTTPException,RuntimeError) as exc:
            status="capture failed (" + (str(exc) if re.fullmatch(r"HTTP_\d{3}",str(exc))
                                        else type(exc).__name__) + "); check server.log and /stop_profile"
            failed=True
    elif args.profile:
        status="skipped: baseline request errors; lower rate and retry"
    save(out/"profile-status.json",{"status":status})
    if args.verify_host:
        probe_dir = out/"restore"
        if failed:
            probe_dir.mkdir()
            save(probe_dir/"result.json", {"status":"SKIPPED_AFTER_ERRORS"})
        else:
            try:
                proof = restore_probe(args, probe_dir)
                expected = "HOST_RESTORE_CONFIRMED" if args.host_gib else "CONTROL_RECOMPUTE"
                failed = proof["status"] != expected or proof["outputs_identical"] is not True
            except (OSError, ValueError, RuntimeError, SystemExit) as exc:
                failed = True
                print("Restore probe failed:",exc,flush=True)
                if probe_dir.is_dir():
                    save(probe_dir/"result.json", {"status":"PROBE_FAILED"})
    feedback(folder,out)
    return 1 if failed else 0


def probe_only(args, folder):
    ready(args, folder)
    if args.host_gib is None:
        raise SystemExit("Start with --host-gib 32 (or 0 for the control).")
    out = folder/("probe-"+secrets.token_hex(4))
    proof = restore_probe(args, out)
    message = "\n".join(proof_lines(proof))
    print(message, flush=True)
    (out/"feedback.txt").write_text(message+"\n", encoding="utf-8")
    expected = "HOST_RESTORE_CONFIRMED" if args.host_gib else "CONTROL_RECOMPUTE"
    return int(proof["status"] != expected or proof["outputs_identical"] is not True)


@contextmanager
def exclusive(folder):
    if not folder.is_dir():
        raise SystemExit("No such session. Check the name and start serve first.")
    with (folder/".client.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another client is already using this session.") from None
        yield


def review_visits(baseline):
    """Join prior Amazon log indices to the verified order, without loading a model."""
    plan = read_json(baseline/"plan.json")
    summary = read_json(baseline/"summary.json")
    if (plan.get("case") != "amazon" or plan.get("history_key_policy") != "stable"
            or plan.get("data_sha256") != LOCK["games"]["files"]["Video_Games.csv.gz"]["sha256"]):
        raise SystemExit("Expected a stable-key Amazon run using the same locked dataset.")
    full = plan.get("all_users_prefilled", False)
    query = argparse.Namespace(case="amazon", users=plan["user_pool"], prefill_all=full,
                               prefill_users=0 if full else plan["hot_user_preload"],
                               prefill_keys=[], synthetic_history=True)
    keys, _, _ = workload(query, plan["requests"])
    warm = query.prefill_keys
    def digest(seq):
        return hashlib.sha256(json.dumps(seq).encode()).hexdigest()
    if (digest(keys) != plan["ordered_user_keys_sha256"]
            or (digest(warm) if warm else None) != plan.get("prefill_order_sha256")):
        raise SystemExit("Trace or warmup order differs from the saved plan. No attribution.")
    with (baseline/"requests.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if (sorted(row["index"] for row in rows) != list(range(len(keys)))
            or sum("send_s" in row for row in rows) != summary["sent"]
            or sum(row["status"] == "ok" for row in rows) != summary["success"]):
        raise SystemExit("Incomplete request log. No attribution.")
    counts = Counter(visits(rows, keys, warm))
    if (counts["observed"] != summary["cached_observations"]
            or counts["zero_prefix"] != summary["cached_histogram"].get("0", 0)):
        raise SystemExit("Per-request prefix observations differ from the saved summary.")
    print(f"Verified order | planned={len(keys)} sent={summary['sent']} "
          f"distinct_sent={counts['first_warm'] + counts['first_other']} preheated={len(warm)}")
    print(*visit_lines(counts), sep="\n")
    if counts["observed"] == summary["sent"]:
        print(f"Any prefix (all tiers) | first_preheated={counts['first_warm'] - counts['zero_first_warm']} "
              f"first_unheated={counts['first_other'] - counts['zero_first_other']} "
              f"repeat={counts['repeat'] - counts['zero_repeat']}")


def report(args,folder):
    candidates=[p.parent.parent for p in folder.glob("run-*/baseline/summary.json")]
    if args.run:
        candidates=[p for p in candidates if p.name==args.run]
    if not candidates:
        raise SystemExit("No completed baseline found under this session.")
    out=max(candidates,key=lambda p:(p/"baseline/summary.json").stat().st_mtime_ns)
    if args.visits_only:
        return review_visits(out/"baseline")
    if args.analyse:
        files=new_profiler_files(folder,out)
        roots=[p for p in files if p.is_dir() and p.name.endswith("ascend_pt")]
        if not roots:
            print("No new ascend_pt directory found. Check profiling/ locally.")
        else:
            from torch_npu.profiler.profiler import analyse
            for path in roots:
                if not any(p.name=="kernel_details.csv" and path in p.parents for p in files):
                    analyse(str(path))
    print("Local results:",out)
    feedback(folder,out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest="command",required=True)
    c=commands.add_parser("capacity",help="Read Host headroom and estimate full-prefix bytes without allocation")
    c.add_argument("--block-size",type=int,choices=[16,32,64,128],default=128)
    s=commands.add_parser("serve",help="Start ordinary vLLM-Ascend inside the single-card container")
    s.add_argument("name")
    s.add_argument("--model",choices=["qwen17","onerec"],default="qwen17",
                   help="onerec selects the local models/OneRec-1.7B snapshot, with no Qwen fallback")
    s.add_argument("--block-size",type=int,choices=[16,32,64,128],
                   help="Request device block size, prefer the runtime metric for reporting")
    s.add_argument("--scale-divisor",type=int,choices=DIVISORS,default=1,
                   help="Divide the 30k user pool, shadow LRU and device KV bytes together")
    s.add_argument("--port",type=int,default=8000)
    s.add_argument("--max-seqs",type=int,default=8)
    s.add_argument("--eager",action="store_true")
    s.add_argument("--host-gib",type=int,default=None,
                   help="Stable user keys. 0 for device-only control, positive for CPUOffloadingSpec")
    s.add_argument("--no-apc",action="store_true")
    s.add_argument("--without-profiler",action="store_true")
    probe=commands.add_parser("probe", help="Only check eviction, reuse and generated IDs")
    probe.add_argument("name")
    probe.set_defaults(profile=False, output=3, timeout=30)
    t=commands.add_parser("test",help="Short diagnostic, optionally followed by profiling")
    t.add_argument("name")
    t.add_argument("--case",choices=["amazon","uniform","hot","cold","mix","cycle"],default="amazon")
    t.add_argument("--rate",type=int,default=S["target_requests_per_s"])
    t.add_argument("--seconds",type=int,default=60)
    warm=t.add_mutually_exclusive_group()
    warm.add_argument("--prefill-users",type=int,default=0,
                   help="Before timing, prefill N distinct recent users from before the Amazon window")
    warm.add_argument("--prefill-all",action="store_true",
                      help="Compute each Amazon or uniform user's history once before measuring")
    t.add_argument("--workers",type=int,default=64)
    t.add_argument("--output",type=int,choices=[1,3,16],default=3)
    t.add_argument("--timeout",type=int,default=15)
    t.add_argument("--profile",action="store_true")
    t.add_argument("--verify-host",action="store_true",
                   help="After the timed runs, check A/A/256 distinct prefixes/A and the tier counters")
    enc=t.add_mutually_exclusive_group()
    enc.add_argument("--synthetic-history",action="store_true",help="Amazon order only, synthetic history")
    enc.add_argument("--sid-map",type=Path,help="JSON mapping parent_asin to three model token IDs")
    r=commands.add_parser("report",help="Reprint saved feedback without new inference")
    r.add_argument("name")
    r.add_argument("--run",help="Specific run directory name within the session; default newest")
    review=r.add_mutually_exclusive_group()
    review.add_argument("--analyse",action="store_true",help="Request local torch-npu trace export for this run")
    review.add_argument("--visits-only",action="store_true",help="Read a saved Amazon log and attribute zero prefix reuse by visit")
    a=p.parse_args()
    if a.command=="capacity":
        return capacity(a.block_size)
    if not re.fullmatch("[a-zA-Z0-9_-]{1,48}",a.name):
        p.error("Use a new alphanumeric run name")
    folder=ROOT/"runs"/"grkv-round"/a.name
    if a.command=="report" and a.visits_only:
        return report(a,folder)
    if a.command=="serve":
        if not 1<=a.port<=65535 or a.max_seqs<1:
            p.error("Invalid port or sequence limit")
        if a.host_gib is not None and (a.host_gib < 0 or a.no_apc):
            p.error("Host comparison needs nonnegative --host-gib with prefix caching on")
        if folder.exists():
            p.error("Session exists. Use a fresh name for each server launch.")
        return serve(a,folder)
    with exclusive(folder):
        if a.command=="report":
            return report(a,folder)
        if a.command=="probe":
            return probe_only(a,folder)
        if not (1<=a.rate<=100 and 5<=a.seconds<=120 and 1<=a.workers<=128
                and 1<=a.timeout<=300 and a.rate*a.seconds>=8):
            p.error("Expected 1-100 req/s, 5-120 s, 1-128 workers, 1-300 s timeout and at least 8 requests")
        if a.case!="amazon" and (a.sid_map or a.synthetic_history):
            p.error("Only --case amazon supports item histories")
        if a.prefill_all and a.case not in ("amazon","uniform"):
            p.error("--prefill-all is for amazon or uniform; cycle already prefills its 256 users")
        if not 0<=a.prefill_users<=USERS or (a.prefill_users and a.case!="amazon"):
            p.error("Use --prefill-users only with Amazon and within the user pool")
        return test(a,folder)


if __name__=="__main__":
    raise SystemExit(main())
