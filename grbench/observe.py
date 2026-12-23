"""Opt-in local prefix observations for a single-rank GR scheduler, without KV offload."""
import json
import os
import re
import time
from pathlib import Path

_TAG = re.compile(r"gr4_[0-9a-f]{16}_[0-9]+")
_SCHEDULER = Path("v1/core/sched/gr_scheduler.py")
_SHA = "036963fd4aca28d4c1752df81920f0a01920ef47207d953f64ee4493addb142a"
_ANCHOR = "                output = super().schedule(throttle_prefills=throttle_prefills)\n"


def observe(scheduler, output):
    """NewRequestData snapshots the computed prefix before the scheduled forward."""
    for item in output.scheduled_new_reqs:
        tag = _TAG.search(item.req_id)
        if tag is None:
            continue
        stamp = time.perf_counter_ns()
        event = {
            "id": tag.group(), "scheduled_ns": stamp, "block": scheduler.block_size,
            "input": len(item.prompt_token_ids) if item.prompt_token_ids is not None else None,
            "computed": item.num_computed_tokens,
        }
        # Only the synthetic run and request number are retained, never prompt contents.
        with open(os.environ["GR4_LOOKUPS"], "a", encoding="ascii") as stream:
            stream.write(json.dumps(event) + "\n")


def prepare(package, destination):
    """Build an isolated import tree. Never edit the installed vLLM-GR package."""
    import hashlib
    import shutil
    path = package / _SCHEDULER
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _SHA or raw.decode().count(_ANCHOR) != 1:
        raise ValueError("Unexpected GR scheduler. Use the pinned checkout or disable observation.")
    target = destination / "vllm_gr"
    shutil.copytree(package, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    text = raw.decode().replace(
        _ANCHOR, _ANCHOR + "            from grbench.observe import observe\n"
        "            observe(self, output)\n"
    )
    compile(text, str(path), "exec")
    (target / _SCHEDULER).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    import argparse
    from importlib.util import find_spec
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    module = find_spec("vllm_gr")
    if module is None or not module.origin:
        parser.error("vllm-gr is not installed in this Python environment")
    prepare(Path(module.origin).resolve().parent, args.destination)
