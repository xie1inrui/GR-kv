"""In-memory rehearsal of the client protocol and report pipeline. No sockets or model."""
import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from grbench import load, observe
from grbench.bundle import bundle
from grbench.__main__ import main as generate


class Simulation:
    def __init__(self):
        self.cache = set()
        self.enabled = False

    def call(self, route, body=None):
        if route == "/v1/models":
            return b'{"data":[{"id":"gr17"}]}'
        if route in ("/health", "/metrics"):
            return b""
        assert route == "/v1/completions"
        request = json.loads(body)
        tokens = request["prompt"]
        salt = request["cache_salt"]
        hit = self.enabled and salt in self.cache
        self.cache.add(salt)
        item = SimpleNamespace(req_id="cmpl-" + request["request_id"] + "-gr-beam-v1-id",
                               prompt_token_ids=tokens,
                               num_computed_tokens=(len(tokens)-1)//128*128 if hit else 0)
        observe.observe(SimpleNamespace(block_size=128), SimpleNamespace(scheduled_new_reqs=[item]))
        return json.dumps({"choices": [{"text":"simulation"}] * 128,
                           "usage": {"prompt_tokens": len(tokens), "completion_tokens": 384}}).encode()


def rehearse(server, base, phase, trace):
    (base / "device.json").write_text('{"device":"simulation"}')
    (base / "gr.yaml").write_bytes((load.ROOT / "configs/gr-qwen17.yaml").read_bytes())

    def launch(name, scenario, *flags):
        out = base / name
        settings = "--enable-prefix-caching" if server.enabled else "--no-enable-prefix-caching"
        (base / "server-settings.txt").write_text(f"simulation\n{settings}\nobserve\n")
        argv = ["load", scenario, "--out", str(out), "--server-dir", str(base),
                "--trace", str(trace), *flags]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            load.main()
        report = json.loads((out / "summary.json").read_text())
        assert report["complete"] and report["success"] == report["observed_successes"]
        with ZipFile(bundle(out)) as z:
            assert "requests.jsonl" not in z.namelist() and z.testzip() is None
            assert json.loads(z.read("summary.json")) == report
        print("SIMULATION", name, "successful", report["success"],
              "cache pattern", report.get("smoke_cached_tokens", "checked"))
    launch("off", "smoke")
    server.enabled = True
    launch("on", "smoke")
    launch("aligned", "smoke", "--aligned")
    launch("open-loop", phase)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="60 s instead of 5 s")
    parser.add_argument("--trace", type=Path, help="existing local replay CSV")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        trace = args.trace
        if trace is None:
            with patch.object(sys, "argv", ["grbench", "--scenario", "zipf", "--out",
                                           str(base / "trace")]), redirect_stdout(io.StringIO()):
                generate()
            trace = base / "trace/zipf.csv"
        server = Simulation()
        with patch.dict(os.environ, GR4_LOOKUPS=str(base / "lookups.jsonl")), \
                patch.object(load.LocalServer, "call", new=server.call):
            rehearse(server, base, "pilot" if args.pilot else "profile", trace)


if __name__ == "__main__":
    main()
