"""CPU protocol tests with simulated responses. No hardware claims."""
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from grbench import load, observe, overlap, report


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.events = self.root / "lookups.jsonl"
        self.seen = set()

    def fake_http(self, endpoint, body=None):
        if endpoint == "/health":
            return b""
        if endpoint == "/v1/models":
            return b'{"data":[{"id":"gr17"}]}'
        if endpoint == "/metrics":
            return b"vllm:prefix_cache_hits_total 42\n"
        self.assertEqual(endpoint, "/v1/completions")
        req = json.loads(body)
        self.assertTrue(req["use_beam_search"])
        self.assertEqual((req["n"], req["max_tokens"]), (128, 3))
        key = (req["cache_salt"], tuple(req["prompt"]))
        n = len(req["prompt"])
        cached = (n - 1) // 128 * 128 if key in self.seen else 0
        self.seen.add(key)
        item = SimpleNamespace(req_id="cmpl-" + req["request_id"] + "-gr-beam-v1-id",
                               prompt_token_ids=req["prompt"], num_computed_tokens=cached)
        observe.observe(SimpleNamespace(block_size=128), SimpleNamespace(scheduled_new_reqs=[item]))
        return json.dumps({"choices": [{"text": "synthetic"}] * 128,
                           "usage": {"prompt_tokens": n, "completion_tokens": 384}}).encode()

    def smoke(self, name="client", *flags):
        (self.root / "server-settings.txt").write_text("simulated\n--enable-prefix-caching\nobserve\n")
        out = self.root / name
        argv = ["bench", "smoke", "--server-dir", str(self.root), "--out", str(out), *flags]
        with patch.dict(os.environ, GR4_LOOKUPS=str(self.events)), patch("sys.argv", argv), \
                patch.object(load.LocalServer, "call", side_effect=self.fake_http), \
                patch("sys.stdout", new_callable=io.StringIO):
            load.main()
        return out

    def test_paired_gr_probe(self):
        out = self.smoke()
        summary = report.summarize(out, self.events)
        self.assertEqual(summary["smoke_cached_tokens"], [0, 896, 0, 896, 0])
        self.assertEqual(summary["reuse"]["all_eligible_pages_rate"], 2/5)
        self.assertIsNone(summary["hbm_full_history_hit_rate"])
        self.assertIsNone(summary["success_per_s"])
        aligned = self.smoke("aligned", "--aligned")
        self.assertEqual(report.summarize(aligned, self.events)["smoke_cached_tokens"], [0, 1024, 0, 1024, 0])
        for path in (self.events, out / "requests.jsonl"):
            self.assertNotIn("prompt", path.read_text())
            self.assertNotIn("cache_salt", path.read_text())

    def test_missing_and_duplicate_observations(self):
        out = self.smoke()
        self.assertIsNone(report.summarize(out)["reuse"])
        rows = list(report.records(self.events))
        self.events.write_text("".join(json.dumps(r) + "\n" for r in rows[1:]))
        self.assertIsNone(report.summarize(out, self.events)["reuse"])
        self.events.write_text("".join(json.dumps(r) + "\n" for r in rows + rows[:1]))
        self.assertIsNone(report.summarize(out, self.events)["reuse"])
        (out / "finished").unlink()
        self.assertFalse(report.summarize(out, self.events)["complete"])

    def test_eviction_breaks_reuse(self):
        events = list(load.arrivals([1, 2, 1, 3, 2], 2))
        self.assertEqual(events[0][1], events[2][1])
        self.assertNotEqual(events[1][1], events[-1][1])
        self.assertEqual([e[2] for e in events], [False, False, True, False, False])

    def test_window_boundary_and_failure(self):
        out = self.smoke()
        plan = json.loads((out / "plan.json").read_text())
        plan.update(seconds=1, phase="pilot")
        (out / "plan.json").write_text(json.dumps(plan))
        rows = list(report.records(out / "requests.jsonl"))
        for row, end in zip(rows, [2, 4, 999, 1000, 1001]):
            row["finish_ms"] = end
        rows[0]["status"] = "client_saturated"
        (out / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        result = report.summarize(out)
        self.assertEqual(result["success_per_s"], 2)
        self.assertEqual(result["successful_after_window"], 2)
        self.assertEqual(result["failures_by_type"], {"client_saturated": 1})

    def test_overlap_uses_union(self):
        events = [{"kind":"compute", "start_us":0, "end_us":5},
                  {"kind":"compute", "start_us":3, "end_us":8},
                  {"kind":"copy", "start_us":2, "end_us":7, "need_us":"5"},
                  {"kind":"copy", "start_us":6, "end_us":10, "need_us":"11"}]
        result = overlap.analyze(events)
        self.assertEqual(result["copy_us"], 8)
        self.assertEqual(result["copy_overlap_ratio"], .75)
        self.assertEqual(result["late_copies"], 1)
        self.assertIsNone(overlap.analyze(events[:2])["copy_overlap_ratio"])
        with self.assertRaises(ValueError):
            overlap.analyze([{"kind":"copy", "start_us":8, "end_us":8}])

    def test_reject_unpinned_scheduler(self):
        src = self.root / "src"
        path = src / observe._SCHEDULER
        path.parent.mkdir(parents=True)
        path.write_text("unrelated scheduler")
        with self.assertRaises(ValueError):
            observe.prepare(src, self.root / "overlay")
        self.assertFalse((self.root / "overlay").exists())
