"""Synthetic byte ranges. No socket, model or external dataset required."""
from contextlib import redirect_stderr
import hashlib
import io
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from scripts import assets, transfer


class Response(io.BytesIO):
    status = 206

    def __init__(self, content, start, end):
        super().__init__(content[start:end + 1])
        self.headers = {"Content-Range": f"bytes {start}-{end}/{len(content)}"}


class DownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.data = bytes(range(79))
        self.spec = {"bytes": len(self.data), "sha256": hashlib.sha256(self.data).hexdigest()}
        self.target = self.root / "fixture" / "model.safetensors"
        self.target.parent.mkdir()
        lock = {"test": {"path": "fixture", "base": "https://example.invalid/",
                         "files": {self.target.name: self.spec}}}
        self.calls = []
        self.stderr = io.StringIO()
        for ctx in [patch.object(assets, "ROOT", self.root), patch.object(assets, "LOCK", lock),
                    patch.object(assets, "RANGE_THRESHOLD", 1),
                    patch.object(transfer, "CHUNK", 32), patch.object(transfer, "BUFFER", 8),
                    patch.object(transfer, "request", self.request), redirect_stderr(self.stderr)]:
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)

    def request(self, url, start, end):
        self.calls.append((start, end))
        return Response(self.data, start, end)

    def test_legacy_still_growing_then_resume(self):
        old = self.target.parent / "tmp_sample" / "model.safetensors.part"
        old.parent.mkdir()
        old.write_bytes(self.data[:38])
        assets.fetch("test", save_partial=True)
        self.assertIn("Saved 38 bytes", self.stderr.getvalue())
        self.assertEqual(old.read_bytes(), self.data[:38])
        self.assertFalse(self.calls)
        old.write_bytes(self.data[:54])
        assets.fetch("test", save_partial=True)
        old.unlink()
        assets.fetch("test", jobs=2)
        self.assertCountEqual(self.calls, [(54, 63), (64, 78)])
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertIn("MiB/s", self.stderr.getvalue())
        self.assertIn("100.00%", self.stderr.getvalue())
        self.assertFalse(list(self.root.rglob("*.part")))
        self.calls.clear()
        assets.fetch("test", check_only=True)
        assets.fetch("test")
        self.assertFalse(self.calls)

    def test_interrupted_ranges_survive_and_parallelize(self):
        def short_response(url, start, end):
            resp = self.request(url, start, end)
            resp.truncate(11 if start == 0 else 0)
            return resp

        cancel = threading.Event()
        with patch.object(transfer, "request", short_response), patch.object(cancel, "wait"):
            part = transfer.parts(self.target, self.spec)[0]
            with self.assertRaises(OSError):
                transfer.transfer_range("https://example.invalid", part, 79, cancel)
        self.assertFalse(self.target.exists())
        self.assertEqual(part[0].read_bytes(), self.data[:11])
        self.calls.clear()
        both = threading.Barrier(2)

        def concurrent(url, start, end):
            if start in (11, 32):
                both.wait(timeout=5)
            return self.request(url, start, end)

        with patch.object(transfer, "request", concurrent):
            assets.fetch("test", jobs=2)
        self.assertCountEqual(self.calls, [(11, 31), (32, 63), (64, 78)])
        self.assertEqual(self.target.read_bytes(), self.data)

    def test_wrong_range_rejected_before_any_write(self):
        with patch.object(transfer, "request", lambda *args: Response(self.data, 1, 2)):
            with self.assertRaisesRegex(ValueError, "Content-Range"):
                assets.fetch("test", jobs=1)
        self.assertFalse(self.target.exists())
        self.assertFalse(list(self.root.rglob("*.part")))

    def test_corrupt_ranges_not_published(self):
        part = transfer.parts(self.target, self.spec)[0][0]
        part.write_bytes(b"wrong!")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            assets.fetch("test")
        self.assertFalse(self.target.exists())
        self.assertTrue(list(self.root.rglob("*.bad-*")))
        assets.fetch("test")
        self.assertEqual(self.target.read_bytes(), self.data)

    def test_single_writer_and_missing_legacy_file(self):
        with self.assertRaisesRegex(ValueError, "No active"):
            assets.fetch("test", save_partial=True)
        with transfer.writer(self.target):
            with self.assertRaisesRegex(ValueError, "Another download"):
                assets.fetch("test")
        self.assertFalse(self.calls)

    def test_no_range_support_uses_checked_fallback(self):
        def whole_response(*args):
            resp = Response(self.data, 0, 78)
            resp.status = 200
            return resp

        with patch.object(transfer, "request", whole_response), \
                patch.object(assets, "single", side_effect=lambda u, s, p: p.write_bytes(self.data)) as single:
            assets.fetch("test", jobs=2)
            self.assertEqual(single.call_count, 1)
        self.assertEqual(self.target.read_bytes(), self.data)
