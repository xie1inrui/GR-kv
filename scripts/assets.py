"""Fetch an explicitly selected public asset to GR_ROOT, or verify it offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

if __package__:
    from . import transfer
else:
    import transfer


REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("GR_ROOT") or REPO / "assets").expanduser().resolve()
LOCK = json.loads((REPO / "configs/assets.lock.json").read_text(encoding="utf-8"))
RANGE_THRESHOLD = 8 * 1024**2


def directory(key):
    path = (ROOT / LOCK[key]["path"]).resolve()
    path.relative_to(ROOT)
    return path


def verify(path, spec):
    if path.stat().st_size != spec["bytes"]:
        raise ValueError(f"Size mismatch: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != spec["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")


def single(url, spec, tmp):
    quiet = ["--silent"] if spec["bytes"] < RANGE_THRESHOLD else []
    subprocess.run([
        "curl", "--fail", *quiet, "--show-error", "--location",
        "--proto", "=https", "--connect-timeout", "20", "--retry", "3",
        "--speed-limit", "1024", "--speed-time", "60",
        "--max-filesize", str(spec["bytes"]), "--output", str(tmp), url,
    ], check=True)


def fetch(key, check_only=False, config_only=False, jobs=4, save_partial=False):
    folder = directory(key)
    saved = 0
    for name, spec in LOCK[key]["files"].items():
        if config_only and name != "config.json":
            continue
        if Path(name).name != name:
            raise ValueError("Expected a plain filename")
        target = folder / name
        if save_partial:
            if spec["bytes"] >= RANGE_THRESHOLD and folder.exists() and not target.exists():
                with transfer.writer(target):
                    count = transfer.save_legacy(target, spec)
                if count:
                    print(f"Saved {count:,} bytes of {name}", file=sys.stderr)
                    saved += count
            continue
        if check_only or target.exists():
            verify(target, spec)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Fetching {name} ({spec['bytes']:,} bytes)", file=sys.stderr)
        with transfer.writer(target), tempfile.TemporaryDirectory(dir=folder) as staging:
            tmp = Path(staging) / "assembled"
            url = LOCK[key]["base"] + name
            chunks = []
            if spec["bytes"] >= RANGE_THRESHOLD:
                try:
                    chunks = transfer.download(url, target, spec, jobs, tmp)
                except transfer.RangeUnsupported:
                    print("Range unavailable, falling back to a single download.", file=sys.stderr)
                    single(url, spec, tmp)
            else:
                single(url, spec, tmp)
            try:
                verify(tmp, spec)
            except ValueError:
                if chunks:
                    src = chunks[0].parent
                    bad = src.with_name(src.name + f".bad-{time.time_ns()}")
                    src.rename(bad)
                    print(f"Invalid parts kept in {bad}. Run again to download a fresh copy.", file=sys.stderr)
                raise
            # Publish only verified files. Never overwrite another user's copy.
            os.link(tmp, target)
            for path in chunks:
                path.unlink()
    if save_partial and not saved:
        raise ValueError(f"No active legacy .part found in {folder}. Check the original download directory.")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=LOCK)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="verify only, no network")
    group.add_argument("--save-partial", action="store_true",
                       help="snapshot the old downloader's live temporary file BEFORE stopping it")
    parser.add_argument("--jobs", type=int, default=4, help="parallel ranges per large file (1-16, default 4)")
    parser.add_argument("--config-only", action="store_true", help="model config only")
    args = parser.parse_args()
    if not 1 <= args.jobs <= 16:
        parser.error("--jobs must be between 1 and 16")
    if args.config_only and (args.save_partial or "config.json" not in LOCK[args.asset]["files"]):
        parser.error("--config-only requires a model and cannot be used with --save-partial")
    try:
        print(fetch(args.asset, args.check, args.config_only, args.jobs, args.save_partial))
    except KeyboardInterrupt:
        sys.exit("Interrupted. Saved ranges will be reused on the next run.")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
