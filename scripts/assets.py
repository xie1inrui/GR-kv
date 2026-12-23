"""Fetch an explicitly selected public asset to GR_ROOT, or verify it offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("GR_ROOT") or REPO / "assets").expanduser().resolve()
LOCK = json.loads((REPO / "configs/assets.lock.json").read_text(encoding="utf-8"))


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


def fetch(key, check_only=False, config_only=False):
    folder = directory(key)
    for name, spec in LOCK[key]["files"].items():
        if config_only and name != "config.json":
            continue
        if Path(name).name != name:
            raise ValueError("Expected a plain filename")
        target = folder / name
        if check_only or target.exists():
            verify(target, spec)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Fetching {name} ({spec['bytes']:,} bytes)", file=sys.stderr)
        with tempfile.TemporaryDirectory(dir=folder) as staging:
            tmp = Path(staging) / (name + ".part")
            subprocess.run([
                "curl", "--fail", "--silent", "--show-error", "--location",
                "--proto", "=https", "--connect-timeout", "20", "--retry", "3",
                "--max-filesize", str(spec["bytes"]), "--output", str(tmp),
                LOCK[key]["base"] + name,
            ], check=True)
            verify(tmp, spec)
            # Publish only verified files. Never overwrite another user's copy.
            os.link(tmp, target)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=LOCK)
    parser.add_argument("--check", action="store_true", help="verify only, no network")
    parser.add_argument("--config-only", action="store_true", help="model config only")
    args = parser.parse_args()
    if args.config_only and "config.json" not in LOCK[args.asset]["files"]:
        parser.error("--config-only is for models")
    try:
        print(fetch(args.asset, args.check, args.config_only))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
