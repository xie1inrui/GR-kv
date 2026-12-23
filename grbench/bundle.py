"""Collect only compact run metadata and aggregate results for manual review."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def bundle(folder):
    parent = folder.parent
    names = [folder / "plan.json", folder / "summary.json", parent / "device.json",
             parent / "server-settings.txt", parent / "gr.yaml"]
    if not all(path.is_file() for path in names):
        raise ValueError("Missing plan, summary, server settings, device or GR configuration")
    plan, summary = [json.loads(path.read_text()) for path in names[:2]]
    if plan["run"] != summary["run"] or not summary["complete"]:
        raise ValueError("Mismatched or unfinished run")
    items = {path.name: path.read_bytes() for path in names}
    digest = {key: hashlib.sha256(content).hexdigest() for key, content in items.items()}
    dest = folder / "review.zip"
    with ZipFile(dest, "x", compression=ZIP_DEFLATED) as archive:
        for name, data in items.items():
            archive.writestr(name, data)
        archive.writestr("sha256.json", json.dumps(digest, indent=2))
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print("Review locally before sharing:", bundle(parser.parse_args().folder))
