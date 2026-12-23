"""Resumable byte-range downloads for the Unix hosts used by this project."""
import concurrent.futures as futures
from contextlib import contextmanager
import fcntl
import http.client
import os
import shutil
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener


CHUNK = 64 * 1024 * 1024
BUFFER = 256 * 1024


class RangeUnsupported(ValueError):
    pass


class HTTPSOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise ValueError("Refusing non-HTTPS redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def request(url, start, end):
    if not url.startswith("https://"):
        raise ValueError("Expected an HTTPS download URL")
    req = Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    return build_opener(HTTPSOnly()).open(req, timeout=30)


@contextmanager
def writer(target):
    """One writer per asset directory. Downloading a model and dataset is independent."""
    fd = os.open(target.parent, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Another download is writing to {target.parent}") from None
        yield
    finally:
        os.close(fd)


def parts(target, spec):
    directory = target.parent / ".downloads" / spec["sha256"]
    directory.mkdir(parents=True, exist_ok=True)
    return [(directory / f"{start}.part", start, min(start + CHUNK, spec["bytes"]))
            for start in range(0, spec["bytes"], CHUNK)]


def size(path):
    return path.stat().st_size if path.exists() else 0


def save_legacy(target, spec):
    """Snapshot a bounded prefix of the previous downloader's live temporary file."""
    candidates = [p for p in target.parent.glob(f"tmp*/{target.name}.part")
                  if not p.parent.is_symlink() and not p.is_symlink() and p.is_file()]
    if not candidates:
        return 0
    with max(candidates, key=size).open("rb") as src:
        limit = os.fstat(src.fileno()).st_size
        if not 0 < limit <= spec["bytes"]:
            raise ValueError(f"Invalid temporary file size for {target.name}: {limit}")
        for path, start, stop in parts(target, spec):
            if start >= limit:
                break
            offset = start + size(path)
            if offset >= min(stop, limit):
                continue
            src.seek(offset)
            with path.open("ab") as out:
                while offset < min(stop, limit):
                    data = src.read(min(BUFFER, min(stop, limit) - offset))
                    if not data:
                        raise OSError("Old download changed during snapshot. Retry --save-partial.")
                    out.write(data)
                    offset += len(data)
    return limit


def transfer_range(url, part, total, cancel):
    path, start, stop = part
    for attempt in range(4):
        offset = start + size(path)
        if offset == stop or cancel.is_set():
            return
        if offset > stop:
            raise ValueError(f"Oversized partial file: {path}")
        try:
            with request(url, offset, stop - 1) as response:
                if response.status == 200:
                    raise RangeUnsupported("Server ignored the byte range")
                expected = f"bytes {offset}-{stop - 1}/{total}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"Unexpected Content-Range, expected {expected}")
                with path.open("ab") as out:
                    while offset < stop and not cancel.is_set():
                        data = response.read1(min(BUFFER, stop - offset))
                        if not data:
                            raise ConnectionError("Download ended before the requested range")
                        out.write(data)
                        offset += len(data)
            return
        except (OSError, http.client.HTTPException) as error:
            if isinstance(error, HTTPError):
                error.close()
                if error.code < 500 and error.code not in (408, 429):
                    raise
            if attempt == 3:
                raise OSError(f"Range starting at {offset} failed: {error}") from error
            cancel.wait(2 ** attempt)


def download(url, target, spec, jobs, tmp):
    """Keep ranges until the caller has verified and published the assembled file."""
    chunks = parts(target, spec)
    total = spec["bytes"]
    initial = sum(size(path) for path, _, _ in chunks)
    cancel = threading.Event()
    started = time.monotonic()
    print(f"{target.name}: {initial:,}/{total:,} bytes saved, "
          f"up to {min(jobs, len(chunks))} connections", file=sys.stderr)
    with futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = {pool.submit(transfer_range, url, part, total, cancel) for part in chunks}
        try:
            while pending:
                done, pending = futures.wait(pending, timeout=2, return_when=futures.FIRST_EXCEPTION)
                for task in done:
                    task.result()
                current = sum(size(path) for path, _, _ in chunks)
                rate = (current - initial) / max(time.monotonic() - started, 0.001)
                eta = f"{(total - current) / rate:.0f}s" if rate > 0 else "--"
                print(f"{target.name}: {current / total:6.2%}  "
                      f"{current / 2**20:.1f}/{total / 2**20:.1f} MiB  "
                      f"{rate / 2**20:.2f} MiB/s  ETA {eta}", file=sys.stderr,
                      end="\r" if pending and sys.stderr.isatty() else "\n", flush=True)
        finally:
            cancel.set()
            for task in pending:
                task.cancel()
    print(f"Assembling and verifying {target.name} ...", file=sys.stderr)
    with tmp.open("xb") as out:
        for path, start, stop in chunks:
            if size(path) != stop - start:
                raise ValueError(f"Incomplete range: {path}")
            with path.open("rb") as src:
                shutil.copyfileobj(src, out, length=BUFFER)
    return [path for path, _, _ in chunks]
