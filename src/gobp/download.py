"""Idempotent downloads driven by the ``downloads:`` list in ``configs/data.yaml``.

python -m gobp.download [--only GROUP ...] [--dry-run] [--yes]
"""

import argparse
import datetime as dt
import gzip
import hashlib
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import yaml

from gobp import paths

GROUPS = (
    "labels",
    "timeline",
    "sequences",
    "embeddings",
    "networks",
    "models",
    "fallback",
    "aux",
    "domains",
    "merged",
)
MANIFEST_COLS = ["name", "kind", "url", "release", "release_date", "sha256", "bytes", "downloaded_at"]
MIN_HOST_INTERVAL_S = 5.0
CONFIRM_BYTES = 2 * 1024**3
# a scanning proxy may hold the first bytes back for minutes: generous read timeout, more (resuming) retries
TIMEOUT_S = float(os.environ.get("GOBP_DOWNLOAD_TIMEOUT", "900"))
RETRIES = int(os.environ.get("GOBP_DOWNLOAD_RETRIES", "8"))

_last_request: dict[str, float] = {}


def load_downloads(config: Path | None = None) -> list[dict]:
    cfg = yaml.safe_load((config or paths.CONFIGS / "data.yaml").read_text())
    return cfg["downloads"]


def dest_path(item: dict) -> Path:
    return paths.RAW / item["name"].split("_")[0] / item["release"] / item["filename"]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(path: Path | None = None) -> dict[str, dict]:
    path = path or paths.MANIFEST
    if not path.exists():
        return {}
    lines = path.read_text().splitlines()
    cols = lines[0].split("\t")
    return {r["name"]: r for r in (dict(zip(cols, ln.split("\t"), strict=True)) for ln in lines[1:] if ln)}


def sync_manifest_metadata(manifest: dict[str, dict], items: list[dict]) -> bool:
    """Refresh kind / release / release_date of existing manifest rows from the config; True if changed."""
    changed = False
    for it in items:
        row = manifest.get(it["name"])
        if row is None:
            continue
        for key in ("kind", "release", "release_date"):
            if row.get(key) != str(it[key]):
                row[key], changed = str(it[key]), True
    return changed


def write_manifest(rows: dict[str, dict], path: Path | None = None) -> None:
    path = path or paths.MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    out = ["\t".join(MANIFEST_COLS)]
    out += ["\t".join(str(r[c]) for c in MANIFEST_COLS) for r in rows.values()]
    path.write_text("\n".join(out) + "\n")


def verify_integrity(path: Path, suffix: str | None = None) -> None:
    """Raise ``ValueError`` if a .gz or .zip file is corrupt (``suffix`` overrides the file's own)."""
    suffix = suffix or path.suffix
    if suffix == ".gz":
        with gzip.open(path, "rb") as f:
            while f.read(1 << 22):
                pass
    elif suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
            if bad is not None:
                raise ValueError(f"corrupt member {bad} in {path}")


def _throttle(url: str) -> None:
    host = urlparse(url).netloc
    wait = _last_request.get(host, 0.0) + MIN_HOST_INTERVAL_S - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_request[host] = time.monotonic()


def _download(url: str, part: Path) -> None:
    """Append the rest of ``url`` to ``part`` (HTTP Range when ``part`` already has bytes); raise if short."""
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "gobp/0.1", **({"Range": f"bytes={have}-"} if have else {})}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        if have and r.status != 206:  # the server ignored the range: start over
            have = 0
        total = r.headers.get("Content-Length")
        expected = have + int(total) if total is not None else None
        with part.open("ab" if have else "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    if expected is not None and part.stat().st_size < expected:  # the connection dropped: resume next try
        raise ConnectionError(f"incomplete: {part.stat().st_size} of {expected} bytes")


def fetch(url: str, dest: Path) -> None:
    """Download to ``dest.part`` with retries and exponential backoff, then rename.

    A dropped connection keeps the partial file and the next try resumes it (HTTP Range); only a complete
    file that fails the integrity check is deleted and fetched again from the start."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(RETRIES):
        try:
            _throttle(url)
            _download(url, part)
            try:
                verify_integrity(part, dest.suffix)
            except (ValueError, EOFError, OSError):
                part.unlink(missing_ok=True)  # complete but corrupt: the next try starts over
                raise
            part.rename(dest)
            return
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, EOFError) as e:
            if attempt == RETRIES - 1:
                raise RuntimeError(f"failed to fetch {url}: {e}") from e
            backoff = 2 ** (attempt + 1) * MIN_HOST_INTERVAL_S / 2.5
            print(f"  retry {attempt + 1}/{RETRIES} after {backoff:.0f}s ({e})", file=sys.stderr)
            time.sleep(backoff)


def select(items: list[dict], only: list[str] | None) -> list[dict]:
    default = (
        [g for g in GROUPS if g not in ("fallback", "models", "aux", "domains", "merged")]
        if not only
        else only
    )  # aux: WITH_AUX=1; domains: the `domains` stage (WP8); merged: WITH_POOL=1 (plan_next part B)
    return [i for i in items if i["group"] in default]


def run(only: list[str] | None, dry_run: bool, assume_yes: bool, check_only: bool = False) -> int:
    return fetch_items(select(load_downloads(), only), dry_run, assume_yes, check_only)


def ensure(wanted) -> int:
    """Fetch the configured downloads for which ``wanted(item)`` is true and that are not on disk yet.

    Lets a pipeline stage pull exactly the sources it needs, so it also works when the ``data`` stage was
    skipped or ran before a new source was added to ``configs/data.yaml``. Idempotent and offline-safe when
    everything is present (nothing is requested).
    """
    return fetch_items([i for i in load_downloads() if wanted(i)], dry_run=False, assume_yes=False)


def fetch_items(items: list[dict], dry_run: bool, assume_yes: bool, check_only: bool = False) -> int:
    """Fetch what is missing; ``check_only`` never downloads (exit 3 if something is missing or corrupt)."""
    manifest = read_manifest()
    if sync_manifest_metadata(manifest, load_downloads()):
        write_manifest(manifest)
    todo = []
    for it in items:
        dest = dest_path(it)
        m = manifest.get(it["name"])
        done = dest.exists() and m is not None and m["sha256"] == sha256_of(dest)
        if dest.exists() and not done:  # put there (or replaced) by hand, e.g. wget -c: adopt it if intact
            why = "not in the manifest" if m is None else "differs from the manifest"
            print(f"checking {dest} ({why}; reads the whole file)", flush=True)
            try:
                verify_integrity(dest)
            except (ValueError, EOFError, OSError) as e:
                print(f"{dest} is corrupt ({e})" + ("" if check_only else ": fetching it again"))
            else:
                manifest[it["name"]] = record(it, dest, "adopted")
                write_manifest(manifest)
                done = True
                print(f"adopted {dest} (already on disk, intact)")
        todo.append((it, dest, done))
    total_mb = sum(it.get("approx_mb") or 0 for it, _, done in todo if not done)
    print(f"{'name':24} {'group':11} {'approx MB':>9}  status")
    for it, dest, done in todo:
        status = "present" if done else f"to fetch (not found at {dest})" if not dest.exists() else "to fetch"
        print(f"{it['name']:24} {it['group']:11} {it.get('approx_mb') or '?':>9}  {status}")
    print(f"planned download: ~{total_mb} MB")
    if check_only:
        missing = [str(dest) for _, dest, done in todo if not done]
        for p in missing:
            print(f"missing or corrupt: {p}")
        if missing:
            print("fetch them first: bash scripts/fetch_pool_sources.sh (resumable, outside the pipeline)")
        return 3 if missing else 0
    if dry_run:
        return 0
    if total_mb * 1024**2 > CONFIRM_BYTES and not assume_yes:
        print("More than 2 GB planned in one invocation: fetch group by group, or pass --yes after approval.")
        return 2
    for it, dest, done in todo:
        if done:
            continue
        print(f"fetching {it['name']} -> {dest}")
        fetch(it["url"], dest)
        manifest[it["name"]] = record(it, dest)
        write_manifest(manifest)
    return 0


def record(it: dict, dest: Path, how: str = "") -> dict:
    """Manifest row of a file on disk (``how`` = "adopted" for one placed there by hand)."""
    when = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    return {
        "name": it["name"],
        "kind": it["kind"],
        "url": it["url"],
        "release": it["release"],
        "release_date": it["release_date"],
        "sha256": sha256_of(dest),
        "bytes": dest.stat().st_size,
        "downloaded_at": f"{when} ({how})" if how else when,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="+", choices=GROUPS, help="download only these groups")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true", help="confirm a >2 GB invocation")
    ap.add_argument(
        "--check-only",
        action="store_true",
        help="never download: register intact files, exit 3 if any is missing",
    )
    a = ap.parse_args(argv)
    return run(a.only, a.dry_run, a.yes, a.check_only)


if __name__ == "__main__":
    sys.exit(main())
