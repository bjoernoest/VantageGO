"""InterPro features for the CAFA5 proteins: the input of both DeepGraphGO and DeepGOZero.

Both methods describe a protein by the binary vector of the InterPro entries it matches (InterProScan in their papers).
Running InterProScan over about 284k proteins is a multi-day CPU job; the InterPro consortium publishes the result of
that scan for all of UniProtKB (``protein2ipr.dat.gz``: accession, InterPro entry, name, signature, start, end), so the
pipeline downloads it and keeps the rows of the CAFA5 proteins. The release is fixed to **94.0 (2023-05-09)**, the
last one before the CAFA5 deadline (2023-08-21); the matches are computed from sequence only.

    python -m cafa5ext.interpro url                       # what is downloaded
    python -m cafa5ext.interpro download [--dest DIR]     # resumable, checked with gzip -t
    python -m cafa5ext.interpro build [--src FILE]        # processed/interpro.npz, interpro_entries.tsv, coverage.json

Optional fallback for proteins the release does not cover: InterProScan itself (not wired in; ``coverage.json`` reports
how many proteins are affected).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
import sys
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from cafa5ext import PROCESSED, RAW

log = logging.getLogger(__name__)
RELEASE = "94.0"
BASE = "https://ftp.ebi.ac.uk/pub/databases/interpro/releases"
NAME = "protein2ipr.dat.gz"
DEST = RAW / "interpro" / RELEASE


def url(name: str = NAME, release: str = RELEASE) -> str:
    return f"{BASE}/{release}/{name}"


def expected_md5(timeout: int = 60, release: str = RELEASE) -> str:
    """The published md5 of ``protein2ipr.dat.gz`` (first token of the ``.md5`` file next to it)."""
    if shutil.which("wget"):  # curl does not work on the server; wget does
        r = subprocess.run(
            ["wget", "-q", "-O", "-", f"--timeout={timeout}", "--tries=3", url(NAME + ".md5", release)],
            capture_output=True,
            text=True,
            check=False,
        )
        if r.returncode == 0 and r.stdout.split():
            return r.stdout.split()[0]
    with urllib.request.urlopen(url(NAME + ".md5", release), timeout=timeout) as r2:  # noqa: S310  (fixed https URL)
        return r2.read().decode().split()[0]


def md5_of(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.md5()  # noqa: S324  (integrity check against the published checksum, not security)
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def gzip_ok(path: Path) -> bool:
    """``gzip -t`` (``pigz -t`` when there): the archive is complete and not damaged."""
    cmd = ["pigz", "-t", str(path)] if shutil.which("pigz") else ["gzip", "-t", str(path)]
    return subprocess.run(cmd, check=False, capture_output=True).returncode == 0


def download(dest: Path = DEST, retries: int = 8, release: str = RELEASE) -> Path:
    """Fetch ``protein2ipr.dat.gz`` (resumable) and check that it is a complete gzip file (no md5). Returns the path."""
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / NAME
    ver = (
        dest / "VERIFIED"
    )  # no md5 (EBI's file does not match the download); the check is: wget finished and gzip -t passes
    msg = f"checking for {out.resolve()}: "
    if out.exists():
        msg += f"found ({out.stat().st_size / 1e9:.1f} GB), verified marker {'yes' if ver.exists() else 'no'}"
    else:
        msg += "not found"
    print(msg, file=sys.stderr, flush=True)
    if out.exists() and ver.exists():
        print("  already verified, nothing to download", file=sys.stderr, flush=True)
        return out
    if out.exists():  # there but never checked: test it before downloading anything
        print(
            "  checking the existing file with gzip -t (a few minutes, no output)",
            file=sys.stderr,
            flush=True,
        )
        if gzip_ok(out):
            ver.write_text("gzip -t ok\n")
            print("  complete and valid, nothing to download", file=sys.stderr, flush=True)
            return out
        print("  incomplete or damaged: resuming the download", file=sys.stderr, flush=True)
    for attempt in range(1, retries + 1):
        print(f"▶ {NAME}  try {attempt}/{retries}", file=sys.stderr, flush=True)
        print(f"  url: {url(release=release)}", file=sys.stderr, flush=True)
        prog = "--progress=bar:force:noscroll" if sys.stderr.isatty() else "--progress=dot:giga"
        tool = [
            "wget",
            "-q",
            "--show-progress",
            prog,
            "-c",
            "--tries=1",
            "--timeout=60",
            "-O",
            str(out),
            url(release=release),
        ]
        if shutil.which("wget") is None:
            tool = [
                "curl",
                "-sSfL",
                "-C",
                "-",
                "--retry",
                "3",
                "--connect-timeout",
                "30",
                "-o",
                str(out),
                url(release=release),
            ]
        done = subprocess.run(tool, check=False).returncode == 0
        if done and out.exists():
            print(
                f"  {NAME}: download finished, checking it with gzip -t (a few minutes, no output)",
                file=sys.stderr,
                flush=True,
            )
        if done and out.exists() and gzip_ok(out):
            print(f"  {NAME}: complete and valid", file=sys.stderr, flush=True)
            ver.write_text("gzip -t ok\n")
            return out
        log.warning("incomplete or damaged file after attempt %d", attempt)
        if done and out.exists():  # complete download that is not a valid gzip: start over
            out.unlink()
    raise RuntimeError(f"{out}: not a complete gzip file after {retries} tries")


def stream_matches(path: Path, accessions: set[str]) -> Iterator[tuple[str, str]]:
    """(accession, InterPro entry) pairs of the rows whose accession is in ``accessions``; duplicates possible."""
    wanted = {a.encode() for a in accessions}
    cmd = ["pigz", "-dc", str(path)] if shutil.which("pigz") else ["gzip", "-dc", str(path)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=1 << 22) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            tab = line.find(b"\t")
            acc = line[:tab]
            if acc in wanted:
                ipr = line[tab + 1 : line.find(b"\t", tab + 1)]
                yield acc.decode(), ipr.decode()
        if proc.wait() != 0:
            raise RuntimeError(f"{' '.join(cmd)} failed: {path} is corrupt or truncated")


def matrix_from_pairs(
    pairs: Iterable[tuple[str, str]], accessions: list[str], min_proteins: int = 1
) -> tuple[sp.csr_matrix, list[str]]:
    """Binary (proteins x InterPro entries) matrix in the order of ``accessions``; entries seen in fewer than
    ``min_proteins`` proteins are dropped; entry columns are sorted by id."""
    row = {a: i for i, a in enumerate(accessions)}
    seen = {(row[a], i) for a, i in pairs if a in row}
    entries = sorted({i for _, i in seen})
    col = {e: j for j, e in enumerate(entries)}
    r = np.fromiter((p for p, _ in seen), dtype=np.int64, count=len(seen))
    c = np.fromiter((col[e] for _, e in seen), dtype=np.int64, count=len(seen))
    m = sp.csr_matrix((np.ones(len(seen), dtype=np.float32), (r, c)), shape=(len(accessions), len(entries)))
    if min_proteins > 1:
        keep = np.flatnonzero(np.asarray(m.sum(axis=0)).ravel() >= min_proteins)
        m, entries = m[:, keep].tocsr(), [entries[k] for k in keep]
    return m, entries


def coverage(m: sp.csr_matrix, flags: dict[str, np.ndarray]) -> dict:
    """Share of the proteins of each group (boolean masks) with at least one InterPro entry."""
    has = np.asarray(m.getnnz(axis=1)).ravel() > 0
    out = {"proteins": int(m.shape[0]), "entries": int(m.shape[1]), "nnz": int(m.nnz)}
    for name, mask in flags.items():
        out[f"{name}_n"] = int(mask.sum())
        out[f"{name}_with_interpro"] = float(has[mask].mean()) if mask.any() else float("nan")
    return out


def build(src: Path, min_proteins: int = 1) -> dict:
    """Filter ``protein2ipr.dat.gz`` to the CAFA5 protein index and write the matrix next to the other inputs."""
    import pandas as pd

    from cafa5.data import PROCESSED as P5
    from cafa5.naive import eval_proteins

    proteins = pd.read_parquet(P5 / "proteins.parquet")
    accessions = proteins.accession.tolist()
    log.info("filtering %s for %d proteins", src, len(accessions))
    m, entries = matrix_from_pairs(stream_matches(src, set(accessions)), accessions, min_proteins)
    ev = set(eval_proteins())
    stats = coverage(
        m,
        {
            "train": proteins.is_train.to_numpy(),
            "target": proteins.is_target.to_numpy(),
            "evaluation": proteins.accession.isin(ev).to_numpy(),
        },
    )
    stats |= {"release": RELEASE, "source": str(src), "min_proteins": min_proteins}
    PROCESSED.mkdir(parents=True, exist_ok=True)
    sp.save_npz(PROCESSED / "interpro.npz", m)
    (PROCESSED / "interpro_entries.tsv").write_text("\n".join(entries) + "\n")
    (PROCESSED / "interpro_coverage.json").write_text(json.dumps(stats, indent=1))
    log.info("interpro: %s", stats)
    return stats


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("url")
    d = sub.add_parser("download")
    d.add_argument("--dest", type=Path, default=DEST)
    b = sub.add_parser("build")
    b.add_argument("--src", type=Path, default=DEST / NAME)
    b.add_argument("--min-proteins", type=int, default=1)
    a = ap.parse_args(argv)
    if a.cmd == "url":
        print(url())
    elif a.cmd == "download":
        print(download(a.dest))
    else:
        build(a.src, a.min_proteins)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
