"""Non-experimental annotations from CAFA5's own GOA snapshot, as stacker features.

CAFA5's official ``all_evidence`` baseline was built from GOA 2023-07-12 (release 216 in EBI's archive; see
``cafa5_plan.md``). The thesis track's GOA 221 (2024-06-14) is a later, different task and is deliberately not
used here. This module streams the release once, keeps only the proteins of the CAFA5 index, and writes sparse
matrices aligned with ``ctx.terms[asp]``:

* ``ann_<code>``: propagated presence of an annotation with an evidence code (IEA, ISS, ...);
* ``ann_group_<group>``: the same, grouped into IEA / homology / phylogenetic / author / curator / other;
* ``ann_count``: number of direct (non-experimental) annotation rows under the term;
* ``ann_codes``: number of distinct evidence codes under the term;
* ``ann_sources``: number of distinct references/with-from/assigned_by sources under the term.

Every row passes the release's own date filter (annotation date <= CAFA5 deadline, NOT removed, UniProtKB only).
The provenance (URL, release, file size, sha256, deadline) is written to ``manifest.json`` next to the matrices.

    python -m cafa5stack.extensions.evidence build [--gaf /path/goa_uniprot_all.gaf.216.gz]
    python -m cafa5stack.extensions.evidence download [--dest DIR]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5stack.extensions import (
    ASPECTS,
    CAFA5_GOA_DATE,
    CAFA5_GOA_RELEASE,
    CAFA5_GOA_URL,
    DATA,
)

log = logging.getLogger(__name__)
DEADLINE = "2023-08-21"
CACHE = DATA / "evidence"
EVIDENCE_CODES = (
    "IEA", "ISS", "ISO", "ISA", "ISM", "IGC", "IBA", "IBD", "IKR", "IRD", "RCA", "NAS", "ND",
)
GROUPS = {
    "iea": ("IEA",),
    "homology": ("ISS", "ISO", "ISA", "ISM", "IGC", "IKR", "IRD", "RCA"),
    "phylogenetic": ("IBA", "IBD"),
    "author": ("NAS",),
    "curator": ("ND",),
}
GROUP_OF = {code: name for name, codes in GROUPS.items() for code in codes}
FEATURE_NAMES = (
    [f"ev_{c.lower()}" for c in EVIDENCE_CODES]
    + [f"ev_group_{g}" for g in GROUPS]
    + ["ev_any", "ev_count", "ev_codes", "ev_sources"]
)


def matrix_path(asp: str) -> Path:
    return CACHE / f"evidence_{asp}.npz"


def manifest_path() -> Path:
    return CACHE / "manifest.json"


def is_built(require_compliant: bool = True) -> bool:
    """True when all evidence matrices and the manifest exist (and record a compliant GAF).

    A stale matrix built from a noncompliant GAF must not make the submitter skip the evidence stage.
    """
    if not manifest_path().exists() or not all(matrix_path(a).exists() for a in ASPECTS):
        return False
    if not require_compliant:
        return True
    try:
        m = json.loads(manifest_path().read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return int(m.get("release", -1)) == CAFA5_GOA_RELEASE and not m.get("date_mismatch_allowed", False) and (
        m.get("release_date") == CAFA5_GOA_DATE
    )


def gaf_name(release: int = CAFA5_GOA_RELEASE) -> str:
    return f"goa_uniprot_all.gaf.{release}.gz"


def shared_gaf_candidates(release: int = CAFA5_GOA_RELEASE) -> list[Path]:
    """Likely shared locations of the all-species GAF, in priority order.

    ``CAFA5_GOA_FILE`` is an explicit override. CAFA5 raw data and extension-local copies follow.
    """
    from cafa5 import DATA as CAFA5_DATA

    name = gaf_name(release)
    roots: list[Path] = []
    env_file = os.environ.get("CAFA5_GOA_FILE")
    if env_file:
        explicit = Path(env_file).expanduser()
        roots.extend([explicit, explicit / name])
    roots += [
        CAFA5_DATA / "raw" / "goa" / str(release) / name,
        CAFA5_DATA / "raw" / "gaf" / name,
        CAFA5_DATA / "raw" / name,
        DATA / "evidence" / "gaf" / name,
        DATA / "evidence" / name,
    ]
    out: list[Path] = []
    seen: set[Path] = set()
    # Search the CAFA5 raw tree recursively as a final fallback.
    if CAFA5_DATA.exists():
        for p in CAFA5_DATA.rglob(name):
            if p.is_file() and p not in seen:
                out.append(p)
                seen.add(p)
    for p in roots:
        if p not in seen:
            out.append(p)
            seen.add(p)
    return out


def find_gaf(release: int = CAFA5_GOA_RELEASE) -> Path | None:
    """First usable GAF: a shared copy, or an extension-local copy whose gzip check passed.

    An interrupted extension download leaves the final filename without a ``.verified`` marker; it is not
    treated as a valid cached file (the next download resumes it instead of parsing a truncated GAF).
    """
    local_roots = {(DATA / "evidence" / "gaf").resolve(), (DATA / "evidence").resolve()}
    for p in shared_gaf_candidates(release):
        if not p.is_file():
            continue
        try:
            in_local_cache = p.resolve().parent in local_roots
        except OSError:
            in_local_cache = False
        if in_local_cache and not p.with_name(p.name + ".verified").exists():
            continue
        return p
    return None


def require_gaf(release: int = CAFA5_GOA_RELEASE) -> Path:
    p = find_gaf(release)
    if p is not None:
        return p
    locations = "\n  ".join(str(p) for p in shared_gaf_candidates(release))
    raise FileNotFoundError(
        f"{gaf_name(release)} not found. Set CAFA5_GOA_FILE=/path/to/{gaf_name(release)} or place it in a "
        f"shared location, or run `python -m cafa5stack.extensions.evidence download`. Searched:\n  {locations}"
    )


def sha256_of(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(dest: Path | None = None, release: int = CAFA5_GOA_RELEASE, url: str = CAFA5_GOA_URL) -> Path:
    """Find the shared CAFA5 GOA GAF, or download it once into the extension cache.

    The shared locations are checked first, so submitting the extension on a cluster that already has the
    GOA 216 file does not fetch it again. A download happens only when no shared/cached copy exists.
    """
    existing = find_gaf(release)
    if existing is not None:
        log.info("using existing GOA GAF: %s", existing)
        return existing
    dest = Path(dest) if dest is not None else (CACHE / "gaf")
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / gaf_name(release)
    verified = out.with_name(out.name + ".verified")
    if out.exists() and verified.exists():
        return out
    if shutil.which("wget"):
        cmd = ["wget", "-c", "--tries=3", "--timeout=900", "-O", str(out), url]
    else:
        cmd = ["curl", "-fL", "-C", "-", "--retry", "3", "-o", str(out), url]
    subprocess.run(cmd, check=True)
    subprocess.run(["gzip", "-t", str(out)], check=True)
    verified.write_text(f"{out.stat().st_size}\n")
    return out


def gaf_header(gaf: Path) -> dict[str, str]:
    """Read the leading GAF comment header without scanning the whole file.

    The important provenance field is ``!date-generated``. The filename alone is not evidence: a GAF
    named ``...216.gz`` can be mislabelled or truncated.
    """
    out: dict[str, str] = {}
    opener = gzip.open if str(gaf).endswith(".gz") else open
    with opener(gaf, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("!"):
                break
            m = re.match(r"!\s*([^:]+):\s*(.*?)\s*$", line)
            if m:
                out[m.group(1).strip().lower()] = m.group(2).strip()
    return out


def gaf_date(gaf: Path) -> str | None:
    """The GAF's own ``date-generated`` (YYYY-MM-DD), or None if the header has none."""
    value = gaf_header(gaf).get("date-generated")
    if not value:
        return None
    m = re.match(r"(\d{4})-?(\d{2})-?(\d{2})", value)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else None


def check_gaf_compliance(
    gaf: Path,
    expected_date: str = CAFA5_GOA_DATE,
    deadline: str = DEADLINE,
    strict: bool = True,
) -> dict:
    """Check that the GAF snapshot is the CAFA5 one and predates the CAFA5 deadline.

    The official non-experimental baseline is GOA 2023-07-12. A later release is not made compliant by
    filtering its annotation rows: it can contain changed/removed evidence and post-cutoff rows. An earlier
    release can miss annotations that were available before the deadline.
    """
    actual = gaf_date(gaf)
    expected = expected_date if strict else None
    ok = actual is not None and actual <= deadline and (expected is None or actual == expected)
    detail = {
        "gaf": str(gaf),
        "header_date": actual,
        "expected_date": expected_date,
        "deadline": deadline,
        "compliant": bool(ok),
    }
    if not ok:
        raise ValueError(
            f"GOA GAF date is {actual!r}, expected {expected_date!r} (CAFA5 baseline), with rows no later "
            f"than {deadline}. Use the correct GAF or pass --allow-date-mismatch only for a clearly labelled "
            f"different experiment."
        )
    return detail


def parse_date(value: str) -> int:
    """GAF date (YYYYMMDD, sometimes YYYY-MM-DD) -> yyyymmdd int; 0 when missing/invalid."""
    digits = "".join(ch for ch in value if ch.isdigit())
    return int(digits[:8]) if len(digits) >= 8 else 0


def read_gaf_rows(
    gaf: Path,
    wanted: set[str],
    deadline: str = DEADLINE,
    chunksize: int = 1_000_000,
    strict_dates: bool = True,
):
    """Yield filtered CAFA5 non-experimental annotation rows from a gzipped GOA GAF.

    Keeps UniProtKB, non-NOT, non-experimental evidence, an accession in ``wanted`` and annotation date no later
    than ``deadline`` (the release may contain rows with a later curation date; the deadline is the safe bound).
    """
    usecols = [0, 1, 3, 4, 5, 6, 7, 8, 10, 13, 14]
    names = [
        "db", "accession", "qualifier", "go", "reference", "evidence", "with_from", "aspect", "taxon",
        "date", "assigned_by",
    ]
    for chunk in pd.read_csv(
        gaf, sep="\t", comment="!", header=None, usecols=usecols, names=names, dtype=str,
        keep_default_na=False, quoting=3, compression="gzip", chunksize=chunksize,
    ):
        chunk = chunk[chunk.db == "UniProtKB"]
        chunk = chunk[chunk.accession.isin(wanted)]
        chunk = chunk[chunk.evidence.isin(EVIDENCE_CODES)]
        chunk = chunk[~chunk.qualifier.str.contains("NOT")]
        chunk = chunk.assign(date_i=chunk.date.map(parse_date))
        # The deadline always applies. strict_dates controls only whether undated rows are kept.
        chunk = chunk[(chunk.date_i > 0) | (not strict_dates and chunk.date_i == 0)]
        chunk = chunk[chunk.date_i <= int(deadline.replace("-", ""))]
        if len(chunk):
            yield chunk[["accession", "go", "evidence", "reference", "with_from", "assigned_by", "taxon", "date_i"]]


def build(
    gaf: Path,
    release: int = CAFA5_GOA_RELEASE,
    deadline: str = DEADLINE,
    min_count: int = 1,
    strict_dates: bool = True,
    allow_date_mismatch: bool = False,
) -> dict:
    """Parse GOA once and write the per-aspect evidence matrices.

    ``min_count`` is a safety filter on the number of proteins carrying an annotation *before* propagation.
    By default the GAF header must say 2023-07-12 and annotation rows must have a date no later than the
    CAFA5 deadline. ``allow_date_mismatch`` exists only for explicitly different experiments.
    """
    compliance = check_gaf_compliance(gaf, deadline=deadline, strict=not allow_date_mismatch)
    from cafa5.data import PROCESSED
    from cafa5.ontology import GoGraph

    proteins = pd.read_parquet(PROCESSED / "proteins.parquet")
    acc = proteins.accession.tolist()
    row = {a: i for i, a in enumerate(acc)}
    go = GoGraph(Path(__import__("cafa5").EVAL) / "go-basic.obo")
    by_aspect_terms = {
        asp: pd.read_csv(PROCESSED / f"terms_{asp}.tsv", header=None)[0].tolist() for asp in ASPECTS
    }
    col = {
        asp: {t: j for j, t in enumerate(terms)} for asp, terms in by_aspect_terms.items()
    }
    closure = go.closure().astype(np.float32)
    per_asp: dict[str, dict[str, sp.csr_matrix]] = {}
    counts = {"rows": 0, "unique": 0}
    direct: dict[str, dict[int, list[tuple[int, int, str, str]]]] = defaultdict(lambda: defaultdict(list))
    for chunk in read_gaf_rows(gaf, set(row), deadline, strict_dates=strict_dates):
        counts["rows"] += len(chunk)
        g = chunk.go.map(lambda t: go.primary(t))
        chunk = chunk.assign(go_i=g)
        chunk = chunk[chunk.go_i.notna()]
        if not len(chunk):
            continue
        chunk = chunk.assign(
            p=chunk.accession.map(row).astype(np.int64),
            g=chunk.go_i.map(go.index).astype(np.int64),
        )
        for p, gi, ev, ref, wf, assigned in zip(
            chunk.p, chunk.g, chunk.evidence, chunk.reference, chunk.with_from, chunk.assigned_by, strict=True
        ):
            asp = go.aspect[gi]
            if not asp:
                continue
            direct[asp][int(gi)].append((int(p), 1, ev, f"{assigned}|{ref}|{wf}"))
    for asp in ASPECTS:
        terms = by_aspect_terms[asp]
        keep = [go.index[t] for t in terms if t in go.index]
        if not keep:
            continue
        n_terms = len(terms)
        # The label matrices in cafa5.data are already propagated over GO. A direct annotation on any
        # descendant of a term contributes to that term; the direct-term matrix is therefore multiplied by
        # the transitive closure restricted to the aspect's terms.
        closure_asp = closure[keep][:, keep].tocsr()
        data: dict[str, list[tuple[int, int, float]]] = {name: [] for name in FEATURE_NAMES}
        for gi, rows_for_term in direct.get(asp, {}).items():
            counts["unique"] += len(rows_for_term)
            agg: dict[int, dict] = {}
            for p, _, code, source in rows_for_term:
                a = agg.setdefault(p, {"codes": set(), "sources": set(), "n": 0, "groups": set()})
                a["codes"].add(code)
                a["sources"].add(source)
                a["n"] += 1
                group = GROUP_OF.get(code, "other")
                a["groups"].add(group)
            for p, a in agg.items():
                j = col[asp].get(go.ids[gi])
                if j is None:
                    continue
                key = (p, j)
                if a["n"] < min_count:
                    continue
                for code in a["codes"]:
                    data[f"ev_{code.lower()}"].append((*key, 1.0))
                for group in a["groups"]:
                    data[f"ev_group_{group}"].append((*key, 1.0))
                data["ev_any"].append((*key, 1.0))
                data["ev_count"].append((*key, float(a["n"])))
                data["ev_codes"].append((*key, float(len(a["codes"]))))
                data["ev_sources"].append((*key, float(len(a["sources"]))))
        mats: dict[str, sp.csr_matrix] = {}
        for name, triples in data.items():
            if not triples:
                mats[name] = sp.csr_matrix((len(acc), n_terms), dtype=np.float32)
                continue
            r, c, v = zip(*triples, strict=True)
            direct_m = sp.csr_matrix((np.asarray(v, dtype=np.float32), (r, c)), shape=(len(acc), n_terms))
            direct_m.sum_duplicates()
            # direct_m is (proteins x aspect terms); closure_asp[i, j] = 1 when j is i or an ancestor of i.
            prop = direct_m @ closure_asp
            if name not in {"ev_count", "ev_codes", "ev_sources"}:
                prop.data[:] = np.minimum(prop.data, 1.0)
            prop.data[prop.data <= 0] = 0
            prop.eliminate_zeros()
            mats[name] = prop.tocsr()
        per_asp[asp] = mats
        CACHE.mkdir(parents=True, exist_ok=True)
        sp.save_npz(
            matrix_path(asp),
            sp.hstack([mats[name] for name in FEATURE_NAMES], format="csr"),
        )
        log.info("evidence %s: %d terms, %d features", asp, n_terms, len(FEATURE_NAMES))
    manifest = {
        "release": release,
        "release_date": compliance["header_date"],
        "expected_release_date": CAFA5_GOA_DATE,
        "deadline": deadline,
        "date_mismatch_allowed": bool(allow_date_mismatch),
        "strict_row_dates": bool(strict_dates),
        "url": CAFA5_GOA_URL,
        "gaf": str(gaf),
        "bytes": gaf.stat().st_size if gaf.exists() else None,
        "sha256": sha256_of(gaf) if gaf.exists() else None,
        "rows": counts["rows"],
        "features": list(FEATURE_NAMES),
        "note": "CAFA5 non-experimental baseline snapshot (GOA 2023-07-12).",
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest_path().write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def load(asp: str) -> dict[str, sp.csr_matrix]:
    """Load the cached feature matrices for one aspect (raises a clear error if the build is missing)."""
    p = matrix_path(asp)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} missing: run `python -m cafa5stack.extensions.evidence download` and `... evidence build`"
        )
    m = sp.load_npz(p).tocsr()
    n_feat = len(FEATURE_NAMES)
    # build() stores the features as n_feat equally wide term blocks side by side (hstack).
    if m.shape[1] == 0 or m.shape[1] % n_feat:
        raise ValueError(f"{p} has {m.shape[1]} columns, expected a multiple of {n_feat}")
    n_terms = m.shape[1] // n_feat
    return {name: m[:, i * n_terms : (i + 1) * n_terms].tocsr() for i, name in enumerate(FEATURE_NAMES)}


def check_manifest(expected_release: int = CAFA5_GOA_RELEASE) -> dict:
    if not manifest_path().exists():
        raise FileNotFoundError(f"{manifest_path()} missing: build the CAFA5 evidence first")
    m = json.loads(manifest_path().read_text())
    if int(m.get("release", -1)) != expected_release:
        raise ValueError(
            f"evidence cache is GOA release {m.get('release')}, expected CAFA5 release {expected_release}; "
            "refusing to mix snapshots"
        )
    return m


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--dest", type=Path, default=CACHE / "gaf")
    d.add_argument("--force", action="store_true", help="ignore a shared copy and download into --dest")
    b = sub.add_parser("build")
    b.add_argument("--gaf", type=Path, default=None, help="explicit GAF; default: find a shared/cached GOA 216")
    b.add_argument("--deadline", default=DEADLINE)
    b.add_argument("--min-count", type=int, default=1)
    b.add_argument("--allow-date-mismatch", action="store_true",
                   help="allow a GAF whose header is not 2023-07-12 (different experiment, not CAFA5 baseline)")
    b.add_argument("--allow-undated-rows", action="store_true",
                   help="keep rows without a parseable annotation date (not CAFA5-compliant by default)")
    r = sub.add_parser("ready")
    r.add_argument("--quiet", action="store_true")
    i = sub.add_parser("inspect")
    i.add_argument("--gaf", type=Path, default=None)
    i.add_argument("--allow-date-mismatch", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "download":
        if a.force:
            dest = Path(a.dest)
            dest.mkdir(parents=True, exist_ok=True)
            out = dest / gaf_name()
            if shutil.which("wget"):
                cmd = ["wget", "-c", "--tries=3", "--timeout=900", "-O", str(out), CAFA5_GOA_URL]
            else:
                cmd = ["curl", "-fL", "-C", "-", "--retry", "3", "-o", str(out), CAFA5_GOA_URL]
            subprocess.run(cmd, check=True)
            subprocess.run(["gzip", "-t", str(out)], check=True)
            out.with_name(out.name + ".verified").write_text(f"{out.stat().st_size}\n")
            print(out)
        else:
            print(download(a.dest))
    elif a.cmd == "build":
        gaf = a.gaf or require_gaf()
        if not gaf.exists():
            raise SystemExit(f"{gaf} missing")
        print(json.dumps(build(
            gaf, deadline=a.deadline, min_count=a.min_count,
            strict_dates=not a.allow_undated_rows,
            allow_date_mismatch=a.allow_date_mismatch,
        ), indent=1))
    elif a.cmd == "inspect":
        gaf = a.gaf or require_gaf()
        print(json.dumps(check_gaf_compliance(gaf, strict=not a.allow_date_mismatch), indent=1))
    else:
        if not a.quiet:
            print("built" if is_built() else "not built")
        return 0 if is_built() else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())