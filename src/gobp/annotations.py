"""M1.2 GAF parsing, evidence filtering, accession/GO mapping and label propagation.

python -m gobp.annotations   # writes processed/labels_<snapshot>.{parquet,npz} for dev, t0, t1

A snapshot entry ``all:<n>`` in ``data.yaml`` reads the species' rows of the all-species UniProt-GOA GAF
release n (used where GOA's per-species archive has no release on the snapshot day); they are streamed out
once (``pigz -dc | grep taxon``) and cached in ``interim/gaf_taxa/``.
"""

import gzip
import json
import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

from gobp import paths
from gobp.ontology import ROOT_BP, Ontology
from gobp.proteins import SPECIES

log = logging.getLogger(__name__)

EXP_CODES_ALL = frozenset("EXP IDA IPI IMP IGI IEP TAS IC HTP HDA HMP HGI HEP".split())
NONEXP_CODES = frozenset(
    "IEA ISS ISO ISA ISM IGC IBA IBD IKR IRD RCA NAS ND".split()
)  # B7 reference baseline
GAF_COLS = {
    1: "accession", 3: "qualifier", 4: "go", 5: "reference", 6: "evidence", 7: "with_from", 8: "aspect",
    12: "taxon", 14: "assigned_by",
}  # fmt: skip
GAF_COLS_DB = 0


def config() -> dict:
    return yaml.safe_load((paths.CONFIGS / "data.yaml").read_text())


def split_variant(split: str) -> tuple[str, str, str | None]:
    """``val@cafa_full`` -> (base split, label set, excluded qualifier prefix); plain names: the default."""
    base, _, variant = split.partition("@")
    cfg = config()
    if not variant:
        return base, cfg["default_label_set"], None
    v = cfg["variants"][variant]
    return base, v.get("label_set", cfg["default_label_set"]), v.get("exclude_qualifier_prefix")


def snapshot_table() -> dict:
    """The core snapshots (dev, t0, t1), the intermediate ones of the score-over-time analysis and the label
    history of temporal training (``history_snapshots``, plan_diagnosis.md Phase 2 fix 1)."""
    cfg = config()
    return {
        **cfg["snapshots"],
        **cfg.get("intermediate_snapshots", {}),
        **cfg.get("history_snapshots", {}),
    }


def gaf_path(species: str, snapshot: str) -> Path:
    rel = str(snapshot_table()[snapshot][species])
    if rel.startswith("all:"):
        n = rel.split(":", 1)[1]
        return paths.RAW / "goa" / n / f"goa_uniprot_all.gaf.{n}.gz"
    return paths.RAW / "goa" / rel / f"goa_{species}.gaf.{rel}.gz"


def taxon_rows(path: Path, taxon: int, out_dir: Path | None = None) -> Path:
    """The rows of one taxon of an all-species GAF as a small gzip GAF (cached; the source is never unpacked).

    The grep keeps every line whose taxon column starts with the taxon (``parse_gaf`` checks it exactly)."""
    out = (out_dir or paths.INTERIM / "gaf_taxa") / f"{path.name.removesuffix('.gz')}.taxon{taxon}.gz"
    if out.exists():
        return out
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: fetch it with scripts/fetch_pool_sources.sh (resumable, outside the "
            "pipeline)"
        )
    from gobp.merged import _decompressor  # merged imports this module

    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    with gzip.open(part, "wb") as dst:
        dec = subprocess.Popen([*_decompressor(), str(path)], stdout=subprocess.PIPE)
        grep = subprocess.Popen(
            ["grep", "-a", "-E", f"\ttaxon:{taxon}(\t|\\|)"],
            stdin=dec.stdout,
            stdout=subprocess.PIPE,
            env={**os.environ, "LC_ALL": "C"},
        )
        dec.stdout.close()
        for chunk in iter(lambda: grep.stdout.read(1 << 20), b""):
            dst.write(chunk)
        if dec.wait() != 0 or grep.wait() > 1:  # grep: 1 = no match
            raise RuntimeError(f"could not stream {path}")
    part.rename(out)
    log.info("%s: taxon %d rows -> %s", path.name, taxon, out)
    return out


def parse_gaf(path: Path | gzip.GzipFile, taxon: int, all_codes: bool = False) -> pd.DataFrame:
    """Experimental-code, non-NOT, UniProtKB, matching-taxon annotations, all aspects.

    ``all_codes=True`` returns the non-experimental rows instead (``NONEXP_CODES``, same NOT / UniProtKB /
    taxon filters); only the B7 reference baseline uses them.

    GAF 2.x has 15 mandatory + 2 optional columns; ``!`` lines are skipped.
    """
    cols = [GAF_COLS_DB, *GAF_COLS]
    df = pd.read_csv(
        path, sep="\t", comment="!", header=None, usecols=cols, dtype=str, keep_default_na=False,
        quoting=3, compression="gzip" if str(path).endswith(".gz") else None,
    )  # fmt: skip
    df.columns = ["db", *GAF_COLS.values()]
    n_raw = len(df)
    df = df[df.db == "UniProtKB"]
    df = df[df.evidence.isin(NONEXP_CODES if all_codes else EXP_CODES_ALL)]
    df = df[~df.qualifier.str.contains("NOT")]
    df = df[df.taxon.str.contains(f"taxon:{taxon}(?:$|\\|)", regex=True)]
    df = df.drop(columns=["db", "taxon"]).reset_index(drop=True)
    df.attrs["n_raw"] = n_raw
    return df


def read_sec_ac(path: Path | None = None) -> dict[str, list[str]]:
    """secondary accession -> list of primary accessions (more than one means demerged)."""
    path = path or paths.RAW / "sec" / "current" / "sec_ac.txt"
    out: dict[str, list[str]] = {}
    started = False
    for line in open(path):
        if line.startswith("____"):
            started = True
            continue
        if not started:
            continue
        parts = line.split()
        if len(parts) == 2:
            out.setdefault(parts[0], []).append(parts[1])
    return out


class AccessionMapper:
    """Map GAF accessions to the protein index.

    An accession that is in the index and not listed as a secondary is kept. A secondary mapping
    to exactly one primary that is in the index is remapped. Everything else (demerged, ambiguous,
    absent from the proteomes) is dropped.
    """

    def __init__(self, index_accessions: set[str], sec: dict[str, list[str]]):
        self.index = index_accessions
        self.sec = sec

    def map_one(self, acc: str) -> tuple[str | None, str]:
        prim = self.sec.get(acc)
        if prim is None:
            return (acc, "kept") if acc in self.index else (None, "not_in_index")
        if len(prim) > 1:
            return None, "demerged"
        return (prim[0], "remapped") if prim[0] in self.index else (None, "not_in_index")

    def map_series(self, s: pd.Series) -> tuple[pd.Series, dict[str, int]]:
        uniq = s.unique()
        res = {a: self.map_one(a) for a in uniq}
        mapped = s.map(lambda a: res[a][0])
        reasons = pd.Series([res[a][1] for a in s]).value_counts().to_dict()
        return mapped, {k: int(v) for k, v in reasons.items()}


@dataclass
class Snapshot:
    name: str
    ann: pd.DataFrame  # mapped accession, all 13 exp codes, all aspects; BP rows carry `term`
    stats: dict


def load_snapshot(
    name: str, onto: Ontology, proteins: pd.DataFrame, mapper: AccessionMapper, all_codes: bool = False
) -> Snapshot:
    cfg = config()["species"]
    frames, stats = [], {}
    for sp_name in SPECIES:
        path, taxon = gaf_path(sp_name, name), cfg[sp_name]["taxon"]
        if path.name.startswith("goa_uniprot_all."):
            path = taxon_rows(path, taxon)
        df = parse_gaf(path, taxon, all_codes)
        st = {"lines_raw": df.attrs["n_raw"], "exp_rows": len(df)}
        df["accession"], reasons = mapper.map_series(df.accession)
        st["acc_reasons"] = reasons
        df = df.dropna(subset=["accession"]).copy()
        df["species"] = sp_name
        is_bp = df.aspect == "P"
        prim = df.go.map(onto.alt_to_primary).fillna(df.go)
        ok = prim.isin(onto.index)
        df["term"] = np.where(is_bp & ok, prim, None)
        st["bp_rows_before_go_map"] = int(is_bp.sum())
        st["bp_dropped_obsolete_or_non_bp"] = int((is_bp & ~ok).sum())
        st["bp_rows_kept"] = int((is_bp & ok).sum())
        st["bp_root_only_rows"] = int((df.term == ROOT_BP).sum())
        frames.append(df)
        stats[sp_name] = st
        log.info("%s %s: %s", name, sp_name, st)
    ann = pd.concat(frames, ignore_index=True)
    ann["idx"] = ann.accession.map(dict(zip(proteins.accession, proteins.idx, strict=True)))
    return Snapshot(name, ann, stats)


def source_check(onto: Ontology, proteins: pd.DataFrame, mapper: AccessionMapper, min_jaccard: float) -> dict:
    """Same-day agreement of the two GAF sources for every species that uses ``all:<n>`` somewhere.

    A species read from the all-species GAF at one snapshot and from its own GOA file at the next would show
    any difference between the two sources as new annotations, i.e. as spurious targets. So for each snapshot
    where the species uses its own file and the merged pool has the all-species release of the same day
    (``pool.gaf_releases``), the experimental BP (protein, term) pairs of both sources are compared; a
    Jaccard below ``min_jaccard`` stops the build. Written to ``interim/source_check.json`` (M1 report)."""
    cfg = config()
    pool_rel = cfg.get("pool", {}).get("gaf_releases", {})
    table = snapshot_table()
    out = {}
    for sp_name in SPECIES:
        if not any(str(table[n][sp_name]).startswith("all:") for n in cfg["snapshots"]):
            continue
        for name in cfg["snapshots"]:
            own = gaf_path(sp_name, name)
            if name not in pool_rel or own.name.startswith("goa_uniprot_all."):
                continue
            taxon = cfg["species"][sp_name]["taxon"]
            allf = paths.RAW / "goa" / str(pool_rel[name]) / f"goa_uniprot_all.gaf.{pool_rel[name]}.gz"
            pairs = []
            for path in (own, taxon_rows(allf, taxon)):
                df = parse_gaf(path, taxon)
                df["accession"], _ = mapper.map_series(df.accession)
                df = df[(df.aspect == "P") & df.accession.notna()]
                go = df.go.map(onto.alt_to_primary).fillna(df.go)
                pairs.append(set(zip(df.accession, go, strict=True)))
            a, b = pairs
            j = len(a & b) / max(len(a | b), 1)
            out[f"{sp_name}/{name}"] = {
                "own_file": own.name, "all_species_file": allf.name, "jaccard": round(j, 5),
                "only_own": len(a - b), "only_all_species": len(b - a),
            }  # fmt: skip
            log.info("source check %s %s: %s", sp_name, name, out[f"{sp_name}/{name}"])
            if j < min_jaccard:
                raise RuntimeError(
                    f"{sp_name}: the all-species GAF and {own.name} disagree on {name} (Jaccard {j:.3f} < "
                    f"{min_jaccard}); the `all:` snapshot would create spurious targets"
                )
    return out


def filter_label_set(
    ann: pd.DataFrame, label_set: str | list[str], exclude_qualifier_prefix: str | None = None
) -> pd.DataFrame:
    codes = config()["label_sets"][label_set] if isinstance(label_set, str) else label_set
    out = ann[ann.evidence.isin(codes)]
    if exclude_qualifier_prefix:
        out = out[~out.qualifier.str.startswith(exclude_qualifier_prefix)]
    return out


def propagate(ann: pd.DataFrame, onto: Ontology, n_proteins: int) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """(direct, propagated) boolean CSR matrices (proteins x BP terms); the root column is empty.

    ``ann`` must hold BP rows with ``idx`` and ``term``. Propagation is over is_a + part_of.
    """
    bp = ann[ann.term.notna() & (ann.aspect == "P")]
    bp = bp[bp.term != ROOT_BP]
    rows = bp.idx.to_numpy(dtype=np.int64)
    cols = bp.term.map(onto.index).to_numpy(dtype=np.int64)
    n_terms = len(onto.ids)
    direct = sp.csr_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(n_proteins, n_terms))
    direct.data[:] = 1
    closure = onto.closure()
    prop = (direct @ closure).tocsr()
    prop.data[:] = 1
    prop = prop.astype(np.uint8)
    prop.data[prop.indices == onto.index[ROOT_BP]] = 0
    prop.eliminate_zeros()
    return direct, prop


def labels_table(
    ann: pd.DataFrame, direct: sp.csr_matrix, prop: sp.csr_matrix, proteins: pd.DataFrame, onto: Ontology
) -> pd.DataFrame:
    coo = prop.tocoo()
    d = {(r, c) for r, c in zip(*direct.nonzero(), strict=True)}
    bp = ann[ann.term.notna() & (ann.aspect == "P")]
    ev = (
        bp.assign(c=bp.term.map(onto.index))
        .groupby(["idx", "c"])
        .evidence.agg(lambda x: ",".join(sorted(set(x))))
        .to_dict()
    )
    sp_of = proteins.species.to_numpy()
    acc = proteins.accession.to_numpy()
    ids = np.array(onto.ids)
    return pd.DataFrame(
        {
            "protein": acc[coo.row],
            "species": sp_of[coo.row],
            "term": ids[coo.col],
            "direct": [(r, c) in d for r, c in zip(coo.row, coo.col, strict=True)],
            "evidence": [ev.get((r, c), "") for r, c in zip(coo.row, coo.col, strict=True)],
        }
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    from gobp.proteins import load as load_proteins

    onto = Ontology.load()
    proteins = load_proteins()
    mapper = AccessionMapper(set(proteins.accession), read_sec_ac())
    default = config()["default_label_set"]
    all_stats = {}
    paths.PROCESSED.mkdir(parents=True, exist_ok=True)
    (paths.INTERIM).mkdir(parents=True, exist_ok=True)
    check = source_check(onto, proteins, mapper, config().get("source_check_min_jaccard", 0.98))
    (paths.INTERIM / "source_check.json").write_text(json.dumps(check, indent=1))
    for name in config()["snapshots"]:
        snap = load_snapshot(name, onto, proteins, mapper)
        snap.ann.to_parquet(paths.INTERIM / f"ann_{name}.parquet")
        sel = filter_label_set(snap.ann, default)
        direct, prop = propagate(sel, onto, len(proteins))
        sp.save_npz(paths.PROCESSED / f"labels_{name}.npz", prop)
        sp.save_npz(paths.PROCESSED / f"labels_direct_{name}.npz", direct)
        labels_table(sel, direct, prop, proteins, onto).to_parquet(paths.PROCESSED / f"labels_{name}.parquet")
        all_stats[name] = snap.stats | {
            "label_set": default,
            "proteins_with_bp": int((prop.getnnz(axis=1) > 0).sum()),
            "propagated_pairs": int(prop.nnz),
            "direct_pairs": int(direct.nnz),
        }
    for name in (
        "dev",
        "t0",
    ):  # B7 inputs: non-experimental rows at the two split starts (never t1: it would leak)
        load_snapshot(name, onto, proteins, mapper, all_codes=True).ann.to_parquet(
            paths.INTERIM / f"ann_nonexp_{name}.parquet"
        )
    for name in config().get("intermediate_snapshots", {}):  # score-over-time cutoffs: annotation tables only
        if not all(gaf_path(s, name).exists() for s in SPECIES):
            log.warning(
                "raw GAF files of %s are missing (python -m gobp.download --only timeline): skipped", name
            )
            continue
        load_snapshot(name, onto, proteins, mapper).ann.to_parquet(paths.INTERIM / f"ann_{name}.parquet")
    for name in config().get("history_snapshots", {}):  # temporal training's label history: annotation tables
        if not all(gaf_path(s, name).exists() for s in SPECIES):
            log.warning("raw GAF files of %s are missing (python -m gobp.download --only labels)", name)
            continue
        load_snapshot(name, onto, proteins, mapper).ann.to_parquet(paths.INTERIM / f"ann_{name}.parquet")
    (paths.INTERIM / "annotation_stats.json").write_text(json.dumps(all_stats, indent=1))


if __name__ == "__main__":
    main()
