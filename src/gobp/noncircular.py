"""Rule L10: non-circular ground truth.

IGI / IPI / HGI annotations record their interaction partner in GAF column 8 (with/from). When that partner
is a graph neighbour of the annotated protein, an edge may "explain" the label. The non-circular ground
truth drops every direct annotation whose partner is adjacent to the protein in an interaction relation and
re-propagates what is left; targets with nothing left are dropped. Every evaluation is run on both.

    python -m gobp.noncircular [--split val test]    # after M4: writes *_nc.tsv files into the split folders
"""

import argparse
import json
import logging
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp

from gobp import paths
from gobp.annotations import AccessionMapper, filter_label_set, propagate, read_sec_ac, split_variant
from gobp.eval.io import read_targets
from gobp.graph import sources
from gobp.models.propagate import relation_adjacency
from gobp.ontology import Ontology
from gobp.proteins import SPECIES, species_config
from gobp.proteins import load as load_proteins
from gobp.splits import SPLITS, split_dir

log = logging.getLogger(__name__)
INTERACTION_RELATIONS = ["ppi_string_exp", "coexp_string", "ppi_biogrid", "gi_biogrid"]
PARTNER_EVIDENCE = frozenset({"IGI", "IPI", "HGI"})
SGD_SOURCES = ("UniProt_DR_SGD", "SGD_ID")
LOCUS_SOURCES = ("UniProt_GN_OrderedLocusNames",)


def split_tokens(with_from: str) -> list[tuple[str, str]]:
    """``"UniProtKB:P1,UniProtKB:P2|SGD:S1"`` -> [("UniProtKB", "P1"), ("UniProtKB", "P2"), ("SGD", "S1")]."""
    out = []
    for tok in re.split(r"[|,]", with_from or ""):
        if ":" in tok:
            db, key = tok.split(":", 1)
            out.append((db.strip(), key.strip()))
    return out


class PartnerResolver:
    """with/from token -> protein index (UniProt directly; SGD IDs and AGI locus codes via STRING aliases;
    the model-organism ids of ``partner_ids`` in ``data.yaml``, e.g. MGI / RGD / FB / WB, via UniProt
    idmapping)."""

    def __init__(
        self,
        acc2idx: dict[str, int],
        mapper: AccessionMapper,
        sgd: dict[str, int],
        locus: dict[str, int],
        mod: dict[str, dict[str, int]] | None = None,
    ):
        self.acc2idx, self.mapper, self.sgd, self.locus = acc2idx, mapper, sgd, locus
        self.mod = mod or {}

    def resolve(self, db: str, key: str) -> int | None:
        if db == "UniProtKB":
            acc = self.mapper.map_one(key)[0]
            return self.acc2idx.get(acc) if acc else None
        if db == "SGD":
            return self.sgd.get(key.upper())
        if db == "AGI_LocusCode":
            return self.locus.get(key.upper())
        if db in self.mod:
            return self.mod[db].get(key)
        return None

    def partners(self, with_from: str) -> list[int]:
        found = (self.resolve(db, k) for db, k in split_tokens(with_from))
        return [i for i in found if i is not None]


def build_resolver(proteins: pd.DataFrame, mapper: AccessionMapper) -> PartnerResolver:
    acc2idx = dict(zip(proteins.accession, proteins.idx, strict=True))
    cfg = species_config()
    sgd, locus = {}, {}
    for sp_name, srcs, target in (("yeast", SGD_SOURCES, sgd), ("arabidopsis", LOCUS_SOURCES, locus)):
        al = sources.read_string_aliases(cfg[sp_name]["string_taxon"])
        sid2acc, _ = sources.choose_string_mapping(al, mapper)
        for _, r in al[al.source.isin(srcs)].iterrows():
            acc = sid2acc.get(r.sid)
            if acc in acc2idx:
                for part in str(r.alias).split("/"):
                    target[part.strip().upper()] = acc2idx[acc]
    return PartnerResolver(acc2idx, mapper, sgd, locus, mod_partner_ids(acc2idx, mapper))


def mod_partner_ids(acc2idx: dict[str, int], mapper: AccessionMapper) -> dict[str, dict[str, int]]:
    """with/from database -> {model-organism id -> protein index}, from each core species' UniProt idmapping
    file (``partner_ids: {<GAF db>: <idmapping type>}``). An id of several proteome entries resolves to the
    first in accession order."""
    from gobp.aux_species import read_idmapping

    out: dict[str, dict[str, int]] = {}
    cfg = species_config()
    for sp_name in SPECIES:
        c = cfg[sp_name]
        for db, id_type in c.get("partner_ids", {}).items():
            f = paths.RAW / "proteome" / "current" / f"{c['proteome']}_{c['taxon']}.idmapping.gz"
            table = out.setdefault(db, {})
            for key, accs in read_idmapping(f, [id_type]).items():
                idx = [acc2idx[m] for a in sorted(accs) if (m := mapper.map_one(a)[0]) in acc2idx]
                if idx:
                    table.setdefault(key, idx[0])
            log.info("%s partner ids (%s): %d", db, sp_name, len(table))
    return out


def circular_mask(rows: pd.DataFrame, resolver: PartnerResolver, adj: sp.csr_matrix) -> np.ndarray:
    """True for direct annotations whose with/from partner is adjacent to the protein."""
    mask = np.zeros(len(rows), dtype=bool)
    idx = rows.idx.to_numpy()
    ev = rows.evidence.to_numpy()
    wf = rows.with_from.to_numpy()
    for i in np.flatnonzero(np.isin(ev, list(PARTNER_EVIDENCE))):
        neigh = adj.indices[adj.indptr[idx[i]] : adj.indptr[idx[i] + 1]]
        if len(neigh) and np.isin(resolver.partners(wf[i]), neigh).any():
            mask[i] = True
    return mask


def noncircular_matrix(
    bp_rows: pd.DataFrame, resolver: PartnerResolver, adj: sp.csr_matrix, onto: Ontology, n: int
) -> tuple[sp.csr_matrix, np.ndarray]:
    """(propagated non-circular label matrix, circular mask over ``bp_rows``)."""
    mask = circular_mask(bp_rows, resolver, adj)
    _, prop = propagate(bp_rows[~mask], onto, n)
    return prop, mask


def interaction_adjacency(n: int, split: str) -> sp.csr_matrix:
    """Neighbours in the split's own graph vintage (the one a model for that split actually sees)."""
    return (relation_adjacency(INTERACTION_RELATIONS, n, split) > 0).astype(np.uint8).tocsr()


def resolved_share(bp: pd.DataFrame, resolver: PartnerResolver) -> float:
    wf = bp[bp.evidence.isin(PARTNER_EVIDENCE)].with_from
    return float(np.mean([bool(resolver.partners(w)) for w in wf])) if len(wf) else 0.0


def end_annotations(split: str) -> pd.DataFrame:
    """End-snapshot annotations under the split's own label set (variants included), like ``build_split``."""
    base, label_set, exclude_prefix = split_variant(split)
    end = SPLITS[base][1]
    return filter_label_set(pd.read_parquet(paths.INTERIM / f"ann_{end}.parquet"), label_set, exclude_prefix)


def build_split_nc(split: str) -> dict:
    """Write targets_*_nc.tsv / gt_*_nc.tsv for one split and return counts (never contents)."""
    onto, proteins = Ontology.load(), load_proteins()
    n = len(proteins)
    mapper = AccessionMapper(set(proteins.accession), read_sec_ac())
    resolver = build_resolver(proteins, mapper)
    adj = interaction_adjacency(n, split)
    ann = end_annotations(split)
    bp = ann[(ann.aspect == "P") & ann.term.notna()]
    prop_nc, mask = noncircular_matrix(bp, resolver, adj, onto, n)
    d = split_dir(split)
    prop_s = sp.load_npz(d / "train_labels.npz").tocsr()
    acc = proteins.accession.to_numpy()
    acc2idx = dict(zip(proteins.accession, proteins.idx, strict=True))
    terms = np.array(onto.ids)
    new_nc = (prop_nc - prop_nc.multiply(prop_s)).tocsr()
    new_nc.eliminate_zeros()
    stats = {
        "bp_direct_rows": len(bp),
        "partner_evidence_rows": int(bp.evidence.isin(PARTNER_EVIDENCE).sum()),
        "circular_rows": int(mask.sum()),
        "partners_resolved_share": float(
            np.mean([bool(resolver.partners(w)) for w in bp[bp.evidence.isin(PARTNER_EVIDENCE)].with_from])
        )
        if bp.evidence.isin(PARTNER_EVIDENCE).any()
        else 0.0,
        "targets": {},
    }
    for sp_name in (*SPECIES, "all"):
        for cat in ("NK", "LK", "PK"):
            tg = [t for t in read_targets(d / f"targets_{sp_name}_{cat}.tsv")]
            rows = np.array([acc2idx[t] for t in tg], dtype=int)
            m = new_nc if cat == "PK" else prop_nc
            keep = np.asarray(m[rows].getnnz(axis=1)).ravel() > 0 if len(rows) else np.zeros(0, bool)
            rows_k = rows[keep]
            sub = m[rows_k].tocoo()
            gt = pd.DataFrame({"protein": acc[rows_k[sub.row]], "term": terms[sub.col]})
            pd.DataFrame({"protein": acc[rows_k]}).to_csv(
                d / f"targets_{sp_name}_{cat}_nc.tsv", sep="\t", index=False, header=False
            )
            gt.to_csv(d / f"gt_{sp_name}_{cat}_nc.tsv", sep="\t", index=False, header=False)
            stats["targets"][f"{sp_name}/{cat}"] = {"original": len(tg), "kept": int(keep.sum())}
    for sp_name in (*SPECIES, "all"):  # NKLK = NK + LK
        for suffix in ("targets", "gt"):
            parts = [(d / f"{suffix}_{sp_name}_{c}_nc.tsv").read_text() for c in ("NK", "LK")]
            (d / f"{suffix}_{sp_name}_NKLK_nc.tsv").write_text("".join(parts))
        stats["targets"][f"{sp_name}/NKLK"] = {
            "kept": stats["targets"][f"{sp_name}/NK"]["kept"] + stats["targets"][f"{sp_name}/LK"]["kept"],
            "original": stats["targets"][f"{sp_name}/NK"]["original"]
            + stats["targets"][f"{sp_name}/LK"]["original"],
        }
    (d / "nc_stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    a = ap.parse_args(argv)
    for s in a.split:
        st = build_split_nc(s)
        log.info(
            "%s: %d / %d partner rows circular, partners resolved %.0f%%; all-species targets kept: %s",
            s, st["circular_rows"], st["partner_evidence_rows"], 100 * st["partners_resolved_share"],
            {c: st["targets"][f"all/{c}"] for c in ("NK", "LK", "PK")},
        )  # fmt: skip


if __name__ == "__main__":
    main()
