"""M4 graph construction -> processed/graph.pt (PyG HeteroData) and processed/edges[_val]/<relation>.parquet.

    python -m gobp.graph.build [--vintage val|test|all] [--force]

Two vintages of the interaction sources: ``test`` (STRING v12.0, BioGRID 4.4.234, dated <= T0) and ``val``
(STRING v11.5, BioGRID 4.4.212, dated <= the dev-train snapshot, so no interaction curated inside the
validation window can explain a validation label). The sequence-derived relations (homology, ortholog,
homology_x, plm_knn) are identical in both.

One node type ``protein`` (the M1.0 index). All relations are undirected (both directions stored), without
self-loops; within-species relation types are shared across species. Leakage rules enforced here and tested:
L1 (default graph has no STRING database / textmining relation) and L2 (every interaction source of a vintage
is dated <= its cutoff: T0 for ``test``, the dev snapshot for ``val``).
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch_geometric.data import HeteroData

from gobp import paths
from gobp.annotations import AccessionMapper, read_sec_ac
from gobp.download import read_manifest
from gobp.graph import homology, profile, sources
from gobp.proteins import SPECIES, species_config
from gobp.proteins import load as load_proteins

log = logging.getLogger(__name__)
LEAKY = ("string_database", "string_textmining")
EDGES_DIR = paths.PROCESSED / "edges"  # test vintage
EDGES_DIR_VAL = paths.PROCESSED / "edges_val"  # validation vintage
GRAPH_PT = paths.PROCESSED / "graph.pt"  # test vintage only
VINTAGES = ("val", "test")
SEQUENCE_RELATIONS = ("homology", "ortholog", "homology_x", "plm_knn")  # no interaction source: same in both


def data_config() -> dict:
    return yaml.safe_load((paths.CONFIGS / "data.yaml").read_text())


def vintage_of(split: str) -> str:
    """``"val"``, ``"val@exp_strict"`` -> ``"val"``; ``"test"`` -> ``"test"``."""
    base = split.partition("@")[0]
    if base not in VINTAGES:
        raise ValueError(f"unknown split {split!r}")
    return base


def vintage_sources(vintage: str) -> dict:
    """``{"string": "v11.5", "biogrid": "4.4.212", "cutoff": "2022-09-16"}`` of a vintage."""
    cfg = data_config()
    v = dict(cfg["graph_vintages"][vintage])
    v["cutoff"] = str(cfg["snapshots"]["dev"]["date"] if vintage == "val" else cfg["t0"])
    return v


def edges_dir(split: str) -> Path:
    """Folder with the capped edge tables a split must use (rule L2: nothing dated after its cutoff)."""
    vintage = vintage_of(split)
    d = EDGES_DIR_VAL if vintage == "val" else EDGES_DIR
    if not d.exists():
        raise FileNotFoundError(f"{d} is missing: run `python -m gobp.graph.build --vintage {vintage}`")
    return d


def graph_config() -> dict:
    return yaml.safe_load((paths.CONFIGS / "graph.yaml").read_text())


def active_relations(cfg: dict | None = None, include_leakage: bool = False) -> list[str]:
    cfg = cfg or graph_config()
    return [r for r, c in cfg["relations"].items() if c["enabled"] or (include_leakage and r in LEAKY)]


# ------------------------------------------------------------------- leakage / sanity checks


def check_l1(cfg: dict | None = None) -> None:
    """L1: the default graph config contains no GO-derived STRING channel."""
    bad = [r for r in active_relations(cfg) if r in LEAKY]
    if bad:
        raise AssertionError(f"leaky relations switched on in the default graph config: {bad}")


def check_l2(
    manifest: dict[str, dict], t0: str, final: bool = True, releases: tuple[str, ...] | None = None
) -> None:
    """L2: every ``interaction`` source is dated <= ``t0`` (the vintage's cutoff).

    With ``releases`` only the manifest rows of those releases are checked, and all of them must be present.
    """
    if not final:
        return
    rows = {n: r for n, r in manifest.items() if r["kind"] == "interaction"}
    if releases is not None:
        rows = {n: r for n, r in rows.items() if r["release"] in releases}
        missing = set(releases) - {r["release"] for r in rows.values()}
        if missing:
            raise AssertionError(f"interaction releases not downloaded: {sorted(missing)}")
    late = [n for n, r in rows.items() if r["release_date"] > t0]
    if late:
        raise AssertionError(f"interaction sources dated after the cutoff ({t0}): {late}")


def ensure_sources(vintage: str) -> None:
    """Download the vintage's STRING and BioGRID releases if they are not on disk, and check their real dates.

    The BioGRID release date is verified against the timestamp of the zip's data file (the configured date is
    only a label), so a wrong entry in ``data.yaml`` cannot let a too-new release into the validation graph.
    """
    from gobp.download import ensure

    src = vintage_sources(vintage)
    rc = ensure(lambda i: i["group"] == "networks" and i["release"] in (src["string"], src["biogrid"]))
    if rc:
        raise RuntimeError(f"could not download the {vintage} interaction sources (exit code {rc})")
    zips = list((paths.RAW / "biogrid" / src["biogrid"]).glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"BioGRID {src['biogrid']} is missing under {paths.RAW / 'biogrid'}")
    check_biogrid_date(zips[0], src["cutoff"])


def check_biogrid_date(zip_path: Path, cutoff: str) -> str:
    """Date of the BioGRID data file inside the zip; raises when it is later than ``cutoff``."""
    import zipfile

    with zipfile.ZipFile(zip_path) as z:
        info = next(i for i in z.infolist() if i.filename.endswith(".txt"))
    date = "{:04d}-{:02d}-{:02d}".format(*info.date_time[:3])
    if date > cutoff:
        raise AssertionError(f"{zip_path.name} is dated {date}, after the cutoff {cutoff} (rule L2)")
    return date


def check_no_cross_species(edges: pd.DataFrame, species_of_idx: np.ndarray) -> int:
    """Number of cross-species edges in a table (must be 0 for within-species relations)."""
    return int((species_of_idx[edges.src.to_numpy()] != species_of_idx[edges.dst.to_numpy()]).sum())


# -------------------------------------------------------------------------- edge post-processing


def apply_degree_cap(edges: pd.DataFrame, cap: int, mode: str = "union") -> pd.DataFrame:
    """Limit edges per node by weight.

    ``union`` (default): each node keeps its top-``cap`` edges and an edge survives if either endpoint keeps
    it, so hubs can exceed ``cap`` but no node loses its strongest edges (best coverage of weakly connected
    proteins). ``strict``: edges are taken in descending weight and added only while both endpoints have
    fewer than ``cap`` edges, so every node has degree <= ``cap``.
    """
    if edges.empty or cap <= 0:
        return edges
    if mode == "strict":
        e = edges.sort_values(["weight", "src", "dst"], ascending=[False, True, True], kind="stable")
        deg = np.zeros(int(max(e.src.max(), e.dst.max())) + 1, dtype=np.int32)
        keep = np.zeros(len(e), dtype=bool)
        for i, (a, b) in enumerate(zip(e.src.to_numpy(), e.dst.to_numpy(), strict=True)):
            if deg[a] < cap and deg[b] < cap:
                keep[i] = True
                deg[a] += 1
                deg[b] += 1
        return e[keep].sort_values(["src", "dst"]).reset_index(drop=True)
    d = pd.concat(
        [
            edges.rename(columns={"src": "node", "dst": "other"}),
            edges.rename(columns={"dst": "node", "src": "other"}),
        ],
        ignore_index=True,
    )
    d = d.sort_values(["node", "weight", "other"], ascending=[True, False, True], kind="stable")
    d = d[d.groupby("node").cumcount() < cap]
    return sources.canonical_edges(
        d.node.to_numpy(np.int64), d.other.to_numpy(np.int64), d.weight.to_numpy(np.float32)
    )


def plm_knn_edges(x: np.ndarray, missing: np.ndarray, k: int = 10, chunk: int = 2048) -> pd.DataFrame:
    """Top-``k`` cosine neighbours (self excluded) over all proteins that have an embedding."""
    valid = np.flatnonzero(~missing)
    xn = x[valid] / np.maximum(np.linalg.norm(x[valid], axis=1, keepdims=True), 1e-12)
    xt = torch.from_numpy(np.ascontiguousarray(xn))
    srcs, dsts, ws = [], [], []
    for s0 in range(0, len(valid), chunk):
        sim = xt[s0 : s0 + chunk] @ xt.T
        sim[torch.arange(sim.shape[0]), torch.arange(s0, s0 + sim.shape[0])] = -1.0  # drop self
        w, j = sim.topk(k, dim=1)
        srcs.append(np.repeat(valid[s0 : s0 + chunk], k))
        dsts.append(valid[j.numpy().ravel()])
        ws.append(w.numpy().ravel())
    return sources.canonical_edges(np.concatenate(srcs), np.concatenate(dsts), np.concatenate(ws))


def with_species_pair(edges: pd.DataFrame, species_of_idx: np.ndarray) -> pd.DataFrame:
    names = np.array(SPECIES)
    a, b = names[species_of_idx[edges.src.to_numpy()]], names[species_of_idx[edges.dst.to_numpy()]]
    out = edges.copy()
    out["species_pair"] = [f"{x}-{y}" if x <= y else f"{y}-{x}" for x, y in zip(a, b, strict=True)]
    return out


# --------------------------------------------------------------------------------- raw sources


def build_string(
    proteins: pd.DataFrame, mapper: AccessionMapper, cfg: dict, version: str = sources.STRING_VERSION
) -> tuple[dict, dict]:
    acc2idx = dict(zip(proteins.accession, proteins.idx, strict=True))
    sp_cfg = species_config()
    rel_channel = {
        "ppi_string_exp": "experimental", "coexp_string": "coexpression",
        "string_database": "database", "string_textmining": "textmining",
        "context_string": "context",
    }  # fmt: skip
    parts: dict[str, list[pd.DataFrame]] = {r: [] for r in rel_channel}
    stats = {}
    for sp_name in SPECIES:
        taxon = sp_cfg[sp_name]["string_taxon"]
        sid2acc, st = sources.choose_string_mapping(sources.read_string_aliases(taxon, version), mapper)
        links = sources.read_string_links(taxon, version)
        ids = pd.unique(pd.concat([links.protein1, links.protein2]))
        unmapped = {i for i in ids if i not in sid2acc}
        st.update(string_ids_in_links=len(ids), unmapped_after_aliases=len(unmapped))
        share = len(unmapped) / max(len(ids), 1)
        if share > cfg["fallback_unmapped_share"]:
            fb = sources.fallback_mapping(
                sp_name,
                taxon,
                unmapped,
                min_id=sp_cfg[sp_name].get("fallback_min_id", 0.98),
                min_cov=sp_cfg[sp_name].get("fallback_min_cov", 0.9),
                version=version,
            )
            fb = {s: a for s, a in fb.items() if a in acc2idx}
            sid2acc.update(fb)
            st["fallback_mapped"] = len(fb)
            st["unmapped_after_fallback"] = len(unmapped) - len(fb)
        covered = {acc2idx[a] for a in sid2acc.values()}
        st["proteome_proteins_with_string_id"] = len(
            covered & set(proteins.index[proteins.species == sp_name])
        )
        stats[sp_name] = st
        log.info("STRING %s: %s", sp_name, st)
        for rel, ch in rel_channel.items():
            parts[rel].append(sources.string_edges(links, sid2acc, acc2idx, ch, cfg["string_threshold"]))
    merged = {
        r: sources.canonical_edges(
            *[np.concatenate([p[c].to_numpy() for p in ps]) for c in ("src", "dst", "weight")]
        )
        for r, ps in parts.items()
    }
    return merged, stats


def raw_dir(vintage: str) -> Path:
    return paths.INTERIM / ("edges_raw_val" if vintage == "val" else "edges_raw")


def raw_cache_complete(vintage: str) -> bool:
    return all((raw_dir(vintage) / f"{r}.parquet").exists() for r in graph_config()["relations"])


def build_raw_edges(vintage: str = "test", force: bool = False) -> dict[str, pd.DataFrame]:
    """All relations (also the off ones), before degree capping; cached in interim/edges_raw[_val]/.

    The interaction relations come from the vintage's STRING and BioGRID releases. The sequence-derived ones
    do not depend on the vintage: the ``val`` build reads them from the ``test`` cache.
    """
    out_dir = raw_dir(vintage)
    cfg = graph_config()
    names = list(cfg["relations"])
    if not force and raw_cache_complete(vintage):
        return {r: pd.read_parquet(out_dir / f"{r}.parquet") for r in names}
    src = vintage_sources(vintage)
    proteins = load_proteins()
    mapper = AccessionMapper(set(proteins.accession), read_sec_ac())
    acc2idx = dict(zip(proteins.accession, proteins.idx, strict=True))
    sp_idx = proteins.species_id.to_numpy()
    edges, all_stats = {}, {"vintage": vintage, **src}
    string_edges, all_stats["string"] = build_string(proteins, mapper, cfg, src["string"])
    edges.update(string_edges)
    bg_cache = sources.biogrid_interim(src["biogrid"])
    if bg_cache.exists():
        bg = pd.read_parquet(bg_cache)
    else:
        bg = sources.parse_biogrid(next((paths.RAW / "biogrid" / src["biogrid"]).glob("*.zip")), bg_cache)
    bg_edges, bg_stats = sources.biogrid_edges(bg, mapper, acc2idx, sp_idx)
    edges.update(bg_edges)
    all_stats["biogrid"] = bg_stats
    edges.update(profile.build_profiles(edges, len(proteins), cfg.get("profile")))  # E47: shared partners
    all_stats["profile"] = {r: len(edges[r]) for r in profile.PROFILE_RELATIONS}
    if vintage == "val":
        shared = raw_dir("test")
        for r in SEQUENCE_RELATIONS:
            if not (shared / f"{r}.parquet").exists():
                raise FileNotFoundError(f"build the test vintage first: {shared / f'{r}.parquet'} is missing")
            edges[r] = pd.read_parquet(shared / f"{r}.parquet")
    else:
        hits = pd.read_parquet(homology.run_search())
        species_of = dict(zip(proteins.accession, proteins.species, strict=True))
        for rel, h in homology.hit_relations(hits, species_of).items():
            edges[rel] = sources.canonical_edges(
                h.a.map(acc2idx).to_numpy(np.int64),
                h.b.map(acc2idx).to_numpy(np.int64),
                h.weight.to_numpy(np.float32),
            )
        x = np.load(paths.PROCESSED / "x_prott5.npy")
        missing = np.load(paths.PROCESSED / "x_prott5_missing.npy")
        edges["plm_knn"] = plm_knn_edges(x, missing, cfg["plm_knn_k"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in names:
        edges[r].to_parquet(out_dir / f"{r}.parquet")
    suffix = "_val" if vintage == "val" else ""
    (paths.INTERIM / f"graph_build_stats{suffix}.json").write_text(
        json.dumps(all_stats, indent=1, default=int)
    )
    return {r: edges[r] for r in names}


# ------------------------------------------------------------------------------------- assembly


def to_hetero(edges: dict[str, pd.DataFrame], species_id: np.ndarray) -> HeteroData:
    data = HeteroData()
    data["protein"].num_nodes = len(species_id)
    data["protein"].species = torch.from_numpy(species_id.astype(np.int64))
    for rel, e in edges.items():
        s = torch.from_numpy(e.src.to_numpy(np.int64))
        d = torch.from_numpy(e.dst.to_numpy(np.int64))
        w = torch.from_numpy(e.weight.to_numpy(np.float32).copy())
        data["protein", rel, "protein"].edge_index = torch.stack([torch.cat([s, d]), torch.cat([d, s])])
        data["protein", rel, "protein"].edge_weight = torch.cat([w, w])
    return data


def build(vintage: str = "test", force: bool = False, include_leakage: bool = False) -> HeteroData:
    cfg = graph_config()
    check_l1(cfg)
    src = vintage_sources(vintage)
    if not raw_cache_complete(vintage):  # a packed data directory (DATA_TAR) needs no raw sources
        ensure_sources(vintage)
    check_l2(read_manifest(), src["cutoff"], releases=(src["string"], src["biogrid"]))
    proteins = load_proteins()
    sp_idx = proteins.species_id.to_numpy()
    raw = build_raw_edges(vintage, force)
    out_dir = EDGES_DIR_VAL if vintage == "val" else EDGES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    capped = {}
    for rel in cfg["relations"]:
        e = apply_degree_cap(raw[rel], cfg["degree_cap"], cfg.get("degree_cap_mode", "union"))
        if cfg["relations"][rel]["scope"] == "within":
            n_bad = check_no_cross_species(e, sp_idx)
            assert n_bad == 0, f"{rel}: {n_bad} cross-species edges"
        with_species_pair(e, sp_idx).to_parquet(out_dir / f"{rel}.parquet")
        capped[rel] = e
        log.info("%s %-18s raw %9d -> capped %9d", vintage, rel, len(raw[rel]), len(e))
    on = active_relations(cfg, include_leakage)
    data = to_hetero({r: capped[r] for r in on}, sp_idx)
    if vintage == "test" and not include_leakage:
        torch.save(data, GRAPH_PT)
    return data


def load_graph() -> HeteroData:
    return torch.load(GRAPH_PT, weights_only=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--vintage", choices=[*VINTAGES, "all"], default="all")
    ap.add_argument("--force", action="store_true", help="rebuild the raw edge cache")
    a = ap.parse_args()
    for v in (
        ("test", "val") if a.vintage == "all" else (a.vintage,)
    ):  # test first: val reuses its sequence edges
        data = build(v, a.force)
        log.info("%s graph: %s", v, data)


if __name__ == "__main__":
    main()
