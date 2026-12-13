"""Broad taxon groups from NCBI ``nodes.dmp`` for per-taxon calibration.

The group is derived from the lineage, not from a raw taxon id, so an unseen species still lands in
Bacteria / Archaea / Fungi / Metazoa / Viridiplantae / other Eukaryota / viruses / unknown. The lineage is read
once and cached next to the extension data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cafa5stack.extensions import ASPECTS, DATA

GROUP_NAMES = (
    "unknown",
    "bacteria",
    "archaea",
    "viruses",
    "fungi",
    "metazoa",
    "viridiplantae",
    "other_eukaryota",
)
MARKERS = (
    (2, 1),      # Bacteria
    (2157, 2),   # Archaea
    (10239, 3),  # Viruses
    (4751, 4),   # Fungi
    (33208, 5),  # Metazoa
    (33090, 6),  # Viridiplantae
    (2759, 7),   # Eukaryota (anything not caught above)
)


def read_nodes(path: Path) -> tuple[dict[int, int], dict[int, str]]:
    """NCBI nodes.dmp -> (parent, rank). Handles the classic 13-column pipe-delimited format."""
    parent: dict[int, int] = {}
    rank: dict[int, str] = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 3:
                continue
            try:
                tax, par = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            parent[tax] = par
            rank[tax] = parts[2]
    return parent, rank


def group_of(tax: int, parent: dict[int, int], cache: dict[int, int], max_steps: int = 128) -> int:
    """Broad lineage group of one taxon id (0 when unknown / not in the taxonomy)."""
    if tax in cache:
        return cache[tax]
    seen: list[int] = []
    cur = int(tax)
    found = 0
    for _ in range(max_steps):
        if cur in cache:
            found = cache[cur]
            break
        seen.append(cur)
        hit = 0
        for marker, group in MARKERS:
            if cur == marker:
                hit = group
                break
        if hit:
            found = hit
            break
        nxt = parent.get(cur)
        if nxt is None or nxt == cur:
            break
        cur = nxt
    for t in seen:
        cache[t] = found
    return found


def groups_for(taxa: np.ndarray, nodes_path: Path, cache_path: Path | None = None) -> np.ndarray:
    """One group id per taxon id (same shape as ``taxa``)."""
    taxa = np.asarray(taxa, dtype=np.int64)
    if cache_path is not None and cache_path.exists():
        z = np.load(cache_path)
        if np.array_equal(z["taxa"], taxa):
            return z["groups"]
    parent, _ = read_nodes(nodes_path)
    cache: dict[int, int] = {}
    out = np.zeros(len(taxa), dtype=np.int8)
    unique = np.unique(taxa)
    mapping = {int(t): group_of(int(t), parent, cache) for t in unique}
    for t, g in mapping.items():
        out[taxa == t] = g
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, taxa=taxa, groups=out, names=np.array(GROUP_NAMES))
    return out


def protein_groups(ctx, nodes_path: Path | None = None) -> np.ndarray:
    """Group of every protein in ``ctx.proteins`` (cached under ``data_cafa5stack/ext``)."""
    from cafa5 import RAW

    nodes = nodes_path or (RAW / "string" / "nodes.dmp")
    taxa = ctx.proteins.taxon.to_numpy()
    return groups_for(taxa, nodes, DATA / "taxon_groups.npz")


def one_hot(groups: np.ndarray) -> np.ndarray:
    """(n, len(GROUP_NAMES)) float32 one-hot columns, robust to an unseen group."""
    g = np.clip(np.asarray(groups, dtype=np.int64), 0, len(GROUP_NAMES) - 1)
    out = np.zeros((len(g), len(GROUP_NAMES)), dtype=np.float32)
    out[np.arange(len(g)), g] = 1.0
    return out


def add_taxon_features(df: pd.DataFrame, candidate_rows: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    """Append the broad lineage one-hot columns for the proteins of the candidate rows."""
    oh = one_hot(groups[candidate_rows])
    for j, name in enumerate(GROUP_NAMES):
        df[f"tax_{name}"] = oh[:, j]
    return df


def group_report(acc: list[str], groups: np.ndarray) -> dict[str, int]:
    """Names of the groups in a report row (the one-hot columns are added by ``add_taxon_features``)."""
    return {a: int(g) for a, g in zip(acc, groups, strict=True)}