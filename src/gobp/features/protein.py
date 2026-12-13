"""M3.1 protein features: pre-computed ProtT5-XL-U50 per-protein embeddings (1024-d).

    python -m gobp.features.protein [--compute-missing] [--aux] [--device cuda]

``--compute-missing`` computes the embeddings the UniProt files lack with ProtT5-XL-U50 on CPU
(``Rostlab/prot_t5_xl_half_uniref50-enc``, ~2.4 GB download, needs ``pip install -e .[prott5]``) and
clears their missing flag. Without it they stay a zero vector with the flag set.

Each species reads the file its ``prott5`` entry in ``data.yaml`` names: UniProt's per-proteome file
(``per_proteome``) or the Swiss-Prot file (``sprot``: yeast, fly; the fly proteins outside Swiss-Prot are then
embedded locally by the GPU stage ``embed``, ``--compute-missing --device cuda``, which resumes an interrupted
run). Only the needed keys are read. Outputs, aligned with ``processed/proteins.parquet``: ``x_prott5.npy``
(float32),
``x_prott5_missing.npy`` (bool flag, zero vector for missing proteins), ``species.npy`` (int8 class id),
and ``reports/M3_protein_coverage.json``.

``--aux`` does the same for the training-only organisms (WP6), aligned with
``processed/proteins_aux.parquet``: ``x_prott5_aux.npy`` / ``x_prott5_missing_aux.npy``."""

import argparse
import json
import logging
import re
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from gobp import paths
from gobp.proteins import AUX_SPECIES, SPECIES, load_aux, sequences_for, species_config
from gobp.proteins import load as load_proteins

log = logging.getLogger(__name__)
DIM = 1024
PROTT5_MODEL = "Rostlab/prot_t5_xl_half_uniref50-enc"
MAX_LEN = 4000  # residues; longer sequences are truncated (ProtT5 is quadratic in length)
SPROT_FILE = "per-protein_uniprot_sprot.h5"


def source_path(species: str) -> Path:
    """The species' per-proteome file, or the Swiss-Prot file (``prott5: sprot`` in ``data.yaml``)."""
    c = species_config()[species]
    name = SPROT_FILE if c["prott5"] == "sprot" else f"per-protein_{c['proteome']}_{c['taxon']}.h5"
    return paths.RAW / "prott5" / "current" / name


def load_species(species: str, accessions: list[str], h5_path: Path | None = None) -> np.ndarray:
    """(len(accessions), DIM) float32; rows of accessions absent from the file are NaN."""
    out = np.full((len(accessions), DIM), np.nan, dtype=np.float32)
    with h5py.File(h5_path or source_path(species), "r") as f:
        keys = set(f.keys())
        for i, acc in enumerate(accessions):
            if acc in keys:
                out[i] = f[acc][:].astype(np.float32)
    return out


def prott5_preprocess(seq: str) -> str:
    """ProtT5 input format: rare residues -> X, residues separated by spaces."""
    return " ".join(re.sub(r"[UZOB]", "X", seq[:MAX_LEN]))


def prott5_embed_fn(model_name: str = PROTT5_MODEL, device: str = "cpu") -> Callable[[list[str]], np.ndarray]:
    """Embedding fn: sequences -> (n, 1024) float32, mean over residues (special token excluded)."""
    import torch
    from transformers import T5EncoderModel, T5Tokenizer

    cache = str(paths.RAW / "hf")
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else device)
    tok = T5Tokenizer.from_pretrained(model_name, do_lower_case=False, cache_dir=cache)
    model = T5EncoderModel.from_pretrained(model_name, cache_dir=cache).float().eval().to(dev)

    def embed(seqs: list[str]) -> np.ndarray:
        out = []
        for s in seqs:  # one at a time: no padding to worry about, memory-safe
            enc = tok(prott5_preprocess(s), return_tensors="pt", add_special_tokens=True).to(dev)
            with torch.no_grad():
                h = model(**enc).last_hidden_state[0].cpu()
            n = min(len(s), MAX_LEN)
            out.append(h[:n].mean(dim=0).numpy().astype(np.float32))
        return np.stack(out)

    return embed


def fill_missing(
    proteins: pd.DataFrame,
    x: np.ndarray,
    missing: np.ndarray,
    embed_fn: Callable[[list[str]], np.ndarray],
) -> int:
    """Embed the proteins flagged missing with ``embed_fn``; updates ``x`` and ``missing`` in place."""
    idx = np.flatnonzero(missing)
    if len(idx) == 0:
        return 0
    seqs = sequences_for(proteins.iloc[idx])
    emb = embed_fn([seqs[a] for a in proteins.accession.iloc[idx]])
    x[idx] = emb
    missing[idx] = False
    return len(idx)


def build(proteins: pd.DataFrame, species: tuple[str, ...] = SPECIES) -> tuple[np.ndarray, np.ndarray]:
    """(x, missing): x is zero where missing."""
    x = np.zeros((len(proteins), DIM), dtype=np.float32)
    missing = np.zeros(len(proteins), dtype=bool)
    for sp_name in species:
        idx = np.flatnonzero((proteins.species == sp_name).to_numpy())
        emb = load_species(sp_name, proteins.accession.to_numpy()[idx].tolist())
        miss = np.isnan(emb).any(axis=1)
        emb[miss] = 0.0
        x[idx], missing[idx] = emb, miss
        log.info("%s: %d/%d with embedding", sp_name, int((~miss).sum()), len(idx))
    return x, missing


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compute-missing", action="store_true", help="embed missing proteins locally")
    ap.add_argument(
        "--aux", action="store_true", help="the training-only organisms (WP6) instead of the core"
    )
    ap.add_argument("--device", default="cpu", help="device of --compute-missing (cpu | cuda | auto)")
    ap.add_argument(
        "--fetch-only", action="store_true", help="only download the ProtT5 weights into data/raw/hf"
    )
    a = ap.parse_args(argv)
    if a.fetch_only:
        prott5_embed_fn(device="cpu")  # loads (and thereby caches) tokenizer and model
        return
    if a.aux:
        return main_aux(a)
    proteins = load_proteins()
    x, missing = build(proteins)
    done, done_missing = paths.PROCESSED / "x_prott5.npy", paths.PROCESSED / "x_prott5_missing.npy"
    if a.compute_missing:
        compute_missing(proteins, x, missing, done, done_missing, a.device)
    else:
        log.info("reused %d locally computed embeddings", reuse_previous(x, missing, done, done_missing))
    np.save(done, x)
    np.save(paths.PROCESSED / "x_prott5_missing.npy", missing)
    np.save(paths.PROCESSED / "species.npy", proteins.species_id.to_numpy(dtype=np.int8))
    cov = {
        s: {
            "proteins": int((proteins.species == s).sum()),
            "missing": int(missing[(proteins.species == s).to_numpy()].sum()),
        }
        for s in SPECIES
    }
    for v in cov.values():
        v["coverage"] = round(1 - v["missing"] / v["proteins"], 5)
    cov["total_missing"] = int(missing.sum())
    paths.REPORTS.mkdir(exist_ok=True)
    (paths.REPORTS / "M3_protein_coverage.json").write_text(json.dumps(cov, indent=1))
    log.info("coverage: %s", cov)


def reuse_previous(x: np.ndarray, missing: np.ndarray, done: Path, done_missing: Path) -> int:
    """Take over (in place) the embeddings an earlier run of this index computed locally; returns the count.

    A rerun of ``prepare`` after the ``embed`` stage therefore keeps the GPU work."""
    if not (done.exists() and done_missing.exists()):
        return 0
    prev, prev_missing = np.load(done), np.load(done_missing)
    if prev.shape != x.shape:
        return 0
    keep = missing & ~prev_missing
    x[keep], missing[keep] = prev[keep], False
    return int(keep.sum())


def compute_missing(
    proteins: pd.DataFrame,
    x: np.ndarray,
    missing: np.ndarray,
    done: Path,
    done_missing: Path,
    device: str,
    block: int = 2000,
) -> int:
    """Embed the missing proteins locally, in blocks saved to ``done`` / ``done_missing`` as they finish.

    Resumes (``reuse_previous``); the model is only loaded when something is left to embed."""
    reuse_previous(x, missing, done, done_missing)
    todo = np.flatnonzero(missing)
    log.info("%d proteins left to embed locally", len(todo))
    if len(todo) == 0:
        return 0
    embed = prott5_embed_fn(device=device)
    for s0 in range(0, len(todo), block):
        sel = np.zeros(len(missing), dtype=bool)
        sel[todo[s0 : s0 + block]] = True
        fill_missing(proteins, x, sel, embed)
        missing[todo[s0 : s0 + block]] = False
        np.save(done, x)
        np.save(done_missing, missing)
        log.info("embedded %d / %d", min(s0 + block, len(todo)), len(todo))
    return len(todo)


def main_aux(a: argparse.Namespace) -> None:
    proteins = load_aux()
    x, missing = build(proteins, AUX_SPECIES)
    done = paths.PROCESSED / "x_prott5_aux.npy"
    if a.compute_missing:
        compute_missing(proteins, x, missing, done, paths.PROCESSED / "x_prott5_missing_aux.npy", a.device)
    np.save(done, x)
    np.save(paths.PROCESSED / "x_prott5_missing_aux.npy", missing)
    cov = {
        s: {
            "proteins": int((proteins.species == s).sum()),
            "missing": int(missing[(proteins.species == s).to_numpy()].sum()),
        }
        for s in AUX_SPECIES
    }
    for v in cov.values():
        v["coverage"] = round(1 - v["missing"] / v["proteins"], 5)
    paths.REPORTS.mkdir(exist_ok=True)
    (paths.REPORTS / "M3_protein_coverage_aux.json").write_text(json.dumps(cov, indent=1))
    log.info("training-only coverage: %s", cov)


if __name__ == "__main__":
    main()
