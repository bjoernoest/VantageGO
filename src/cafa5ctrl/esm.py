"""ESM-2 (650M) per-protein embeddings for the CAFA5 proteins: the second language model of the controls (optional).

    python -m cafa5ctrl.esm download                    # login node (internet): fetch the weights into the Hugging Face cache
    python -m cafa5ctrl.esm embed [--device cuda]       # GPU job, resumable: data_cafa5/processed/x_esm2{,_missing}.npy
    python -m cafa5ctrl.esm link                        # data_cafa5/processed_esm2/: the processed folder with ESM-2 as x_prott5

Same recipe as ``cafa5.embed`` (sequences from the Kaggle FASTA files, sorted by length, batches under a token budget, fp16 on the
GPU, mean over the residues: the start and end tokens and the padding are not averaged), with ``facebook/esm2_t33_650M_UR50D``
(1280 dimensions). Sequences longer than 1022 residues are cut, as ESM-2 was trained. ``mlp_ctrl`` and ``gnn_ctrl`` with
``--embedding esm2`` read the linked folder, so the frozen MLP and GNN run unchanged on the other features.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
MODELS = {"esm2": ("facebook/esm2_t33_650M_UR50D", 1280)}
MAX_LEN = 1022


def files(kind: str = "esm2") -> tuple[Path, Path]:
    from cafa5.data import PROCESSED

    return PROCESSED / f"x_{kind}.npy", PROCESSED / f"x_{kind}_missing.npy"


def cache_dir() -> str:
    try:
        from gobp import paths

        return str(paths.RAW / "hf")
    except Exception:  # noqa: BLE001 - outside the gobp env: the default Hugging Face cache
        return None


def linked_processed(kind: str = "esm2") -> Path:
    """``data_cafa5/processed_<kind>/``: every entry of the processed folder linked, ``x_prott5{,_missing}.npy`` -> the ``kind`` files."""
    from cafa5.data import PROCESSED

    xf, mf = files(kind)
    if not (xf.exists() and mf.exists()):
        raise SystemExit(f"{xf.name} not found: run `python -m cafa5ctrl.esm embed` first")
    if np.load(mf).any():
        raise SystemExit(f"{int(np.load(mf).sum())} proteins have no {kind} embedding yet: run the embed job again (it resumes)")
    out = PROCESSED.parent / f"processed_{kind}"
    out.mkdir(exist_ok=True)
    for src in PROCESSED.iterdir():
        if src.name in ("x_prott5.npy", "x_prott5_missing.npy"):
            continue
        dst = out / src.name
        if not dst.exists() and not dst.is_symlink():
            dst.symlink_to(src.resolve())
    for name, target in (("x_prott5.npy", xf), ("x_prott5_missing.npy", mf)):
        dst = out / name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(target.resolve())
    return out


def make_embedder(device: str, kind: str = "esm2"):
    import torch
    from transformers import AutoTokenizer, EsmModel

    name, _ = MODELS[kind]
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but no GPU is visible")
    tok = AutoTokenizer.from_pretrained(name, cache_dir=cache_dir())
    model = EsmModel.from_pretrained(name, cache_dir=cache_dir(), add_pooling_layer=False)
    model = (model.half() if dev.type == "cuda" else model.float()).eval().to(dev)

    @torch.no_grad()
    def embed(seqs: list[str]) -> np.ndarray:
        cut = [s[:MAX_LEN] for s in seqs]
        enc = tok(cut, return_tensors="pt", padding=True, add_special_tokens=True)
        enc = {k: v.to(dev) for k, v in enc.items()}
        h = model(**enc).last_hidden_state.float()
        return np.stack([h[i, 1 : len(s) + 1].mean(dim=0).cpu().numpy() for i, s in enumerate(cut)])  # residues only

    return embed


def embed_all(a) -> int:
    from cafa5.data import PROCESSED
    from cafa5.embed import KAGGLE, length_batches, read_fasta_seqs

    _, dim = MODELS[a.kind]
    proteins = pd.read_parquet(PROCESSED / "proteins.parquet")
    accs = proteins.accession.tolist()
    xf, mf = files(a.kind)
    if xf.exists() and mf.exists() and np.load(xf, mmap_mode="r").shape == (len(accs), dim):
        x, missing = np.load(xf), np.load(mf)
        log.info("resuming: %d of %d proteins without an embedding", int(missing.sum()), len(accs))
    else:
        x, missing = np.zeros((len(accs), dim), dtype=np.float16), np.ones(len(accs), dtype=bool)
    todo = np.flatnonzero(missing)[: a.limit] if a.limit else np.flatnonzero(missing)
    if not len(todo):
        log.info("nothing to embed")
        return 0
    seqs = {**read_fasta_seqs(KAGGLE / "train_sequences.fasta"), **read_fasta_seqs(KAGGLE / "testsuperset.fasta")}
    lacking = [accs[i] for i in todo if accs[i] not in seqs]
    if lacking:
        raise SystemExit(f"{len(lacking)} proteins have no sequence in the Kaggle FASTA files, e.g. {lacking[:3]}")
    texts = [seqs[accs[i]][:MAX_LEN] for i in todo]
    batches = length_batches(np.array([len(t) + 2 for t in texts]), a.token_budget)
    embed = make_embedder(a.device, a.kind)
    t0, done, since = time.time(), 0, 0
    for b in batches:
        x[todo[b]] = embed([texts[j] for j in b]).astype(np.float16)
        missing[todo[b]] = False
        done, since = done + len(b), since + len(b)
        if since >= a.block:
            np.save(xf, x)
            np.save(mf, missing)
            since = 0
            rate = done / (time.time() - t0)
            log.info("embedded %d / %d (%.1f proteins/s, ~%.0f min left)", done, len(todo), rate, (len(todo) - done) / rate / 60)
    np.save(xf, x)
    np.save(mf, missing)
    log.info("done: %d embedded, %d still missing", done, int(missing.sum()))
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["download", "embed", "link"])
    ap.add_argument("--kind", choices=list(MODELS), default="esm2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--token-budget", type=int, default=8000)
    ap.add_argument("--block", type=int, default=5000)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    if a.action == "download":
        from transformers import AutoTokenizer, EsmModel

        name, _ = MODELS[a.kind]
        AutoTokenizer.from_pretrained(name, cache_dir=cache_dir())
        EsmModel.from_pretrained(name, cache_dir=cache_dir(), add_pooling_layer=False)
        print(f"{name} is in the cache ({cache_dir() or 'default Hugging Face cache'})")
        return 0
    if a.action == "link":
        print(linked_processed(a.kind))
        return 0
    return embed_all(a)


if __name__ == "__main__":
    raise SystemExit(main())
