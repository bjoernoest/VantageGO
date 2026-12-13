"""K1.4 ProtT5 embeddings for the CAFA5 proteins (training + target superset), resumable, batched by length.

    python -m cafa5.embed [--sprot PATH_TO_per-protein_uniprot_sprot.h5] [--device cuda] [--token-budget 12000] [--limit N]

1. Proteins in UniProt's precomputed Swiss-Prot file (ProtT5-XL-U50, mean over residues) take its vector.
2. The rest are embedded here with the same model (``gobp.features.protein.PROTT5_MODEL``), sequences sorted by
   length and batched under a token budget, fp16 on the GPU, mean over the real residues (special token and padding
   excluded), sequences cut at ``MAX_LEN`` residues. Checkpoints every ``--block`` proteins; a rerun continues.

Outputs in ``data_cafa5/processed/``: ``x_prott5.npy`` (float16, rows follow ``proteins.parquet``) and
``x_prott5_missing.npy`` (bool, True = no embedding yet). The sequences come from the Kaggle FASTA files.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cafa5 import RAW
from cafa5.data import PROCESSED

log = logging.getLogger(__name__)
DIM = 1024
KAGGLE = RAW / "kaggle"


def read_fasta_seqs(path: Path) -> dict[str, str]:
    """accession -> sequence of a UniProt-style FASTA (``>sp|P12345|NAME`` or ``>P12345``)."""
    out: dict[str, str] = {}
    acc, buf = None, []
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                if acc is not None:
                    out[acc] = "".join(buf)
                head = line[1:].split()[0]
                acc = head.split("|")[1] if head.count("|") >= 2 else head
                buf = []
            else:
                buf.append(line.strip())
    if acc is not None:
        out[acc] = "".join(buf)
    return out


def length_batches(lengths: np.ndarray, token_budget: int, max_batch: int = 256) -> list[np.ndarray]:
    """Index batches of similar length: sorted by length, a batch holds at most ``token_budget`` padded tokens."""
    order = np.argsort(lengths, kind="stable")
    batches, cur = [], []
    for i in order:
        longest = max(int(lengths[i]), int(lengths[cur[-1]]) if cur else 0)
        if cur and (longest * (len(cur) + 1) > token_budget or len(cur) >= max_batch):
            batches.append(np.array(cur))
            cur = []
        cur.append(int(i))
    if cur:
        batches.append(np.array(cur))
    return batches


def load_sprot(path: Path, accessions: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(x, found): vectors of the accessions present in the Swiss-Prot h5 file."""
    import h5py

    x = np.zeros((len(accessions), DIM), dtype=np.float16)
    found = np.zeros(len(accessions), dtype=bool)
    with h5py.File(path, "r") as f:
        keys = set(f.keys())
        for i, a in enumerate(accessions):
            if a in keys:
                x[i] = f[a][:].astype(np.float16)
                found[i] = True
    return x, found


def make_embedder(device: str):
    import torch
    from transformers import T5EncoderModel, T5Tokenizer

    from gobp import paths
    from gobp.features.protein import MAX_LEN, PROTT5_MODEL, prott5_preprocess

    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but no GPU is visible (request one: sbatch --gres=gpu:1)")
    log.info("embedding on %s", torch.cuda.get_device_name(0) if dev.type == "cuda" else dev)
    cache = str(paths.RAW / "hf")
    tok = T5Tokenizer.from_pretrained(PROTT5_MODEL, do_lower_case=False, cache_dir=cache)
    model = T5EncoderModel.from_pretrained(PROTT5_MODEL, cache_dir=cache)
    model = (model.half() if dev.type == "cuda" else model.float()).eval().to(dev)

    @torch.no_grad()
    def embed(seqs: list[str]) -> np.ndarray:
        enc = tok([prott5_preprocess(s) for s in seqs], return_tensors="pt", padding=True, add_special_tokens=True)
        enc = {k: v.to(dev) for k, v in enc.items()}
        h = model(**enc).last_hidden_state.float()
        out = []
        for i, s in enumerate(seqs):
            n = min(len(s), MAX_LEN)  # residues only: the end token and padding are not averaged
            out.append(h[i, :n].mean(dim=0).cpu().numpy())
        return np.stack(out)

    return embed


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kaggle", type=Path, default=KAGGLE)
    ap.add_argument("--sprot", type=Path, help="UniProt per-protein Swiss-Prot ProtT5 h5 file (optional)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--token-budget", type=int, default=12000, help="padded tokens per batch")
    ap.add_argument("--block", type=int, default=5000, help="checkpoint every this many proteins")
    ap.add_argument("--limit", type=int, help="embed at most this many proteins (a smoke test)")
    a = ap.parse_args(argv)
    proteins = pd.read_parquet(PROCESSED / "proteins.parquet")
    accs = proteins.accession.tolist()
    xf, mf = PROCESSED / "x_prott5.npy", PROCESSED / "x_prott5_missing.npy"
    if xf.exists() and mf.exists() and np.load(xf, mmap_mode="r").shape[0] == len(accs):
        x, missing = np.load(xf), np.load(mf)
        log.info("resuming: %d of %d proteins still without an embedding", int(missing.sum()), len(accs))
    else:
        x, missing = np.zeros((len(accs), DIM), dtype=np.float16), np.ones(len(accs), dtype=bool)
        if a.sprot is not None:
            xs, found = load_sprot(a.sprot, accs)
            x[found], missing[found] = xs[found], False
            log.info("Swiss-Prot file: %d of %d proteins", int(found.sum()), len(accs))
        else:
            log.info("no --sprot file: every protein is embedded here")
        np.save(xf, x)
        np.save(mf, missing)
    todo = np.flatnonzero(missing)
    if a.limit:
        todo = todo[: a.limit]
    if not len(todo):
        log.info("nothing to embed")
        return 0
    seqs = {**read_fasta_seqs(a.kaggle / "train_sequences.fasta"), **read_fasta_seqs(a.kaggle / "testsuperset.fasta")}
    lacking = [accs[i] for i in todo if accs[i] not in seqs]
    if lacking:
        raise SystemExit(f"{len(lacking)} proteins have no sequence in the Kaggle FASTA files, e.g. {lacking[:3]}")
    texts = [seqs[accs[i]] for i in todo]
    batches = length_batches(np.array([len(t) for t in texts]), a.token_budget)
    log.info("%d proteins to embed in %d batches", len(todo), len(batches))
    embed = make_embedder(a.device)
    t0, done, since = time.time(), 0, 0
    for b in batches:
        emb = embed([texts[j] for j in b])
        rows = todo[b]
        x[rows] = emb.astype(np.float16)
        missing[rows] = False
        done += len(b)
        since += len(b)
        if since >= a.block:
            np.save(xf, x)
            np.save(mf, missing)
            since = 0
            rate = done / (time.time() - t0)
            log.info("embedded %d / %d (%.1f proteins/s, ~%.0f min left)", done, len(todo), rate, (len(todo) - done) / rate / 60)
    np.save(xf, x)
    np.save(mf, missing)
    log.info("done: %d embedded here, %d proteins still missing", done, int(missing.sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
