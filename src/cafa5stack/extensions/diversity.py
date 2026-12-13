"""Model diversity (ProtBoost): the frozen MLP on other protein inputs, as out-of-fold stacker components.

ProtBoost's best single input was ProtT5 concatenated with ESM-2 and the taxon. The track's MLP (``cafa5.mlp``, ProtT5 + a taxon
embedding) is trained again, unchanged, on

* ``esm2``: ESM-2 alone (the embeddings of ``cafa5ctrl.esm``)                 -> component ``mlp_esm2``
* ``cat`` : ProtT5 and ESM-2 side by side (built once into ``processed_cat``)  -> component ``mlp_cat``

exactly as ``cafa5stack.oof`` trains the ``mlp`` component: for fold F on every training protein outside F, scoring the sample of F;
for the evaluation proteins on every training protein. Outputs: ``data_cafa5stack/ext/oof/<component>/fold<F>_<aspect>.npz`` and
``data_cafa5stack/ext/targets/<component>_<aspect>.npz``; ``gostack fit --extra-components mlp_cat --tag div`` uses them.

    python -m cafa5stack.extensions.diversity fold --input cat --fold 0     # 0..4, GPU
    python -m cafa5stack.extensions.diversity targets --input cat           # GPU
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from cafa5stack.extensions import ASPECTS, DATA, TARGETS

log = logging.getLogger(__name__)
INPUTS = {"esm2": "mlp_esm2", "cat": "mlp_cat"}


def concat_folder(src: Path, other: Path, out: Path, chunk: int = 20000) -> Path:
    """A copy of the processed folder (symbolic links) whose ``x_prott5.npy`` is ``src``'s next to ``other``'s embedding."""
    target = out / "x_prott5.npy"
    if target.exists() and (out / "x_prott5_missing.npy").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name in ("x_prott5.npy", "x_prott5_missing.npy"):
            continue
        link = out / f.name
        if not link.exists():
            link.symlink_to(f.resolve())
    a = np.load(src / "x_prott5.npy", mmap_mode="r")
    b = np.load(other / "x_prott5.npy", mmap_mode="r")
    if a.shape[0] != b.shape[0]:
        raise SystemExit(f"{src} has {a.shape[0]} embeddings, {other} {b.shape[0]}: they must follow the same protein index")
    tmp = out / "x_prott5.tmp.npy"
    m = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(a.shape[0], a.shape[1] + b.shape[1]))
    for i in range(0, a.shape[0], chunk):
        m[i : i + chunk, : a.shape[1]] = a[i : i + chunk]
        m[i : i + chunk, a.shape[1] :] = b[i : i + chunk]
    m.flush()
    del m
    os.replace(tmp, target)
    miss = np.load(src / "x_prott5_missing.npy") | np.load(other / "x_prott5_missing.npy")
    np.save(out / "x_prott5_missing.npy", miss)
    log.info("concatenated embeddings: %s (%d x %d)", target, a.shape[0], a.shape[1] + b.shape[1])
    return out


def linked(kind: str) -> Path:
    import cafa5.data
    from cafa5ctrl import esm

    if kind == "esm2":
        return esm.linked_processed("esm2")
    if kind == "cat":
        return concat_folder(cafa5.data.PROCESSED, esm.linked_processed("esm2"), DATA / "processed_cat")
    raise SystemExit(f"unknown input {kind}; choose from {list(INPUTS)}")


def scores(ctx, kind: str, train_mask: np.ndarray, query_rows: np.ndarray, seeds: int, device: str) -> dict[str, sp.csr_matrix]:
    """``cafa5stack.oof.mlp_scores`` with the protein input swapped (``cafa5.data.PROCESSED`` patched for the call only)."""
    import cafa5.data
    from cafa5ctrl.gnn_ctrl import patched
    from cafa5stack.oof import mlp_scores

    folder = linked(kind)
    with patched(cafa5.data, "PROCESSED", folder):
        return mlp_scores(ctx, train_mask, query_rows, seeds, device)


def run_fold(kind: str, f: int, seeds: int, device: str) -> None:
    from cafa5stack.oof import load_ctx, save

    ctx = load_ctx()
    q = ctx.rows_of(f)
    acc = ctx.proteins.accession.to_numpy()[q].tolist()
    train_mask = ctx.proteins.is_train.to_numpy() & (ctx.fold != f)
    save(INPUTS[kind], f, scores(ctx, kind, train_mask, q, seeds, device), acc, root=DATA / "oof")
    log.info("%s fold %d: %d proteins", INPUTS[kind], f, len(acc))


def run_targets(kind: str, seeds: int, device: str) -> None:
    from cafa5stack.oof import load_ctx

    ctx = load_ctx()
    acc = (TARGETS / "rows.txt").read_text().split()
    rows = np.array([ctx.row[a] for a in acc])
    s = scores(ctx, kind, ctx.proteins.is_train.to_numpy(), rows, seeds, device)
    for asp in ASPECTS:
        sp.save_npz(TARGETS / f"{INPUTS[kind]}_{asp}.npz", s[asp].tocsr())
    log.info("%s targets: %d evaluation proteins", INPUTS[kind], len(acc))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    f = sub.add_parser("fold")
    f.add_argument("--input", choices=list(INPUTS), default="cat")
    f.add_argument("--fold", type=int, required=True)
    t = sub.add_parser("targets")
    t.add_argument("--input", choices=list(INPUTS), default="cat")
    for p in (f, t):
        p.add_argument("--seeds", type=int, default=3)
        p.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    if a.stage == "fold":
        run_fold(a.input, a.fold, a.seeds, a.device)
    else:
        run_targets(a.input, a.seeds, a.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
