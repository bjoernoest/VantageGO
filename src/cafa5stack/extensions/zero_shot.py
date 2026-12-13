"""Zero-shot protein–GO link prediction for CAFA5 (BPO first), as an opt-in extension.

The frozen GNN-GO scores GO terms it never saw during training only through ontology structure. This module
makes zero-shot behaviour explicit and measurable:

1. **Term semantics** from GO name/definition (sentence embeddings when available locally, otherwise
   deterministic TF-IDF/SVD) plus ontology structure (``term_features``).
2. **ID-modality dropout**: the learned identity part of a term is masked during training, so the model must
   use semantics. **Term masking** removes a random subset of vocabulary terms from each batch's loss while
   leaving their semantic features in the graph.
3. **Hierarchical prior**: an unseen term inherits the smoothed mean prior of its ancestors.
4. **Rare/unseen reporting**: AP is reported separately for zero-count, rare and known terms, with the
   zero-count bucket as the direct zero-shot test.
5. **Known-term-preserving calibration**: a logistic map fitted on validation proteins is applied only to
   rare/unseen columns. Known-term scores are untouched. Raw and calibrated scores are compared on OOF BPO
   wFmax, so calibration cannot "win" by crowding out strong known-term predictions.

    python -m cafa5stack.extensions.zero_shot --fold 0 --device cuda --run-id v2
    python -m cafa5stack.extensions.zero_shot --evaluate --run-id v2
    python -m cafa5stack.extensions.zero_shot --final --device cuda --run-id v2   # evaluation-protein predictions

**v3** (all opt-in; the defaults reproduce v2 exactly):

6. ``--prior-mode capped``: an unseen term's prior is its rarest parent's prior times the median child share
   (child count / rarest parent count over trained terms), instead of the mean of its parents' priors. A child can no
   longer be as frequent as its parent, which is what made the raw v2 tail overconfident.
7. ``--unseen-sim F``: train the test-time condition. Each batch picks subtrees of trained terms (roots with at most
   ``--sim-max-count`` training proteins; about a fraction F of the vocabulary) and removes, for the root and all its
   descendants, the learned ID, the neighbour-label feature and the own prior (replaced by the unseen prior), while
   **keeping them in the loss**. ``term_mask`` only drops terms from the loss and never shows the model this condition.
   A fixed simulated set on the validation proteins is scored every epoch ("val zero-shot AP" in the log).
8. ``--text-mode rich`` / ``--text-source sentence-transformers`` / ``--text-model``: synonyms and parent names in the
   term text, encoded by MiniLM through the ``sentence-transformers`` package (fails instead of falling back to
   TF-IDF); ``--text-model`` names another model: a local folder, a key (``pubmedbert``) or a Hugging Face name (see
   ``term_features``).
9. ``--seeds 0,1,2``: average models trained with different seeds on the same train/validation split.
10. ``--xcal`` (with ``--evaluate``): cross-fold calibration of the rare/unseen columns, fitted on the OTHER folds'
    held-out tail cells, separately for zero-count and rare terms. These are real unseen terms with real held-out
    positives, unlike the validation proteins (where a zero-count term has no positive by construction). The fit on
    all folds is stored in ``xcal.json`` and used by ``--final --final-variant xcal``.
11. The story table compares unseen/rare terms with a **parent-score baseline**: the frozen GNN's best score among
    the term's parents. It answers whether the link predictor knows more than "the parent is predicted".

    python -m cafa5stack.extensions.zero_shot --all --device cuda --run-id v3 --prior-mode capped \
        --unseen-sim 0.2 --term-mask 0 --text-mode rich --seeds 0,1,2
    python -m cafa5stack.extensions.zero_shot --evaluate --xcal --run-id v3
    python -m cafa5stack.extensions.zero_shot --final --final-variant xcal --device cuda --run-id v3 \
        --prior-mode capped --unseen-sim 0.2 --term-mask 0 --text-mode rich --seeds 0,1,2

**v4** (all opt-in; the defaults reproduce v3): CAFA5-era non-experimental annotations (GOA 216, ``evidence``) as weak
labels, see ``weak``:

12. ``--weak GROUPS`` (iea, homology, phylogenetic or all): per group, 1 where the protein has a weak annotation on the
    scored term, added to the logit with one learned weight per group and aspect, shared by all terms (so it carries over
    to terms without training proteins). Simulated-unseen terms keep these features, as real unseen terms do.
13. ``--weak-nbr``: the share of the protein's STRING neighbours with a weak annotation on the term, per graph.
14. ``--weak-input`` (masked annotation modelling): the protein's most specific weak terms of all three aspects enter its
    first layer as the mean of their term embeddings; ``--weak-input-drop`` of the entries are dropped in each step.
15. ``--weak-aux W``: for ``--weak-aux-frac`` of each batch, every weak entry of the scored aspect is hidden from the
    input and from the cell features, and the hidden weak labels become targets of an auxiliary loss with weight W
    (a separate bias, the same protein and term embeddings). Terms without training proteins get a training signal
    through it whenever they have weak annotations.
16. ``--compare RUN`` (with ``--run-id``): term AP by rarity and paired out-of-fold wFmax of two runs on the same folds.
17. ``--explain-top K`` (with ``--fold``): for 3000 held-out proteins, the logit of each top-K term and of each positive
    zero- / rare-count term split into its additive parts (protein-term match, term bias, prior, neighbour labels per
    graph, weak-label features), the match without learned term identities, the winning protein facet, and for rare terms
    the three trained terms with the closest term vector. ``--evaluate`` summarises them in ``EXPLAIN.md``.

    python -m cafa5stack.extensions.zero_shot --all --device cuda --run-id v4 --prior-mode capped --unseen-sim 0.2 \
        --term-mask 0 --text-mode rich --text-source sentence-transformers --seeds 0,1,2 \
        --weak all --weak-nbr --weak-input --weak-aux 0.5
    python -m cafa5stack.extensions.zero_shot --evaluate --xcal --run-id v4
    python -m cafa5stack.extensions.zero_shot --compare v3 --run-id v4

Outputs are versioned by ``run_id`` under ``data_cafa5stack/ext/zero_shot/<run_id>`` and
``reports/cafa5stack_ext/zero_shot/<run_id>``. Existing runs are not overwritten. No final CAFA5 ground truth
is read.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5stack.extensions import ASPECTS, DATA, PRIMARY_ASPECT, REPORTS, term_features, weak

log = logging.getLogger(__name__)
OUT = DATA / "zero_shot"
REPORT = REPORTS / "zero_shot"
DEFAULT_RUN = "v2"
COUNT_BINS = ((0, 0), (1, 5), (6, 20), (21, 100), (101, 10**9))


@dataclass
class ZSConfig:
    min_count: int = 5
    d_term: int = 256
    term_layers: int = 3
    dropout: float = 0.3
    id_dropout: float = 0.5
    modality_dropout: float = 0.35
    term_mask: float = 0.25
    max_epochs: int = 30
    patience: int = 5
    batch: int = 4096
    lr: float = 1e-3
    rare_weight_floor: float = 0.001
    calibration_negatives: int = 200_000
    # v3 (defaults = v2)
    prior_mode: str = "inherit"
    unseen_sim: float = 0.0
    sim_max_count: int = 100
    text_mode: str = "basic"
    text_model: str | None = None
    # v4 (defaults = v3): weak labels from CAFA5-era non-experimental annotations
    weak_groups: str = ""
    weak_nbr: bool = False
    weak_input: bool = False
    weak_input_drop: float = 0.3
    weak_aux: float = 0.0
    weak_aux_frac: float = 0.5
    weak_aux_cols: int = 8192
    weak_min_rows: int = 3

    def weak_settings(self) -> dict:
        groups = weak.parse_groups(self.weak_groups)
        weak.check_config(groups, self.weak_nbr, self.weak_input, self.weak_aux)
        return {"groups": groups, "nbr": self.weak_nbr, "input": self.weak_input, "aux": self.weak_aux,
                "min_rows": self.weak_min_rows}  # fmt: skip


@dataclass(frozen=True)
class TermCalibrator:
    """Logistic map ``sigmoid(a * logit(score) + b)`` applied only to rare/unseen columns."""

    a: float = 1.0
    b: float = 0.0
    positives: int = 0
    negatives: int = 0

    def apply(self, score: np.ndarray) -> np.ndarray:
        s = np.clip(np.asarray(score, dtype=np.float64), 1e-6, 1 - 1e-6)
        z = self.a * np.log(s / (1 - s)) + self.b
        return 1.0 / (1.0 + np.exp(-z))

    def as_dict(self) -> dict:
        return {"a": self.a, "b": self.b, "positives": self.positives, "negatives": self.negatives}


def run_dir(run_id: str) -> Path:
    return OUT / run_id


def report_dir(run_id: str, out_dir=None) -> Path:
    return (Path(out_dir) if out_dir is not None else REPORT) / run_id


# ------------------------------------------------------------------------------------------ term prior


def counts_to_go(go, col_go: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Map counts aligned with scored columns to a vector aligned with ``go.ids``.

    A GO id can occur in more than one scored column (e.g. the label-file column and the zero-shot extra
    block). The label-file column carries the annotations; zero-shot-only columns add zero, so summing keeps
    the correct total regardless of column order.
    """
    col_go = np.asarray(col_go, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.float64)
    if len(col_go) != len(counts):
        raise ValueError(f"col_go has {len(col_go)} entries but counts has {len(counts)}")
    if (col_go < 0).any() or (col_go >= len(go.ids)).any():
        raise ValueError("col_go outside the GO index")
    out = np.zeros(len(go.ids), dtype=np.float64)
    np.add.at(out, col_go, counts)
    return out


PRIOR_MODES = ("inherit", "capped")


def estimate_child_share(go, counts: np.ndarray, min_count: int = 5) -> float:
    """Median of ``count(term) / count(rarest parent)`` over trained terms whose parents are annotated.

    Counts are propagated, so the ratio is at most 1. Used by the ``capped`` prior: an unseen child is expected to
    carry about this share of its rarest parent's proteins (before the evidence that it was seen zero times).
    """
    counts = np.asarray(counts, dtype=np.float64)
    ratios = []
    for i in np.flatnonzero(counts >= min_count):
        parents = [p for p in go.parents[i] if p != i]
        if not parents:
            continue
        pc = counts[parents]
        if (pc <= 0).any():
            continue
        ratios.append(counts[i] / pc.min())
    if not ratios:
        return 0.1
    return float(np.clip(np.median(ratios), 0.01, 1.0))


def _depth_order(go) -> np.ndarray:
    closure = go.closure().tocsr()
    depth = np.asarray(closure.sum(axis=1)).ravel()
    return np.argsort(depth, kind="stable")


def _inherit(parent_probs: np.ndarray, mode: str, child_share: float) -> float:
    if mode == "inherit":
        return float(np.mean(parent_probs))
    return float(np.min(parent_probs) * child_share)


def hierarchical_prior(
    go,
    counts: np.ndarray,
    n_train: int,
    alpha: float = 1.0,
    mode: str = "inherit",
    child_share: float | None = None,
) -> np.ndarray:
    """Smoothed term prior in logit space; a zero-count term inherits a prior from its parents.

    ``counts`` must be aligned with ``go.ids``. Zero-count terms are processed shallow-first, so an unseen
    parent's inherited prior is available before its unseen children.

    ``mode="inherit"`` (v2): the mean of the parents' priors. ``mode="capped"`` (v3): the rarest parent's prior times
    ``child_share`` (estimated from the trained terms when not given), so an unseen child is never as frequent as a
    parent.
    """
    if mode not in PRIOR_MODES:
        raise ValueError(f"unknown prior mode {mode!r}")
    counts = np.asarray(counts, dtype=np.float64)
    if len(counts) != len(go.ids):
        raise ValueError(f"counts has {len(counts)} entries but the GO graph has {len(go.ids)} terms")
    base = (counts + alpha) / max(n_train + 2 * alpha, 1.0)
    floor = 1e-6 if mode == "inherit" else 1e-9
    base = np.clip(base, floor, 1 - 1e-6)
    prior = base.copy()
    share = 1.0 if mode == "inherit" else (child_share if child_share is not None else estimate_child_share(go, counts))
    for i in _depth_order(go):
        if counts[i] > 0:
            continue
        parents = [p for p in go.parents[i] if p != i]
        if parents:
            prior[i] = max(_inherit(prior[parents], mode, share), floor)
    return np.log(prior / (1 - prior)).astype(np.float32)


def unseen_prior(go, prior_logit: np.ndarray, mode: str = "inherit", child_share: float = 1.0) -> np.ndarray:
    """For every term, the prior it would get if it had no training protein, given its parents' actual priors.

    Used for the simulated-unseen terms of ``--unseen-sim``: their own prior is swapped for this one in a batch.
    """
    if mode not in PRIOR_MODES:
        raise ValueError(f"unknown prior mode {mode!r}")
    p = 1.0 / (1.0 + np.exp(-np.asarray(prior_logit, dtype=np.float64)))
    out = p.copy()
    share = 1.0 if mode == "inherit" else child_share
    floor = 1e-6 if mode == "inherit" else 1e-9
    for i in range(len(go.ids)):
        parents = [q for q in go.parents[i] if q != i]
        if parents:
            out[i] = max(_inherit(p[parents], mode, share), floor)
    out = np.clip(out, floor, 1 - 1e-6)
    return np.log(out / (1 - out)).astype(np.float32)


def subset_columns(cols: dict, aspect: str) -> dict:
    """Restrict ``build_columns`` output to one aspect and remap vocabulary indices."""
    aspect_idx = ASPECTS.index(aspect)
    keep = np.flatnonzero(np.asarray(cols["col_aspect"]) == aspect_idx)
    remap = np.full(len(cols["col_go"]), -1, dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    vocab = remap[cols["vocab"]]
    vocab = vocab[vocab >= 0]
    return {
        "y": cols["y"][:, keep].tocsr(),
        "col_go": cols["col_go"][keep],
        "col_aspect": cols["col_aspect"][keep],
        "vocab": vocab,
        "ann": cols["ann"],
        "counts": cols["counts"][keep],
    }


def build_inputs(
    ctx,
    aspect: str = PRIMARY_ASPECT,
    min_count: int = 5,
    text_source: str = "auto",
    term_feature_cache=None,
    train_mask: np.ndarray | None = None,
    prior_mode: str = "inherit",
    text_mode: str = "basic",
    text_model: str | None = None,
) -> dict:
    """Term features, GO graph, aspect columns and prior for one CAFA5 aspect.

    ``train_mask`` restricts the proteins that define the vocabulary, counts and prior. OOF passes only the
    visible training proteins, so the held-out fold cannot influence the zero-shot definition.
    """
    from cafa5 import EVAL
    from cafa5.gnn_go import build_columns
    from cafa5.ontology import GoGraph

    train = ctx.proteins.is_train.to_numpy()
    visible = train if train_mask is None else (train & np.asarray(train_mask, dtype=bool))
    go = GoGraph(EVAL / "go-basic.obo")
    ys = {asp: ctx.labels[asp] for asp in ASPECTS}
    names = {asp: ctx.terms[asp] for asp in ASPECTS}
    all_cols = build_columns(go, ys, names, visible, min_count, True)
    cols = subset_columns(all_cols, aspect)
    # Build the prior over all GO ids, then select this aspect's scored columns. Both the column order and
    # the aspect-local counts differ from go.ids, so the explicit col_go mapping is required.
    counts_go = counts_to_go(go, all_cols["col_go"], all_cols["counts"])
    share = estimate_child_share(go, counts_go, min_count) if prior_mode == "capped" else 1.0
    prior_go = hierarchical_prior(go, counts_go, max(int(visible.sum()), 1), mode=prior_mode, child_share=share)
    prior = prior_go[cols["col_go"]]
    prior_unseen = unseen_prior(go, prior_go, prior_mode, share)[cols["col_go"]]
    tf = term_features.build(
        go,
        source=text_source,
        cache_dir=term_feature_cache or term_features.CACHE,
        text_mode=text_mode,
        model_path=text_model,
    )
    log.info("term features: %s (%s text); prior %s, child share %.3f", tf["source"], text_mode, prior_mode, share)
    return {
        "go": go,
        "cols": cols,
        "features": tf["features"],
        "feature_source": tf["source"],
        "prior": prior,
        "prior_unseen": prior_unseen,
        "child_share": share,
        "topology": tf["topology"],
        "text": tf["text"],
        "ids": tf["ids"],
    }


# ------------------------------------------------------------------------------------------ model


def make_net(
    d_in,
    n_taxa,
    n_rel,
    n_term_feat,
    n_go,
    d=512,
    d_term=256,
    layers=2,
    dropout=0.3,
    rel_dropout=0.25,
    id_dropout=0.5,
    modality_dropout=0.35,
    n_extra=0,
    weak_in=False,
    weak_aux=False,
):
    """GNN-GO-style network with separately maskable semantic and identity term modalities.

    v4 (all off by default; the v3 network and its parameter initialisation are unchanged): ``n_extra`` per-cell input
    features with one weight per feature and aspect, ``weak_in`` an annotation summary (d_term) added to the first layer
    (zero-initialised), ``weak_aux`` a separate bias for the auxiliary weak-label head."""
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.tax = nn.Embedding(n_taxa, 32)
            self.inp = nn.Linear(d_in + 32, d)
            self.rel_l = nn.ModuleList(
                [nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_rel)]) for _ in range(layers)]
            )
            self.att_p = nn.ModuleList([nn.Linear(2 * d, d // 4) for _ in range(layers)])
            self.att_q = nn.ModuleList([nn.Linear(d // 4, 1, bias=False) for _ in range(layers)])
            self.upd = nn.ModuleList([nn.Linear(2 * d, d) for _ in range(layers)])
            self.gate = nn.ModuleList([nn.Linear(2 * d, d) for _ in range(layers)])
            self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
            self.t_semantic = nn.Linear(n_term_feat, d_term)
            self.t_id = nn.Embedding(n_go, d_term)
            nn.init.normal_(self.t_id.weight, std=1.0)
            self.t_self = nn.ModuleList([nn.Linear(d_term, d_term) for _ in range(3)])
            self.t_up = nn.ModuleList([nn.Linear(d_term, d_term, bias=False) for _ in range(3)])
            self.t_down = nn.ModuleList([nn.Linear(d_term, d_term, bias=False) for _ in range(3)])
            self.t_norm = nn.ModuleList([nn.LayerNorm(d_term) for _ in range(3)])
            self.facets = nn.Linear(d, 4 * d_term)
            self.t_bias = nn.Linear(d_term, 1)
            self.gamma = nn.Parameter(torch.ones(n_rel, 3))
            self.drop = nn.Dropout(dropout)
            self.rel_dropout = rel_dropout
            self.id_dropout = id_dropout
            self.modality_dropout = modality_dropout
            self.n_rel = n_rel
            self.K = 4
            self.d_term = d_term
            self.tg = None
            # v4 parts, created last so that the v3 parameters draw the same random numbers
            self.n_extra = n_extra
            if n_extra:
                self.beta = nn.Parameter(torch.ones(n_extra, 3))
            self.ann_in = nn.Linear(d_term, d) if weak_in else None
            if weak_in:
                nn.init.zeros_(self.ann_in.weight)
                nn.init.zeros_(self.ann_in.bias)
            if weak_aux:
                self.t_bias_w = nn.Linear(d_term, 1)
                self.w_off = nn.Parameter(torch.zeros(3))

        def set_terms(self, feats, up, down, device):
            import torch as th

            self.tg = (
                th.from_numpy(feats.astype(np.float32)).to(device),
                sp_to_torch(up, device),
                sp_to_torch(down, device),
            )

        def relation_mask(self):
            if not self.training or self.rel_dropout <= 0 or self.n_rel == 1:
                return [True] * self.n_rel
            use = (torch.rand(self.n_rel) >= self.rel_dropout).tolist()
            return use if any(use) else [True] * self.n_rel

        def graph(self, x, tax, adjs, use, ann=None):
            """``ann`` (v4): the annotation summary of every protein (n x d_term), or None."""
            z0 = self.inp(torch.cat([x, self.tax(tax)], dim=1))
            if ann is not None:
                z0 = z0 + self.ann_in(ann)
            h = self.drop(torch.relu(z0))
            for li in range(len(self.upd)):
                msgs = [self.rel_l[li][r](torch.sparse.mm(adj, h)) for r, adj in enumerate(adjs) if use[r]]
                score = torch.cat(
                    [self.att_q[li](torch.tanh(self.att_p[li](torch.cat([h, m], dim=1)))) for m in msgs], dim=1
                )
                alpha = torch.softmax(score, dim=1)
                agg = sum(alpha[:, i : i + 1] * m for i, m in enumerate(msgs))
                c = torch.cat([h, agg], dim=1)
                h = self.norm[li](
                    h + self.drop(torch.sigmoid(self.gate[li](c)) * torch.nn.functional.gelu(self.upd[li](c)))
                )
            return h

        def terms(self, in_vocab, mask_ids=False):
            """Term embeddings; ``mask_ids=True`` removes every learned ID, including for known terms."""
            feats, up, down = self.tg
            h = self.t_semantic(feats)
            ids = self.t_id.weight * in_vocab[:, None]
            if mask_ids:
                ids = torch.zeros_like(ids)
            elif self.training and self.modality_dropout > 0:
                keep = (torch.rand(ids.shape[0], 1, device=ids.device) >= self.modality_dropout).float()
                ids = ids * keep
            if self.training and self.id_dropout > 0:
                keep = (torch.rand(ids.shape[0], 1, device=ids.device) >= self.id_dropout).float()
                ids = ids * keep
            h = h + ids
            for ls, lu, ld, nm in zip(self.t_self, self.t_up, self.t_down, self.t_norm, strict=True):
                h = nm(
                    h + torch.nn.functional.gelu(ls(h) + lu(torch.sparse.mm(up, h)) + ld(torch.sparse.mm(down, h)))
                )
            return h

        def logits(self, h_batch, zs, use, H_cols, prior, col_aspect, extras=None):
            f = self.facets(h_batch).view(h_batch.shape[0], self.K, self.d_term)
            dots = torch.einsum("bkd,td->bkt", f, H_cols) / self.d_term**0.5
            out = torch.logsumexp(dots, dim=1) + self.t_bias(H_cols).squeeze(-1)[None, :] + prior[None, :]
            for r, z in enumerate(zs):
                if use[r]:
                    out = out + z * self.gamma[r][col_aspect][None, :]
            for k, e in enumerate(extras or []):
                out = out + e * self.beta[k][col_aspect][None, :]
            return out

        def logits_weak(self, h_batch, H_cols, col_aspect):
            """v4 auxiliary head: the same protein facets and term embeddings, its own bias (weak labels are more frequent
            and differently distributed than experimental ones); no prior, no neighbour or cell features."""
            f = self.facets(h_batch).view(h_batch.shape[0], self.K, self.d_term)
            dots = torch.einsum("bkd,td->bkt", f, H_cols) / self.d_term**0.5
            return torch.logsumexp(dots, dim=1) + self.t_bias_w(H_cols).squeeze(-1)[None, :] + self.w_off[col_aspect][None, :]

    return Net()


def sp_to_torch(m, device):
    import torch

    m = m.tocoo()
    idx = torch.from_numpy(np.vstack([m.row, m.col]).astype(np.int64))
    return torch.sparse_coo_tensor(idx, torch.from_numpy(m.data.astype(np.float32)), m.shape).coalesce().to(device)


def in_vocab_vector(inputs: dict, device):
    import torch

    v = np.zeros(len(inputs["go"].ids), dtype=np.float32)
    v[inputs["col_go"][inputs["vocab"]]] = 1.0
    return torch.from_numpy(v).to(device)


class WeakInput:
    """v4 annotation input on the device: ``summary(H)`` = for every protein, the weighted mean of the term embeddings of
    its kept weak entries (``weak.InputEntries``; weight 1 / (kept entries + 1))."""

    def __init__(self, entries, device):
        import torch

        self.entries = entries
        self.device = device
        self.idx = torch.from_numpy(np.vstack([entries.rows, entries.cols])).to(device)
        self.full = torch.from_numpy(entries.weights(np.ones(len(entries), dtype=bool))).to(device)

    def summary(self, H, keep: np.ndarray | None = None):
        import torch

        w = self.full if keep is None else torch.from_numpy(self.entries.weights(keep)).to(self.device)
        try:  # the entries are row-major and unique, so the tensor is coalesced by construction
            a = torch.sparse_coo_tensor(self.idx, w, self.entries.shape, is_coalesced=True)
        except TypeError:  # torch < 2.1 has no is_coalesced argument
            a = torch.sparse_coo_tensor(self.idx, w, self.entries.shape).coalesce()
        return torch.sparse.mm(a, H)


def dense_rows(m: sp.csr_matrix, pos: np.ndarray, device, cols: np.ndarray | None = None):
    """Rows ``pos`` (and optionally columns ``cols``) of a sparse matrix as a dense float32 tensor."""
    import torch

    b = m[pos]
    if cols is not None:
        b = b[:, cols]
    return torch.from_numpy(b.toarray().astype(np.float32)).to(device)


class UnseenSimulator:
    """Samples simulated-unseen subtrees of the vocabulary (``--unseen-sim``).

    Roots are trained terms with at most ``sim_max_count`` training proteins (real unseen terms are specific). A root
    takes all its trained descendants with it: a real unseen term has no trained descendant either, because labels are
    propagated. The number of roots is set so that about ``fraction`` of the vocabulary is simulated per batch.
    """

    def __init__(self, data: dict, vocab: np.ndarray, fraction: float, max_count: int):
        self.vocab_go = np.asarray(data["col_go"])[vocab]
        desc = data["go_desc"].tocsc()
        self.desc = desc
        n_go = desc.shape[0]
        self.pos_of_go = sp.csr_matrix(
            (np.ones(len(vocab), dtype=np.float32), (self.vocab_go, np.arange(len(vocab)))), shape=(n_go, len(vocab))
        )
        counts = np.asarray(data["counts"])[vocab]
        self.pool = np.flatnonzero(counts <= max_count)
        self.n_vocab = len(vocab)
        if len(self.pool) == 0 or fraction <= 0:
            self.n_roots = 0
            return
        reach = (self.pos_of_go.T @ desc[:, self.vocab_go[self.pool]]).tocsc()
        sizes = np.maximum(np.diff(reach.indptr), 1)
        self.n_roots = int(min(len(self.pool), max(1, round(fraction * len(vocab) / float(sizes.mean())))))

    def sample(self, rng) -> tuple[np.ndarray, np.ndarray]:
        """(mask over vocabulary positions, GO indices whose learned ID is removed)."""
        mask = np.zeros(self.n_vocab, dtype=bool)
        if self.n_roots == 0:
            return mask, np.zeros(0, dtype=np.int64)
        roots = rng.choice(self.pool, size=self.n_roots, replace=False)
        root_go = self.vocab_go[roots]
        go_ids = np.union1d(np.unique(self.desc[:, root_go].indices), root_go).astype(np.int64)
        mask[np.unique(self.pos_of_go[go_ids].indices)] = True
        return mask, go_ids


def _mean_ap(scores: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    aps = [average_precision_score(labels[:, j], scores[:, j]) for j in range(labels.shape[1]) if labels[:, j].any()]
    return float(np.mean(aps)) if aps else float("nan")


def fit(
    data: dict, device, seed: int = 0, cfg: ZSConfig | None = None, split_seed: int | None = None
) -> tuple:
    """Train one aspect's zero-shot model with term masking, ID/modality dropout and (v3) simulated-unseen terms.

    ``split_seed`` fixes the train/validation split independently of the model seed (multi-seed ensembles);
    ``None`` or ``split_seed == seed`` is the v2 behaviour, bit for bit. Without ``data["weak"]`` (v4) every random
    number is drawn as in v3.
    """
    cfg = cfg or ZSConfig()
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    vocab = data["vocab"]
    n_rel = len(data["adjs"])
    wk = data.get("weak")
    extra_mats = weak_extras(data)
    n_cells = 0 if wk is None else len(wk["cells"])  # the first n_cells extras are the protein's own weak labels
    use_input = wk is not None and wk["input"] is not None
    use_aux = wk is not None and cfg.weak_aux > 0 and use_input and len(wk["aux_cols"]) > 0
    model = make_net(
        data["x"].shape[1],
        data["n_taxa"],
        n_rel,
        data["features"].shape[1],
        len(data["go"].ids),
        d_term=cfg.d_term,
        dropout=cfg.dropout,
        id_dropout=cfg.id_dropout,
        modality_dropout=cfg.modality_dropout,
        n_extra=len(extra_mats),
        weak_in=use_input,
        weak_aux=use_aux,
    ).to(device)
    model.set_terms(data["features"], data["go_up"], data["go_down"], device)
    x = torch.from_numpy(data["x"]).to(device).float()
    tax = torch.from_numpy(data["tax"]).to(device)
    adjs = [sp_to_torch(a, device) for a in data["adjs"]]
    y = data["y"].tocsr()[:, vocab].tocsr()
    zv = [z[:, vocab].tocsr() for z in data["z"]]
    ann = torch.from_numpy(data["ann"]).to(device)
    col_aspect = torch.from_numpy(data["col_aspect"][vocab]).to(device)
    prior = torch.from_numpy(data["prior"][vocab]).to(device)
    col_go = torch.from_numpy(data["col_go"][vocab]).to(device)
    in_vocab = in_vocab_vector(data, device)
    rows_t = torch.from_numpy(data["rows"]).to(device)
    wi = WeakInput(wk["input"], device) if use_input else None
    aspect_i = ASPECTS.index(data["aspect"])
    if use_aux:
        aux_cols = np.asarray(wk["aux_cols"])
        aux_y = wk["any"][:, aux_cols].tocsr()
        aux_go = torch.from_numpy(data["col_go"][aux_cols]).to(device)
        aux_asp = torch.from_numpy(data["col_aspect"][aux_cols]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    if split_seed is None or split_seed == seed:
        order = rng.permutation(data["seeds_pos"])
    else:
        order = np.random.default_rng(split_seed).permutation(data["seeds_pos"])
    n_val = max(1, len(order) // 20)
    val, tr = order[:n_val], order[n_val:]
    sim = None
    if cfg.unseen_sim > 0:
        sim = UnseenSimulator(data, vocab, cfg.unseen_sim, cfg.sim_max_count)
        prior_unseen = torch.from_numpy(np.asarray(data["prior_unseen"])[vocab]).to(device)
        val_mask, val_go = sim.sample(np.random.default_rng(10_007 + (split_seed if split_seed is not None else seed)))
        log.info(
            "  unseen simulation: %d roots per batch, pool %d, %d of %d vocabulary terms in the fixed validation set",
            sim.n_roots, len(sim.pool), int(val_mask.sum()), len(vocab),
        )
    if wk is not None:
        log.info(
            "  weak labels: %d logit features, annotation input %s, auxiliary loss %s",
            len(extra_mats), "on" if use_input else "off",
            f"weight {cfg.weak_aux} on {cfg.weak_aux_frac:.0%} of each batch, {len(wk['aux_cols'])} columns" if use_aux else "off",
        )

    def extras_of(pos, hide=None):
        """The weak-label features of the batch over the vocabulary; ``hide`` (bool per row) empties the rows' own weak
        labels (the auxiliary targets), never their neighbours' shares."""
        out = []
        for k, m in enumerate(extra_mats):
            e = dense_rows(m, data["rows"][pos], device, vocab)
            if hide is not None and k < n_cells and hide.any():
                e[torch.from_numpy(np.flatnonzero(hide)).to(device)] = 0.0
            out.append(e)
        return out

    def full_graph(H, use):
        """Evaluation-time protein states: every weak entry in the input."""
        return model.graph(x, tax, adjs, use, wi.summary(H) if wi is not None else None)

    def simulated(mask_np, go_np, zs, prior_vec, iv):
        """Apply the unseen condition to the masked vocabulary positions."""
        m = torch.from_numpy(mask_np).to(device)
        iv = iv.clone()
        if len(go_np):
            iv[torch.from_numpy(go_np).to(device)] = 0.0
        zs = [z * (~m)[None, :].float() for z in zs]
        return zs, torch.where(m, prior_unseen, prior_vec), iv

    def val_zero_shot_ap(h, use):
        """Mean AP of the fixed simulated-unseen set on the validation proteins (diagnostic only)."""
        cols = np.flatnonzero(val_mask)
        out, lab = [], []
        for i in range(0, len(val), cfg.batch):
            pos = val[i : i + cfg.batch]
            zs = [torch.from_numpy(z[pos].toarray().astype(np.float32)).to(device) for z in zv]
            zs, pr, iv = simulated(val_mask, val_go, zs, prior, in_vocab)
            H = model.terms(iv)
            pt = torch.from_numpy(pos).to(device)
            lg = model.logits(h[rows_t[pt]], zs, use, H[col_go], pr, col_aspect, extras_of(pos))
            out.append(torch.sigmoid(lg[:, torch.from_numpy(cols).to(device)]).cpu().numpy())
            lab.append(y[data["rows"][pos]][:, cols].toarray() > 0)
        return _mean_ap(np.vstack(out), np.vstack(lab))

    def loss_of(h, H, pos, use):
        zs = [torch.from_numpy(z[pos].toarray().astype(np.float32)).to(device) for z in zv]
        yb = torch.from_numpy(y[data["rows"][pos]].toarray().astype(np.float32)).to(device)
        pt = torch.from_numpy(pos).to(device)
        mask = ann[pt][:, col_aspect].float()
        lg = model.logits(h[rows_t[pt]], zs, use, H[col_go], prior, col_aspect, extras_of(pos))
        return (F.binary_cross_entropy_with_logits(lg, yb, reduction="none") * mask).sum() / mask.sum().clamp(min=1)

    best, best_state, bad, history = np.inf, None, 0, []
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        t0 = time.time()
        tr = rng.permutation(tr)
        tot, nb, aux_tot = 0.0, 0, 0.0
        for i in range(0, len(tr), cfg.batch):
            use = model.relation_mask()
            if wi is None:  # v3 order; with the annotation input the graph needs the term embeddings first
                h = model.graph(x, tax, adjs, use)
            keep = np.ones(len(vocab), dtype=bool)
            if cfg.term_mask > 0:
                keep = rng.random(len(vocab)) >= cfg.term_mask
                if not keep.any():
                    keep[rng.integers(len(vocab))] = True
            pos = tr[i : i + cfg.batch]
            zs = [torch.from_numpy(z[pos].toarray().astype(np.float32)).to(device) for z in zv]
            prior_b, iv = prior, in_vocab
            if sim is not None and sim.n_roots:
                sim_mask, sim_go = sim.sample(rng)
                zs, prior_b, iv = simulated(sim_mask, sim_go, zs, prior, in_vocab)
                keep = keep | sim_mask  # simulated-unseen terms always stay in the loss
            H = model.terms(iv)
            hide = rng.random(len(pos)) < cfg.weak_aux_frac if use_aux else None
            if wi is not None:
                kept = wi.entries.keep_mask(
                    rng, cfg.weak_input_drop, data["rows"][pos[hide]] if hide is not None else None, aspect_i
                )
                h = model.graph(x, tax, adjs, use, wi.summary(H, kept))
            yb = torch.from_numpy(y[data["rows"][pos]].toarray().astype(np.float32)).to(device)
            pt = torch.from_numpy(pos).to(device)
            mask = ann[pt][:, col_aspect].float()
            mask = mask * torch.from_numpy(keep.astype(np.float32)).to(device)[None, :]
            lg = model.logits(h[rows_t[pt]], zs, use, H[col_go], prior_b, col_aspect, extras_of(pos, hide))
            loss = (F.binary_cross_entropy_with_logits(lg, yb, reduction="none") * mask).sum() / mask.sum().clamp(min=1)
            if use_aux and hide.any():
                ar = data["rows"][pos[hide]]
                sub = aux_y[ar]
                cols_np = weak.aux_columns(sub, cfg.weak_aux_cols, rng)
                if len(cols_np):
                    ct = torch.from_numpy(cols_np).to(device)
                    yw = torch.from_numpy(sub[:, cols_np].toarray().astype(np.float32)).to(device)
                    lw = model.logits_weak(h[rows_t[torch.from_numpy(pos[hide]).to(device)]], H[aux_go[ct]], aux_asp[ct])
                    aux_loss = F.binary_cross_entropy_with_logits(lw, yw)
                    loss = loss + cfg.weak_aux * aux_loss
                    aux_tot += aux_loss.item()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        model.eval()
        with torch.no_grad():
            if wi is None:
                h = model.graph(x, tax, adjs, [True] * n_rel)
                H = model.terms(in_vocab)
            else:
                H = model.terms(in_vocab)
                h = full_graph(H, [True] * n_rel)
            v = float(
                np.mean(
                    [loss_of(h, H, val[i : i + cfg.batch], [True] * n_rel).item() for i in range(0, len(val), cfg.batch)]
                )
            )
            zs_ap = val_zero_shot_ap(h, [True] * n_rel) if sim is not None and sim.n_roots else None
        history.append((tot / max(nb, 1), v))
        log.info(
            "  epoch %2d train %.5f held-out %.5f%s%s (%.0fs)",
            epoch,
            tot / max(nb, 1),
            v,
            "" if zs_ap is None else f" val zero-shot AP {zs_ap:.4f}",
            f" weak aux {aux_tot / max(nb, 1):.5f}" if use_aux else "",
            time.time() - t0,
        )
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, (x, tax, adjs, device), history


def predict(models, ctx, data: dict, positions: np.ndarray, batch: int = 1024) -> np.ndarray:
    """Mean sigmoid score over models for every scored column of this aspect."""
    import torch

    models = models if isinstance(models, (list, tuple)) else [models]
    x, tax, adjs, device = ctx
    use = [True] * len(adjs)
    col_aspect = torch.from_numpy(data["col_aspect"]).to(device)
    prior = torch.from_numpy(data["prior"]).to(device)
    col_go = torch.from_numpy(data["col_go"]).to(device)
    in_vocab = in_vocab_vector(data, device)
    rows_t = torch.from_numpy(data["rows"]).to(device)
    extra_mats = weak_extras(data)
    wk = data.get("weak")
    wi = WeakInput(wk["input"], device) if wk is not None and wk["input"] is not None else None
    out = np.zeros((len(positions), len(data["col_go"])), dtype=np.float32)
    with torch.no_grad():
        for m in models:
            moved = unpark_model(m, device)  # seed ensembles keep the other models on the CPU
            m.eval()
            if wi is None:
                h = m.graph(x, tax, adjs, use)
                H = m.terms(in_vocab)[col_go]
            else:
                H_all = m.terms(in_vocab)
                h = m.graph(x, tax, adjs, use, wi.summary(H_all))
                H = H_all[col_go]
                del H_all
            for i in range(0, len(positions), batch):
                pos = positions[i : i + batch]
                zs = [torch.from_numpy(z[pos].toarray().astype(np.float32)).to(device) for z in data["z"]]
                ex = [dense_rows(e, data["rows"][pos], device) for e in extra_mats]
                g = rows_t[torch.from_numpy(pos).to(device)]
                out[i : i + len(pos)] += (
                    torch.sigmoid(m.logits(h[g], zs, use, H, prior, col_aspect, ex)).cpu().numpy() / len(models)
                )
            del h, H
            if moved:
                park_model(m)
    return out


def free_gpu() -> None:
    """Collect garbage and return cached GPU memory to the driver (no-op without CUDA)."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def park_model(model) -> None:
    """Move a trained model, with its term-graph tensors (``tg``, plain attributes that ``.to`` skips), to the CPU."""
    model.to("cpu")
    if getattr(model, "tg", None) is not None:
        model.tg = tuple(t.cpu() for t in model.tg)
    free_gpu()


def unpark_model(model, device) -> bool:
    """Move a parked model back to ``device``; True if it had to be moved."""
    import torch

    if next(model.parameters()).device.type == torch.device(device).type:
        return False
    model.to(device)
    if getattr(model, "tg", None) is not None:
        model.tg = tuple(t.to(device) for t in model.tg)
    return True


# ------------------------------------------------------------------------------------------ calibration


def fit_calibrator(
    scores: np.ndarray,
    labels: np.ndarray,
    low_mask: np.ndarray,
    max_negatives: int = 200_000,
    seed: int = 0,
) -> TermCalibrator:
    """Logistic calibration on low-count columns only, using visible validation proteins.

    Known-term columns are excluded. If there are no positive rare/unseen labels, the calibrator is the
    identity map rather than an arbitrary suppression of all zero-shot terms.
    """
    cols = np.flatnonzero(np.asarray(low_mask, dtype=bool))
    if len(cols) == 0:
        return TermCalibrator()
    s = np.asarray(scores[:, cols], dtype=np.float64).ravel()
    y = np.asarray(labels[:, cols]).ravel()
    pos = np.flatnonzero(y > 0)
    neg = np.flatnonzero(y <= 0)
    if len(pos) == 0 or len(neg) == 0:
        return TermCalibrator()
    rng = np.random.default_rng(seed)
    if len(neg) > max_negatives:
        neg = rng.choice(neg, size=max_negatives, replace=False)
    take = np.concatenate([pos, neg])
    x = np.clip(s[take], 1e-6, 1 - 1e-6)
    x = np.log(x / (1 - x)).reshape(-1, 1)
    target = (y[take] > 0).astype(int)
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression(C=1e3, max_iter=300)
    lr.fit(x, target)
    a = float(np.clip(lr.coef_[0, 0], 0.05, 10.0))
    b = float(np.clip(lr.intercept_[0], -20.0, 20.0))
    return TermCalibrator(a, b, len(pos), len(neg))


def apply_calibration(scores: np.ndarray, calibrator: TermCalibrator, low_mask: np.ndarray) -> np.ndarray:
    """Calibrate only low-count columns; known-term scores are bit-for-bit preserved."""
    out = np.asarray(scores, dtype=np.float32).copy()
    cols = np.flatnonzero(np.asarray(low_mask, dtype=bool))
    if len(cols):
        out[:, cols] = calibrator.apply(out[:, cols]).astype(np.float32)
    return out


def calibration_positions(data: dict, seed: int) -> np.ndarray:
    """The same validation split used for early stopping, so calibration uses visible proteins only."""
    order = np.random.default_rng(seed).permutation(data["seeds_pos"])
    n_val = max(1, len(order) // 20)
    return order[:n_val]


def fit_validation_calibrator(
    model, model_ctx, data: dict, cfg: ZSConfig, seed: int = 0
) -> TermCalibrator:
    pos = calibration_positions(data, seed)
    scores = predict(model, model_ctx, data, pos)
    labels = data["y"][data["rows"][pos]].toarray()
    low = np.asarray(data["counts"]) < cfg.min_count
    return fit_calibrator(scores, labels, low, cfg.calibration_negatives, seed)


# ------------------------------------------------------------------------------------------ cross-fold calibration (v3)

XCAL_GROUPS = ("zero", "rare")
XCAL_MIN_POSITIVES = 20


def values_at(m: sp.spmatrix, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Values of a sparse matrix at (rows, cols), 0 where nothing is stored (vectorised lookup)."""
    m = m.tocsr().copy()
    m.sum_duplicates()
    m.sort_indices()
    coo = m.tocoo()
    width = np.int64(m.shape[1])
    keys = coo.row.astype(np.int64) * width + coo.col.astype(np.int64)
    q = np.asarray(rows, dtype=np.int64) * width + np.asarray(cols, dtype=np.int64)
    if len(keys) == 0:
        return np.zeros(len(q), dtype=np.float64)
    idx = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1)
    hit = keys[idx] == q
    return np.where(hit, coo.data[idx], 0.0).astype(np.float64)


def fit_logistic_1d(scores: np.ndarray, labels: np.ndarray, max_negatives: int = 2_000_000, seed: int = 0):
    """``sigmoid(a * logit(score) + b)`` fitted on stored cells; negatives are subsampled with weights, so the
    intercept still reflects the full negative count. Returns None with too few positives."""
    from sklearn.linear_model import LogisticRegression

    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels) > 0
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    if len(pos) < XCAL_MIN_POSITIVES or len(neg) == 0:
        return None
    w_neg = 1.0
    n_neg = len(neg)
    if len(neg) > max_negatives:
        w_neg = len(neg) / max_negatives
        neg = np.random.default_rng(seed).choice(neg, size=max_negatives, replace=False)
    take = np.concatenate([pos, neg])
    x = np.clip(s[take], 1e-6, 1 - 1e-6)
    x = np.log(x / (1 - x)).reshape(-1, 1)
    w = np.concatenate([np.ones(len(pos)), np.full(len(neg), w_neg)])
    lr = LogisticRegression(C=1.0, max_iter=500)
    lr.fit(x, y[take].astype(int), sample_weight=w)
    a = float(np.clip(lr.coef_[0, 0], 0.05, 10.0))
    b = float(np.clip(lr.intercept_[0], -30.0, 30.0))
    return TermCalibrator(a, b, int(len(pos)), int(n_neg))


def fit_xcal(cells: list[dict]) -> dict[str, TermCalibrator]:
    """One calibrator per group (zero-count, rare) from pooled tail cells; a group with too few positives uses the
    pooled fit, and with no usable fit at all the identity is returned (and logged)."""
    v = np.concatenate([c["v"] for c in cells]) if cells else np.zeros(0)
    g = np.concatenate([c["g"] for c in cells]) if cells else np.zeros(0, dtype=int)
    y = np.concatenate([c["y"] for c in cells]) if cells else np.zeros(0, dtype=bool)
    pooled = fit_logistic_1d(v, y) or TermCalibrator()
    out = {}
    for gi, name in enumerate(XCAL_GROUPS):
        sel = g == gi
        out[name] = fit_logistic_1d(v[sel], y[sel]) or pooled
    if pooled.positives == 0:
        log.warning("cross-fold calibration: too few tail positives, identity map")
    return out


def tail_groups(counts: np.ndarray, min_count: int) -> np.ndarray:
    """-1 known, 0 zero-count, 1 rare (1 .. min_count-1), aligned with ``counts``."""
    counts = np.asarray(counts)
    g = np.full(len(counts), -1, dtype=np.int64)
    g[counts == 0] = 0
    g[(counts > 0) & (counts < min_count)] = 1
    return g


def apply_xcal_dense(raw: np.ndarray, cal: np.ndarray, counts: np.ndarray, cals: dict, min_count: int) -> np.ndarray:
    """Known columns from ``cal`` (= raw), tail columns from the cross-fold calibrators applied to raw scores."""
    out = np.asarray(cal, dtype=np.float32).copy()
    g = tail_groups(counts, min_count)
    for gi, name in enumerate(XCAL_GROUPS):
        cols = np.flatnonzero(g == gi)
        if len(cols):
            out[:, cols] = cals[name].apply(np.asarray(raw)[:, cols]).astype(np.float32)
    return out


def _fold_tail_cells(ctx, f: int, asp: str, run_id: str, min_count: int) -> dict:
    meta = json.loads((run_dir(run_id) / f"fold{f}.json").read_text())
    raw = load_scores(f, asp, "raw", run_id)
    cm = meta["columns"][asp]
    counts = np.zeros(raw.shape[1], dtype=np.float64)
    counts[np.asarray(cm["term_cols"], dtype=np.int64)] = np.asarray(cm["counts"], dtype=np.float64)
    group = tail_groups(counts, min_count)
    coo = raw.tocoo()
    sel = group[coo.col] >= 0
    r, c, v = coo.row[sel], coo.col[sel], coo.data[sel]
    y = values_at(ctx.labels[asp][ctx.rows_of(f)], r, c) > 0
    return {"r": r, "c": c, "v": v, "g": group[c], "y": y, "group": group, "shape": raw.shape}


def crossfold_calibrate(k: int = 5, run_id: str = DEFAULT_RUN, min_count: int = 5) -> dict:
    """Calibrate the tail of fold f on the other folds' tail cells; write ``fold<f>_<asp>_xcal.npz`` and ``xcal.json``.

    Known-term columns are copied from the ``cal`` matrix (identical to raw there). Only stored top-k cells take part,
    which is what the protein-centric metric sees.
    """
    from cafa5stack.oof import load_ctx, topk_sparse_matrix

    ctx = load_ctx()
    root = run_dir(run_id)
    report: dict = {"min_count": min_count, "folds": {}, "all": {}}
    for asp in ASPECTS:
        cells = {f: _fold_tail_cells(ctx, f, asp, run_id, min_count) for f in range(k)}
        for f in range(k):
            cals = fit_xcal([cells[g] for g in range(k) if g != f])
            cf = cells[f]
            new_v = np.empty(len(cf["v"]), dtype=np.float32)
            for gi, name in enumerate(XCAL_GROUPS):
                sel = cf["g"] == gi
                new_v[sel] = cals[name].apply(cf["v"][sel]).astype(np.float32)
            cal = load_scores(f, asp, "cal", run_id)
            known = (cf["group"] < 0).astype(np.float32)
            known_part = sp.csr_matrix(cal.multiply(known[None, :]))
            known_part.eliminate_zeros()
            tail_part = sp.csr_matrix((new_v, (cf["r"], cf["c"])), shape=cf["shape"])
            sp.save_npz(root / f"fold{f}_{asp}_xcal.npz", topk_sparse_matrix((known_part + tail_part).tocsr()).tocsr())
            report["folds"].setdefault(str(f), {})[asp] = {
                name: {**cals[name].as_dict(), "fold_positives": int(cf["y"][cf["g"] == gi].sum())}
                for gi, name in enumerate(XCAL_GROUPS)
            }
            log.info(
                "xcal %s fold %d: zero a=%.3f b=%.3f, rare a=%.3f b=%.3f",
                asp, f, cals["zero"].a, cals["zero"].b, cals["rare"].a, cals["rare"].b,
            )
        allc = fit_xcal(list(cells.values()))
        report["all"][asp] = {name: allc[name].as_dict() for name in XCAL_GROUPS}
    (root / "xcal.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def load_xcal(run_id: str) -> dict:
    p = run_dir(run_id) / "xcal.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run 'zero_shot --evaluate --xcal --run-id {run_id}' on the OOF folds first")
    d = json.loads(p.read_text())["all"]
    return {asp: {g: TermCalibrator(**d[asp][g]) for g in XCAL_GROUPS} for asp in ASPECTS}


# ------------------------------------------------------------------------------------------ data preparation


def prepare(
    ctx,
    aspect: str,
    min_count: int = 5,
    text_source: str = "auto",
    train_mask: np.ndarray | None = None,
    prior_mode: str = "inherit",
    text_mode: str = "basic",
    text_model: str | None = None,
    weak_cfg: dict | None = None,
) -> dict:
    """Build model inputs for one aspect; ``train_mask`` controls all label-derived inputs.

    ``weak_cfg`` (v4, ``ZSConfig.weak_settings``) adds ``data["weak"]``: non-experimental annotations, which are inputs for
    every protein (training and evaluation alike) and never depend on ``train_mask``."""
    from cafa5.gnn import neighbour_shares
    from cafa5.mlp import taxon_ids
    from cafa5.net import shrink_normalise
    from cafa5.string_net import protein_taxa
    from cafa5stack.oof import load_graphs

    proteins = ctx.proteins
    train = proteins.is_train.to_numpy()
    visible = train if train_mask is None else (train & np.asarray(train_mask, dtype=bool))
    ptax = protein_taxa()
    comb, _, prof = load_graphs(ctx)
    adjs = [shrink_normalise(comb, 1.0), shrink_normalise(prof, 1.0)]
    x = np.load(__import__("cafa5").DATA / "processed" / "x_prott5.npy", mmap_mode="r")
    tax_all = taxon_ids(ptax.taxon.to_numpy(), train)
    inputs = build_inputs(
        ctx,
        aspect=aspect,
        min_count=min_count,
        text_source=text_source,
        train_mask=visible,
        prior_mode=prior_mode,
        text_mode=text_mode,
        text_model=text_model,
    )
    cols = inputs["cols"]
    go = inputs["go"]
    y_train = sp.diags(visible.astype(np.float32)) @ cols["y"]
    rows = np.arange(len(proteins))
    z = [neighbour_shares(a, y_train, rows) for a in adjs]
    seeds_global = np.flatnonzero(cols["ann"].any(axis=1) & visible)
    seeds_pos = np.searchsorted(rows, seeds_global)
    _, up, down = go_structure_up(go)
    term_cols = term_indices(ctx, go, cols["col_go"], aspect)
    data = {
        "x": x,
        "tax": tax_all,
        "n_taxa": int(tax_all.max()) + 1,
        "adjs": adjs,
        "y": cols["y"],
        "z": z,
        "rows": rows,
        "seeds_pos": seeds_pos,
        "ann": cols["ann"],
        "col_aspect": cols["col_aspect"],
        "col_go": cols["col_go"],
        "term_cols": term_cols,
        "vocab": cols["vocab"],
        "prior": inputs["prior"],
        "prior_unseen": inputs["prior_unseen"],
        "child_share": inputs["child_share"],
        "go": go,
        "go_desc": checked_closure(go).tocsc(),  # column a: a and its descendants (rows = terms, columns = ancestors)
        "go_up": up,
        "go_down": down,
        "features": inputs["features"],
        "counts": cols["counts"],
        "aspect": aspect,
    }
    if weak_cfg and weak_cfg.get("groups"):
        data["weak"] = weak_data(ctx, go, aspect, term_cols, adjs, rows, weak_cfg, cols["counts"], min_count)
    validate_data(data, len(ctx.terms[aspect]), len(proteins))
    return data


_WEAK_CACHE: dict = {}


def evidence_groups(aspect: str, groups: tuple[str, ...]) -> dict[str, sp.csr_matrix]:
    """Binary propagated non-experimental annotations per group (proteins x ``ctx.terms[aspect]``), cached per process."""
    key = (aspect, tuple(groups))
    if key not in _WEAK_CACHE:
        from cafa5stack.extensions import evidence

        evidence.check_manifest()
        mats = evidence.load(aspect)
        _WEAK_CACHE[key] = {g: weak.binary(mats[f"ev_group_{g}"]) for g in groups}
        del mats
    return _WEAK_CACHE[key]


def weak_data(ctx, go, aspect: str, term_cols: np.ndarray, adjs, rows: np.ndarray, weak_cfg: dict, counts, min_count: int):
    """The weak-label inputs of one aspect (see ``weak``): cell features per group, neighbour shares, annotation input
    entries (most specific weak terms of all three aspects, GO-id space) and the columns of the auxiliary loss."""
    from cafa5.gnn import neighbour_shares

    groups = tuple(weak_cfg["groups"])
    n = len(ctx.proteins)
    mats = evidence_groups(aspect, groups)
    for g, m in mats.items():
        if m.shape != (n, len(ctx.terms[aspect])):
            raise ValueError(f"evidence {aspect}/{g} has shape {m.shape}, expected ({n}, {len(ctx.terms[aspect])})")
    cells = [weak.to_scored(mats[g], term_cols) for g in groups]
    w_any = weak.any_of(cells)
    nbr = [neighbour_shares(a, w_any, rows).astype(np.float32) for a in adjs] if weak_cfg.get("nbr") else []
    entries = None
    if weak_cfg.get("input"):
        key = ("input", groups)  # the same for the three aspects of a run: built once per process
        if key not in _WEAK_CACHE:
            tot = None
            for asp in ASPECTS:
                m_asp = evidence_groups(asp, groups)
                g_space = weak.any_of([weak.go_space(m_asp[g], ctx.terms[asp], go, asp) for g in groups])
                tot = g_space if tot is None else tot + g_space
            _WEAK_CACHE[key] = weak.InputEntries(weak.most_specific(tot, go.closure()), go)
        entries = _WEAK_CACHE[key]
    aux_cols = weak.aux_eligible(w_any, weak_cfg.get("min_rows", 3)) if weak_cfg.get("aux", 0) > 0 else np.zeros(0, np.int64)
    cov = weak.coverage(w_any, counts, min_count)
    log.info(
        "weak labels %s (%s): %d cells, %d neighbour matrices, %s input entries, %d auxiliary columns; scored columns "
        "with a weak annotation: zero-count %d/%d, rare %d/%d, known %d/%d",
        aspect, ",".join(groups), w_any.nnz, len(nbr), "no" if entries is None else len(entries), len(aux_cols),
        *cov["zero"], *cov["rare"], *cov["known"],
    )
    return {"groups": groups, "cells": cells, "any": w_any, "nbr": nbr, "input": entries, "aux_cols": aux_cols}


def weak_extras(data: dict) -> list[sp.csr_matrix]:
    """The weak-label matrices added to the logit (cell features per group, then neighbour shares); [] without v4."""
    wk = data.get("weak")
    return [] if wk is None else [*wk["cells"], *wk["nbr"]]



def validate_data(data: dict, n_aspect_terms: int, n_proteins: int) -> None:
    """Fail early on the indexing mistakes that are expensive to hit inside a GPU job.

    Checks the three distinct index spaces: GO ids (``col_go``), scored aspect columns (``counts`` /
    ``prior``), and aspect label columns (``term_cols``).
    """
    n_scores = len(data["col_go"])
    if not (
        len(data["col_aspect"]) == len(data["counts"]) == len(data["prior"]) == len(data["term_cols"]) == n_scores
    ):
        raise ValueError("zero-shot scored columns are not aligned")
    if data["y"].shape != (n_proteins, n_scores):
        raise ValueError(f"y shape {data['y'].shape} != ({n_proteins}, {n_scores})")
    if data["features"].shape[0] != len(data["go"].ids):
        raise ValueError("term features are not aligned with GO ids")
    if len(data["x"]) != n_proteins or len(data["tax"]) != n_proteins:
        raise ValueError("protein features are not aligned with ctx.proteins")
    if any(a.shape != (n_proteins, n_proteins) for a in data["adjs"]):
        raise ValueError("adjacency shape does not match the protein index")
    if data["ann"].shape != (n_proteins, 3):
        raise ValueError(f"ann shape {data['ann'].shape} != ({n_proteins}, 3)")
    if any(z.shape != (n_proteins, n_scores) for z in data["z"]):
        raise ValueError("neighbour-share shape does not match scored columns")
    if not np.isfinite(data["prior"]).all():
        raise ValueError("non-finite term prior")
    wk = data.get("weak")
    if wk is not None:
        if any(m.shape != (n_proteins, n_scores) for m in weak_extras(data)):
            raise ValueError("weak-label features do not match the protein index and scored columns")
        if wk["input"] is not None and wk["input"].shape != (n_proteins, len(data["go"].ids)):
            raise ValueError("weak annotation input does not match the protein index and GO ids")
        if len(wk["aux_cols"]) and (wk["aux_cols"].min() < 0 or wk["aux_cols"].max() >= n_scores):
            raise ValueError("auxiliary columns outside the scored columns")
    if (data["col_go"] < 0).any() or (data["col_go"] >= len(data["go"].ids)).any():
        raise ValueError("col_go outside the GO index")
    if (data["vocab"] < 0).any() or (data["vocab"] >= n_scores).any():
        raise ValueError("vocab outside the scored columns")
    term_cols = np.asarray(data["term_cols"])
    if (term_cols < 0).any() or (term_cols >= n_aspect_terms).any():
        raise ValueError("term_cols outside the aspect term columns")
    if len(np.unique(term_cols)) != len(term_cols):
        raise ValueError("duplicate term_cols: a GO id was mapped twice for this aspect")
    log.info(
        "zero-shot preflight ok: %d proteins, %d scored %s columns, %d GO terms, %d vocabulary terms",
        n_proteins,
        n_scores,
        data["aspect"],
        len(data["go"].ids),
        len(data["vocab"]),
    )


def checked_closure(go) -> sp.csr_matrix:
    """``go.closure()`` with its orientation checked: row = term, columns = the term's ancestors (and itself)."""
    c = go.closure().tocsr()
    for i in range(len(go.ids)):
        parents = [p for p in go.parents[i] if p != i]
        if parents:
            if c[i, parents[0]] == 0:
                raise ValueError("go.closure() is not term x ancestor: the unseen simulation would pick ancestors")
            break
    return c


def go_structure_up(go):
    from cafa5.gnn_go import go_structure

    return go_structure(go)


def term_indices(ctx, go, col_go: np.ndarray, aspect: str) -> np.ndarray:
    """Map scored GO columns to local columns of ``ctx.labels[aspect]``; -1 if unknown."""
    local = {t: i for i, t in enumerate(ctx.terms[aspect])}
    out = np.full(len(col_go), -1, dtype=np.int64)
    for j, g in enumerate(col_go):
        out[j] = local.get(go.ids[int(g)], -1)
    return out


def prepare_cfg(ctx, aspect: str, cfg: ZSConfig, text_source: str, train_mask: np.ndarray | None) -> dict:
    return prepare(
        ctx,
        aspect,
        cfg.min_count,
        text_source,
        train_mask,
        prior_mode=cfg.prior_mode,
        text_mode=cfg.text_mode,
        text_model=cfg.text_model,
        weak_cfg=cfg.weak_settings(),
    )


def fit_seeds(data: dict, device, seeds, cfg: ZSConfig) -> tuple:
    """One model per seed on the SAME train/validation split (the first seed's), so the validation calibrator
    never sees proteins another seed trained on. A single seed is exactly ``fit(data, device, seed, cfg)``."""
    seeds = [int(x) for x in (seeds if isinstance(seeds, (list, tuple)) else [seeds])]
    models, histories, model_ctx = [], [], None
    for k, s_ in enumerate(seeds):
        model_ctx = None  # the previous seed's GPU copies of x and the graph go before the next fit makes its own
        free_gpu()
        m, model_ctx, h = fit(data, device, s_, cfg, split_seed=seeds[0])
        if k < len(seeds) - 1:
            park_model(m)  # only the model in use stays on the GPU (three BPO models do not fit in 24 GB)
        models.append(m)
        histories.append(h)
    return (models if len(models) > 1 else models[0]), model_ctx, histories


def train_aspect(
    ctx,
    aspect: str,
    seed: int,
    cfg: ZSConfig,
    device: str,
    text_source: str = "auto",
    train_mask: np.ndarray | None = None,
) -> tuple:
    data = prepare_cfg(ctx, aspect, cfg, text_source, train_mask)
    model, model_ctx, history = fit(data, device, seed, cfg)
    return model, model_ctx, data, history


def predict_aspect(ctx, models, model_ctx, data, positions: np.ndarray) -> np.ndarray:
    return predict(models, model_ctx, data, positions)


# ------------------------------------------------------------------------------------------ OOF / evaluation


def scores_in_aspect_order(scores, term_cols: np.ndarray):
    """Reorder score columns from ``col_go`` order to ``ctx.terms[aspect]`` order for wFmax/storage.

    The result is a CSR matrix, because the saved OOF matrices must be sparse.
    """
    term_cols = np.asarray(term_cols, dtype=np.int64)
    if (term_cols < 0).any():
        raise ValueError("scored columns include GO terms outside the aspect term list")
    if len(np.unique(term_cols)) != len(term_cols):
        raise ValueError("duplicate term_cols cannot be reordered into aspect columns")
    order = np.argsort(term_cols, kind="stable")
    expected = np.arange(len(term_cols))
    if not np.array_equal(term_cols[order], expected):
        raise ValueError("term_cols is not a permutation of the aspect term columns")
    if hasattr(scores, "tocsr"):
        return scores.tocsr()[:, order].tocsr()
    return sp.csr_matrix(np.asarray(scores)[:, order])


def ap_by_term(scores: np.ndarray, gt: sp.csr_matrix, term_cols: np.ndarray) -> pd.DataFrame:
    """Term-centric AP with the actual aspect-local column mapping, never ``range(width)``."""
    from sklearn.metrics import average_precision_score

    g = gt.tocsc()
    rows = []
    for j, t in enumerate(term_cols):
        if t < 0:
            continue
        pos = g.indices[g.indptr[t] : g.indptr[t + 1]]
        if len(pos) == 0:
            continue
        y = np.zeros(scores.shape[0], dtype=int)
        y[pos] = 1
        rows.append(
            {
                "score_col": int(j),
                "term_col": int(t),
                "n_pos": len(pos),
                "prevalence": len(pos) / scores.shape[0],
                "ap": float(average_precision_score(y, scores[:, j])),
            }
        )
    return pd.DataFrame(rows, columns=["score_col", "term_col", "n_pos", "prevalence", "ap"])


def save_fold(
    f: int,
    run_id: str,
    ctx,
    q: np.ndarray,
    aspect_data: dict,
    calibrators: dict,
    seed: int,
    cfg: ZSConfig,
) -> None:
    """Write sparse top-k scores and per-term AP; dense score matrices are not persisted."""
    from cafa5stack.oof import topk_sparse_matrix

    root = run_dir(run_id)
    root.mkdir(parents=True, exist_ok=True)
    ap_frames = []
    meta = {
        "seed": seed,
        "config": cfg.__dict__,
        "aspects": list(ASPECTS),
        "query_rows": q.tolist(),
        "calibrators": {asp: calibrators[asp].as_dict() for asp in ASPECTS},
        "columns": {},
    }
    for asp in ASPECTS:
        raw = aspect_data[asp]["raw"]
        cal = aspect_data[asp]["cal"]
        data = aspect_data[asp]["data"]
        raw_ordered = scores_in_aspect_order(raw, data["term_cols"])
        cal_ordered = scores_in_aspect_order(cal, data["term_cols"])
        sp.save_npz(root / f"fold{f}_{asp}_raw.npz", topk_sparse_matrix(raw_ordered).tocsr())
        sp.save_npz(root / f"fold{f}_{asp}_cal.npz", topk_sparse_matrix(cal_ordered).tocsr())
        gt = ctx.labels[asp][q].tocsr()
        raw_ap = ap_by_term(raw, gt, data["term_cols"])
        cal_ap = ap_by_term(cal, gt, data["term_cols"])
        merged = raw_ap.merge(
            cal_ap, on=["score_col", "term_col", "n_pos", "prevalence"], suffixes=("_raw", "_cal")
        )
        merged.insert(0, "aspect", asp)
        # counts are aligned with scored columns; term_col is the aspect-local GO column.
        merged["visible_count"] = data["counts"][merged["score_col"].to_numpy()].astype(int)
        merged["go_id"] = [ctx.terms[asp][t] for t in merged["term_col"]]
        # A GO id can occur in more than one scored column (alternative ids). Keep one deterministic
        # representative so the per-term AP table has one row per term.
        merged = merged.sort_values(["term_col", "score_col"], kind="stable").drop_duplicates("term_col")
        ap_frames.append(merged)
        meta["columns"][asp] = {
            "term_cols": data["term_cols"].tolist(),
            "counts": np.asarray(data["counts"]).tolist(),
        }
    pd.concat(ap_frames, ignore_index=True).to_csv(root / f"fold{f}_ap.tsv", sep="\t", index=False)
    (root / f"fold{f}.json").write_text(json.dumps(meta, indent=1) + "\n")


def load_ap(f: int, run_id: str = DEFAULT_RUN) -> pd.DataFrame:
    p = run_dir(run_id) / f"fold{f}_ap.tsv"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run zero_shot --fold {f} first")
    return pd.read_csv(p, sep="\t")


def load_scores(f: int, asp: str, variant: str, run_id: str = DEFAULT_RUN) -> sp.csr_matrix:
    p = run_dir(run_id) / f"fold{f}_{asp}_{variant}.npz"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run zero_shot --fold {f} first")
    return sp.load_npz(p).tocsr()


def oof_fold(
    f: int,
    seed=0,
    cfg: ZSConfig | None = None,
    device: str = "cuda",
    text_source: str = "auto",
    run_id: str = DEFAULT_RUN,
    explain_top: int = 0,
    explain_proteins: int = 3000,
) -> dict:
    """Train on other folds, score this fold, and write versioned raw/calibrated OOF outputs.

    ``seed`` may be a list of seeds (an ensemble on one train/validation split). ``explain_top`` > 0 (v4) also writes the
    logit parts of the top terms (and the positive zero- / rare-count terms) of ``explain_proteins`` held-out proteins."""
    from cafa5stack.oof import load_ctx

    cfg = cfg or ZSConfig()
    seeds = list(seed) if isinstance(seed, (list, tuple)) else [seed]
    ctx = load_ctx()
    q = ctx.rows_of(f)
    aspect_data, calibrators = {}, {}
    for asp in ASPECTS:
        data = prepare_cfg(ctx, asp, cfg, text_source, ctx.fold != f)
        model, model_ctx, history = fit_seeds(data, device, seeds, cfg)
        calibrator = fit_validation_calibrator(model, model_ctx, data, cfg, seeds[0])
        raw = predict(model, model_ctx, data, q)
        low = np.asarray(data["counts"]) < cfg.min_count
        cal = apply_calibration(raw, calibrator, low)
        if explain_top > 0:
            pick = np.sort(np.random.default_rng(f).choice(len(q), size=min(explain_proteins, len(q)), replace=False))
            tab, nn_tab = explain_predictions(model, model_ctx, data, q[pick], raw[pick], explain_top,
                                              data["y"][q[pick]].tocsr(), cfg.min_count)  # fmt: skip
            save_explain(f, run_id, ctx, asp, data, tab, nn_tab)
        data.pop("weak", None)  # v4: the weak-label matrices are not needed to save the fold
        aspect_data[asp] = {"data": data, "raw": raw, "cal": cal, "history": history}
        calibrators[asp] = calibrator
        del model, model_ctx  # this aspect's models and GPU copies go before the next aspect trains
        free_gpu()
        log.info(
            "zero-shot %s fold %d: %d proteins, %d columns, calibrator a=%.3f b=%.3f",
            asp,
            f,
            len(q),
            raw.shape[1],
            calibrator.a,
            calibrator.b,
        )
    save_fold(f, run_id, ctx, q, aspect_data, calibrators, seeds if len(seeds) > 1 else seeds[0], cfg)
    return aspect_data


# ------------------------------------------------------------------------------------------ final predictions


def final_name(run_id: str) -> str:
    """Name of the prediction folder under ``reports/cafa5stack_ext`` (usable with ``predict score --variants``)."""
    return f"zero_shot_{run_id}"


def save_final(run_id: str, acc: list[str], aspect_data: dict, calibrators: dict, seed: int, cfg: ZSConfig) -> None:
    """Write sparse top-k raw/calibrated scores for the evaluation proteins, aligned with ``final_rows.txt``."""
    from cafa5stack.oof import topk_sparse_matrix

    root = run_dir(run_id)
    root.mkdir(parents=True, exist_ok=True)
    (root / "final_rows.txt").write_text("\n".join(acc) + "\n")
    meta = {
        "seed": seed,
        "config": cfg.__dict__,
        "proteins": len(acc),
        "calibrators": {asp: calibrators[asp].as_dict() for asp in ASPECTS},
        "zero_count_terms": {},
    }
    for asp in ASPECTS:
        d = aspect_data[asp]
        term_cols = d["data"]["term_cols"]
        for variant in ("raw", "cal", "xcal"):
            if variant not in d:
                continue
            ordered = scores_in_aspect_order(d[variant], term_cols)
            sp.save_npz(root / f"final_{asp}_{variant}.npz", topk_sparse_matrix(ordered).tocsr())
        counts = np.asarray(d["data"]["counts"])
        meta["zero_count_terms"][asp] = int((counts == 0).sum())
    (root / "final.json").write_text(json.dumps(meta, indent=1) + "\n")


def check_final_config(run_id: str, cfg: ZSConfig, seed) -> None:
    """``--final`` must train the configuration of the run's out-of-fold folds: refuse if it differs from ``fold0.json``.

    A run without folds is not checked. The text source is not in the fold metadata; ``submit_day2.sh`` passes the folds'
    option string, so it is the same by construction."""
    p = run_dir(run_id) / "fold0.json"
    if not p.exists():
        return
    meta = json.loads(p.read_text())
    now = json.loads(json.dumps({"config": cfg.__dict__, "seed": seed}))
    # Folds written before a version added an option have no entry for it: they ran with its default.
    default = json.loads(json.dumps(ZSConfig().__dict__))
    diff = {
        k: (meta["config"].get(k, default.get(k)), v)
        for k, v in now["config"].items()
        if meta["config"].get(k, default.get(k)) != v
    }
    if meta.get("seed") != now["seed"]:
        diff["seed"] = (meta.get("seed"), now["seed"])
    if diff:
        raise SystemExit(f"zero_shot --final for run {run_id} differs from its folds ({p}); (folds, final): {diff}")


def final_predict(
    seed=0,
    cfg: ZSConfig | None = None,
    device: str = "cuda",
    text_source: str = "auto",
    run_id: str = DEFAULT_RUN,
    variant: str = "cal",
) -> Path:
    """Train on every labelled training protein and score the evaluation proteins.

    Reads no final ground truth. The evaluation proteins are not in ``is_train``, so their labels never
    enter the vocabulary, counts, prior, neighbour shares or calibration. ``variant`` selects the scores
    written to the prediction file: ``cal`` calibrates only rare/unseen columns, ``raw`` leaves them as is.
    """
    from cafa5 import EVAL
    from cafa5.data import PROCESSED
    from cafa5stack import metrics
    from cafa5stack.extensions import checks
    from cafa5stack.extensions.predict import target_rows
    from cafa5stack.oof import load_ctx
    from cafa5stack.stack import write_scores

    if variant not in ("raw", "cal", "xcal"):
        raise ValueError("variant must be raw, cal or xcal")
    cfg = cfg or ZSConfig()
    seeds = list(seed) if isinstance(seed, (list, tuple)) else [seed]
    check_final_config(run_id, cfg, seeds if len(seeds) > 1 else seeds[0])
    xcal = load_xcal(run_id) if variant == "xcal" else None
    ctx = load_ctx()
    acc, rows = target_rows(ctx)
    aspect_data, calibrators = {}, {}
    for asp in ASPECTS:
        data = prepare_cfg(ctx, asp, cfg, text_source, None)
        model, model_ctx, history = fit_seeds(data, device, seeds, cfg)
        calibrator = fit_validation_calibrator(model, model_ctx, data, cfg, seeds[0])
        raw = predict(model, model_ctx, data, rows)
        low = np.asarray(data["counts"]) < cfg.min_count
        cal = apply_calibration(raw, calibrator, low)
        data.pop("weak", None)  # v4: the weak-label matrices are not needed to save the scores
        aspect_data[asp] = {"data": data, "raw": raw, "cal": cal, "history": history}
        if xcal is not None:
            aspect_data[asp]["xcal"] = apply_xcal_dense(raw, cal, np.asarray(data["counts"]), xcal[asp], cfg.min_count)
        calibrators[asp] = calibrator
        del model, model_ctx
        free_gpu()
        log.info(
            "zero-shot final %s: %d proteins, %d columns, %d zero-count, calibrator a=%.3f b=%.3f",
            asp, len(rows), raw.shape[1], int((np.asarray(data["counts"]) == 0).sum()), calibrator.a, calibrator.b,
        )
    save_final(run_id, acc, aspect_data, calibrators, seeds if len(seeds) > 1 else seeds[0], cfg)
    terms = {asp: pd.read_csv(PROCESSED / f"terms_{asp}.tsv", header=None)[0].tolist() for asp in ASPECTS}
    per = {
        asp: sp.load_npz(run_dir(run_id) / f"final_{asp}_{variant}.npz").tocsr() for asp in ASPECTS
    }
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    out = REPORTS / final_name(run_id)
    out.mkdir(parents=True, exist_ok=True)
    write_scores(out / "predictions.tsv", acc, per, terms, ontos)
    if checks.report(checks.check_predictions(out / "predictions.tsv")):
        raise SystemExit(f"{final_name(run_id)}: prediction file failed checks")
    log.info("zero-shot final predictions: %s", out / "predictions.tsv")
    return out / "predictions.tsv"


def rarity_group(counts: np.ndarray, min_count: int) -> np.ndarray:
    counts = np.asarray(counts)
    return np.where(counts == 0, "zero", np.where(counts < min_count, "rare", "known"))


def summarize_ap(ap: pd.DataFrame, min_count: int = 5) -> pd.DataFrame:
    """Mean AP by aspect and training-count bucket, including a dedicated zero-count row."""
    rows = []
    for asp, group in ap.groupby("aspect"):
        group = group.copy()
        group["rarity"] = rarity_group(group["visible_count"].to_numpy(), min_count)
        for rarity in ("zero", "rare", "known"):
            g = group[group["rarity"] == rarity]
            if g.empty:
                continue
            rows.append(
                {
                    "aspect": asp,
                    "group": rarity,
                    "terms": len(g),
                    "ap_raw": float(g["ap_raw"].mean()),
                    "ap_cal": float(g["ap_cal"].mean()),
                    "ap_delta": float((g["ap_cal"] - g["ap_raw"]).mean()),
                    "prevalence": float(g["prevalence"].mean()),
                }
            )
    return pd.DataFrame(rows)


def evaluate(
    k: int = 5,
    run_id: str = DEFAULT_RUN,
    out_dir=None,
    boot: int = 500,
    seed: int = 0,
    min_count: int = 5,
    xcal: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Zero-shot AP by rarity and final OOF wFmax for raw vs calibrated scores.

    ``xcal=True`` first runs the cross-fold tail calibration, and the wFmax tables gain the ``xcal`` rows."""
    if xcal:
        crossfold_calibrate(k, run_id, min_count)
    root = report_dir(run_id, out_dir)
    root.mkdir(parents=True, exist_ok=True)
    ap_frames, summary_frames = [], []
    for f in range(k):
        ap = load_ap(f, run_id)
        ap.to_csv(root / f"fold{f}_ap_by_term.tsv", sep="\t", index=False)
        summary = summarize_ap(ap, min_count)
        summary.insert(0, "fold", f)
        summary.to_csv(root / f"fold{f}_zero_shot_metrics.tsv", sep="\t", index=False)
        ap_frames.append(ap)
        summary_frames.append(summary)
    ap_all = pd.concat(ap_frames, ignore_index=True)
    summary_all = pd.concat(summary_frames, ignore_index=True)
    # Keep the old filename shape but version it in a run-specific folder.
    count_rows = []
    for asp, group in ap_all.groupby("aspect"):
        for lo, hi in COUNT_BINS:
            g = group[(group["visible_count"] >= lo) & (group["visible_count"] <= hi)]
            if g.empty:
                continue
            count_rows.append(
                {
                    "aspect": asp,
                    "bin": f"{lo}-{hi}",
                    "terms": len(g),
                    "AP_raw": float(g["ap_raw"].mean()),
                    "AP_cal": float(g["ap_cal"].mean()),
                    "prevalence": float(g["prevalence"].mean()),
                }
            )
    pd.DataFrame(count_rows).to_csv(root / "zero_shot_ap_by_count.tsv", sep="\t", index=False)
    summary_all.to_csv(root / "zero_shot_summary.tsv", sep="\t", index=False)
    wf, paired = evaluate_wfmax(k, run_id, root, boot, seed)
    zero_shot_story(k, run_id, root, min_count)
    zero_shot_story(k, run_id, root, min_count, min_pos=1, name="zero_shot_story_all.tsv")
    explain_summary(k, run_id, root, min_count)
    return summary_all, wf


def parent_columns(go, terms: list[str]) -> list[list[int]]:
    """For each aspect-local term column, the aspect-local columns of its direct parents (is_a / part_of)."""
    local = {t: i for i, t in enumerate(terms)}
    out = []
    for t in terms:
        gi = go.index.get(go.primary(t) or t, -1) if hasattr(go, "primary") else go.index.get(t, -1)
        if gi < 0:
            out.append([])
            continue
        out.append([local[go.ids[p]] for p in go.parents[gi] if p != gi and go.ids[p] in local])
    return out


def parent_baseline_scores(m: sp.csc_matrix, parents: list[int], n: int) -> np.ndarray | None:
    """Best score among the parents' columns of ``m`` (the 'parent is predicted' baseline)."""
    if not parents:
        return None
    s = np.zeros(n)
    for p in parents:
        col = np.zeros(n)
        col[m.indices[m.indptr[p] : m.indptr[p + 1]]] = m.data[m.indptr[p] : m.indptr[p + 1]]
        s = np.maximum(s, col)
    return s


def _boot_mean_ci(x: np.ndarray, boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(boot, len(x)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def zero_shot_story(
    k: int = 5,
    run_id: str = DEFAULT_RUN,
    out_dir=None,
    min_count: int = 5,
    min_pos: int = 3,
    name: str = "zero_shot_story.tsv",
) -> pd.DataFrame:
    """Chance-normalised AP of unseen/rare/known terms, against the frozen GNN and a parent-score baseline.

    ``lift`` is AP divided by the term's prevalence (random AP). Only terms with at least ``min_pos`` held-out
    positives are kept, because AP of a term with 1-2 positives is mostly noise. The frozen GNN has no trained
    column for a zero-count term, so its AP there shows what the baseline achieves without zero-shot machinery.
    The **parent baseline** (rare/unseen terms only) ranks proteins by the frozen GNN's best score among the term's
    direct parents: if the link predictor does not beat it, its zero-shot lift is the hierarchy, not the term text.
    The per-term rows are written next to the summary (``*_terms.tsv``) for ``zs_profile``.
    """
    from sklearn.metrics import average_precision_score

    from cafa5 import EVAL
    from cafa5.ontology import GoGraph
    from cafa5stack.oof import OOF as FROZEN_OOF
    from cafa5stack.oof import load_ctx

    root = Path(out_dir) if out_dir is not None else report_dir(run_id)
    ctx = load_ctx()
    go = GoGraph(EVAL / "go-basic.obo")
    parents = {asp: parent_columns(go, list(ctx.terms[asp])) for asp in ASPECTS}
    rows = []
    for f in range(k):
        ap = load_ap(f, run_id)
        ap = ap[ap["n_pos"] >= min_pos].copy()
        ap["group"] = rarity_group(ap["visible_count"].to_numpy(), min_count)
        q = ctx.rows_of(f)
        for asp in ASPECTS:
            p = FROZEN_OOF / "gnn" / f"fold{f}_{asp}.npz"
            sub = ap[ap["aspect"] == asp]
            base = np.full(len(sub), np.nan)
            par = np.full(len(sub), np.nan)
            if p.exists() and len(sub):
                m = sp.load_npz(p).tocsc()
                gt = ctx.labels[asp][q].tocsc()
                groups = sub["group"].to_numpy()
                for i, t in enumerate(sub["term_col"].to_numpy()):
                    y = np.zeros(len(q), dtype=int)
                    y[gt.indices[gt.indptr[t] : gt.indptr[t + 1]]] = 1
                    s = np.zeros(len(q))
                    s[m.indices[m.indptr[t] : m.indptr[t + 1]]] = m.data[m.indptr[t] : m.indptr[t + 1]]
                    base[i] = average_precision_score(y, s)
                    if groups[i] != "known":
                        ps = parent_baseline_scores(m, parents[asp][t], len(q))
                        if ps is not None:
                            par[i] = average_precision_score(y, ps)
            sub = sub.assign(ap_frozen_gnn=base, ap_parent_gnn=par, fold=f)
            rows.append(sub)
    t = pd.concat(rows, ignore_index=True)
    t["lift"] = t["ap_cal"] / t["prevalence"]
    t["beats_parent"] = np.where(
        t["ap_parent_gnn"].notna(), (t["ap_cal"] > t["ap_parent_gnn"]).astype(float), np.nan
    )
    t["diff_vs_parent"] = t["ap_cal"] - t["ap_parent_gnn"]
    out = (
        t.groupby(["aspect", "group"])
        .agg(
            term_folds=("go_id", "size"),
            mean_n_pos=("n_pos", "mean"),
            prevalence=("prevalence", "mean"),
            ap_zero_shot=("ap_cal", "mean"),
            ap_frozen_gnn=("ap_frozen_gnn", "mean"),
            median_lift=("lift", "median"),
            frac_above_chance=("lift", lambda v: float((v > 1).mean())),
            ap_parent_gnn=("ap_parent_gnn", "mean"),
            frac_beats_parent=("beats_parent", "mean"),
            diff_vs_parent=("diff_vs_parent", "mean"),
        )
        .reset_index()
    )
    ci = [
        _boot_mean_ci(t.loc[(t["aspect"] == a) & (t["group"] == g), "diff_vs_parent"].to_numpy())
        for a, g in zip(out["aspect"], out["group"], strict=True)
    ]
    out["diff_vs_parent_lo"] = [c[0] for c in ci]
    out["diff_vs_parent_hi"] = [c[1] for c in ci]
    root.mkdir(parents=True, exist_ok=True)
    out.to_csv(root / name, sep="\t", index=False)
    # per-term rows of the tail only (known terms have no parent baseline), so the file stays small enough for git
    t[t["group"] != "known"].to_csv(root / name.replace(".tsv", "_terms.tsv"), sep="\t", index=False)
    return out


def evaluate_wfmax(
    k: int = 5,
    run_id: str = DEFAULT_RUN,
    out_dir=None,
    boot: int = 500,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """OOF wFmax for raw/calibrated zero-shot scores, with the frozen GNN as optional reference."""
    from cafa5 import EVAL
    from cafa5stack import metrics
    from cafa5stack.oof import OOF as FROZEN_OOF
    from cafa5stack.oof import load_ctx
    from cafa5stack.run import concat_counts

    root = Path(out_dir) if out_dir is not None else report_dir(run_id)
    root.mkdir(parents=True, exist_ok=True)
    ctx = load_ctx()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    rows, paired_rows = [], []
    has_xcal = all((run_dir(run_id) / f"fold{f}_{a}_xcal.npz").exists() for f in range(k) for a in ASPECTS)
    variants = ("raw", "cal", "xcal") if has_xcal else ("raw", "cal")
    for asp in ASPECTS:
        parts: dict[str, list] = {v: [] for v in variants}
        optional = {}
        for comp in ("gnn", "gnn_go"):
            if all((FROZEN_OOF / comp / f"fold{f}_{asp}.npz").exists() for f in range(k)):
                optional[comp] = []
        for f in range(k):
            q = ctx.rows_of(f)
            acc = ctx.proteins.accession.to_numpy()[q]
            coo = ctx.labels[asp][q].tocoo()
            terms = np.asarray(ctx.terms[asp])
            pairs = pd.DataFrame({"p": acc[coo.row], "t": terms[coo.col]})
            cell = metrics.make_cell(asp, ontos[asp], pairs, None)
            pos = {a: i for i, a in enumerate(acc)}
            order = [pos[p] for p in cell.proteins]
            for variant in variants:
                m = load_scores(f, asp, variant, run_id)
                parts[variant].append(
                    metrics.counts_from_matrix(cell, metrics.scores_matrix(cell, m[order], ctx.terms[asp]))
                )
            for comp in optional:
                m = sp.load_npz(FROZEN_OOF / comp / f"fold{f}_{asp}.npz").tocsr()
                optional[comp].append(
                    metrics.counts_from_matrix(cell, metrics.scores_matrix(cell, m[order], ctx.terms[asp]))
                )
        all_parts = {**parts, **{k2: v for k2, v in optional.items()}}
        cn = {name: concat_counts(c) for name, c in all_parts.items()}
        w = metrics.bootstrap_weights(len(cn["raw"].proteins), boot, seed)
        for name, c in cn.items():
            lo, hi = metrics.interval(metrics.bootstrap(c, w))
            rows.append(
                {
                    "aspect": asp,
                    "model": name,
                    "wFmax": metrics.wfmax(c),
                    "lo": lo,
                    "hi": hi,
                    "proteins": len(c.proteins),
                }
            )
        paired_rows.append({"aspect": asp, "contrast": "cal_minus_raw", **metrics.paired(cn["cal"], cn["raw"], w)})
        for comp in optional:
            paired_rows.append(
                {"aspect": asp, "contrast": f"cal_minus_{comp}", **metrics.paired(cn["cal"], cn[comp], w)}
            )
        if has_xcal:
            for other in ("raw", "cal", *optional):
                paired_rows.append(
                    {"aspect": asp, "contrast": f"xcal_minus_{other}", **metrics.paired(cn["xcal"], cn[other], w)}
                )
    wf = pd.DataFrame(rows)
    paired = pd.DataFrame(paired_rows)
    wf.to_csv(root / "zero_shot_wfmax.tsv", sep="\t", index=False)
    paired.to_csv(root / "zero_shot_wfmax_paired.tsv", sep="\t", index=False)
    return wf, paired


# ------------------------------------------------------------------------------------------ explanation (v4)

RELATION_NAMES = ("string", "shared_partners")  # order of data["adjs"] (prepare)


def part_names(data: dict) -> list[str]:
    """Names of the additive logit parts: protein-term match, term bias, prior, neighbour labels, weak-label features."""
    rel = list(RELATION_NAMES[: len(data["adjs"])])
    names = ["embed", "term_bias", "prior", *[f"nbr_{r}" for r in rel]]
    wk = data.get("weak")
    if wk is not None:
        names += [f"weak_{g}" for g in wk["groups"]] + [f"weak_nbr_{r}" for r in rel[: len(wk["nbr"])]]
    return names


def select_pairs(raw: np.ndarray, top: int, gt: sp.csr_matrix | None, low: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rows, cols, in_top): each row's ``top`` best columns, plus (with ``gt``) its positive low-count columns."""
    k = min(top, raw.shape[1])
    best = np.argpartition(-raw, k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(raw.shape[0]), k)
    cols = best.ravel()
    width = np.int64(raw.shape[1])
    keys = rows.astype(np.int64) * width + cols
    top_keys = np.unique(keys)
    if gt is not None:
        coo = gt.tocoo()
        keep = np.asarray(low)[coo.col] & (coo.data > 0)
        keys = np.union1d(top_keys, coo.row[keep].astype(np.int64) * width + coo.col[keep])
    else:
        keys = top_keys
    return (keys // width).astype(np.int64), (keys % width).astype(np.int64), np.isin(keys, top_keys)


def explain_predictions(models, model_ctx, data: dict, positions: np.ndarray, raw: np.ndarray, top: int,
                        gt: sp.csr_matrix | None = None, min_count: int = 5, chunk: int = 16384):  # fmt: skip
    """Exact additive logit parts of each protein's ``top`` best terms and (with ``gt``, its labels in scored-column order)
    of its positive zero- and rare-count terms; parts averaged over the seed models.

    logit = embed (max-like log-sum-exp over the four protein facets of facet . term vector) + term bias + prior
    + neighbour-label shares x weight + weak-label features x weight. ``embed_no_id`` is the match with the learned term
    identities removed (the term text and GO position only). Returns (pairs table, nearest trained terms table)."""
    import torch

    models = models if isinstance(models, (list, tuple)) else [models]
    x, tax, adjs, device = model_ctx
    use = [True] * len(adjs)
    counts = np.asarray(data["counts"])
    rows, cols, in_top = select_pairs(raw, top, gt, counts < min_count)
    prot = np.asarray(positions)[rows]
    names = part_names(data)
    parts = np.zeros((len(rows), len(names)))
    no_id = np.zeros(len(rows))
    facet_votes = np.zeros((len(rows), 4))
    col_aspect = np.asarray(data["col_aspect"])
    zvals = [values_at(z, data["rows"][prot], cols) for z in data["z"]]
    evals = [values_at(e, data["rows"][prot], cols) for e in weak_extras(data)]
    wk = data.get("weak")
    wi = WeakInput(wk["input"], device) if wk is not None and wk["input"] is not None else None
    in_vocab = in_vocab_vector(data, device)
    col_go = torch.from_numpy(data["col_go"]).to(device)
    nn_tab = None
    with torch.no_grad():
        for mi, m in enumerate(models):
            moved = unpark_model(m, device)
            m.eval()
            H_all = m.terms(in_vocab)
            h = m.graph(x, tax, adjs, use, wi.summary(H_all) if wi is not None else None)
            H = H_all[col_go]
            H0 = m.terms(in_vocab, mask_ids=True)[col_go]
            tb = m.t_bias(H).squeeze(-1).cpu().numpy()
            gamma = m.gamma.detach().cpu().numpy()
            beta = m.beta.detach().cpu().numpy() if getattr(m, "n_extra", 0) else None
            for i in range(0, len(rows), chunk):
                sl = slice(i, i + chunk)
                pr = torch.from_numpy(data["rows"][prot[sl]]).to(device)
                ct = torch.from_numpy(cols[sl]).to(device)
                f = m.facets(h[pr]).view(len(ct), m.K, m.d_term)
                d1 = torch.einsum("pkd,pd->pk", f, H[ct]) / m.d_term**0.5
                d0 = torch.einsum("pkd,pd->pk", f, H0[ct]) / m.d_term**0.5
                parts[sl, 0] += torch.logsumexp(d1, dim=1).cpu().numpy() / len(models)
                no_id[sl] += torch.logsumexp(d0, dim=1).cpu().numpy() / len(models)
                facet_votes[np.arange(i, i + len(ct)), d1.argmax(dim=1).cpu().numpy()] += 1
            parts[:, 1] += tb[cols] / len(models)
            parts[:, 2] += np.asarray(data["prior"])[cols] / len(models)
            for r, zv in enumerate(zvals):
                parts[:, 3 + r] += zv * gamma[r, col_aspect[cols]] / len(models)
            for k, ev in enumerate(evals):
                parts[:, 3 + len(zvals) + k] += ev * beta[k, col_aspect[cols]] / len(models)
            if mi == 0:
                nn_tab = nearest_trained(H.cpu().numpy(), data, np.unique(cols[counts[cols] < min_count]))
            del h, H, H0, H_all
            if moved:
                park_model(m)
    tab = pd.DataFrame(parts, columns=names)
    tab.insert(0, "row", prot)
    tab.insert(1, "score_col", cols)
    tab["embed_no_id"] = no_id
    tab["logit"] = parts.sum(axis=1)
    tab["score"] = raw[rows, cols]
    tab["facet"] = facet_votes.argmax(axis=1)
    tab["in_top"] = in_top
    tab["visible_count"] = counts[cols].astype(int)
    if gt is not None:
        tab["label"] = (values_at(gt, rows, cols) > 0).astype(int)
    if len(models) == 1 and len(tab):  # one model: the parts must give its score back exactly
        gap = float(np.max(np.abs(1 / (1 + np.exp(-tab["logit"].to_numpy())) - tab["score"].to_numpy())))
        log.info("  explained %d pairs; largest gap between sigmoid(sum of parts) and the score: %.2e", len(tab), gap)
    return tab, nn_tab


def nearest_trained(H: np.ndarray, data: dict, cols: np.ndarray, k: int = 3) -> pd.DataFrame:
    """For each scored column in ``cols``: the ``k`` trained (vocabulary) terms with the most similar term vector."""
    vocab = np.asarray(data["vocab"])
    if not len(cols) or not len(vocab):
        return pd.DataFrame(columns=["score_col"])
    hn = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-9)
    sim = hn[cols] @ hn[vocab].T
    sim[np.asarray(cols)[:, None] == vocab[None, :]] = -np.inf
    k = min(k, len(vocab))
    best = np.argsort(-sim, axis=1)[:, :k]
    out = {"score_col": cols}
    for j in range(k):
        out[f"nn{j + 1}_col"] = vocab[best[:, j]]
        out[f"nn{j + 1}_sim"] = sim[np.arange(len(cols)), best[:, j]]
    return pd.DataFrame(out)


def save_explain(f: int, run_id: str, ctx, asp: str, data: dict, tab: pd.DataFrame, nn_tab: pd.DataFrame | None) -> None:
    """``fold<f>_explain_<asp>.tsv.gz`` (logit parts per protein-term pair) and ``fold<f>_explain_nn_<asp>.tsv``."""
    root = run_dir(run_id)
    root.mkdir(parents=True, exist_ok=True)
    go = data["go"]
    tab = tab.copy()
    tab.insert(0, "protein", ctx.proteins.accession.to_numpy()[tab["row"].to_numpy()])
    tab.insert(1, "go_id", [go.ids[int(g)] for g in np.asarray(data["col_go"])[tab["score_col"].to_numpy()]])
    tab.drop(columns=["row"]).to_csv(root / f"fold{f}_explain_{asp}.tsv.gz", sep="\t", index=False, float_format="%.5g")
    if nn_tab is not None and len(nn_tab):
        nn = nn_tab.copy()
        cg = np.asarray(data["col_go"])
        for c in [c for c in nn.columns if c.endswith("_col")]:
            nn[c.replace("_col", "")] = [go.ids[int(g)] for g in cg[nn[c].to_numpy()]]
        nn.insert(0, "go_id", [go.ids[int(g)] for g in cg[nn["score_col"].to_numpy()]])
        keep = ["go_id"] + [c for c in nn.columns if c.startswith("nn") and not c.endswith("_col")]
        nn[keep].to_csv(root / f"fold{f}_explain_nn_{asp}.tsv", sep="\t", index=False, float_format="%.4f")


def explain_summary(k: int, run_id: str, root: Path, min_count: int = 5) -> pd.DataFrame | None:
    """Mean logit part by aspect, rarity and label over the explained pairs of every fold (``EXPLAIN.md``); None when no
    fold was explained."""
    frames = []
    for f in range(k):
        for asp in ASPECTS:
            p = run_dir(run_id) / f"fold{f}_explain_{asp}.tsv.gz"
            if p.exists():
                frames.append(pd.read_csv(p, sep="\t").assign(aspect=asp, fold=f))
    if not frames:
        return None
    d = pd.concat(frames, ignore_index=True)
    d["rarity"] = rarity_group(d["visible_count"].to_numpy(), min_count)
    meta = {"protein", "go_id", "score_col", "embed_no_id", "logit", "score", "facet", "in_top", "visible_count", "label",
            "aspect", "fold", "rarity"}  # fmt: skip
    parts = [c for c in d.columns if c not in meta]
    label = d["label"] if "label" in d else pd.Series(-1, index=d.index)
    rows = []
    for (asp, rar, lab), g in d.assign(label=label).groupby(["aspect", "rarity", "label"]):
        lead = g[parts].idxmax(axis=1).value_counts(normalize=True)
        r = {"aspect": asp, "rarity": rar, "label": int(lab), "pairs": len(g), "in_top": float(g["in_top"].mean()),
             "score": float(g["score"].mean()), "logit": float(g["logit"].mean()), "embed_no_id": float(g["embed_no_id"].mean())}  # fmt: skip
        for c in parts:
            r[c] = float(g[c].mean())
            r[f"lead_{c}"] = float(lead.get(c, 0.0))
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_csv(root / "explain_parts.tsv", sep="\t", index=False, float_format="%.4f")
    if "label" in d:  # worked examples for the paper: the best-scored correct terms without training proteins
        ex = d[(d["label"] == 1) & (d["rarity"] == "zero")].sort_values("score", ascending=False).groupby("aspect").head(5)
        nn_frames = []
        for f in range(k):
            for asp in ASPECTS:
                p_nn = run_dir(run_id) / f"fold{f}_explain_nn_{asp}.tsv"
                if p_nn.exists():
                    nn_frames.append(pd.read_csv(p_nn, sep="\t").assign(aspect=asp, fold=f))
        if nn_frames and len(ex):
            ex = ex.merge(pd.concat(nn_frames).drop_duplicates(["aspect", "fold", "go_id"]), on=["aspect", "fold", "go_id"], how="left")
        ex.to_csv(root / "explain_examples.tsv", sep="\t", index=False, float_format="%.4f")
    lines = [f"# Zero-shot {run_id}: what the logit is made of (out of fold)", "",
             "Explained pairs: each held-out protein's top terms and its positive zero- / rare-count terms. Parts are "
             "additive (they sum to the logit); lead = share of pairs where the part is the largest. label 1 = the "
             "held-out protein has the term.", "",
             "| aspect | rarity | label | pairs | score | " + " | ".join(parts) + " | " +
             " | ".join(f"lead {c}" for c in parts) + " |", "|---" * (5 + 2 * len(parts)) + "|"]  # fmt: skip
    for r in tab.itertuples(index=False):
        rr = r._asdict()
        lines.append(f"| {rr['aspect']} | {rr['rarity']} | {rr['label']} | {rr['pairs']} | {rr['score']:.3f} | "
                     + " | ".join(f"{rr[c]:+.2f}" for c in parts) + " | "
                     + " | ".join(f"{rr[f'lead_{c}']:.2f}" for c in parts) + " |")  # fmt: skip
    (root / "EXPLAIN.md").write_text("\n".join(lines) + "\n")
    return tab


# ------------------------------------------------------------------------------------------ run comparison (v4)


def paired_terms(frames: list[pd.DataFrame], run_a: str, run_b: str) -> pd.DataFrame:
    """The fold AP tables of two runs, merged per fold, aspect and term; refuses runs scored on different folds or terms."""
    out = []
    for f, (a, b) in enumerate(frames):
        m = a.merge(b, on=["aspect", "term_col"], suffixes=("_a", "_b"), validate="one_to_one")
        if len(m) != len(a) or len(m) != len(b):
            raise ValueError(f"fold {f}: {run_a} and {run_b} have AP for different terms (different folds or options?)")
        if not ((m["n_pos_a"] == m["n_pos_b"]).all() and (m["visible_count_a"] == m["visible_count_b"]).all()):
            raise ValueError(f"fold {f}: {run_a} and {run_b} differ in held-out positives or training counts")
        out.append(m.assign(fold=f))
    return pd.concat(out, ignore_index=True)


def compare_ap(d: pd.DataFrame, run_a: str, run_b: str, min_count: int = 5, boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Mean term AP of run_b minus run_a by aspect, rarity and variant; 95% interval from resampling GO terms (a term's
    folds stay together); ``better`` = share of term-folds where run_b is higher."""
    rng = np.random.default_rng(seed)
    d = d.assign(rarity=rarity_group(d["visible_count_a"].to_numpy(), min_count))
    rows = []
    for asp, g0 in d.groupby("aspect"):
        for rarity in ("zero", "rare", "known", "all"):
            g = g0 if rarity == "all" else g0[g0["rarity"] == rarity]
            if g.empty:
                continue
            for v in ("raw", "cal"):
                diff = (g[f"ap_{v}_b"] - g[f"ap_{v}_a"]).to_numpy()
                per = pd.DataFrame({"t": g["term_col"].to_numpy(), "d": diff}).groupby("t")["d"].agg(["sum", "count"])
                s_, c_ = per["sum"].to_numpy(), per["count"].to_numpy()
                lo = hi = np.nan
                if len(per) >= 3:
                    idx = rng.integers(0, len(per), size=(boot, len(per)))
                    r = s_[idx].sum(axis=1) / c_[idx].sum(axis=1)
                    lo, hi = float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))
                rows.append({
                    "aspect": asp, "rarity": rarity, "variant": v, "terms": len(per), "term_folds": len(g),
                    f"ap_{run_a}": float(g[f"ap_{v}_a"].mean()), f"ap_{run_b}": float(g[f"ap_{v}_b"].mean()),
                    "delta": float(diff.mean()), "lo": lo, "hi": hi, "better": float((diff > 0).mean()),
                })  # fmt: skip
    return pd.DataFrame(rows)


def compare_wfmax(run_a: str, run_b: str, k: int = 5, boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """OOF wFmax of both runs for every score variant both have, and run_b minus run_a paired over proteins."""
    from cafa5 import EVAL
    from cafa5stack import metrics
    from cafa5stack.oof import load_ctx
    from cafa5stack.run import concat_counts

    def has(r, v):
        return all((run_dir(r) / f"fold{f}_{a}_{v}.npz").exists() for f in range(k) for a in ASPECTS)

    variants = [v for v in ("raw", "cal", "xcal") if has(run_a, v) and has(run_b, v)]
    if not variants:
        raise FileNotFoundError(f"no score variant saved for all folds of both {run_a} and {run_b}")
    ctx = load_ctx()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    rows = []
    for asp in ASPECTS:
        parts = {(r, v): [] for r in (run_a, run_b) for v in variants}
        for f in range(k):
            q = ctx.rows_of(f)
            acc = ctx.proteins.accession.to_numpy()[q]
            coo = ctx.labels[asp][q].tocoo()
            terms = np.asarray(ctx.terms[asp])
            cell = metrics.make_cell(asp, ontos[asp], pd.DataFrame({"p": acc[coo.row], "t": terms[coo.col]}), None)
            pos = {a: i for i, a in enumerate(acc)}
            order = [pos[p] for p in cell.proteins]
            for (r, v), lst in parts.items():
                m = load_scores(f, asp, v, r)
                lst.append(metrics.counts_from_matrix(cell, metrics.scores_matrix(cell, m[order], ctx.terms[asp])))
        cn = {key: concat_counts(c) for key, c in parts.items()}
        w = metrics.bootstrap_weights(len(cn[(run_a, variants[0])].proteins), boot, seed)
        for v in variants:
            rows.append({
                "aspect": asp, "variant": v, f"wFmax_{run_a}": metrics.wfmax(cn[(run_a, v)]),
                f"wFmax_{run_b}": metrics.wfmax(cn[(run_b, v)]), **metrics.paired(cn[(run_b, v)], cn[(run_a, v)], w),
            })  # fmt: skip
    return pd.DataFrame(rows)


def compare(run_a: str, run_b: str, k: int = 5, min_count: int = 5, boot: int = 500, seed: int = 0, out_dir=None):
    """run_b against run_a on the same folds: ``compare_<run_a>_ap.tsv`` and ``compare_<run_a>_wfmax.tsv`` in run_b's
    report folder. Reads only the out-of-fold outputs of the two runs (no final ground truth)."""
    frames = [(load_ap(f, run_a), load_ap(f, run_b)) for f in range(k)]
    ap_tab = compare_ap(paired_terms(frames, run_a, run_b), run_a, run_b, min_count, max(boot, 1000), seed)
    wf_tab = compare_wfmax(run_a, run_b, k, boot, seed)
    root = report_dir(run_b, out_dir)
    root.mkdir(parents=True, exist_ok=True)
    ap_tab.to_csv(root / f"compare_{run_a}_ap.tsv", sep="\t", index=False)
    wf_tab.to_csv(root / f"compare_{run_a}_wfmax.tsv", sep="\t", index=False)
    md = compare_markdown(run_a, root.parent)
    log.info("comparison written to %s; every run against %s: %s", root, run_a, md)
    return ap_tab, wf_tab


def compare_markdown(base: str, report_root: Path) -> Path:
    """``COMPARE_<base>.md`` in the zero-shot report folder: every run that has been compared with ``base``."""
    lines = [f"# Zero-shot runs against {base} (out of fold, same folds)", "",
             "Term AP: mean over term-folds of the run minus " + base + ", 95% interval from resampling GO terms; "
             "better = share of term-folds where the run is higher. wFmax: paired over proteins (diff, interval, share "
             "of resamples where the run is not better). Generated by `zero_shot --compare`.", ""]  # fmt: skip
    for d in sorted(report_root.iterdir()):
        ap_f, wf_f = d / f"compare_{base}_ap.tsv", d / f"compare_{base}_wfmax.tsv"
        if not (ap_f.exists() and wf_f.exists()):
            continue
        ap_t = pd.read_csv(ap_f, sep="\t")
        wf_t = pd.read_csv(wf_f, sep="\t")
        lines += [f"## {d.name}", "", "| aspect | rarity | variant | terms | delta AP | 95% CI | better |", "|---" * 7 + "|"]
        for r in ap_t.itertuples():
            lines.append(f"| {r.aspect} | {r.rarity} | {r.variant} | {r.terms} | {r.delta:+.4f} | "
                         f"{r.lo:+.4f} to {r.hi:+.4f} | {r.better:.2f} |")  # fmt: skip
        lines += ["", "| aspect | variant | wFmax " + base + f" | wFmax {d.name} | diff | 95% CI | p not better |",
                  "|---" * 7 + "|"]  # fmt: skip
        for r in wf_t.to_dict("records"):
            lines.append(f"| {r['aspect']} | {r['variant']} | {r[f'wFmax_{base}']:.4f} | {r[f'wFmax_{d.name}']:.4f} | "
                         f"{r['diff']:+.4f} | {r['lo']:+.4f} to {r['hi']:+.4f} | {r['p_not_better']:.3f} |")  # fmt: skip
        lines.append("")
    out = report_root / f"COMPARE_{base}.md"
    out.write_text("\n".join(lines) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--final", action="store_true", help="train on all folds and score the evaluation proteins")
    ap.add_argument("--final-variant", default="cal", choices=["raw", "cal", "xcal"])
    ap.add_argument("--all", action="store_true", help="run all folds then evaluate")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--run-id", default=DEFAULT_RUN)
    ap.add_argument("--text-source", default="auto", choices=["auto", "tfidf", "sentence-transformers"])
    ap.add_argument("--term-mask", type=float, default=ZSConfig.term_mask)
    ap.add_argument("--modality-dropout", type=float, default=ZSConfig.modality_dropout)
    ap.add_argument("--max-epochs", type=int, default=ZSConfig.max_epochs)
    ap.add_argument("--batch", type=int, default=ZSConfig.batch, help="proteins per step (lower it if the GPU runs out)")
    ap.add_argument("--boot", type=int, default=500)
    # v3 (defaults reproduce v2)
    ap.add_argument("--seeds", default=None, help="comma-separated seeds for an ensemble, e.g. 0,1,2 (overrides --seed)")
    ap.add_argument("--prior-mode", default=ZSConfig.prior_mode, choices=list(PRIOR_MODES))
    ap.add_argument("--unseen-sim", type=float, default=ZSConfig.unseen_sim)
    ap.add_argument("--sim-max-count", type=int, default=ZSConfig.sim_max_count)
    ap.add_argument("--text-mode", default=ZSConfig.text_mode, choices=["basic", "rich"])
    ap.add_argument("--text-model", default=None, help="sentence model: local folder, key (minilm) or Hugging Face name")
    ap.add_argument("--xcal", action="store_true", help="with --evaluate/--all: cross-fold tail calibration")
    # v4 (defaults reproduce v3)
    ap.add_argument("--weak", default=ZSConfig.weak_groups,
                    help="weak labels from non-experimental annotations: iea, homology, phylogenetic (comma list) or all")
    ap.add_argument("--weak-nbr", action="store_true", help="neighbour shares of the weak labels as logit features")
    ap.add_argument("--weak-input", action="store_true", help="the protein's weak terms as input (masked annotation modelling)")
    ap.add_argument("--weak-input-drop", type=float, default=ZSConfig.weak_input_drop)
    ap.add_argument("--weak-aux", type=float, default=ZSConfig.weak_aux,
                    help="weight of the auxiliary loss on hidden weak labels (needs --weak-input)")
    ap.add_argument("--weak-aux-frac", type=float, default=ZSConfig.weak_aux_frac)
    ap.add_argument("--weak-aux-cols", type=int, default=ZSConfig.weak_aux_cols)
    ap.add_argument("--weak-min-rows", type=int, default=ZSConfig.weak_min_rows)
    ap.add_argument("--explain-top", type=int, default=0,
                    help="with --fold: logit parts of each held-out protein's top terms (v4; not part of the configuration)")
    ap.add_argument("--explain-proteins", type=int, default=3000, help="held-out proteins explained per fold")
    ap.add_argument("--compare", default=None, metavar="RUN",
                    help="compare --run-id with RUN on the same folds (term AP by rarity, paired OOF wFmax)")
    a = ap.parse_args(argv)
    cfg = ZSConfig(
        term_mask=a.term_mask,
        modality_dropout=a.modality_dropout,
        max_epochs=a.max_epochs,
        batch=a.batch,
        prior_mode=a.prior_mode,
        unseen_sim=a.unseen_sim,
        sim_max_count=a.sim_max_count,
        text_mode=a.text_mode,
        text_model=a.text_model,
        weak_groups=",".join(weak.parse_groups(a.weak)),
        weak_nbr=a.weak_nbr,
        weak_input=a.weak_input,
        weak_input_drop=a.weak_input_drop,
        weak_aux=a.weak_aux,
        weak_aux_frac=a.weak_aux_frac,
        weak_aux_cols=a.weak_aux_cols,
        weak_min_rows=a.weak_min_rows,
    )
    try:
        cfg.weak_settings()
    except ValueError as e:
        ap.error(str(e))
    seed = [int(x) for x in a.seeds.split(",") if x.strip()] if a.seeds else a.seed
    if a.compare:
        ap_tab, wf_tab = compare(a.compare, a.run_id, a.k, cfg.min_count, a.boot, a.seed)
        print(ap_tab.to_string(index=False))
        print("\nOOF wFmax, paired:")
        print(wf_tab.to_string(index=False))
    elif a.all:
        for f in range(a.k):
            oof_fold(f, seed, cfg, a.device, a.text_source, a.run_id)
        evaluate(a.k, a.run_id, boot=a.boot, seed=a.seed, min_count=cfg.min_count, xcal=a.xcal)
    elif a.final:
        final_predict(seed, cfg, a.device, a.text_source, a.run_id, a.final_variant)
    elif a.evaluate:
        summary, wf = evaluate(a.k, a.run_id, boot=a.boot, seed=a.seed, min_count=cfg.min_count, xcal=a.xcal)
        print(summary.to_string(index=False))
        print("\nOOF wFmax:")
        print(wf.to_string(index=False))
    elif a.fold is not None:
        oof_fold(a.fold, seed, cfg, a.device, a.text_source, a.run_id, a.explain_top, a.explain_proteins)
    else:
        ap.error("give --fold F, --all, --evaluate or --final")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
