"""Stronger explanations of the STRING GNN: exact channel attribution, a faithfulness benchmark and a sanity test.

Called from ``explain gnn`` (``--channels``, ``--faithfulness``; with ``--replay`` the saved models are explained again
without retraining). Every function works on one protein's ego graph (``explain.Ego``) and its case columns.

**Channel attribution.** A STRING edge's weight comes from its seven channel scores s_c (neighborhood, fusion,
cooccurence, coexpression, experimental, database, textmining), combined by the noisy-OR s = 1 - prod_c (1 - s_c)
(STRING's prior correction left out, so no evidence gives s = 0). Integrated gradients along the path that scales every
channel score of every edge of the protein from 0 to its value (mask of edge e = s_e(alpha) / s_e) give each (edge,
channel) its share of the network effect; summed over channels and edges they give the whole message-passing part
(completeness, error reported), and the neighbour-label part, linear in the mask, is split along the same path exactly.
Shared-partner edges have no channels and are scaled as one category; STRING edges without channel scores go to
"unknown". This replaces the dominant-channel approximation of ``explain.channel_table``.

**Faithfulness.** For each case column, neighbours are ranked by each method and removed (deletion) or kept alone
(insertion), k = 1, 2, 3, 5, 10, 20 at a time; the change in the full logit (messages and labels) is recorded. Methods:
``ig`` (the integrated-gradients attribution of ``explain``), ``gnnexplainer`` (a soft edge mask trained to keep the
prediction with a size and an entropy penalty, Ying et al. 2019), ``label`` (neighbours carrying the term first, then by
weight: guilt by association), ``weight`` (edge weight), ``degree`` (hubs first) and ``random`` (mean of draws). A
faithful attribution removes most of the network effect with the fewest neighbours.

**Sanity.** Model randomisation (Adebayo et al. 2018): the model's layers are re-initialised top-down (output, then
message passing, then everything) and the integrated-gradients ranking of the neighbours recomputed. An explanation that
reflects the model must change (Spearman with the original near 0); edge weight, which ignores the model, would not.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

CHANNELS = ("neighborhood", "fusion", "cooccurence", "coexpression", "experimental", "database", "textmining")
CATEGORIES = (*CHANNELS, "shared partners", "unknown")
KS = (1, 2, 3, 5, 10, 20)
FAITH_METHODS = ("ig", "gnnexplainer", "label", "weight", "degree", "random")
SANITY_LEVELS = {"output": ("out",), "message passing": ("out", "rel_l", "self_l", "norm", "gate", "upd", "att"),
                 "all": None}  # fmt: skip  (None: every parameter)


# ------------------------------------------------------------------ channels
def channel_lookup(ch: pd.DataFrame | None, row_of: dict) -> dict:
    """(protein row, neighbour row) -> seven channel scores in [0, 1), from ``exact/channels.tsv``."""
    if ch is None or ch.empty:
        return {}
    ch = ch.drop_duplicates(["protein", "neighbour"])
    s = np.clip(ch[list(CHANNELS)].fillna(0).to_numpy(np.float64) / 1000.0, 0.0, 0.999)
    out = {}
    for p, q, v in zip(ch.protein.to_numpy(), ch.neighbour.to_numpy(), s, strict=True):
        if p in row_of and q in row_of:
            out[(int(row_of[p]), int(row_of[q]))] = v
    return out


def channel_matrix(ego, i: int, lookup: dict, relations: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """(S n_mask x 7 channel scores, kind n_mask: 0 STRING with channels, 1 shared partners, 2 STRING without)."""
    S = np.zeros((ego.n, len(CHANNELS)))
    kind = np.zeros(ego.n, dtype=np.int64)
    for k, (r, j, _) in enumerate(ego.entries):
        if relations[r] != "string":
            kind[k] = 1
            continue
        v = lookup.get((i, j))
        if v is None or (1.0 - np.prod(1.0 - v)) <= 0:
            kind[k] = 2
        else:
            S[k] = v
    return S, kind


def channel_ig(ego, logits_fn, label_parts: np.ndarray, S: np.ndarray, kind: np.ndarray, steps: int) -> dict:
    """Integrated gradients over channel scores. Returns ``msg`` and ``label`` (n_mask x 9 categories x C) and the
    completeness error per column (sum of ``msg`` minus l1 - l0)."""
    import torch

    dev = ego.device
    C = label_parts.shape[1] if label_parts.ndim == 2 else 0
    msg = np.zeros((ego.n, len(CATEGORIES), C))
    lab = np.zeros((ego.n, len(CATEGORIES), C))
    with torch.no_grad():
        ego.set_mask(torch.ones(ego.n, device=dev))
        l1 = logits_fn().detach().cpu().numpy().astype(np.float64)
        ego.set_mask(torch.zeros(ego.n, device=dev))
        l0 = logits_fn().detach().cpu().numpy().astype(np.float64)
    if ego.n == 0:
        return {"msg": msg, "label": lab, "error": np.zeros(len(l1)), "l1": l1, "l0": l0}
    has = kind == 0
    full = 1.0 - np.prod(1.0 - S, axis=1)
    full_safe = np.where(has, full, 1.0)
    St = torch.as_tensor(S, dtype=torch.float32, device=dev)
    fullt = torch.as_tensor(full_safe, dtype=torch.float32, device=dev)
    hast = torch.as_tensor(has, device=dev)
    other = np.where(kind == 1, CATEGORIES.index("shared partners"), CATEGORIES.index("unknown"))
    dm = np.zeros((ego.n, len(CHANNELS)))  # mean over steps of d mask / d u_c (label part, analytic)
    for k in range(steps):
        a = (k + 0.5) / steps
        u = (a * St).detach().requires_grad_(True)
        lin = torch.full((ego.n,), a, device=dev, requires_grad=True)
        comb = 1.0 - torch.prod(1.0 - u, dim=1)
        m = torch.where(hast, comb / fullt, lin)
        ego.set_mask(m)
        lg = logits_fn()
        for c in range(len(l1)):
            gu, gl = torch.autograd.grad(lg[c], [u, lin], retain_graph=c < len(l1) - 1, allow_unused=True)
            if gu is not None:
                msg[:, : len(CHANNELS), c] += (gu * St).detach().cpu().numpy()
            if gl is not None:
                g = gl.detach().cpu().numpy()
                msg[~has, other[~has], c] += g[~has]
        uu = a * S
        one_minus = 1.0 - uu
        prod_all = np.prod(one_minus, axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            excl = np.where(one_minus > 0, prod_all / one_minus, 0.0)
        dm += excl / full_safe[:, None]
    msg /= steps
    dm /= steps
    for c in range(C):
        lab[has, : len(CHANNELS), c] = label_parts[has, c][:, None] * dm[has] * S[has]
        lab[~has, other[~has], c] = label_parts[~has, c]
    return {"msg": msg, "label": lab, "error": msg.sum(axis=(0, 1)) - (l1 - l0), "l1": l1, "l0": l0}


# ------------------------------------------------------------------ faithfulness
def per_neighbour(values: np.ndarray, nb: np.ndarray) -> pd.Series:
    """Per-entry values summed per neighbour."""
    return pd.Series(values).groupby(nb).sum()


def gnnexplainer(ego, logits_fn, label_parts: np.ndarray, epochs: int = 100, lr: float = 0.05, size: float = 0.005,
                 ent: float = 0.1) -> np.ndarray:  # fmt: skip
    """Soft edge masks (n_mask x C), one per column, trained to keep the column's positive prediction."""
    import torch

    dev = ego.device
    C = label_parts.shape[1]
    out = np.zeros((ego.n, C))
    if ego.n == 0:
        return out
    lab = torch.as_tensor(label_parts, dtype=torch.float32, device=dev)
    for c in range(C):
        theta = torch.full((ego.n,), 2.0, device=dev, requires_grad=True)
        opt = torch.optim.Adam([theta], lr=lr)
        for _ in range(epochs):
            m = torch.sigmoid(theta)
            ego.set_mask(m)
            z = logits_fn()[c] + (lab[:, c] * m).sum()
            mm = m.clamp(1e-6, 1 - 1e-6)
            entropy = -(mm * torch.log(mm) + (1 - mm) * torch.log(1 - mm)).mean()
            loss = -torch.nn.functional.logsigmoid(z) + size * m.sum() + ent * entropy
            (g,) = torch.autograd.grad(loss, theta)  # only the mask: the model's own .grad stay untouched
            theta.grad = g
            opt.step()
        out[:, c] = torch.sigmoid(theta).detach().cpu().numpy()
    return out


def rankings(nb: np.ndarray, ig_total: np.ndarray, gx: np.ndarray | None, label_parts: np.ndarray, w: np.ndarray,
             degree: np.ndarray, c: int) -> dict[str, list[int]]:  # fmt: skip
    """Neighbours (global rows) of one column in the order each method would remove them."""
    out = {"ig": per_neighbour(ig_total[:, c], nb).sort_values(ascending=False, kind="stable").index.tolist()}
    if gx is not None:
        out["gnnexplainer"] = per_neighbour(gx[:, c], nb).sort_values(ascending=False, kind="stable").index.tolist()
    wn = per_neighbour(w, nb)
    out["label"] = (per_neighbour(label_parts[:, c], nb) * 1e6 + wn).sort_values(ascending=False, kind="stable").index.tolist()
    out["weight"] = wn.sort_values(ascending=False, kind="stable").index.tolist()
    u = wn.index.to_numpy()
    out["degree"] = [int(x) for x in u[np.argsort(-degree[u], kind="stable")]]
    return out


def full_logit(ego, logits_fn, label_parts: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Logits (C,) with mask ``keep`` (n_mask, 0/1), messages plus the neighbour-label term."""
    import torch

    with torch.no_grad():
        ego.set_mask(torch.as_tensor(keep.astype(np.float32), device=ego.device))
        lg = logits_fn().detach().cpu().numpy().astype(np.float64)
    return lg + (label_parts * keep[:, None]).sum(axis=0)


def deletion_curves(ego, logits_fn, label_parts: np.ndarray, ig_total: np.ndarray, gx: np.ndarray | None,
                    degree: np.ndarray, rng, ks=KS, draws: int = 5) -> list[dict]:  # fmt: skip
    """Rows (column, method, k, deletion drop, insertion gain, network effect) for one protein."""
    nb = np.array([e[1] for e in ego.entries], dtype=np.int64)
    w = np.array([e[2] for e in ego.entries], dtype=np.float64)
    uniq = np.unique(nb)
    C = label_parts.shape[1]
    ones, zeros = np.ones(ego.n), np.zeros(ego.n)
    full, none = full_logit(ego, logits_fn, label_parts, ones), full_logit(ego, logits_fn, label_parts, zeros)
    rows = []
    for c in range(C):
        orders = rankings(nb, ig_total, gx, label_parts, w, degree, c)
        orders["random"] = [list(rng.permutation(uniq)) for _ in range(draws)]
        for method, order in orders.items():
            for k in ks:
                if k > len(uniq):
                    break
                dels, ins = [], []
                for o in (order if method == "random" else [order]):
                    top = set(o[:k])
                    in_top = np.isin(nb, list(top))
                    dels.append(full[c] - full_logit(ego, logits_fn, label_parts, (~in_top).astype(float))[c])
                    ins.append(full_logit(ego, logits_fn, label_parts, in_top.astype(float))[c] - none[c])
                rows.append({"col": c, "method": method, "k": k, "n_neighbours": len(uniq), "deletion": float(np.mean(dels)),
                             "insertion": float(np.mean(ins)), "network": float(full[c] - none[c])})  # fmt: skip
    return rows


def aopc(curves: pd.DataFrame) -> pd.DataFrame:
    """Per method: mean deletion and insertion over k, as a fraction of the network effect (cases with a network effect
    of at least 0.1 logit), with a case bootstrap interval."""
    d = curves[curves.network > 0.1].copy()
    if d.empty:
        return pd.DataFrame()
    d["del_frac"], d["ins_frac"] = d.deletion / d.network, d.insertion / d.network
    per = d.groupby(["case_id", "method"])[["del_frac", "ins_frac"]].mean().reset_index()
    rng = np.random.default_rng(0)
    out = []
    for m, g in per.groupby("method"):
        boot = [g.sample(len(g), replace=True, random_state=int(rng.integers(1 << 31))).del_frac.mean() for _ in range(200)]
        out.append({"method": m, "cases": len(g), "aopc_deletion": float(g.del_frac.mean()), "lo": float(np.quantile(boot, 0.025)),
                    "hi": float(np.quantile(boot, 0.975)), "aopc_insertion": float(g.ins_frac.mean())})  # fmt: skip
    return pd.DataFrame(out).sort_values("aopc_deletion", ascending=False)


# ------------------------------------------------------------------ sanity
def randomised(model, level: str, seed: int = 0):
    """A copy of ``model`` with the parameters of ``SANITY_LEVELS[level]`` re-initialised (cascading, top-down)."""
    import torch

    torch.manual_seed(seed)
    m = copy.deepcopy(model)
    prefixes = SANITY_LEVELS[level]
    for name, mod in m.named_modules():
        if not name or not hasattr(mod, "reset_parameters"):
            continue
        if prefixes is None or name.split(".")[0] in prefixes:
            mod.reset_parameters()
    if prefixes is None:
        for name, p in m.named_parameters(recurse=False):  # e.g. gamma
            with torch.no_grad():
                p.normal_(1.0, 0.5)
    return m.eval()


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def sanity_rows(ego, make_fn, model, ig_fn, ig_ref: np.ndarray, steps: int) -> list[dict]:
    """Spearman between the neighbours' message-passing attributions of the trained and the randomised models, per
    column and level. ``make_fn(model)`` returns a ``logits_fn``; ``ig_fn(ego, logits_fn, steps)`` the IG matrix."""
    nb = np.array([e[1] for e in ego.entries], dtype=np.int64)
    w = np.array([e[2] for e in ego.entries], dtype=np.float64)
    rows = []
    if len(np.unique(nb)) < 3:
        return rows
    for level in SANITY_LEVELS:
        rm = randomised(model, level)
        ig_r = ig_fn(ego, make_fn(rm), steps)
        for c in range(ig_ref.shape[1]):
            a, b = per_neighbour(ig_ref[:, c], nb), per_neighbour(ig_r[:, c], nb)
            rows.append({"col": c, "level": level, "spearman": spearman(a.to_numpy(), b.reindex(a.index).to_numpy()),
                         "spearman_weight": spearman(a.to_numpy(), per_neighbour(w, nb).reindex(a.index).to_numpy())})  # fmt: skip
    return rows


# ------------------------------------------------------------------ the runner used by explain.Explainer
class Extras:
    """Collects channel attributions, deletion curves and sanity rows during ``explain gnn``."""

    def __init__(self, channels: dict | None, faith: bool, faith_proteins: int, gx_epochs: int, sanity_proteins: int,
                 relations: tuple[str, ...], acc: np.ndarray, seed: int = 0):  # fmt: skip
        self.lookup, self.faith, self.faith_proteins, self.gx_epochs = channels, faith, faith_proteins, gx_epochs
        self.sanity_proteins, self.relations, self.acc = sanity_proteins, relations, acc
        self.rng = np.random.default_rng(seed)
        self.channel_rows: list[dict] = []
        self.curve_rows: list[dict] = []
        self.sanity: list[dict] = []
        self.checks: list[dict] = []
        self.n_faith = 0
        self.n_sanity = 0

    def name(self, j: int) -> str:
        return str(self.acc[j]) if 0 <= j < len(self.acc) else str(j)

    def run(self, seed: int, i: int, grp: list[tuple[int, int]], ego, logits_fn, make_fn, model, label_parts: np.ndarray,
            res: dict, degree: np.ndarray, steps: int, ig_fn) -> None:  # fmt: skip
        nb = np.array([e[1] for e in ego.entries], dtype=np.int64)
        rel = [self.relations[e[0]] for e in ego.entries]
        if self.lookup is not None and ego.n:
            S, kind = channel_matrix(ego, i, self.lookup, self.relations)
            r = channel_ig(ego, logits_fn, label_parts, S, kind, steps)
            for c, (case_id, _) in enumerate(grp):
                self.checks.append({"case_id": case_id, "seed": seed, "channel_ig_error": float(r["error"][c]),
                                    "network_mp": float(r["l1"][c] - r["l0"][c])})  # fmt: skip
                tot = r["msg"][:, :, c] + r["label"][:, :, c]
                for k, q in zip(*np.nonzero(np.abs(tot) > 1e-6), strict=True):
                    self.channel_rows.append({"case_id": case_id, "seed": seed, "neighbour": self.name(nb[k]), "relation": rel[k],
                                              "category": CATEGORIES[q], "messages": float(r["msg"][k, q, c]),
                                              "label": float(r["label"][k, q, c])})  # fmt: skip
        if seed != 0 or not ego.n:
            return
        if self.faith and self.n_faith < self.faith_proteins and len(np.unique(nb)) >= 2:
            self.n_faith += 1
            ig_total = res["ig"] + label_parts
            gx = gnnexplainer(ego, logits_fn, label_parts, self.gx_epochs) if self.gx_epochs > 0 else None
            for row in deletion_curves(ego, logits_fn, label_parts, ig_total, gx, degree, self.rng):
                row["case_id"] = grp[row.pop("col")][0]
                self.curve_rows.append(row)
        if self.n_sanity < self.sanity_proteins:
            self.n_sanity += 1
            for row in sanity_rows(ego, make_fn, model, ig_fn, res["ig"], steps):
                row["case_id"] = grp[row.pop("col")][0]
                self.sanity.append(row)

    def write(self, out) -> None:
        from cafa5stack.extensions.explain import write_table

        out.mkdir(parents=True, exist_ok=True)
        if self.channel_rows:
            pd.DataFrame(self.channel_rows).to_csv(out / "channels_ig.tsv.gz", sep="\t", index=False)
            write_table(pd.DataFrame(self.checks), out / "channels_ig_checks.tsv")
        if self.curve_rows:
            pd.DataFrame(self.curve_rows).to_csv(out / "faithfulness.tsv.gz", sep="\t", index=False)
        if self.sanity:
            write_table(pd.DataFrame(self.sanity), out / "sanity.tsv")


# ------------------------------------------------------------------ report tables (CPU, from the files above)
def channel_summary(ch: pd.DataFrame, cases: pd.DataFrame) -> pd.DataFrame:
    """Share of the positive network part per category, overall and per aspect (seed mean first)."""
    if ch.empty:
        return pd.DataFrame()
    seeds = max(ch.seed.nunique(), 1)
    d = ch.assign(total=ch.messages + ch.label).groupby(["case_id", "neighbour", "category"], as_index=False).total.sum()
    d["total"] /= seeds
    d = d.merge(cases[["case_id", "aspect"]], on="case_id", how="left")
    out = []
    for asp, g in [("all", d), *d.groupby("aspect")]:
        pos = g[g.total > 0].groupby("category").total.sum()
        for cat, v in pos.items():
            out.append({"aspect": asp, "category": cat, "share": float(v / pos.sum()), "contribution": float(v)})
    return pd.DataFrame(out)


def sanity_summary(s: pd.DataFrame) -> pd.DataFrame:
    if s.empty:
        return pd.DataFrame()
    g = s.groupby("level")
    return pd.DataFrame({"cases": g.size(), "median_spearman": g.spearman.median(), "mean_spearman": g.spearman.mean(),
                         "median_spearman_weight": g.spearman_weight.median()}).reindex(list(SANITY_LEVELS)).reset_index()  # fmt: skip
