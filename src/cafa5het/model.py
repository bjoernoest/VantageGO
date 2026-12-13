"""The heterogeneous GNN: proteins, GO terms and InterPro entries updated together, and its training loop.

Per layer (all node types at once, from the previous layer's states):

* protein:  h_p <- LN(h_p + drop(relu(W_self h_p + sum_r W_r A_r h_p + sum_s V_s B_s h_go + U B_ipr h_ipr)))
  r = protein relations (STRING or its channels, shared partners, optional ProtT5 neighbours), s = annotation relations
  (experimental, IEA, homology, phylogenetic), each a shrunk mean over the visible edges. Options: a protein relation cut into
  score bins is ``sum_b w_b A_rb`` with one learned weight per bin (a learned threshold), and ``rel_att`` replaces the plain sum
  over the protein relations by ``R * sum_r alpha_r(p) W_r A_r h_p``, alpha a per-protein softmax (starts uniform: the plain sum);
* GO term:  h_go <- LN(h_go + drop(gelu(W_self h_go + W_up up h_go + W_down down h_go + sum_s V'_s B_s^T h_p)))
  (a term hears its parents, its children and the proteins annotated to it);
* InterPro: h_ipr <- LN(h_ipr + drop(gelu(W_self h_ipr + U' B_ipr^T h_p))).

The GO states start from a 2-layer encoder over the ontology alone (structural features + an ID embedding per term).
Output for protein p and vocabulary term t: ``w_t . h_p + b_t + <q(h_p), h_go[t]> / sqrt(dt) + sum_r gamma_{r,aspect} z_r(p, t)``
with b_t initialised at the log prior and z_r the share of p's neighbours carrying t (own labels never included), as in
``cafa5.gnn``. Messages are full-graph sparse products, one loss mini-batch per step (as ``cafa5.gnn``).
"""

from __future__ import annotations

import logging
import math
import time
from functools import partial

import numpy as np
import scipy.sparse as sp

from cafa5het.edges import sample_views

log = logging.getLogger(__name__)
TAXON_DIM = 32
SOFTPLUS_INV_1 = math.log(math.e - 1.0)  # softplus(x) = 1: a learned score-bin weight starts at 1


def csr_to_torch(m: sp.spmatrix, device):
    import torch

    coo = m.tocoo()
    idx = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
    val = torch.from_numpy(coo.data.astype(np.float32))
    return torch.sparse_coo_tensor(idx, val, coo.shape).coalesce().to(device)


class Bipartite:
    """Edges protein -> node (GO term or InterPro entry) on the device, with a per-step visibility mask.

    ``aspect`` per edge (0-2) lets a protein's own edges of one aspect be hidden; -1 = never hidden (InterPro)."""

    def __init__(self, p: np.ndarray, t: np.ndarray, aspect: np.ndarray, n_p: int, n_t: int, device, shrink: float = 1.0):
        import torch

        order = np.lexsort((t, p))  # by protein, then node: the order of a coalesced (n_p x n_t) tensor
        p, t, aspect = p[order], t[order], np.asarray(aspect)[order]
        perm = np.lexsort((p, t))  # by node, then protein: the transposed tensor
        dev = torch.device(device)
        self.p = torch.from_numpy(p.astype(np.int64)).to(dev)
        self.t = torch.from_numpy(t.astype(np.int64)).to(dev)
        self.a = torch.from_numpy(np.maximum(aspect, 0).astype(np.int64)).to(dev)
        self.never = torch.from_numpy(aspect < 0).to(dev)
        self.perm = torch.from_numpy(perm.astype(np.int64)).to(dev)
        self.p_t, self.t_t = self.p[self.perm], self.t[self.perm]
        self.n_p, self.n_t, self.shrink, self.n = n_p, n_t, shrink, len(p)
        self._full = None

    def keep(self, hidden):
        """Visible edges given ``hidden`` (n_p x 3 bool tensor); None = all visible."""
        if hidden is None:
            return None
        return (~hidden[self.p, self.a]) | self.never

    def adj(self, keep=None):
        """(P <- node, node <- P) sparse tensors, each a shrunk mean over the visible edges."""
        if keep is None:
            if self._full is None:
                self._full = self._build(None)
            return self._full
        return self._build(keep)

    def _build(self, keep):
        import torch

        if keep is None:
            p, t, pt_, tt_ = self.p, self.t, self.p_t, self.t_t
        else:
            p, t = self.p[keep], self.t[keep]
            kt = keep[self.perm]
            pt_, tt_ = self.p_t[kt], self.t_t[kt]
        deg_p = torch.bincount(p, minlength=self.n_p).float()
        deg_t = torch.bincount(t, minlength=self.n_t).float()
        a = torch.sparse_coo_tensor(torch.stack([p, t]), 1.0 / (deg_p[p] + self.shrink), (self.n_p, self.n_t), is_coalesced=True)
        b = torch.sparse_coo_tensor(torch.stack([tt_, pt_]), 1.0 / (deg_t[tt_] + self.shrink), (self.n_t, self.n_p), is_coalesced=True)
        return a, b


def make_net(cfg: dict):
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.checkpoint import checkpoint

    d, dt, L, GL = cfg["d"], cfg["dt"], cfg["layers"], cfg["go_layers"]
    rels, n_pp, has_ipr = list(cfg["go_rels"]), cfg["n_pp"], cfg["n_ipr"] > 0
    pp_bins = list(cfg.get("pp_bins") or [1] * n_pp)  # score bins per protein relation (1 = one matrix)
    rel_att = bool(cfg.get("rel_att", False)) and n_pp > 1
    ATT = 64

    class HetNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.tax = nn.Embedding(cfg["n_taxa"], TAXON_DIM)
            self.inp = nn.Linear(cfg["d_in"] + TAXON_DIM, d)
            # GO encoder over the ontology alone
            self.t_inp = nn.Linear(cfg["n_go_feat"], dt)
            self.t_id = nn.Embedding(cfg["n_go"], dt)
            nn.init.normal_(self.t_id.weight, std=0.1)
            self.e_self = nn.ModuleList([nn.Linear(dt, dt) for _ in range(GL)])
            self.e_up = nn.ModuleList([nn.Linear(dt, dt, bias=False) for _ in range(GL)])
            self.e_down = nn.ModuleList([nn.Linear(dt, dt, bias=False) for _ in range(GL)])
            self.e_norm = nn.ModuleList([nn.LayerNorm(dt) for _ in range(GL)])
            if has_ipr:
                self.i_emb = nn.Embedding(cfg["n_ipr"], dt)
                nn.init.normal_(self.i_emb.weight, std=0.1)
            # joint layers
            self.p_self = nn.ModuleList([nn.Linear(d, d) for _ in range(L)])
            self.p_pp = nn.ModuleList([nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_pp)]) for _ in range(L)])
            self.p_pg = nn.ModuleList([nn.ModuleDict({r: nn.Linear(dt, d, bias=False) for r in rels}) for _ in range(L)])
            self.p_norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(L)])
            self.g_self = nn.ModuleList([nn.Linear(dt, dt) for _ in range(L)])
            self.g_up = nn.ModuleList([nn.Linear(dt, dt, bias=False) for _ in range(L)])
            self.g_down = nn.ModuleList([nn.Linear(dt, dt, bias=False) for _ in range(L)])
            self.g_gp = nn.ModuleList([nn.ModuleDict({r: nn.Linear(d, dt, bias=False) for r in rels}) for _ in range(L)])
            self.g_norm = nn.ModuleList([nn.LayerNorm(dt) for _ in range(L)])
            if has_ipr:
                self.p_pi = nn.ModuleList([nn.Linear(dt, d, bias=False) for _ in range(L)])
                self.i_self = nn.ModuleList([nn.Linear(dt, dt) for _ in range(L)])
                self.i_ip = nn.ModuleList([nn.Linear(d, dt, bias=False) for _ in range(L)])
                self.i_norm = nn.ModuleList([nn.LayerNorm(dt) for _ in range(L)])
            # head
            self.out = nn.Linear(d, cfg["n_out"])
            with torch.no_grad():
                self.out.bias.copy_(torch.from_numpy(cfg["bias"].astype(np.float32)))
            self.q = nn.Linear(d, dt) if cfg["go_dot"] else None
            self.gamma = nn.Parameter(torch.ones(max(n_pp, 1), 3))
            # learned weight of each score bin of a protein relation (shared by the layers), softplus, starts at 1
            self.bin_w = nn.ParameterList([nn.Parameter(torch.full((nb,), SOFTPLUS_INV_1)) for nb in pp_bins])
            if rel_att:  # per-protein attention over the protein relations; a_q = 0 at the start, so every relation weighs the same
                self.a_h = nn.ModuleList([nn.Linear(d, ATT) for _ in range(L)])
                self.a_m = nn.ModuleList([nn.Linear(d, ATT, bias=False) for _ in range(L)])
                self.a_q = nn.ModuleList([nn.Linear(ATT, 1, bias=False) for _ in range(L)])
                for lin in self.a_q:
                    nn.init.zeros_(lin.weight)
            self.register_buffer("col_aspect", torch.from_numpy(cfg["col_aspect"].astype(np.int64)))
            self.drop = nn.Dropout(cfg["dropout"])
            self.rel_dropout, self.ckpt = cfg["rel_dropout"], cfg["checkpoint"]
            self.att_record = None  # a list: the next forward appends (layer, active relations, attention) per layer

        # ---------------------------------------------------------------- relation dropout (E31)
        def sample_use(self):
            if not self.training or self.rel_dropout <= 0:
                return {"pp": [True] * n_pp, "pg": {r: True for r in rels}, "pi": has_ipr}
            pp = (torch.rand(n_pp) >= self.rel_dropout).tolist()
            if n_pp and not any(pp):
                pp = [True] * n_pp
            pg = {r: bool(torch.rand(()) >= self.rel_dropout) for r in rels}
            pi = has_ipr and bool(torch.rand(()) >= self.rel_dropout)
            return {"pp": pp, "pg": pg, "pi": pi}

        # ---------------------------------------------------------------- encoders
        def go_encoder(self, A):
            up, down = A["go"]
            h = self.t_inp(A["go_feats"]) + self.t_id.weight
            for ls, lu, ld, nm in zip(self.e_self, self.e_up, self.e_down, self.e_norm):
                h = nm(h + self.drop(F.gelu(ls(h) + lu(torch.sparse.mm(up, h)) + ld(torch.sparse.mm(down, h)))))
            return h

        def _layer(self, li, A, use, h_p, h_g, h_i):
            # W (A h) = A (h W) for a bias-free W: the weight goes first, so autograd keeps h (shared by every relation, and small
            # for GO / InterPro) instead of one (proteins x d) product per relation
            m = self.p_self[li](h_p)
            msgs = []
            for r, adj in enumerate(A["pp"]):
                if not use["pp"][r]:
                    continue
                hw = self.p_pp[li][r](h_p)
                if isinstance(adj, (list, tuple)):  # score bins: sum_b w_b A_b (h W), w_b learned (the weight goes on h)
                    wb = F.softplus(self.bin_w[r])
                    msgs.append(sum(torch.sparse.mm(a, hw * wb[b]) for b, a in enumerate(adj)))
                else:
                    msgs.append(torch.sparse.mm(adj, hw))
            if msgs and rel_att and len(msgs) > 1:  # each protein weighs its relations (x the number active: starts as the sum)
                base = self.a_h[li](h_p)
                score = torch.cat([self.a_q[li](torch.tanh(base + self.a_m[li](mm))) for mm in msgs], dim=1)
                alpha = torch.softmax(score, dim=1)
                if self.att_record is not None:
                    self.att_record.append((li, [r for r in range(n_pp) if use["pp"][r]], alpha.detach()))
                m = m + len(msgs) * sum(alpha[:, i : i + 1] * mm for i, mm in enumerate(msgs))
            elif msgs:
                m = m + sum(msgs)
            for r, (pg, _) in A["pg"].items():
                if use["pg"][r]:
                    m = m + torch.sparse.mm(pg, self.p_pg[li][r](h_g))
            if h_i is not None and use["pi"]:
                m = m + torch.sparse.mm(A["pi"][0], self.p_pi[li](h_i))
            new_p = self.p_norm[li](h_p + self.drop(F.relu(m)))
            up, down = A["go"]
            mg = self.g_self[li](h_g) + self.g_up[li](torch.sparse.mm(up, h_g)) + self.g_down[li](torch.sparse.mm(down, h_g))
            for r, (_, gp) in A["pg"].items():
                if use["pg"][r]:
                    mg = mg + self.g_gp[li][r](torch.sparse.mm(gp, h_p))
            new_g = self.g_norm[li](h_g + self.drop(F.gelu(mg)))
            new_i = None
            if h_i is not None:
                mi = self.i_self[li](h_i)
                if use["pi"]:
                    mi = mi + self.i_ip[li](torch.sparse.mm(A["pi"][1], h_p))
                new_i = self.i_norm[li](h_i + self.drop(F.gelu(mi)))
            return new_p, new_g, new_i

        def graph(self, x, tax, A, use):
            """Final protein and GO states (all nodes)."""
            h_p = self.drop(F.relu(self.inp(torch.cat([x, self.tax(tax)], dim=1))))
            h_g = self.go_encoder(A)
            h_i = self.i_emb.weight if has_ipr else None
            for li in range(L):
                fn = partial(self._layer, li, A, use)
                if self.ckpt and self.training:
                    h_p, h_g, h_i = checkpoint(fn, h_p, h_g, h_i, use_reentrant=False)
                else:
                    h_p, h_g, h_i = fn(h_p, h_g, h_i)
            return h_p, h_g

        def logits(self, hb, h_cols, zs, use_pp):
            """(B x n_out); ``h_cols`` = GO states of the output terms (n_out x dt)."""
            out = self.out(hb)
            if self.q is not None:
                out = out + self.q(hb) @ h_cols.T / math.sqrt(dt)
            for r, z in enumerate(zs):
                if use_pp[r]:
                    out = out + z * self.gamma[r][self.col_aspect][None, :]
            return out

    return HetNet()


# ------------------------------------------------------------------------------------------ training


class Context:
    """The graph on the device and the per-step adjacency builder."""

    def __init__(self, data: dict, device):
        import torch

        self.device = torch.device(device)
        dev = self.device
        self.x = torch.from_numpy(np.asarray(data["x"], dtype=np.float32)).to(dev)
        self.tax = torch.from_numpy(data["tax"]).to(dev)
        self.n = self.x.shape[0]
        bins = data.get("adj_bins") or [None] * len(data["adjs"])
        self.pp = [[csr_to_torch(b, dev) for b in bins[r]] if bins[r] else csr_to_torch(a, dev) for r, a in enumerate(data["adjs"])]
        self.go = (csr_to_torch(data["go_up"], dev), csr_to_torch(data["go_down"], dev))
        self.go_feats = torch.from_numpy(data["go_feats"]).to(dev)
        n_go = data["go_feats"].shape[0]
        self.bip = {r: Bipartite(*e, self.n, n_go, dev) for r, e in data["go_edges"].items()}  # e = (p, g, aspect)
        self.hidable = set(data.get("hidable", ["exp"]))  # relations whose edges follow the views (the experimental one)
        self.ipr = None
        if data.get("ipr_edges") is not None:
            p, i, n_ipr = data["ipr_edges"]
            self.ipr = Bipartite(p, i, np.full(len(p), -1), self.n, n_ipr, dev).adj(None)
        self.col_go = torch.from_numpy(data["col_go"]).to(dev)
        self.col_aspect = torch.from_numpy(data["col_aspect"]).to(dev)
        self.rows = torch.from_numpy(data["rows"]).to(dev)
        self.hidden = torch.zeros((self.n, 3), dtype=torch.bool, device=dev)
        self.ev_hidden = torch.zeros((self.n, 3), dtype=torch.bool, device=dev)

    def adjacency(self, glob=None, hide=None, ev_hide=None):
        """Adjacency of one forward pass; ``glob`` (global protein ids) lose their experimental edges where ``hide`` (len x 3)
        is set, and their non-experimental ones where ``ev_hide`` is."""
        import torch

        self.hidden.zero_()
        self.ev_hidden.zero_()
        if glob is not None and hide is not None:
            self.hidden[glob] = torch.as_tensor(hide, device=self.device)
        if glob is not None and ev_hide is not None:
            self.ev_hidden[glob] = torch.as_tensor(ev_hide, device=self.device)
        pg = {}
        for r, b in self.bip.items():
            mask = self.hidden if r in self.hidable else self.ev_hidden
            pg[r] = b.adj(b.keep(mask) if bool(mask.any()) else None)
        return {"pp": self.pp, "pg": pg, "pi": self.ipr, "go": self.go, "go_feats": self.go_feats}


def batch_z(data, pos, device):
    import torch

    return [torch.from_numpy(z[pos].toarray().astype(np.float32)).to(device) for z in data["z"]]


def fit(data: dict, device, cfg: dict, seed: int = 0, max_epochs: int = 30, patience: int = 5, batch: int = 4096,
        lr: float = 1e-3, ctx: Context | None = None) -> tuple:  # fmt: skip
    """Train one model. Returns (model, ctx, history) with history = [(train loss, held-out loss)].

    ``data``: x, tax, adjs, go_up/go_down/go_feats, go_edges {relation: (protein, GO index, aspect)}, ipr_edges or None,
    y (csr, global rows x output terms), z (list of csr over ``rows``), rows, seeds_pos, ann (len(rows) x 3), col_go,
    col_aspect, prior, n_taxa."""
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    ctx = ctx or Context(data, device)
    dev = ctx.device
    full = dict(cfg, d_in=data["x"].shape[1], n_taxa=data["n_taxa"], n_pp=len(data["adjs"]), n_go=data["go_feats"].shape[0],
                n_go_feat=data["go_feats"].shape[1], n_ipr=0 if ctx.ipr is None else data["ipr_edges"][2],
                go_rels=list(data["go_edges"]), n_out=data["y"].shape[1], col_aspect=data["col_aspect"], bias=data["prior"],
                pp_bins=[len(b) if b else 1 for b in (data.get("adj_bins") or [None] * len(data["adjs"]))])  # fmt: skip
    model = make_net(full).to(dev)
    y = data["y"].tocsr()
    ann = np.asarray(data["ann"], dtype=bool)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    order = rng.permutation(data["seeds_pos"])
    n_val = max(1, len(order) // 20)
    val, tr = order[:n_val], order[n_val:]
    v_hide, v_loss = sample_views(ann[val], np.random.default_rng(10_000 + seed), cfg["p_nk"])  # fixed held-out views

    def loss_of(pos, hide, lossm, use, ev_hide=None):
        g = data["rows"][pos]
        A = ctx.adjacency(torch.from_numpy(g).to(dev), hide, ev_hide)
        h_p, h_g = model.graph(ctx.x, ctx.tax, A, use)
        lg = model.logits(h_p[ctx.rows[torch.from_numpy(pos).to(dev)]], h_g[ctx.col_go], batch_z(data, pos, dev), use["pp"])
        yb = torch.from_numpy(y[g].toarray().astype(np.float32)).to(dev)
        mask = torch.from_numpy(lossm).to(dev)[:, ctx.col_aspect].float()
        return (F.binary_cross_entropy_with_logits(lg, yb, reduction="none") * mask).sum() / mask.sum().clamp(min=1)

    best, best_state, bad, history = np.inf, None, 0, []
    for epoch in range(1, max_epochs + 1):
        model.train()
        t0 = time.time()
        tr = rng.permutation(tr)
        tot, nb = 0.0, 0
        for i in range(0, len(tr), batch):
            pos = tr[i : i + batch]
            hide, lossm = sample_views(ann[pos], rng, cfg["p_nk"])
            ev_hide = hide & (rng.random(hide.shape) < cfg["ev_drop"])
            loss = loss_of(pos, hide, lossm, model.sample_use(), ev_hide)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        model.eval()
        all_on = model.sample_use()
        with torch.no_grad():
            parts = [(loss_of(val[i : i + batch], v_hide[i : i + batch], v_loss[i : i + batch], all_on).item(),
                      int(v_loss[i : i + batch].sum())) for i in range(0, len(val), batch)]  # fmt: skip
        v = sum(a * b for a, b in parts) / max(sum(b for _, b in parts), 1)
        history.append((tot / max(nb, 1), v))
        log.info("  epoch %2d train %.5f held-out %.5f (%.0fs)", epoch, tot / max(nb, 1), v, time.time() - t0)
        if v < best - 1e-6 or best_state is None:
            best, bad = min(v, best), 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, ctx, history


def predict_rows(models, ctx: Context, data: dict, positions: np.ndarray, batch: int = 2048) -> np.ndarray:
    """Mean sigmoid scores (len(positions) x n_out). One forward pass per aspect: in the pass of aspect a the scored proteins
    lose their own experimental edges of aspect a (as in training) and keep the other aspects (CAFA5 limited knowledge)."""
    import torch

    models = models if isinstance(models, (list, tuple)) else [models]
    dev = ctx.device
    out = np.zeros((len(positions), len(data["col_go"])), dtype=np.float32)
    glob = torch.from_numpy(data["rows"][positions]).to(dev)
    with torch.no_grad():
        for m in models:
            m.eval()
            use = m.sample_use()
            for ai in range(3):
                cols = np.flatnonzero(data["col_aspect"] == ai)
                if not len(cols):
                    continue
                cols_t = torch.from_numpy(cols).to(dev)
                hide = np.zeros((len(positions), 3), dtype=bool)
                hide[:, ai] = True
                A = ctx.adjacency(glob, hide, None)
                h_p, h_g = m.graph(ctx.x, ctx.tax, A, use)
                hc = h_g[ctx.col_go]
                for i in range(0, len(positions), batch):
                    pos = positions[i : i + batch]
                    lg = m.logits(h_p[ctx.rows[torch.from_numpy(pos).to(dev)]], hc, batch_z(data, pos, dev), use["pp"])
                    out[i : i + len(pos), cols] += torch.sigmoid(lg[:, cols_t]).cpu().numpy() / len(models)
    return out


def relation_attention(models, ctx: Context, data: dict, positions: np.ndarray) -> np.ndarray | None:
    """Attention weight of every protein relation (positions x layers x relations, mean over the seed models) for the
    proteins at ``positions``, in one pass with their own experimental BP edges hidden (as in their BP prediction); None
    for a model without relation attention."""
    import torch

    models = models if isinstance(models, (list, tuple)) else [models]
    n_pp = len(data["adjs"])
    out = None
    glob = torch.from_numpy(data["rows"][positions]).to(ctx.device)
    idx = ctx.rows[torch.from_numpy(np.asarray(positions)).to(ctx.device)]
    with torch.no_grad():
        for m in models:
            if not hasattr(m, "a_q"):
                return None
            m.eval()
            hide = np.zeros((len(positions), 3), dtype=bool)
            hide[:, 0] = True
            A = ctx.adjacency(glob, hide, None)
            m.att_record = []
            try:
                m.graph(ctx.x, ctx.tax, A, m.sample_use())
                rec = m.att_record
            finally:
                m.att_record = None
            if out is None:
                out = np.zeros((len(positions), len(m.p_norm), n_pp), dtype=np.float64)
            for li, act, alpha in rec:
                out[:, li, act] += alpha[idx].cpu().numpy() / len(models)
    return out


def attention_summary(att: np.ndarray, names: list[str]) -> list[dict]:
    """Per layer and relation: mean and SD of the attention weight, and the share of proteins for which it is the largest."""
    rows = []
    for li in range(att.shape[1]):
        a = att[:, li, :]
        top = a.argmax(axis=1)
        for r, nm in enumerate(names):
            rows.append({"layer": li, "relation": nm, "mean": float(a[:, r].mean()), "sd": float(a[:, r].std()),
                         "share_top": float((top == r).mean())})  # fmt: skip
    return rows


def knn_graph(x: np.ndarray, cand: np.ndarray, k: int, device, chunk: int = 1024) -> sp.csr_matrix:
    """Each protein's ``k`` most similar ``cand`` proteins by ProtT5 cosine (itself excluded); weight = max(cosine, 0)."""
    import torch
    import torch.nn.functional as F

    dev = torch.device(device)
    n = x.shape[0]
    xc = F.normalize(torch.from_numpy(np.asarray(x[cand], dtype=np.float32)).to(dev), dim=1)
    pos_in_cand = np.full(n, -1, dtype=np.int64)
    pos_in_cand[cand] = np.arange(len(cand))
    rows, cols, vals = [], [], []
    for i in range(0, n, chunk):
        q = F.normalize(torch.from_numpy(np.asarray(x[i : i + chunk], dtype=np.float32)).to(dev), dim=1)
        s = q @ xc.T
        self_col = torch.from_numpy(pos_in_cand[i : i + len(q)]).to(dev)
        has = self_col >= 0
        s[torch.arange(len(q), device=dev)[has], self_col[has]] = -2.0
        v, j = s.topk(min(k, len(cand)), dim=1)
        rows.append(np.repeat(np.arange(i, i + len(q)), v.shape[1]))
        cols.append(cand[j.cpu().numpy().ravel()])
        vals.append(v.clamp(min=0).cpu().numpy().ravel())
    m = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    m.eliminate_zeros()
    return m
