"""The GNN with attention over relations + concatenation + gate on the protein side and the LINEAR head (classification).

    python -m cafa5ext.gnn_att --smoke                     # 2 epochs on a few thousand proteins, nothing scored
    python -m cafa5ext.gnn_att [--seeds 3] [--device cuda]  # CAFA5: trained and scored once, outputs in reports/cafa5ext/gnn/gnn_att
    python -m cafa6ext.gnn_att [--seeds 3] [--device cuda]  # CAFA6: component reports/cafa6ext/components/gnn_att.npz (cafa6ext/gnn_att.py)

The third cell of the design with ``cafa5.gnn`` and ``cafa5.gnn_go``:

| protein side                                 | linear head, one column per term | term-as-node dot product |
|----------------------------------------------|----------------------------------|--------------------------|
| residual per-relation messages               | ``cafa5.gnn``                    | (not built)              |
| attention over relations + concat + gate     | **this model**                   | ``cafa5.gnn_go``         |

So ``gnn_go`` against this model isolates the head (term-as-node link prediction against a linear classification layer) and
this model against ``cafa5.gnn`` isolates the protein side (attention + concat + gate against residual messages).

Protein side, exactly that of ``cafa5.gnn_go`` (HinSAGE style, whole graph per step, no neighbour sampling): per relation the
message is ``W_r`` times the confidence-weighted mean of the neighbours' vectors; a learned softmax over the relations (per protein,
from ``[h || message]``) weights them; the protein vector and the aggregated message are concatenated, ``c = [h || agg]``, and the
update is ``h <- LayerNorm(h + dropout(sigmoid(gate(c)) * gelu(upd(c))))``. Head, loss, neighbour-label (guilt-by-association) term,
training, early stopping and prediction are those of ``cafa5.gnn`` and are **not copied**: the frozen pipeline runs unchanged with its
network factory swapped (``use_attention_net``) and its outputs redirected, so data, relation graphs (E45c, E47r), labels, relation
dropout, optimiser and evaluation are identical by construction. Nothing under ``src/cafa5`` or ``reports/cafa5`` is edited or written.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
TAXON_DIM = 32  # as cafa5.gnn


def make_net_att(
    d_in, n_taxa, n_rel, n_out, col_aspect, bias, d=512, layers=2, dropout=0.3, rel_dropout=0.25
):
    """Same signature and interface as ``cafa5.gnn.make_net``: ``relation_mask``, ``graph(x, tax, adjs, use)``, ``logits(h, zs, use)``."""
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.tax = nn.Embedding(n_taxa, TAXON_DIM)
            self.inp = nn.Linear(d_in + TAXON_DIM, d)
            self.rel_l = nn.ModuleList(
                [nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_rel)]) for _ in range(layers)]
            )
            self.att_p = nn.ModuleList([nn.Linear(2 * d, d // 4) for _ in range(layers)])
            self.att_q = nn.ModuleList([nn.Linear(d // 4, 1, bias=False) for _ in range(layers)])
            self.upd = nn.ModuleList([nn.Linear(2 * d, d) for _ in range(layers)])
            self.gate = nn.ModuleList([nn.Linear(2 * d, d) for _ in range(layers)])
            self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
            self.out = nn.Linear(d, n_out)  # the linear head of cafa5.gnn
            with torch.no_grad():
                self.out.bias.copy_(torch.from_numpy(bias.astype(np.float32)))
            self.gamma = nn.Parameter(
                torch.ones(n_rel, 3)
            )  # guilt-by-association weight per relation and aspect
            self.register_buffer("col_aspect", torch.from_numpy(col_aspect.astype(np.int64)))
            self.drop = nn.Dropout(dropout)
            self.rel_dropout = rel_dropout
            self.n_rel = n_rel

        def relation_mask(self):
            if not self.training or self.rel_dropout <= 0 or self.n_rel == 1:
                return [True] * self.n_rel
            use = (torch.rand(self.n_rel) >= self.rel_dropout).tolist()
            return use if any(use) else [True] * self.n_rel

        def graph(self, x, tax, adjs, use):
            h = self.drop(torch.relu(self.inp(torch.cat([x, self.tax(tax)], dim=1))))
            for li in range(len(self.upd)):
                msgs = [self.rel_l[li][r](torch.sparse.mm(adj, h)) for r, adj in enumerate(adjs) if use[r]]
                score = torch.cat(
                    [self.att_q[li](torch.tanh(self.att_p[li](torch.cat([h, m], dim=1)))) for m in msgs],
                    dim=1,
                )
                alpha = torch.softmax(score, dim=1)  # attention over the relations, per protein
                agg = sum(alpha[:, i : i + 1] * m for i, m in enumerate(msgs))
                c = torch.cat([h, agg], dim=1)
                h = self.norm[li](
                    h + self.drop(torch.sigmoid(self.gate[li](c)) * torch.nn.functional.gelu(self.upd[li](c)))
                )
            return h

        def logits(self, h_batch, zs, use):
            out = self.out(h_batch)
            for r, z in enumerate(zs):
                if use[r]:
                    out = out + z * self.gamma[r][self.col_aspect][None, :]
            return out

    return Net()


@contextmanager
def patched(obj, name: str, value) -> Iterator[None]:
    """Temporarily set ``obj.name`` (restored even on an error): how the frozen pipelines are run with another network."""
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def use_attention_net():
    """Context in which ``cafa5.gnn.fit`` (and so ``cafa5.gnn.main`` and ``cafa6.gnn.main``) builds this network."""
    import cafa5.gnn

    return patched(cafa5.gnn, "make_net", make_net_att)


def with_default(argv: list[str] | None, option: str, value: str) -> list[str]:
    argv = list(sys.argv[1:] if argv is None else argv)
    if option not in argv:
        argv += [option, value]
    return argv


def main(argv: list[str] | None = None) -> int:
    """CAFA5: ``cafa5.gnn.main`` with this network, outputs in ``reports/cafa5ext`` and the prediction file checked before scoring."""
    import cafa5
    import cafa5.evaluate as ev
    import cafa5.gnn as gnn
    from cafa5ext import REPORTS, checks

    argv = with_default(argv, "--name", "gnn_att")
    original = ev.evaluate

    def guarded(pred, out, *a, **k):
        if checks.report(checks.check_predictions(Path(pred))):
            raise SystemExit("the prediction file failed its checks; nothing was scored")
        return original(pred, out, *a, **k)

    REPORTS.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        stack.enter_context(use_attention_net())
        stack.enter_context(patched(cafa5, "REPORTS", REPORTS))
        if "--smoke" not in argv:  # a smoke test scores nothing
            stack.enter_context(patched(ev, "evaluate", guarded))
        return gnn.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
