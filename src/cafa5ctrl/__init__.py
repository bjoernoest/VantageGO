"""K7: controls for the claim that the STRING network helps (CAFA5RUN of the referee report, CAFA5CTRL_RUN.md).

The frozen GNN (``cafa5.gnn``) is rerun with exactly one thing changed: its graph (empty, rewired, without STRING's database and
text-mining channels, or with as many random edges removed), its shared-partner relation, or its neighbour-label term. The frozen
pipeline runs unchanged with single functions swapped (as ``cafa5ext.gnn_att`` does), so data, labels, architecture, relation dropout,
optimiser, seeds and evaluation are identical by construction. Nothing under ``src/cafa5`` or ``reports/cafa5`` is edited or written;
outputs go to ``reports/cafa5ctrl`` and every look at the final ground truth is appended to ``reports/cafa5ctrl/final_runs.log``.
"""

from cafa5 import ROOT

REPORTS = ROOT / "reports" / "cafa5ctrl"
DATA = ROOT / "data_cafa5ctrl"  # derived inputs too big for git (data_*/ is ignored), e.g. the ortholog edges
