"""CAFA5 track, K8: the heterogeneous knowledge-graph GNN (the thesis study's E33, ported to CAFA5).

One graph with four node types, and messages that pass between all of them:

* **proteins**: ProtT5 + taxon, linked by STRING v11.5 (combined score >= 400) and the shared-partner graph (as ``cafa5.gnn``),
  optionally by their ProtT5 nearest neighbours;
* **GO terms**: every term of the three aspects, linked by the ontology (parent / child);
* **InterPro entries**: release 94.0 (2023-05-09), linked to the proteins that match them;
* **annotation edges** protein - GO term: the experimental training annotations (Kaggle ``train_terms``, t0) and the
  non-experimental ones of GOA 216 (2023-07-12; IEA, homology-based ISS/ISO/..., phylogenetic IBA/IBD), one relation per
  source. Only the most specific terms become edges; the ontology layers carry them upwards.

Everything is dated before the CAFA5 prediction deadline (2023-08-21). ``cafa5`` (the frozen track) is imported read-only;
output goes to ``reports/cafa5het/`` only. See ``CAFA5HET_RUN.md``.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports" / "cafa5het"
ASPECTS = ("BPO", "MFO", "CCO")
