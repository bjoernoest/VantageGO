"""Opt-in CAFA5 stacker extensions (new code only; the frozen stacker and reports stay unchanged).

BPO is the primary objective. The package adds:

* ``adaptive``  : kNN transfer with a per-protein neighbour count chosen from a small grid by leave-one-out
  agreement with the protein's own sequence neighbourhood (an "adaptive RAG" style retrieval gate);
* ``interpro``  : OOF scores of the InterPro-only MLP control (0.4838) as a stacker component;
* ``evidence``  : non-experimental GOA features built from CAFA5-era files, with the release pinned in a sidecar
  manifest; every row is filtered by release and annotation date;
* ``hybrid``    : a rare-term link-prediction head blended with a linear classifier for known terms, with the
  blend weight chosen on OOF wFmax for BPO (and independently for the other aspects);
* ``retrieval`` : adaptive retrieval as a gate: soft and confidence-scaled ProtT5 transfer by similarity band, retrieval-confidence
  features for the stacker, and a guarded single CAFA5 scoring (``scripts/slurm/submit_cafa5_retrieval.sh``);
* ``zero_shot`` : protein-term link prediction for terms with few or no training proteins (v2; v3 options for the
  unseen-term prior, simulated-unseen training, rich term text, seeds and cross-fold tail calibration; v4 weak labels);
* ``weak``      : zero-shot v4: CAFA5-era non-experimental annotations as weak labels (cell and neighbour features,
  masked annotation input, auxiliary loss on the hidden weak labels; ``scripts/slurm/submit_zs4.sh``, ``ZS4_RUN.md``);
* ``zs_hybrid`` : the extension stacker plus zero-shot tail terms behind a parent-capped logistic gate, with a
  pre-declared rule and a single logged CAFA5 scoring;
* ``explain``   : why single predictions are made: neighbours (integrated gradients for the GNN and zero-shot model, exact
  parts for label propagation and kNN), homologs, STRING channels, stacker counterfactuals (``submit_cafa5_explain.sh``);
* ``cross_aspect``: the protein's predicted (or known) MF and CC profile as features of the BP stacker, mapped to BP terms by
  co-annotation, with a pre-declared rule and a single logged CAFA5 scoring (``submit_cafa5_cross_aspect.sh``);
* ``combo``     : pre-declared mean fusions of existing prediction files, each scored once (``submit_cafa5_combo.sh``);
* ``run``       : the separate extension pipeline. It writes below ``data_cafa5stack/ext`` and
  ``reports/cafa5stack_ext`` and never calls ``cafa5stack.run score``.

CAFA5's non-experimental baseline uses GOA release 216 (generated 2023-07-12; see ``cafa5_plan.md``).
The evidence builder refuses a different release unless a caller passes an explicit override.
"""

from cafa5 import ROOT

DATA = ROOT / "data_cafa5stack" / "ext"
REPORTS = ROOT / "reports" / "cafa5stack_ext"
OOF = DATA / "oof"
TARGETS = DATA / "targets"
ASPECTS = ("BPO", "MFO", "CCO")
PRIMARY_ASPECT = "BPO"

# CAFA5 non-experimental baseline: GOA release 216, the last release before the 2023-08-21 deadline.
CAFA5_GOA_RELEASE = 216
CAFA5_GOA_DATE = "2023-07-12"
CAFA5_GOA_URL = "https://ftp.ebi.ac.uk/pub/databases/GO/goa/old/UNIPROT/goa_uniprot_all.gaf.216.gz"
GOA_GRACE_DAYS = 0  # dates in the 2023 GAF can precede the deadline independently of the release's file mtime