"""CAFA5 K4 (stacker) and K6 (report), built beside the frozen CAFA5 track (``src/cafa5``, ``reports/cafa5``), which is only called.

* ``metrics``  : the CAFA-evaluator-PK weighted Fmax per protein, with bootstrap confidence intervals and paired differences
* ``folds``    : homology-grouped folds of the training proteins (MMseqs2 clusters) and the protein sample the stacker is trained on
* ``oof``      : out-of-fold scores of the components (MLP, ProtT5 kNN, MMseqs2 best hits, STRING label propagation, GNN)
* ``stack``    : candidate terms, features, the gradient-boosting stacker, prediction files
* ``run``      : stages of the pipeline: the components for the evaluation proteins (``targets``), ``fit``, ``score``
* ``report``   : ``reports/cafa5/REPORT.md`` (K6)

Data in ``data_cafa5stack/``, results in ``reports/cafa5stack/``. ``CAFA5STACK_RUN.md`` has the run order.
"""

from cafa5 import ROOT

DATA = ROOT / "data_cafa5stack"
REPORTS = ROOT / "reports" / "cafa5stack"
OOF = DATA / "oof"
