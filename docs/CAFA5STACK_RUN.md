# CAFA5 K4 (stacker) and K6 (report): how to run

New package `src/cafa5stack`; the frozen CAFA5 code (`src/cafa5`) and results (`reports/cafa5`) are only called. Data in `data_cafa5stack/`,
results in `reports/cafa5stack/`, the report in `reports/cafa5/REPORT.md`.

## What it does

1. **Folds** (`cafa5stack.folds`): MMseqs2 clusters of the training proteins (30% identity, coverage 0.8), whole clusters assigned to 5 folds; a sample of
   40,000 annotated proteins (8,000 per fold) is what the stacker is trained on.
2. **Out-of-fold scores** (`cafa5stack.oof`): for every fold, each component is trained on the other four folds and scores the sample of the fold:
   `mlp` (frozen `cafa5.mlp` code, 3 seeds), `knn` (cosine on ProtT5, k = 3), `blast` (MMseqs2 best hits, identity as score), `net` (frozen `net_full`
   with the labels of the fold hidden), `gnn` (the frozen `cafa5.gnn.main` with the labels of the fold hidden, 1 seed; `gnn_go` is available but not in the
   stack by default).
3. **Components for the evaluation proteins** (`run targets`): `knn` and `blast` computed the same way on all training proteins; `mlp`, `net`, `gnn` and the
   non-experimental annotations are the frozen runs' predictions.
4. **Stacker** (`run fit`): candidates = union of the components' top 200 terms; features = scores, scores relative to the protein's best, max / mean / support,
   rank, term frequency, IA, depth, has-network; one gradient-boosting model per aspect; scores propagated up the ontology with the maximum.
   Leave-one-fold-out check on the sampled proteins with the evaluator's metric (`cafa5stack.metrics`, equal to CAFA-evaluator-PK on a test ontology),
   paired bootstrap against the best single component and against the track's mean fusion. **Rule fixed before any run:** an aspect uses the stacker only if it
   beats both (paired p < 0.05); otherwise it keeps the mean fusion. Output: `stack` and `stack_all` (0.8 stacker + 0.2 non-experimental annotations, the
   weight one of five equal components has in the track's fusions).
5. **Final scoring** (`run score`): the evaluator on the final ground truth, once for each of the two files; logged in `reports/cafa5/final_runs.log`.
6. **Report** (`cafa5stack.report`): `reports/cafa5/REPORT.md`: ranking score and the nine cells with 95% bootstrap intervals for every model whose
   predictions are on disk, paired differences, network gain on proteins with and without a STRING network, the stacker's internal check, what is comparable.
   A cell whose protein-level number differs from the evaluator's by more than 0.002 gets no interval and is flagged.

## Order (login node)

Needs the frozen CAFA5 runs done first (embeddings, `mlp`, `net`, `gnn`, with the taxon mapping; `scripts/slurm/submit_cafa5.sh`), STRING files, and `mmseqs` on the PATH.

```bash
git pull
scripts/slurm/submit_cafa5stack.sh --dry-run            # what would be submitted
scripts/slurm/submit_cafa5stack.sh                       # folds, 25 out-of-fold jobs, targets, fit: no ground truth is read
```
Read `reports/cafa5stack/internal.tsv`, `internal_paired.tsv` and `use_stack.tsv`. Only then the single look at the final ground truth and the report:
```bash
scripts/slurm/submit_cafa5stack.sh --skip folds,oof,targets,fit --with-final
```
(or run `--with-final` in the first call: `score` then waits for `fit`).

Pieces can be run alone: `python -m cafa5stack.folds`, `python -m cafa5stack.oof mlp --fold 0`, `python -m cafa5stack.run fit`,
`python -m cafa5stack.report --models mlp gnn stack` (a few models), `python -m cafa5stack.report --tables-only` (rewrite `REPORT.md` from the saved tables).
`--components mlp,knn,net` on the submit script leaves out components (their OOF jobs and their place in the stack; pass the same list to `run fit --components`).

## Cost (estimates, not measured)

Folds: MMseqs2 clustering of 142k sequences, under an hour. OOF: mlp 5 x minutes; knn minutes; blast and net: hours each (MMseqs2 search, graph build once,
cached in `data_cafa5stack/graphs.npz`); gnn: 5 jobs of one seed, each about a third of the frozen 3-seed run (hours). Fit: 3 aspects x 6 gradient-boosting
fits on up to about 12 million candidate rows, hours; 160 GB of memory requested. The report needs the prediction files of all models in memory per cell.

## Limits

* The stacker's check uses ground truth built from the training labels (propagated with the CAFA5 relation set) and no known terms: it picks between models, it
  is not comparable with the official cells.
* OOF `gnn` and `mlp` runs use fewer seeds than the frozen target predictions (1 against 3 for the GNN): the target scores are a little smoother than the ones the
  stacker learned on.
* The non-experimental annotations cannot be an out-of-fold component (they exist only for the evaluation proteins in the released baseline), so they join after the
  stacker with a fixed weight.
* Not run on real data when this was written: the pieces are tested on toy data and the metric against the evaluator itself (`tests/test_cafa5stack.py`).

## BPO-first extension (new code only)

The opt-in extension in `src/cafa5stack/extensions/` adds an adaptive ProtT5 neighbourhood, an InterPro OOF component, GOA
non-experimental annotation features, a per-taxon calibration A/B, and a hybrid classifier/link-predictor plan. It writes
only to `data_cafa5stack/ext/` and `reports/cafa5stack_ext/`; see [CAFA5STACK_EXT_RUN.md](CAFA5STACK_EXT_RUN.md).
