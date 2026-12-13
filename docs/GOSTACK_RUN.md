# ProtBoost's missing parts on the extension stacker (`cafa5stack.extensions.gostack`)

ProtBoost (CAFA5 rank 2) differs from our extension stacker (`ext_plus`) in four ways. All four are now implemented on top of
`ext_plus`, with the same components (mlp, knn, blast, net, gnn, interpro, knn_adapt), the same GOA 216 evidence features, the same
taxon groups and the same out-of-fold proteins, so every difference is measured against `ext_plus` itself.

| ProtBoost part | here | module |
|---|---|---|
| hierarchy-propagated versions of every model's score | per component: max over the term and its descendants, max over the parents, max over the children, as stacker features | `hierarchy.candidate_features` |
| GO-graph stacking (graph network over GO, one node per protein and term) | node features per component (logit, max-up, min-down, present flag), GOA evidence, term frequency / IA / depth, a learned 8-d term embedding; layers with parent mean, child mean and child max; BCE | `gcn_stack` |
| min / max propagation post-processing | `w * max-propagated + (1 - w) * min-propagated`, `w` chosen on the out-of-fold proteins from {1, 0.7, 0.5, 0.3} (1 = today's rule) | `hierarchy.blend` |
| model diversity (ProtT5 + ESM-2 + taxon) | the frozen MLP on ProtT5 and ESM-2 side by side (`mlp_cat`) or on ESM-2 alone (`mlp_esm2`), out of fold, as an extra component | `diversity` |

| Py-Boost (multi-output gradient boosting on ProtT5 + taxon, ~4,500 terms) | `pyboost`: one tree per round for all terms of an aspect, split search on a random projection of the gradients (SketchBoost), leaf values on the full gradients; the `py_boost` package when CuPy works, otherwise this module's own PyTorch booster; top 3000 BPO / 1000 MFO / 500 CCO terms, ProtT5 (or `--input cat`) + one-hot of the 30 most frequent taxa | `pyboost` |

Not ported: ProtBoost's conditional-probability models.

`scripts/slurm/submit_cafa5_gostack.sh --pyboost-check` first: a toy multilabel problem where the booster must beat the prior clearly and
come near or above logistic regression (both backends if CuPy works). `--pyboost` then runs five fold jobs and the targets before the
fits, in a separate run `x_pyboost` (with `--diversity` too: `x_mlp_cat_pyboost`). `PYBOOST_ARGS="--backend torch"` forces the own
booster, `"--input cat"` uses ProtT5 | ESM-2.

## Variants and files

`fit` (one job per aspect) computes, leave one fold out, `plus` (= ext_plus), `plus_go` (+ hierarchy features), `gcn` (the GO-graph
stacker on the terms with >= 10 training proteins, closed under ancestors; `plus_go` on the rest) and `mean` (of the two), each with its
best post-processing weight; the paired bootstrap against `plus` (w = 1) is in `reports/cafa5stack_ext/gostack/paired_<aspect>.tsv`.
No ground truth is read before `score`.

`predict` writes `go_pp` (plus + post-processing: what post-processing alone adds), `go_plus`, `go_gcn`, `go_mean` and `gostack` (per
aspect the variant with the highest out-of-fold wFmax; rule fixed before any run). `score` scores each once (logged in
`reports/cafa5/final_runs.log`) and writes `RESULTS.md` next to the existing `ext_plus` and `extension_fused` rows.

The diversity run (`--diversity`) is separate (`--tag div`, below `gostack/div/`): its reference `plus` includes the extra component,
so `div/plus` vs `plus` is what the extra MLP adds and `div/gostack` vs `gostack` the same on top of everything else.

## Running it (login node, repository root, after committing)

```bash
python -m pytest tests/test_gostack.py -q                       # 8 tests; the 2 GO-graph ones need torch
scripts/slurm/submit_cafa5_gostack.sh --smoke                   # CCO, 2 folds, small models; writes below smoke/ only
scripts/slurm/submit_cafa5_gostack.sh                           # 3 fits (GPU), predict, score
scripts/slurm/submit_cafa5_gostack.sh --no-gcn                  # without the GO-graph stacker, CPU only
scripts/slurm/submit_cafa5_gostack.sh --diversity cat           # + ProtT5|ESM-2 MLP (5 fold jobs + targets first), run "div"
```

Needs what the extension stacker needed: the out-of-fold components incl. `interpro` and `knn_adapt`, `data_cafa5stack/ext/targets`
and the evidence matrices; `--diversity` also needs the ESM-2 embeddings of `cafa5ctrl.esm` (`cafa5ctrl_esm_embed`).

Resources: a fit job holds one aspect's candidate tables (BPO: tens of millions of rows) and trains 2 x 6 gradient-boosting models,
6 GO-graph stackers, and 4 x 4 post-processing evaluations; the defaults ask for the site's GPU memory and 36 hours.

Reading rule as the paper: a difference counts only if it exceeds the run-to-run spread and the paired interval excludes 0.
