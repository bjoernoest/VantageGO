# K7: controls and analyses for the referee report

Everything from the repository root on the login node, in the `gobp` environment. Nothing of the frozen tracks is edited or rewritten:
the controls write to `reports/cafa5ctrl/`, the analyses to `reports/cafa5/review/`, `paper_cafa5/figures/fig2_forest.*` and
`paper_cafa5/tables/table1_bpo.tex`.

## 1. Smoke test (one GPU job, minutes)

```bash
bash scripts/slurm/submit_cafa5ctrl.sh --smoke
```

Runs every GNN variant for 2 epochs on ~5,000 proteins of the largest species. Each prints `smoke test ok`.

## 2. Everything

```bash
bash scripts/slurm/submit_cafa5ctrl.sh --dry-run     # prints the sbatch calls
bash scripts/slurm/submit_cafa5ctrl.sh               # add --with-esm for the second language model (ESM-2, downloads ~2.5 GB)
```

| job | resources | what | answers |
|---|---|---|---|
| `cafa5ctrl_graphs` | CPU 16, 128 GB | builds every graph variant, checks the rebuilt graph equals the frozen one, `graph_variants.tsv` | (gate for the GNN jobs) |
| `cafa5ctrl_gnn_ref` | GPU | the frozen GNN again, per-seed files kept | S4 seeds, S9 run-to-run |
| `cafa5ctrl_gnn_empty` | GPU | same model and training, no edges | M6 |
| `cafa5ctrl_gnn_rewired` | GPU | both graphs rewired, every protein's degree kept | M6 |
| `cafa5ctrl_gnn_clean` | GPU | STRING without database and text mining | S3, H4 |
| `cafa5ctrl_gnn_randrm` | GPU | as many random edges removed per genome as `clean` removes | S3 |
| `cafa5ctrl_gnn_noprof` / `_nolabel` | GPU | without the shared-partner relation / the neighbour-label term | design claims |
| `cafa5ctrl_mlp_ref` | GPU | the frozen MLP again, per-seed files kept | S4 |
| `cafa5ctrl_esm_*` | GPU (`--with-esm`) | ESM-2 embeddings, then the MLP and the GNN on them | M1 |
| `cafa5ctrl_review` | CPU 16, 160 GB, after all (afterany) | `paper_cafa5/paper_review.py`: new fusions, MMseqs2 identity, all contrasts, figure, table, `REVIEW.md` | everything else |

`--skip clean,randrm` etc. leaves jobs out. The analyses alone, at any time: `python paper_cafa5/paper_review.py` (one CPU job) or
`--local` on an interactive node; `--only figure,table,summary` needs no job.

## 3. Read the results

1. `reports/cafa5ctrl/graph_variants.tsv`: `equals_frozen_graph` must be True for `full`; the edge counts of `clean` and `randrm` match.
2. `reports/cafa5/review/gnn_check.md`: which GNN file the fusions and the evaluator's numbers belong to.
3. `reports/cafa5/review/REVIEW.md`: every number of the revision plan, item by item.
4. `paper_cafa5/figures/fig2_forest.pdf` and `paper_cafa5/tables/table1_bpo.tex` for the paper.

## 4. Is the GNN's lead architecture? (`cafa5ctrl.arch`)

The GNN without edges is already 0.008 above the MLP. `src/cafa5ctrl/arch.py` asks which of the four differences between the
two models carries that (output bias at the log prior; one model for three aspects with the GNN's training loop; the 512-d
input layer; the two residual LayerNorm layers) and whether the GNN's fusion gain survives when the fusion's sequence model
already has the GNN's architecture. Variants, contrasts and reading rules are in the module docstring; commit it and record
the plan before anything runs:

```bash
python -m cafa5ctrl.arch plan > reports/cafa5ctrl/arch_plan.txt      # commit this file too
bash scripts/slurm/submit_cafa5ctrl_arch.sh --smoke                  # the joint variants for 2 epochs on one species
bash scripts/slurm/submit_cafa5ctrl_arch.sh --dry-run
bash scripts/slurm/submit_cafa5ctrl_arch.sh                          # 4 GPU trainings + fusions (CPU), then the report
```

| job | resources | what |
|---|---|---|
| `cafa5ctrl_arch_mlp_prior` | GPU | a1: the frozen MLP, output bias at the log prior |
| `cafa5ctrl_arch_joint_mlp` | GPU | a2: one model for three aspects, the GNN's loop, MLP trunk (empty graph) |
| `cafa5ctrl_arch_joint_res0` | GPU | a3: as a2 with the GNN's 512-d input layer, no residual layers |
| `cafa5ctrl_arch_joint_mlp_noprior` | GPU | a2 without the prior |
| `cafa5ctrl_arch_fuse` | CPU 16, 128 GB | ten mean fusions with the MLP or the GNN without edges (`gnn_empty`) as sequence model |
| `cafa5ctrl_arch_report` | CPU 16, 160 GB, after all (afterany) | paired bootstrap of every contrast -> `reports/cafa5ctrl/arch/REPORT.md` |

The rungs a0 (frozen MLP), a4 (`gnn_empty`) and the GNN are existing runs; the fusions need no training. Read
`REPORT.md`: the verdict lines apply the fixed rules (a rung matters if its step exceeds the run-to-run spread, 0.002 on
the ranking score and 0.004 on LK BPO, and its interval excludes 0; the difference of differences says how much of the
fusion's +0.018 the architecture accounts for).

## 5. How does the GNN use its neighbours? (`cafa5ctrl.neighbours`)

Three things were never tested on CAFA5: one hop against two (the frozen GNN has two message-passing layers; only the
thesis's E21_L1 had one, a single seed on its own validation data: 0.362 against about 0.37 for the two-layer models), attention over single neighbours
(the thesis's E34 ran only in the thesis pipeline, level with its mean-aggregation control), and term-conditioned
neighbour attention (the thesis's E44 never ran: its base E38a needed out-of-fold inputs that were not built).
`src/cafa5ctrl/neighbours.py` runs each on CAFA5 with the frozen `cafa5.gnn.main` and only the network swapped; E34 is
scaled to start exactly as `gnn_att` and the reranker to start exactly as the GNN, so each contrast isolates one change.
Variants, contrasts and reading rules are in the module docstring; commit it and record the plan first:

```bash
python -m cafa5ctrl.neighbours plan > reports/cafa5ctrl/neighbours_plan.txt   # commit this file too
bash scripts/slurm/submit_cafa5ctrl_neighbours.sh --smoke                      # every variant for 2 epochs on one species
bash scripts/slurm/submit_cafa5ctrl_neighbours.sh --dry-run
bash scripts/slurm/submit_cafa5ctrl_neighbours.sh                              # 5 GPU trainings, then the report
```

| job | resources | what |
|---|---|---|
| `cafa5ctrl_nbr_gnn_1hop` | GPU | the frozen GNN with one message-passing layer (first-degree neighbours only) |
| `cafa5ctrl_nbr_gnn_e34` | GPU, 36 h | `gnn_att` with attention over single neighbours (q.k + c log w per edge, starts as the weighted mean) |
| `cafa5ctrl_nbr_gnn_rerank` | GPU | E44: the frozen GNN plus attention over the 30 strongest neighbours with a query from the protein and each of its top 200 terms |
| `cafa5ctrl_nbr_gnn_rerank_blind` | GPU | E44b: the same without the term in the query |
| `cafa5ctrl_nbr_gnn_rerank_shuffle` | GPU | E44s: the query uses another candidate term of the same protein |
| `cafa5ctrl_nbr_report` | CPU 16, 160 GB, after all (afterany) | paired bootstrap of every contrast -> `reports/cafa5ctrl/neighbours/REPORT.md` |

References are existing runs: `gnn`, `gnn_empty` (no edges) and `gnn_att` (attention over relations, the base of E34).
Read `REPORT.md`: the second hop matters if gnn - gnn_1hop exceeds the spread with an interval excluding 0, and the share of
the graph effect one hop reaches is printed; E34 helps if gnn_e34 - gnn_att does; the reranker is *term-specific* only if it
beats the GNN and both controls, otherwise a gain is protein-specific weighting. `gnn_e34` scores every STRING edge in each
step (checkpointed chunks); if it runs out of GPU memory, rerun it with `NBR_TRAIN_ARGS="--edge-chunk 1000000"`.
`python -m cafa5stack.extensions.explain` (CAFA5STACK_EXT_RUN.md 3.10) shows, per prediction, how many neighbours carry the
network part: one informative neighbour diluted in a large neighbourhood is the case these variants address.

## 6. One heterogeneous graph: which edge types add value? (`cafa5ctrl.hetero`)

Proteins, GO terms and InterPro entries are nodes of one graph; STRING, ortholog (reciprocal best hits across species,
`cafa5ctrl.orthologs`), protein-InterPro and protein-GO annotation edges are switchable edge types, and information passes over
all of them before the protein-term score is computed. The model, the leakage rule (a loss protein's own annotation edges are
removed from the graph in each step; evaluation proteins' at prediction), the ten variants, the contrasts and the reading rules
are in the module docstring. Commit and record the plan before anything runs:

```bash
python -m cafa5ctrl.hetero plan > reports/cafa5ctrl/hetero_plan.txt   # commit this file too
bash scripts/slurm/submit_cafa5ctrl_hetero.sh --smoke                 # h_none and h_all for 2 epochs on one species
bash scripts/slurm/submit_cafa5ctrl_hetero.sh --dry-run
bash scripts/slurm/submit_cafa5ctrl_hetero.sh                         # orthologs (CPU), 10 GPU trainings, 2 fusions, the report
```

| job | resources | what |
|---|---|---|
| `cafa5ctrl_het_orthologs` | CPU 16, 128 GB | MMseqs2 all-against-all over every CAFA5 protein -> `data_cafa5ctrl/orthologs.npz`, `reports/cafa5ctrl/hetero/orthologs.json`; skipped if the file exists |
| `cafa5ctrl_het_h_none` | GPU | the GO graph in the head only, no other edges |
| `cafa5ctrl_het_h_<edge type>` | GPU | one edge type: `string`, `ortholog`, `interpro`, `annotation` (ortholog waits for the orthologs job) |
| `cafa5ctrl_het_h_all` | GPU | all four edge types, per-seed files kept |
| `cafa5ctrl_het_h_all_no_<edge type>` | GPU | all but one |
| `cafa5ctrl_het_fuse` | CPU 16, 128 GB, after h_all | `fx_h_all` (mlp, blast, knn, h_all), `fx_all_h_all` (+ non-exp. annotations) |
| `cafa5ctrl_het_report` | CPU 16, 160 GB, after all (afterany) | paired bootstrap -> `reports/cafa5ctrl/hetero/{REPORT.md,edges.tsv,scores.tsv,contrasts.tsv}` |

Needs `data_cafa5ext/processed/interpro.npz` (K5, `python -m cafa5ext.interpro download && build`) and `mmseqs` on the PATH.
Read `edges.tsv`: per edge type, "alone" (h_X - h_none) and "given the other three" (h_all - h_all_no_X) on the ranking score
(Holm over the eight) and LK BPO; an edge type adds value if its difference exceeds the run-to-run spread with an interval above 0.
"Alone but not given the rest" means the other edges carry the same information. `h_all - gnn_go` answers whether one graph beats
two graphs joined by the score; the fusion rows whether the heterogeneous model is a better fourth component than the frozen GNN.

## Rules

* Every control is one frozen configuration, trained and scored once; every look is a line in `reports/cafa5ctrl/final_runs.log`.
  The variants were fixed before any of them ran (this file, `src/cafa5ctrl/gnn_ctrl.py`).
* The rewiring and the random removal use seed 0 (`--graph-seed`); the training seeds are those of the frozen GNN (0, 1, 2).
* Known terms in PK: the evaluator removes them from predictions and ground truth *after* the 500-term cap, so a model that spends
  slots on them is penalised only through the cap (`pk_slots.tsv`).
