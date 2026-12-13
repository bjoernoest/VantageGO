# CAFA5 BPO-first extension: methods, interpretation and cluster runbook

This is the runbook for the **opt-in extension** to the CAFA5 stacker. It covers every module under
`src/cafa5stack/extensions/`, what it is for, what it writes, how to read the result, and how to submit the
production jobs to the Slurm cluster.

The extension is deliberately separate from the frozen CAFA5 work:

| | frozen track | this extension |
|---|---|---|
| code | `src/cafa5`, `src/cafa5stack` | `src/cafa5stack/extensions/` |
| data | `data_cafa5/`, `data_cafa5stack/` | `data_cafa5stack/ext/` |
| results | `reports/cafa5/`, `reports/cafa5stack/` | `reports/cafa5stack_ext/` |
| Slurm entry point | `scripts/slurm/submit_cafa5.sh`, `submit_cafa5stack.sh` | `scripts/slurm/submit_cafa5stack_ext.sh` |
| final ground truth | only the frozen, logged score stage | only `cafa5ext_score`, and only with `--with-final` |

BPO is the primary objective; MFO and CCO are secondary. No extension stage edits a frozen model, prediction,
OOF matrix, report, or `final_runs.log`. All new outputs are additive.

## 1. What is ready to submit, and what is not

### New submission scripts

Yes. There are two dedicated Slurm scripts for this extension, plus the job wrapper:

* `scripts/slurm/submit_cafa5stack_ext.sh` — **the submission entry point**. Submit this, not the `sbatch`
  files directly.
* `scripts/slurm/stages_cafa5stack_ext.sh` — the implementation of each stage.
* `scripts/slurm/stage_cafa5stack_ext.sbatch` — the per-job wrapper that loads `env.sh`, activates the `gobp`
  environment and calls the stage script.

These are **new scripts**; the frozen `submit_cafa5stack.sh`, `stages_cafa5stack.sh` and `stage_cafa5stack.sbatch`
remain the entry points of the frozen stacker. The extension submitter has the same `--dry-run`, `--skip`,
`--folds`, `--run-id` and environment conventions as the other Slurm scripts in the repository.

### The main Slurm chain

`submit_cafa5stack_ext.sh` submits:

1. `cafa5ext_checks`
2. per fold: `cafa5ext_adapt_<f>`, `cafa5ext_interpro_<f>`
3. `cafa5ext_adapt_select`
4. `cafa5ext_evidence`
5. `cafa5ext_targets`
6. `cafa5ext_fit`
7. `cafa5ext_predict`
8. `cafa5ext_fuse`
9. optional `cafa5ext_score` with `--with-final`

The dependency chain is encoded in `logs/<run-id>/jobs.tsv`, so no stage starts before its inputs exist.
`cafa5ext_score` is the only stage that reads final ground truth and is not submitted unless `--with-final` is
explicitly given.

### The IC-loss A/B chain

The new IC-weighted BCE experiment is **not a separate submission script**; it is an opt-in part of the same
submission script:

```bash
scripts/slurm/submit_cafa5stack_ext.sh --with-ic-loss
```

This adds `cafa5ext_ic_<f>` for each fold and a final `cafa5ext_ic_eval`. It is independent of the stacker
jobs, reads no final ground truth, and is the recommended way to run the loss experiment.

### Local / experimental modules

The following are **not** part of the main Slurm chain:

| module | how to run now | status |
|---|---|---|
| `zero_shot` | Slurm: `--with-zero-shot --zs-run-id zs1`; local: `python -m cafa5stack.extensions.zero_shot --fold 0 --device cuda --run-id zs1`, then `--evaluate --run-id zs1` | OOF/AP + wFmax evaluation; `--final` writes evaluation-protein predictions; scored on CAFA5 by `scripts/slurm/submit_cafa5_zeroshot.sh` (section 3.7.1) |
| `hybrid` | `python -m cafa5stack.extensions.hybrid fit --fold 0` | local OOF blend; not wired into Slurm or final target predictions |
| `calibration` | `python -m cafa5stack.extensions.calibration --components mlp,knn,blast,net,gnn` | local standalone A/B; its taxon features are also exercised by `cafa5ext_fit` through `plus` vs `plus_no_taxon` |
| `term_features` | `python -m cafa5stack.extensions.term_features --source auto` | helper for `zero_shot`; can pre-build/cache term embeddings |
| `zs_hybrid` | `python -m cafa5stack.extensions.zs_hybrid oof --base ext_plus --zs-run v3` (needs `run fit --only plus --save-oof`) | gated open-vocabulary hybrid on the extension stacker; pre-declared rule in `decision.json`; one logged look via `zs_hybrid score` (section 3.7.2) |
| `paper_cafa5/zero_shot_profile.py` | `python paper_cafa5/zero_shot_profile.py --run v2` (laptop) | where the zero-shot model works: lift by GO property, adjusted model, LaTeX table (section 3.7.3) |
| `explain` | Slurm: `scripts/slurm/submit_cafa5_explain.sh` (first `--smoke`); local: `python -m cafa5stack.extensions.explain cases`, then `exact` / `gnn` / `zero-shot` / `stacker` / `report` | why single predictions are made: neighbours, homologs, components, STRING channels; no ground truth unless `report --mark-truth` (section 3.10) |

Do not submit these as final models until their outputs and OOF results have been checked. `zero_shot` (run id `v2`,
whose out-of-fold results are in `reports/cafa5stack_ext/zero_shot/v2/`) has a final path of its own, section 3.7.1, for
the paper's comparison of fixed term lists and open vocabulary; it is not part of the extension stacker. Use a fresh `--run-id` for each experiment;
run outputs are versioned and never overwrite an earlier run.

## 2. Data and code prerequisites

Everything is read-only except the extension output directories. The expected layout on the cluster is:

```text
net_predict/                              repository root
├── data_cafa5/
│   ├── processed/
│   │   ├── proteins.parquet
│   │   ├── labels_BPO.npz, labels_MFO.npz, labels_CCO.npz
│   │   ├── terms_BPO.tsv, terms_MFO.tsv, terms_CCO.tsv
│   │   ├── x_prott5.npy
│   │   └── x_prott5_missing.npy
│   ├── raw/ ...                          Kaggle/FASTA/taxonomy/STRING inputs
│   └── eval/ ...                         go-basic.obo, IA_t0.tsv, evaluation files
├── data_cafa5ext/
│   └── processed/interpro.npz            required by the InterPro component
├── data_cafa5stack/
│   ├── folds.tsv                         homology-grouped folds and OOF sample
│   ├── graphs.npz                        cached STRING graph, if already built
│   ├── oof/
│   │   ├── rows_fold0.txt ... rows_fold4.txt
│   │   ├── mlp/fold<f>_<aspect>.npz
│   │   ├── knn/fold<f>_<aspect>.npz
│   │   ├── blast/fold<f>_<aspect>.npz
│   │   ├── net/fold<f>_<aspect>.npz
│   │   └── gnn/fold<f>_<aspect>.npz
│   └── targets/
│       └── <component>_<aspect>.npz
├── reports/cafa5/...                     frozen models/predictions, read-only
├── reports/cafa5stack/...                frozen stacker, read-only
└── scripts/slurm/site.env                optional cluster-specific settings
```

The prerequisite pipeline is:

1. **Frozen CAFA5 data and models** (`CAFA5_RUN.md`, `scripts/cafa5_prep.sh`,
   `scripts/slurm/submit_cafa5.sh`). This creates the processed labels/terms, ProtT5 embeddings, STRING
   inputs, and frozen models.
2. **Frozen CAFA5 stacker** (`CAFA5STACK_RUN.md`, `scripts/slurm/submit_cafa5stack.sh`). This creates
   `data_cafa5stack/folds.tsv`, the five fold files, frozen OOF components and frozen target components.
3. **InterPro matrix** (`CAFA5EXT_RUN.md`, `scripts/slurm/submit_cafa5ext.sh`, or
   `python -m cafa5ext.interpro download/build`). This creates `data_cafa5ext/processed/interpro.npz`, used
   by the extension's InterPro component.
4. **GOA 216 annotation file (2023-07-12)**: the CAFA5-era snapshot for the *new* OOF evidence features.
   The extension searches `data_cafa5/raw/goa/216/goa_uniprot_all.gaf.216.gz`, `data_cafa5/raw`,
   and its own evidence cache (plus a recursive fallback under `data_cafa5/`).
   `CAFA5_GOA_FILE=/path/to/goa_uniprot_all.gaf.216.gz` is an explicit override. It downloads only when no
   shared/cached file exists. `--no-download` forbids the login-node fetch. Already-built compliant evidence
   matrices skip `cafa5ext_evidence` entirely.

   **The existing CAFA5 tracks do not need a GOA-based rerun.** The frozen fusions use the released CAFA5
   `all_evidence.tsv`, which is the official non-experimental baseline. That file covers evaluation proteins
   only, so it cannot supply OOF features. GOA 216 is used only to build the *new* extension's training/OOF
   annotation features consistently with that baseline. Do not replace the frozen inputs or rerun frozen
   models with a different GOA snapshot.
5. **Taxonomy**: `nodes.dmp` for taxon groups. If it is absent, the taxon features fall back to group
   `unknown` only in the sense that no lineage information is available; the run should be checked before
   drawing a taxon conclusion.
6. **Tools**: `mmseqs` for the frozen folds/BLAST components, and a GPU-enabled `gobp` Python environment for
   InterPro, GNN-GO-based experiments and target prediction. The submitter sources `scripts/slurm/config.sh`
   and `site.env` exactly like the other Slurm submissions.

`cafa5ext_checks` fails early if the core CAFA5 inputs or frozen fold files are missing. Check that
`data_cafa5stack/ext/` and `reports/cafa5stack_ext/` are the only intended new output roots.

## 3. Components and what they do

### 3.1 Adaptive ProtT5 neighborhood — `extensions.adaptive`

**Intention.** The frozen kNN always uses three neighbors. A protein in a dense family may benefit from more;
a unique protein may be harmed by distant neighbors. The adaptive version is analogous to an adaptive-RAG
retrieval gate: keep the neighbors whose cosine similarity is within `delta` of the best hit, capped at 64,
with at least one neighbor.

**Method.**

* Candidate deltas: `0.02, 0.05, 0.10, 0.20, 0.40`.
* All five candidates are computed per fold.
* For each fold, one delta is selected using **other folds only** (`cafa5ext_adapt_select`).
* Scores are similarity-weighted neighbor-label transfer, restricted to top-200 terms per protein.
* Final target prediction uses the median of the selected deltas, not the held-out fold's own choice.

**Outputs.**

```
data_cafa5stack/ext/oof/knn_adapt_candidates/fold<f>_<aspect>_d<delta>.npz
data_cafa5stack/ext/oof/knn_adapt/fold<f>_<aspect>.npz
data_cafa5stack/ext/oof/knn_adapt/selection.json
```

**Interpretation.** `selection.json` shows the chosen delta and the other-fold wFmax by delta. A larger
delta means more neighbors; a smaller delta means a tighter neighborhood. The stacker's `plus` versus
`plus_no_*` ablations matter more than the raw kNN matrix: the question is whether adaptive retrieval adds
information beyond the frozen `knn`.

### 3.2 InterPro-only component — `extensions.interpro`

**Intention.** Add a component whose input is not ProtT5. It is the K5 InterPro-only MLP control (0.4838),
included without ontology axioms and without zero-shot terms so that it measures independent InterPro signal
rather than DeepGOZero's benchmark behavior.

**Method.**

* Binary/sparse InterPro vector to a 1024-unit MLP (`cafa5ext.dgz` with `el_weight=0`).
* Terms need at least 10 training proteins.
* Three seeds are averaged.
* OOF uses only the other folds; targets use all training proteins.

**Outputs.**

```
data_cafa5stack/ext/oof/interpro/fold<f>_<aspect>.npz
data_cafa5stack/ext/targets/interpro_<aspect>.npz
```

**Interpretation.** It is a stacker component, not a replacement for the frozen stacker. Its contribution
is visible in `plus_minus_base` together with adaptive kNN and in the ablations; it is not scored as a
separate final model.

### 3.3 Non-experimental annotations — `extensions.evidence`

**Intention.** Give the stacker access to the same kind of non-experimental GOA annotation signal that helped
the frozen fusions, but in a way that is available for training/OOF proteins. The released `all_evidence.tsv`
covers evaluation proteins only and therefore cannot be an OOF feature.

**Snapshot and date compliance.** CAFA5's GOA release is **216, 2023-07-12**, and it predates the
2023-08-21 CAFA5 cutoff. The builder checks the GAF header's `!date-generated` value
is exactly 2023-07-12 before parsing; the filename alone is not accepted as proof. It also keeps only rows
with an annotation date `<= 2023-08-21` (undated rows are dropped by default), UniProtKB, non-NOT,
non-experimental evidence codes. `--allow-date-mismatch` and `--allow-undated-rows` exist for explicitly
different experiments and are not CAFA5-compliant. Existing evidence matrices are skipped only when their
manifest records release 216 / 2023-07-12 without a date override. `evidence inspect` prints the compliance
check for a GAF.

**Features per candidate term** (`ev_*`):

* individual non-experimental evidence codes;
* groups: IEA, homology, phylogenetic, author, curator;
* `ev_any`: any qualifying annotation;
* `ev_count`: direct annotation rows;
* `ev_codes`: distinct evidence codes;
* `ev_sources`: distinct `assigned_by|reference|with_from` sources.

Binary features are propagated to ancestors; count/source features sum over descendants. The GOA release,
URL, file size, sha256, row counts and deadline are recorded in `manifest.json`.

**Outputs.**

```
data_cafa5stack/ext/evidence/gaf/goa_uniprot_all.gaf.216.gz[.verified]
data_cafa5stack/ext/evidence/evidence_<aspect>.npz
data_cafa5stack/ext/evidence/manifest.json
```

**Interpretation.** The important test is `evidence_effect = plus - plus_no_evidence` in
`reports/cafa5stack_ext/extension_paired.tsv`. A positive BPO difference with an interval above zero supports
the feature block. A difference near zero means the stacker did not use it beyond the other components.
`check_manifest()` refuses a different GOA release; do not override it just to make a run proceed.

### 3.4 Taxon features and per-taxon calibration — `extensions.taxon`, `extensions.calibration`

**Intention.** Test whether broad lineage information improves calibration, without memorizing species
identity. Groups are derived from NCBI `nodes.dmp`: unknown, Bacteria, Archaea, viruses, fungi, Metazoa,
Viridiplantae, other Eukaryota.

There are two complementary uses:

1. **Stacker A/B** (`run fit`): `plus` includes taxon one-hot columns; `plus_no_taxon` removes them. The
   paired `taxon_effect` is the primary test.
2. **Standalone calibration A/B** (`calibration.py`): base versus taxon features on identical candidate sets,
   plus per-group wFmax. This is a focused diagnostic and a local command, not a separate Slurm stage.

**Outputs.**

```
data_cafa5stack/ext/taxon_groups.npz
reports/cafa5stack_ext/taxon_calibration.tsv       # standalone local run
```

**Interpretation.** In `taxon_calibration.tsv`, `taxon_minus_base` is the paired effect and rows with a
`group` column are per-lineage wFmax. `n < 20` groups are not reported. A good aggregate result with a poor
large group is a warning that calibration is uneven, not an automatic success. In the extension A/B, prefer
`taxon_effect` in `extension_paired.tsv` as the primary confirmation.

### 3.5 Extension stacker and ablations — `extensions.run`

**Intention.** Extend the frozen stacker, not replace it, and measure each new ingredient with predeclared
ablations on the same OOF candidates.

**Variants.**

| variant | components | evidence | taxon |
|---|---|---|---|
| `base` | `mlp,knn,blast,net,gnn` | no | no |
| `plus` | base + `interpro,knn_adapt` | yes | yes |
| `plus_no_evidence` | base + `interpro,knn_adapt` | no | yes |
| `plus_no_taxon` | base + `interpro,knn_adapt` | yes | no |

`base` is the frozen-stacker-style control **inside the extension's own candidate tables**; it is not a
re-run of the frozen pipeline and its output is written only to extension files. Candidate generation,
features, folds and training are otherwise identical across variants.

**Outputs.**

```
reports/cafa5stack_ext/extension_internal.tsv
reports/cafa5stack_ext/extension_paired.tsv
reports/cafa5stack_ext/extension_summary.json
```

**How to interpret `extension_internal.tsv`.**

* one row per aspect and variant, with OOF wFmax, 95% bootstrap interval and protein count;
* these are internal training-fold metrics, not official CAFA5 cells;
* compare variants with the paired file, not by eyeballing overlapping intervals.

**How to interpret `extension_paired.tsv`.**

| contrast | question |
|---|---|
| `plus_minus_base` | do all extension additions together help? |
| `evidence_effect` | does the GOA block add anything beyond taxon and extra components? |
| `taxon_effect` | do lineage columns add anything beyond evidence and extra components? |

`diff` is the wFmax difference, `lo`/`hi` the paired 95% bootstrap interval, and `p_not_better` the share of
bootstrap resamples where the first model is not better. **BPO is the primary row.** A positive point estimate
whose interval crosses zero is inconclusive, not evidence of improvement.

### 3.6 Hybrid classifier/link predictor — `extensions.hybrid`

**Intention.** Use the ordinary GNN classifier where it is strong (terms with at least 5 training
annotations) and the GO-node link predictor for rare terms. The link scores are calibrated per aspect with a
logistic map on other folds. A rare-term weight is selected from a grid on OOF wFmax and set to zero unless
the gain is at least 0.001.

**Outputs.**

```
data_cafa5stack/ext/oof/hybrid/fold<f>_<aspect>.npz
data_cafa5stack/ext/oof/hybrid/fold<f>.json
```

**Interpretation.** This is a local OOF experiment. The JSON records the chosen weight, calibrator
coefficients, wFmax by weight, and rare-term count. Weight 0 means the rare-term link head did not clear the
improvement floor. It is **not yet a final target component or a Slurm stage**.

### 3.7 Zero-shot term features and link prediction — `term_features`, `zero_shot`

**Intention.** Support the novelty claim that a protein–GO link predictor can score a term with **no
training annotations**, rather than only memorizing term IDs. This is the main experimental research
direction, not yet part of the frozen or main extension submission.

**Term features (`term_features`).**

* GO name + definition text, encoded by a sentence model (v3: MiniLM through the `sentence-transformers` package) or,
  in v2, deterministic TF-IDF/SVD;
* ontology structure: aspect and ancestor/descendant/parent/child counts;
* standardized concatenation and a manifest/cache of source and dimensions.

**Zero-shot model (`zero_shot`).**

* separate semantic and ID modalities;
* modality dropout and random term masking during training;
* hierarchical prior for unseen terms from ancestors;
* per-aspect column handling so BPO/MFO/CCO are not mixed;
* OOF fold labels excluded from vocabulary, counts, prior, neighbor-label features and seed selection;
* sparse top-k OOF scores rather than dense query-by-all-GO matrices;
* separate AP for zero-count, rare and known terms;
* logistic calibration fitted on the training fold's validation proteins, applied **only** to rare/unseen
  columns. Known-term scores are unchanged, so calibration cannot crowd them out;
* OOF wFmax for both raw and calibrated scores.

**Outputs (versioned by `--run-id`).**

```text
data_cafa5stack/ext/term_features/term_features_<tag>.npz
data_cafa5stack/ext/term_features/term_features_<tag>.json
data_cafa5stack/ext/zero_shot/<run-id>/fold<f>_<aspect>_raw.npz
data_cafa5stack/ext/zero_shot/<run-id>/fold<f>_<aspect>_cal.npz
data_cafa5stack/ext/zero_shot/<run-id>/fold<f>_ap.tsv
data_cafa5stack/ext/zero_shot/<run-id>/fold<f>.json
reports/cafa5stack_ext/zero_shot/<run-id>/fold<f>_ap_by_term.tsv
reports/cafa5stack_ext/zero_shot/<run-id>/fold<f>_zero_shot_metrics.tsv
reports/cafa5stack_ext/zero_shot/<run-id>/zero_shot_ap_by_count.tsv
reports/cafa5stack_ext/zero_shot/<run-id>/zero_shot_summary.tsv
reports/cafa5stack_ext/zero_shot/<run-id>/zero_shot_wfmax.tsv
reports/cafa5stack_ext/zero_shot/<run-id>/zero_shot_wfmax_paired.tsv
```

**Interpretation.** The key row is `group == "zero"` in `zero_shot_summary.tsv`: those terms have no
visible training annotation. `ap_raw` and `ap_cal` compare ranking before and after calibration; `ap_delta`
is their mean paired difference over terms. `zero_shot_ap_by_count.tsv` additionally keeps the original
count-bin view (`0-0`, `1-5`, ...). AP must be read with prevalence. For final BPO wFmax, read
`zero_shot_wfmax.tsv` and `zero_shot_wfmax_paired.tsv`: `cal_minus_raw` tests whether calibration preserves
or improves overall performance, and `cal_minus_gnn` / `cal_minus_gnn_go` (when frozen OOF exists) compare
against the classifier and link predictor. A model that improves overall wFmax but has no zero-count AP
signal does not support the zero-shot claim.

The zero-shot pipeline is available in Slurm as `cafa5ext_zs_<fold>` + `cafa5ext_zs_eval`, but it has not
been validated on the full CAFA5 data and is **not wired into the stacker or final target generation**.
Use `--run-id` so repeated experiments do not overwrite each other.


#### 3.7.1 The zero-shot model on the CAFA5 ground truth — `submit_cafa5_zeroshot.sh`

```bash
scripts/slurm/submit_cafa5_zeroshot.sh --dry-run          # prints the three sbatch calls
scripts/slurm/submit_cafa5_zeroshot.sh                    # run id v2, the configuration of the out-of-fold results
```

| job | resources | what |
|---|---|---|
| `cafa5ext_zs_final` | GPU | `zero_shot --final`: trains on every training protein (calibrator on its 5% validation split), writes `reports/cafa5stack_ext/zero_shot_v2/predictions.tsv` (calibrated scores, propagated, top 500 per protein and aspect). No ground truth. |
| `cafa5ext_zs_score` | CPU, 160 GB | `predict score --variants zero_shot_v2`: ONE logged look with the official evaluator → `zero_shot_v2/cells.tsv`, a row in `extension_results.tsv` (other rows kept) |
| `cafa5ext_zs_paper` | CPU, 160 GB | `paper_data.py --only report --models zero_shot` (intervals, contrasts with `gnn` and `gnn_go`), `paper_vocab.py` (ground truth outside the fixed term list, AP on unseen terms), `make_thesis_tables.py`, `make_paper.py` |

`--skip final` scores an existing prediction file; `--skip paper` stops after the score. The settings are the stage defaults
(`ZS_TERM_MASK=0.25`, `ZS_MODALITY_DROPOUT=0.35`, `ZS_MAX_EPOCHS=30`, seed 0, `--text-source auto`), the same as the out-of-fold
run; leave them unchanged so that the CAFA5 score belongs to the configuration the paper describes. If the evaluator runs out of
memory, rerun only the score with `EVAL_THREADS_MAX=1` (`--skip final,paper`) or on a node with more memory.

#### 3.7.2 Zero-shot v3, the parent baseline and the gated hybrid

**Why.** The v2 out-of-fold results say three things. (1) Calibration cannot change a term's AP: it is one increasing
map per column, so `ap_delta` is ~1e-7 by construction; its whole BPO wFmax gain (0.257 -> 0.410) is the suppression of
the tail columns, which were overconfident. (2) The likely cause is the prior: an unseen term took the *mean* prior of
its parents, i.e. the base rate of a term seen hundreds of times, on tens of thousands of BPO columns. (3) The validation
calibrator never sees a zero-count positive (validation proteins are part of the visible set that defines the counts),
so it is fitted on rare terms and transferred to unseen ones. And the only comparison for unseen terms was a constant
(the frozen GNN has no column), so "300x chance" had no non-trivial baseline.

**What v3 changes** (all flags; the defaults reproduce v2 bit for bit):

| flag | change |
|---|---|
| `--prior-mode capped` | unseen prior = rarest parent's prior x median child share (child count / rarest parent count over trained terms) |
| `--unseen-sim 0.2` | each batch removes ID, neighbour-label feature and own prior from whole subtrees of low-count trained terms (about 20% of the vocabulary) and **keeps them in the loss**; the log shows "val zero-shot AP" on a fixed simulated set every epoch |
| `--term-mask 0` | the old term mask only drops terms from the loss; off in v3 (the simulation replaces it) |
| `--text-mode rich` | term text = name, definition, synonyms, `is_a` and `part_of` parent names |
| `--text-source sentence-transformers` | term text encoded by MiniLM, loaded through the `sentence-transformers` package as `gobp.features.term` does (local folder, `data/raw/hf`, the package's default cache, then a download); fails instead of falling back to TF-IDF. Fetch the model once on a node with internet: `python -m gobp.features.term --fetch-only` (`submit_day1.sh` does it) |
| `--text-model M` | another model: a local folder, `pubmedbert` or a Hugging Face name |
| `--seeds 0,1,2` | ensemble on one train/validation split |
| `--evaluate --xcal` | cross-fold tail calibration: zero-count and rare columns calibrated separately on the OTHER folds' real tail cells; `xcal.json` holds the all-fold fit for `--final --final-variant xcal` |

**Check first which text encoder v2 used**: `source` in `data_cafa5stack/ext/term_features/term_features_*.json`. If it
says `tfidf-svd` (it does for v2: `--text-source auto` looked only for a downloaded folder), v3's
`--text-source sentence-transformers` is the largest single lever.

**The parent baseline** is now in every story table (`zero_shot_story.tsv`, and `zero_shot_story_all.tsv` with all
terms that have at least one held-out positive): `ap_parent_gnn` ranks proteins by the frozen GNN's best score among the
term's parents, `frac_beats_parent` is the share of terms where the link predictor is better, `diff_vs_parent` the mean
AP difference with a bootstrap interval. Re-running `--evaluate` on v2 adds these columns without retraining
(`zero_shot --evaluate --run-id v2`, CPU). If the link predictor does not beat the parent baseline, the paper's sentence
on unseen terms must say that the lift comes from the hierarchy.

**The gated hybrid** (`extensions.zs_hybrid`) keeps a fixed-list system's scores for known terms and lets a zero-shot
candidate through only as `min(rarest parent's base score, gate)`, where the gate is a 4-feature logistic regression
(zero-shot score, rarest parent's score, the term's own base score, zero-count flag) fitted on the other folds' tail
cells. Scores are put in the submitted form (propagated, top 500, 3 decimals) before any metric. Decision rule, fixed
before the run: BPO better with `p_not_better < 0.05`, MFO/CCO not lower by more than 0.005; otherwise `score` refuses.

```bash
# v3 OOF (GPU, 5 folds x 3 aspects x 3 seeds), then evaluation with cross-fold calibration (CPU)
python -m cafa5stack.extensions.zero_shot --fold F --device cuda --run-id v3 --prior-mode capped \
    --unseen-sim 0.2 --term-mask 0 --text-mode rich --text-source sentence-transformers --seeds 0,1,2
python -m cafa5stack.extensions.zero_shot --evaluate --xcal --run-id v3
# base system OOF scores for the hybrid (CPU; writes data_cafa5stack/ext/oof/stack_plus/, reports untouched)
python -m cafa5stack.extensions.run fit --only plus --save-oof
python -m cafa5stack.extensions.zs_hybrid oof --base ext_plus --zs-run v3      # A/B + decision.json
# final: zero-shot evaluation-protein scores, then the hybrid file, then ONE logged look
python -m cafa5stack.extensions.zero_shot --final --final-variant xcal --device cuda --run-id v3 \
    --prior-mode capped --unseen-sim 0.2 --term-mask 0 --text-mode rich --text-source sentence-transformers --seeds 0,1,2
python -m cafa5stack.extensions.zs_hybrid final --base ext_plus --zs-run v3
python -m cafa5stack.extensions.zs_hybrid score --base ext_plus --zs-run v3
```

On the cluster, everything after the folds' evaluation is one script (day 2):

```bash
bash scripts/slurm/submit_day2.sh --dry-run
bash scripts/slurm/submit_day2.sh --a30-partition gpu --a30-gres gpu:nvidia_a30:1
```

| job | resources | what |
|---|---|---|
| `cafa5ext_fit_saveoof` | CPU | only if `data_cafa5stack/ext/oof/stack_plus/` is incomplete |
| `cafa5ext_zsh_oof` | CPU | gate, hybrid against `ext_plus` out-of-fold, `decision.json` |
| `cafa5ext_zsv_final` | A30, 36 h (capped at the partition's MaxTime) | `zero_shot --final --final-variant xcal` with `ZS_V3_ARGS` (`config.sh`, the string the folds used); refused if the configuration differs from `fold0.json` |
| `cafa5ext_zsh_final` | CPU | `zs_hybrid final` |
| `cafa5ext_zs_score` | CPU | ONE logged look: zero-shot v3 alone |
| `cafa5ext_zsh_score` | CPU | ONE logged look at the hybrid, refused unless `decision.json` qualifies; after the first look, since both rewrite `extension_results.tsv` |
| `cafa5ext_zsv_paper` | CPU | `paper_data.py --only report` and `paper_vocab.py` with `ZS_RUN_ID=v3` (afterany: also when the hybrid did not qualify) |

`--skip saveoof,oof,final,hfinal,score,hscore,paper` leaves steps out; the script refuses to score a model that already has
a `cells.tsv`.

Read, in this order: `zero_shot/v3/zero_shot_story_all.tsv` (zero-count AP against v2 and against the parent baseline),
`zero_shot_wfmax_paired.tsv` (`xcal_minus_gnn`), `zs_hybrid/ext_plus_v3/paired.tsv` and `decision.json`, then
`tail_ap_summary.tsv` and `tail_recovery.tsv` (how many tail annotations the hybrid recovers and at what precision).

#### 3.7.3 Where zero-shot works — `paper_cafa5/zero_shot_profile.py`

Describes every out-of-fold term-fold by GO properties (rarity, depth, children, top-level branch, IA, name class such
as `regulation of X` / `response to X` / `X binding`, whether `X` is itself a GO term and was trained, rarest parent's
count, definition length, synonyms) and reports chance-normalised AP (lift = AP / prevalence) per property with GO-term
bootstrap intervals, plus a multivariable model of log lift. Runs on a laptop with the report folder and `go-basic.obo`:

```bash
python paper_cafa5/zero_shot_profile.py --run v2
python paper_cafa5/zero_shot_profile.py --run v3 --counts data_cafa5stack/ext/zero_shot/v3   # adds trained-X / parent counts
```

Outputs in `reports/cafa5stack_ext/zero_shot/<run>/profile/`: `summary.md` (best and worst areas per property, for the
paper text), `by_<property>.tsv`, `model.tsv`, `terms.tsv` and `table_profile.tex` (supplement table, BPO tail).

#### 3.7.4 Figures: where each method works — `export_fig_data.py`, `fig_where.py`

Two steps. On the cluster (CPU, no GPU; the `groups` step rescores existing prediction files on the final ground truth and
writes one line in `reports/cafa5/final_runs.log`, as `paper_data.py` does):

```bash
python paper_cafa5/export_fig_data.py                 # terms, proteins, groups, copy -> reports/cafa5/fig_data/
python paper_cafa5/export_fig_data.py --only terms --zs-run v3      # refresh the method table after zero-shot v3
```

`fig_data/` holds `method_ap_by_term` (out-of-fold AP per term for mlp, knn, blast, net, gnn, gnn_go, `stack_plus` if
`run fit --only plus --save-oof` has run, and the zero-shot run), `visible_counts`, `protein_props` (nearest-neighbour
ProtT5 cosine, STRING degree, species and the fixed bins), `groups_where` (CAFA5 wFmax per bin with intervals),
`go-basic.obo` and `IA_t0.tsv`, and `manifest.json`. Files over 10 MB are written gzipped (`.gz`, allowed in git for this
folder). Copy the folder to the laptop, then:

```bash
python paper_cafa5/fig_where.py            # fig6_overview, fig7_where, fig8_zero_shot, figS_species, figS_branches
```

Panels whose inputs are missing are drawn as "pending"; every plotted number is in `figures/fig_where_values.tsv`.

### 3.8 IC-weighted BCE A/B — `extensions.ic_loss`

**Intention.** Test whether missing a specific positive term should cost more than missing a generic parent.
The base model is the **GNN on STRING**, the best single neural model in K2 (0.4928). This is the new loss
setup and is fully additive.

**Method.** For each OOF fold, two identical GNNs are trained with the same seed:

* `bce`: ordinary BCE control;
* `ic`: IC-weighted BCE.

Visible-fold counts give

\[
IC(t) = -\log\frac{n_t + \alpha}{N_{visible} + 2\alpha}.
\]

IC is min-max scaled over the trained vocabulary and mapped to `1 + strength * scaled_IC`, capped by
`max_weight`. Defaults: `strength=1`, `alpha=1`, `max_weight=3`. Only positives are reweighted by default, so
false-positive cost is unchanged and a strict descendant does not become a partial match. IC is computed
from fold-visible labels only, preventing leakage.

**Outputs.**

```
data_cafa5stack/ext/oof/ic_loss/bce/fold<f>_<aspect>.npz
data_cafa5stack/ext/oof/ic_loss/ic/fold<f>_<aspect>.npz
data_cafa5stack/ext/oof/ic_loss/fold<f>_rows.txt
data_cafa5stack/ext/oof/ic_loss/fold<f>.json
reports/cafa5stack_ext/ic_loss/internal.tsv
reports/cafa5stack_ext/ic_loss/paired.tsv
reports/cafa5stack_ext/ic_loss/summary.json
```

**Interpretation.**

* `internal.tsv`: OOF wFmax for `bce` and `ic` per aspect with bootstrap intervals;
* `paired.tsv`: `ic_minus_bce`, with `diff`, `lo`, `hi`, and `p_not_better`;
* `fold<f>.json`: weight range, visible count, and the two training histories.

The primary decision is the **BPO** row. A useful result has `diff > 0`, an interval that does not include
zero, and a small `p_not_better`. MFO/CCO are secondary. If BPO does not improve, do not add IC to the
stacker or final target model. The current setup is a paired OOF test only; it does not generate final
predictions by itself.

### 3.9 Adaptive retrieval as a gate — `extensions.retrieval`, `submit_cafa5_retrieval.sh`

**Why a second version.** In 3.1 the adaptive kNN was *added* next to the frozen k=3 kNN, and both normalise the neighbour
weights to 1: a protein whose best hit has cosine 0.99 and one at 0.50 get scores on the same scale, and the stacker has no
feature that says how close the neighbours are. Its OOF effect together with InterPro was about zero (`plus_no_evidence` against
`base`: BPO +0.002, MFO 0.000, CCO −0.002). That tests a hard cut with a normalised score, not the idea of an adaptive
retrieval gate.

**Step 2, transfer rules, out of fold** (`retrieval oof --fold F`, then `retrieval select`): `knn3` (the frozen rule),
`adaptive` (cut at `delta` below the best hit, grid as in 3.1), `soft` (weights `exp((s_j − s_1)/tau)` over the top 64,
`tau` in 0.01, 0.02, 0.05, 0.10), and `knn3_conf` / `soft_conf` (the same scores times the best-hit cosine `s_1`, so closeness
survives). Every parameter is chosen on the other folds. Reported overall and by tercile of `s_1` (`low`, `mid`, `high`),
with paired bootstrap intervals against `knn3` (`standalone.tsv`, `standalone_paired.tsv`, `bands.json`, `selection.json`).

**Step 3, gate features in the stacker** (`retrieval fit`): per protein `s_1`, the gap to the second hit, the mean of the top 3
and top 10, the neighbours within 0.05 and 0.10 of `s_1`; per candidate term the highest cosine among the neighbours that carry
it. Variants on the same folds: `base` (mlp, knn, blast, net, gnn), `gate` (base + gate features, same candidates), `replace`
(`soft` instead of `knn`, + gate features; `soft` was fixed as the replacement before step 2 ran). No evidence or taxon
features, so the contrast is retrieval alone. Writes `internal.tsv`, `paired.tsv` and `decision.json`.

**Decision rule, fixed before any run.** A variant qualifies for the CAFA5 scoring when its BPO OOF wFmax is above `base` with
a paired bootstrap probability of not being better below 0.05, and MFO and CCO are not lower by more than 0.005. The qualifying
variant with the larger BPO gain is scored together with `base` refitted by the same code (two logged looks). With no
qualifying variant `retrieval score` refuses; `--force --variant gate|replace` overrides and writes a FORCED line in
`reports/cafa5/final_runs.log`.

**Step 4** (`retrieval final`, then `retrieval score`): neighbours of the evaluation proteins among all training proteins,
`tau` = median of the per-fold choices, the final stacker per variant fitted on all OOF proteins →
`reports/cafa5stack_ext/ret_{base,gate,replace}/predictions.tsv` (no ground truth); the scoring writes `cells.tsv` next to the
scored ones and a row in `extension_results.tsv`. `paper_cafa5/paper_data.py` picks up only scored variants (those with a
`cells.tsv`) and adds the contrasts `ret_gate − ret_base` and `ret_replace − ret_base`.

```bash
scripts/slurm/submit_cafa5_retrieval.sh --dry-run
scripts/slurm/submit_cafa5_retrieval.sh                   # steps 2, 3 and 4a; no ground truth
scripts/slurm/submit_cafa5_retrieval.sh --skip oof,select,fit,final --with-final    # step 4b, after reading decision.json
```

Five fold jobs (CPU, 96 GB, in parallel), then `select`, `fit`, `final` (CPU, 160 GB). `--with-final` on the first call
chains the scoring directly after `final`; it still refuses if the rule is not met.

**Reading it.** First `standalone_paired.tsv`: if `soft` or `*_conf` beat `knn3` only in the `low` or `high` band, the idea
works where a fixed k should be wrong. Then `paired.tsv`: `gate − base` says whether the stacker uses retrieval confidence;
`replace − gate` whether the soft transfer adds to it. The homology-grouped folds (30% identity) leave held-out proteins with
few close relatives, so the OOF numbers may understate what retrieval does for CAFA5 targets that have close homologues.

### 3.10 Explaining single predictions — `extensions.explain`, `submit_cafa5_explain.sh`

**Question.** Which neighbours, homologs, components and term-side signals does a prediction rest on? A *case* is
(evaluation protein, aspect, GO term). `cases` picks them without the ground truth: `--proteins` given by hand plus a seeded
sample of evaluation proteins with a STRING network (`--sample 200`), and per protein and aspect the top `--top 5` terms of a
reference prediction file (`--ref stack_all`, the best system so far; any prediction folder works) with information
accretion >= 1 (generic terms near the root are skipped). Every later stage explains the same cases.

| model | what is reported | how |
|---|---|---|
| label propagation (`net_full`) | the neighbours that carry the term and their share w / (sum w + 1), per relation | exact; the parts sum to the score |
| kNN (k = 3) | the three nearest training proteins, cosine, weight, whether each carries the term | exact |
| BLAST (MMseqs2) | the hits that carry the term and their identity; the best sets the score | exact (`--blast`, on by default in Slurm) |
| GNN, zero-shot | logit = base + sequence + network (messages) + network (neighbour labels); per neighbour, both network parts | label part exact; messages by integrated gradients over a mask on the protein's own edges |
| stacker | the term the propagated `stack_all` score comes from; per component, the drop in the stacker's probability without that component's score for the term | exact counterfactual on the refitted final model |

**Why the GNN split works.** Message passing reaches protein *i* only through *i*'s own edges, in both layers. With all of
them scaled to 0, *i* receives no message at all and its logit is the same model's sequence-only logit. Integrated
gradients over that mask (0 to 1, 32 steps) therefore split the whole network effect over *i*'s direct neighbours; a
two-hop path is credited to the neighbour it passes through. The forward runs on *i*'s two-hop ego graph, which gives the
full-graph output (checked per case, `score_check`). Two faithfulness checks per case: completeness (`ig_error`, the sum of
the attributions against the logit difference) and deletion (`delta_top3` against `delta_random3`: removing the three
neighbours with the largest contribution should lower the logit more than removing three random ones). Every seed is
explained; the report gives the rank agreement between seeds. For the zero-shot model also the term side: prior, term
bias, the protein facet that carries the score, the three nearest trained terms by term vector, and the tail group.

**Retraining.** The frozen runs saved no model weights, so `gnn` reruns the frozen `cafa5.gnn.main` unchanged (data,
settings, three seeds) with hooks: each trained model is explained and saved (`--save-models`; `--replay` reloads them in
minutes instead of training), the evaluation is switched off, and outputs go to
`reports/cafa5stack_ext/explain/retrained/`. The report compares the retrained predictions with the frozen file (correlation
over the case proteins, no ground truth); with the run-to-run spread of 0.002 on the ranking score they should agree closely
but not exactly. `zero-shot` does the same for `zero_shot --final` (raw scores, before calibration; outputs redirected,
nothing overwritten); `--zs-args` on the submit script names the run to explain (default: the frozen v2 options). `stacker`
refits the final per-aspect models from the saved out-of-fold scores with the settings of `cafa5stack.run fit` (same rows,
features and seed, so the same model) and checks them against `stack_all/predictions.tsv` (`file_agrees`).

**STRING channels.** `exact` reads the seven channel scores of every STRING edge of the case proteins from the detailed
links files. A channel's share of an edge is its share of the summed evidence −log(1 − s/1000), the noisy-OR without
STRING's prior correction (an approximation). The report sums the positive network contributions per channel and for the
shared-partner relation. Text mining and curated databases can echo existing GO annotations, so a large share there is
worth reporting.

**Ground truth.** No stage reads it. `report --mark-truth` (`--mark-truth` on the submit script) marks whether each case term
is in the protein's propagated ground truth and in which setting, for case studies of correct predictions; it is one logged
line in `reports/cafa5/final_runs.log` and selects nothing.

```bash
scripts/slurm/submit_cafa5_explain.sh --smoke                 # minutes: the GNN smoke run, two proteins, checks printed
scripts/slurm/submit_cafa5_explain.sh --dry-run               # cases, exact, gnn, zs, stacker in parallel after cases; report afterany
scripts/slurm/submit_cafa5_explain.sh --sample 200 --proteins P12345,Q67890
scripts/slurm/submit_cafa5_explain.sh --skip cases,exact,gnn,stacker --zs-args "--run-id v3 --prior-mode capped --unseen-sim 0.2 --term-mask 0 --text-mode rich --seeds 0,1,2"
scripts/slurm/submit_cafa5_explain.sh --skip cases --replay   # new report from saved models (new cases: drop --skip cases)
```

Outputs: `reports/cafa5stack_ext/explain/` (`REPORT.md` with case cards for the cases with the largest network part,
`summary.tsv`, `cases.tsv`, `neighbours.tsv` with the top 20 neighbours per case and their dominant channel; tables over 10
MB are gzipped) and `data_cafa5stack/ext/explain/` (per-seed tables with every neighbour, saved models). What to read first in
`summary.tsv`: the deletion row (top-3 minus random-3 with a protein-bootstrap interval: above 0 means the attributions point
at neighbours that matter), `n50` by degree quartile (how many neighbours carry half of the network part: a small number
at high degree means one informative neighbour diluted in a mean, the case for neighbour attention), and the channel shares.

**Explorer (`explorer/`).** `paper_cafa5/export_explorer.py` turns these tables into one self-contained HTML page (data embedded,
opens offline): pick a protein, see its top predictions and the attributions behind them. Without `data_cafa5stack/ext/explain/`
(cluster only) the stacker, GNN-logit and label-propagation panels read "not exported", so build the page on the cluster, after the
report job has finished, and commit it:

```bash
python paper_cafa5/export_explorer.py --out explorer/index.html   # about 6 MB on the laptop; check the size on the cluster
git add explorer/index.html && git commit -m "Prediction explorer" && git push
```

Over a few tens of MB (the tracked-file limit is 10 MB), add `--split` and also commit `explorer/explorer_data.json`. The push to
`main` of the GitHub repository (`bjoernoest/VantageGO`) runs `.github/workflows/pages.yml`, which publishes `explorer/`; set
Settings > Pages > Source to GitHub Actions once. The address is `https://bjoernoest.github.io/VantageGO/`. For the paper
(Availability line) use that address and archive a tagged release on Zenodo (it can archive a GitHub release directly) for a
permanent copy and the repository DOI. The page
reads only the explanation tables, so it needs no ground truth.

### 3.11 MF and CC profile for BP — `extensions.cross_aspect`, `submit_cafa5_cross_aspect.sh`

**Why.** Every stacker is fitted per sub-ontology, so a BP candidate never sees the protein's MF or CC terms, predicted or
known. A protein's function and location constrain its processes, and an LK protein's MF/CC annotations at t0 are
information no member uses.

**What.** Per fold, from the training proteins of the other folds annotated in both sub-ontologies, a map
`P(BP term | MF term)` and `P(BP term | CC term)`. Each BP candidate gets, per source sub-ontology, the weighted mean and the
maximum of these probabilities over the protein's 20 most informative source terms, the lift over the term's frequency, and
whether a profile exists. Two variants of the profile:

| variant | MF/CC profile |
|---|---|
| `xpred` | the mean of the five frozen members' MF/CC scores (held-out for the stacker's rows, target predictions for the evaluation proteins) |
| `xknown` | the protein's MF/CC annotations where it has any, `xpred`'s profile otherwise (+ a flag) |

Only the BP stacker changes; MF and CC predictions of every variant are those of `base` (the frozen members and features).

**Rule (fixed before any run, module docstring).** A variant qualifies if its out-of-fold BPO wFmax beats `base` with
`p_not_better < 0.05`; every qualifying variant is scored once with `base` (at most three looks). **Reading rule for the
paper:** a variant helps only if, on CAFA5, LK BPO is above `base` with a paired interval above 0 and the ranking score is not
lower by more than 0.002. Held-out gains may be inflated (a training protein's MF and BP annotations often come from the same
papers); `paired_by_group.tsv` splits the held-out contrast by whether the protein has MF or CC annotations.

```bash
scripts/slurm/submit_cafa5_cross_aspect.sh --dry-run
scripts/slurm/submit_cafa5_cross_aspect.sh                                    # 5 folds + targets, fit, final: no ground truth
cat reports/cafa5stack_ext/cross_aspect/decision.json
scripts/slurm/submit_cafa5_cross_aspect.sh --skip features,fit,final --with-final   # only if decision.json names a variant
```

Outputs: `reports/cafa5stack_ext/cross_aspect/` (`assoc.tsv`, `internal.tsv`, `paired.tsv`, `paired_by_group.tsv`,
`decision.json`), `reports/cafa5stack_ext/xasp_{base,xpred,xknown}/`; features in `data_cafa5stack/ext/cross_aspect/`.

### 3.12 Pre-declared combinations — `extensions.combo`, `submit_cafa5_combo.sh`

`fused_pyboost` = the unweighted mean of `stack_all` and the Py-Boost extended stacker with ProtBoost's GO-graph parts
(`gostack/x_pyboost/gostack`): the recipe of `extension_fused` applied to the strongest extended stacker. Declared in the code
on 2026-12-10, after both of its parts and `extension_fused` were scored, so it is exploratory: one look, reported with its
paired interval against `extension_fused`, and no other combination is scored.

```bash
scripts/slurm/submit_cafa5_combo.sh --dry-run
scripts/slurm/submit_cafa5_combo.sh          # build (no ground truth) -> one look -> paper_data report
```

## 4. Final target prediction, fusion and optional scoring — `extensions.predict`

This is the final-model part of the main extension chain. It is separate from the IC and zero-shot
experiments.

### `targets`

Builds the extension target components for the evaluation proteins:

* frozen target components `mlp`, `knn`, `blast`, `net`, `gnn` when present;
* `interpro`;
* `knn_adapt`.

It writes target matrices and checks them. It reads `eval_proteins()` but **does not read final ground truth
annotations**.

### `fit` / `predict`

In the Slurm chain, `cafa5ext_fit` calls `run fit` for the OOF A/B. `cafa5ext_predict` then runs
`predict.predict`, which trains each variant on all OOF folds and writes the evaluation predictions:

```text
reports/cafa5stack_ext/extension_internal.tsv        # OOF A/B
reports/cafa5stack_ext/extension_paired.tsv
reports/cafa5stack_ext/extension_summary.json
```

The final predictions are:

```
reports/cafa5stack_ext/ext_base/predictions.tsv
reports/cafa5stack_ext/ext_plus/predictions.tsv
reports/cafa5stack_ext/ext_plus_no_evidence/predictions.tsv
reports/cafa5stack_ext/ext_plus_no_taxon/predictions.tsv
reports/cafa5stack_ext/variants.json
```

Each file is checked for score range, current GO terms, the 500-term limit, evaluation coverage and
duplicates before it is accepted.

### `fuse`

Reads the extension predictions and, if present, the frozen `reports/cafa5stack/stack_all/predictions.tsv`.
It writes `reports/cafa5stack_ext/extension/` and, when the frozen file exists,
`reports/cafa5stack_ext/extension_fused/`. The fusion is a pre-declared unweighted mean, not a weight tuned
on final ground truth.

### `score` (only with `--with-final`)

This is the **single optional look at final ground truth**. It logs the run and writes
`reports/cafa5stack_ext/extension_results.tsv` with the official evaluator cells. Do not use it repeatedly
to tune the extension. If `extension_fused` is produced, it is the main candidate to compare with the frozen
results; `extension` alone is the extension stacker without the frozen ensemble.

## 5. Checks and safety guarantees

`extensions.checks` implements the same `ok`/`warn`/`FAIL` pattern as the other tracks:

| command | purpose |
|---|---|
| `python -m cafa5stack.extensions.checks inputs` | CAFA5 processed files, ProtT5 and frozen fold files |
| `... checks evidence` | GOA manifest and the three evidence matrices |
| `... checks targets` | InterPro/adaptive target files and frozen target components |
| `... checks predictions FILE` | score range, GO terms, <=500 terms per protein/aspect, coverage, duplicates |

A `FAIL` stops the stage. Warnings are things to inspect, not necessarily stop conditions.

Other safeguards:

* The extension's `DATA` and `REPORTS` roots are separate constants in `extensions/__init__.py`.
* Fold-visible labels are used for IC counts and zero-shot statistics.
* `cafa5ext_score` is not submitted without `--with-final`.
* Existing user/frozen files are never used as output paths.

## 6. How to submit on the Slurm cluster

### 6.1 First check the plan

From the repository root on the login node:

```bash
git pull
scripts/slurm/submit_cafa5stack_ext.sh --dry-run
```

A dry run creates a log directory and `jobs.tsv` but does not submit jobs. Inspect the generated
`dry_run_commands.txt` and confirm the chain:

```text
checks -> adapt/interpro folds -> adapt_select -> targets/fit -> predict -> fuse
```

Evidence runs in parallel after checks; targets need `adapt_select`; fit needs `adapt_select` plus
evidence; predict needs targets and fit.

### 6.2 Submit the main extension (no final ground truth)

```bash
scripts/slurm/submit_cafa5stack_ext.sh
```

Before submitting, the script finds a shared GOA 216 GAF (or skips the evidence stage if its matrices are
already built). It downloads only when no shared/cached GAF exists, unless `--no-download` is supplied. Set
`CAFA5_GOA_FILE=/path/to/goa_uniprot_all.gaf.216.gz` in `scripts/slurm/site.env` if the CAFA5 GAF is in a
nonstandard location. Then it submits the checks, OOF components, target components, extension A/B, final
predictions and fusion. It does **not** read final ground truth.

Useful options:

| option | meaning |
|---|---|
| `--dry-run` | print the planned submissions only |
| `--smoke` | submit only the input checks |
| `--no-download` | skip the login-node GOA fetch; a shared GAF/evidence build must already exist or be supplied separately |
| `--skip checks,oof,adapt,interpro,ic_folds,zs_folds,zs_eval,evidence,targets,fit,predict,fuse,score` | skip named stages/groups; useful when resuming |
| `--folds K` | use folds `0..K-1` (default 5) |
| `--run-id ID` | choose the log directory name |
| `--with-ic-loss` | add the IC-weighted BCE A/B jobs |
| `--with-final` | also submit the one final-ground-truth scoring job |

Examples:

```bash
# Resume after the OOF and evidence stages completed
scripts/slurm/submit_cafa5stack_ext.sh \
  --skip checks,oof,evidence --run-id cafa5stack_ext_resume_1

# Only the IC-loss A/B (plus the cheap check job)
scripts/slurm/submit_cafa5stack_ext.sh \
  --with-ic-loss --skip oof,evidence,targets,fit,predict,fuse

# Everything except the final ground-truth look
scripts/slurm/submit_cafa5stack_ext.sh --with-ic-loss

# Deliberate final scoring (do this only after reviewing OOF results)
scripts/slurm/submit_cafa5stack_ext.sh --skip checks,oof,evidence,targets,fit,predict,fuse --with-final
```

### 6.3 Submit the IC-weighted BCE A/B

```bash
scripts/slurm/submit_cafa5stack_ext.sh --with-ic-loss --dry-run
scripts/slurm/submit_cafa5stack_ext.sh --with-ic-loss
```

This adds, in addition to the main chain:

```
cafa5ext_checks -> cafa5ext_ic_0 ... cafa5ext_ic_4 -> cafa5ext_ic_eval
```

The IC jobs are independent of the stacker chain, so they can be requested with the `--skip` example above
when only the loss comparison is wanted. They never read final ground truth.

Environment overrides (normally placed in `scripts/slurm/site.env`):

| variable | default | meaning |
|---|---|---|
| `IC_STRENGTH` | `1.0` | maximum IC weight increment |
| `IC_ALPHA` | `1.0` | IC smoothing |
| `IC_MAX_WEIGHT` | `3.0` | cap on positive term weight |
| `IC_MAX_EPOCHS` | `30` | epochs per BCE/IC run |
| `TIME_STACK_IC_LOSS` | `12:00:00` | per-fold job time |
| `TIME_STACK_IC_EVAL` | `02:00:00` | evaluation job time |

### 6.4 Monitor and locate results

```bash
# Job table and logs for a run
column -t -s$'\t' logs/<run-id>/jobs.tsv
tail -f logs/<run-id>/gobp-cafa5ext_fit_<jobid>.out

# Main extension reports
cat reports/cafa5stack_ext/extension_internal.tsv
cat reports/cafa5stack_ext/extension_paired.tsv

# IC-loss A/B reports
cat reports/cafa5stack_ext/ic_loss/internal.tsv
cat reports/cafa5stack_ext/ic_loss/paired.tsv
```

### 6.5 Local equivalents (for debugging, not the preferred cluster path)

```bash
# Main components
python -m cafa5stack.extensions.evidence inspect   # checks the GAF header date and CAFA5 cutoff
python -m cafa5stack.extensions.adaptive --fold 0       # then 1..4
python -m cafa5stack.extensions.adaptive --select-all
python -m cafa5stack.extensions.interpro --fold 0 --device cuda
python -m cafa5stack.extensions.evidence download
python -m cafa5stack.extensions.evidence build
python -m cafa5stack.extensions.run fit
python -m cafa5stack.extensions.calibration

# IC-loss A/B
python -m cafa5stack.extensions.ic_loss --fold 0 --device cuda
python -m cafa5stack.extensions.ic_loss --all --device cuda
python -m cafa5stack.extensions.ic_loss --evaluate

# Zero-shot research prototype (versioned, local; no final ground truth)
python -m cafa5stack.extensions.term_features --source auto
python -m cafa5stack.extensions.zero_shot --fold 0 --device cuda --run-id zs1
python -m cafa5stack.extensions.zero_shot --evaluate --run-id zs1
cat reports/cafa5stack_ext/zero_shot/zs1/zero_shot_summary.tsv
cat reports/cafa5stack_ext/zero_shot/zs1/zero_shot_wfmax.tsv
```

## 7. Recommended order of interpretation

1. **Check the inputs.** Read `cafa5ext_checks`; do not interpret anything from a run with missing folds,
   embeddings, or InterPro.
2. **Read the internal A/B first.** `extension_paired.tsv` -> BPO `plus_minus_base`, then the evidence and
   taxon effects.
3. **Read the IC A/B.** `ic_loss/paired.tsv` -> BPO `ic_minus_bce`. A positive OOF result is a prerequisite
   for adding IC-weighted training elsewhere.
4. **Inspect the standalone diagnostics.** Taxon group rows, adaptive delta selection, hybrid weight.
5. **Only then consider final scoring.** Run `cafa5ext_score` once, deliberately, after the model/fusion
   choice has been fixed on OOF data.
6. **Treat zero-shot separately.** The zero-count AP bucket is the evidence for the zero-shot novelty claim;
   overall wFmax alone does not establish it.

## 8. Current limitations

* The extension has not been run end-to-end on the full CAFA5 data in this checkout; resource estimates in
  `site.env` should be checked after the first real run.
* The released `all_evidence.tsv` cannot be an OOF feature; this is why the GOA 216 builder exists. Its
  propagation and source-count conventions differ from the released baseline and should be interpreted as
  features, not as a reproduction of that baseline.
* Taxon groups are deliberately broad; they test lineage transfer, not species memorization.
* The hybrid and zero-shot modules are not final-target paths. The hybrid needs explicit wiring; zero-shot
  needs real-data validation and target generation before a production run. Zero-shot OOF storage is now
  sparse top-k, its outputs are versioned by `--run-id`, and its Slurm chain is available through
  `--with-zero-shot`.
* The IC-loss experiment currently uses one seed per fold for the paired control and variant. If the result
  is promising, repeat with more seeds before making a strong claim.
* Internal OOF wFmax uses training-label ground truth and no known terms, so it is a model-selection metric,
  not an official CAFA5 score. The official comparison is the single logged `cafa5ext_score` stage.
