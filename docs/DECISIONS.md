# Decisions log

Format: date — decision — alternatives — reason.

- 2026-10-04 — Implementing `gobp/PLAN.md` (not `~/.claude/plans/rustling-tickling-tarjan.md`, which belongs to an
  unrelated Godot game project) — n/a — the GOBP plan matches this working directory.
- 2026-10-04 — BioGRID release **4.4.234** (build page last modified 2024-06-01; 4.4.235 is July 2024), so it is the
  latest release dated <= T0 (2024-06-14). Alternatives: 4.4.233 (May 2024). Reason: plan rule L2; the exact release day
  is taken from the wiki page timestamp, not a response header. URL returned HTTP 200.
- 2026-10-04 — L2 exemption: UniProt `current_release` files (proteomes, ProtT5 embeddings, `sec_ac.txt`) are
  sequence/identifier-only and carry no function labels, so a post-T0 release is acceptable (plan M0.4 note).
- 2026-10-04 — UniProt release at download time: UniProt Release 2026_03
- 2026-10-04 — NK/LK/PK status at the start release uses the *active label set's* evidence codes for all aspects
  (not all 13 codes). Alternative: always the 13 CAFA codes. Reason: a protein whose only evidence is IEP is
  label-less for the model, so it is genuinely "no knowledge" for it; consistent with E25 variants applying to GT too.
- 2026-10-04 — Accession mapping: an accession in the proteome and not in `sec_ac` is kept; a secondary with one
  primary in the index is remapped; demerged (several primaries) or absent accessions are dropped and counted.
  An accession that is both in the index and listed as secondary follows `sec_ac` (conservative).
- 2026-10-04 — IA: the implicit root parent counts as annotated for every protein with >= 1 BP label; terms with
  parent-conditional probability 1 or no training support both get IA = 0.
- 2026-10-04 — Splits write a combined `NKLK` category (primary metric group) alongside NK/LK/PK; species
  names are `human`, `yeast`, `arabidopsis` (plan wrote `ath`).
- 2026-10-04 — Observation: the test split has 852 Arabidopsis NK targets (vs 21 in val), probably one bulk
  TAIR annotation batch between T0 and T1. Pooled test metrics will be dominated by Arabidopsis; macro-average over
  species matters. Val Arabidopsis NK+LK is only 45 (< 50), so validation-time per-species Arabidopsis numbers for
  NK/LK are noisy (decision rule in C1 is defined on test, where every species has >= 94).
- 2026-10-05 — M2 metrics. (a) cafaeval runs with `-no_orphans` so the root is not scored; thresholds are cafaeval's
  `arange(0.01, 1, 0.01)` (99 values, not 101) so fast metrics can match it exactly. (b) Smin is the IA-weighted
  `s_w` (cafaeval's own `s` column is unweighted and is not what CAFA calls Smin). (c) micro-AUPR is a trapezoid
  over the micro PR points with all-empty thresholds dropped (cafaeval convention); it is a truncated area.
  (d) PK is evaluated with `fast_metrics`, not cafaeval: cafaeval 1.3.0 has no known-term exclusion, and stripping
  known terms from the prediction file does not work because its max-propagation puts the known ancestors back as
  false positives. fast_metrics masks known terms after propagation. It agrees with cafaeval on NK/LK to <= 0.0006
  on real data (B0 naive predictor, val) and on three toy cases to <= 0.005.
  (e) Bootstrap and stratification helpers live in `eval/stats.py` rather than `eval/cafa.py`.
  (f) `run_cafaeval` pre-filters the prediction file to the GT proteins: cafaeval parses every line in Python.
- 2026-10-05 — cafaeval is the default backend for *every* category including PK, so final evaluations can use it.
  PK trick: we max-propagate predictions and mask each protein's known terms ourselves, then run cafaeval on a flat
  (edge-free) BP ontology so its own propagation is a no-op (`eval/cafa.py: run_cafaeval_pk`). `--cross-check`
  runs both backends. Real val data, all 16 species x category rows: max |diff| 0.0024 (Fmax, wFmax, Smin); a toy
  PK test agrees within 0.005. The earlier "PK only via fast_metrics" decision is superseded (fast stays as the
  early-stopping/bootstrap backend and as an independent check).
- 2026-10-05 — M3.1: 3 of 54,214 proteins (3 human) have no ProtT5 embedding in the UniProt file. The plan allows local
  ProtT5 only if < 300 are missing, but that needs the 2.4 GB `prot_t5_xl_half_uniref50-enc` download (ask-first
  item). Decision: zero vector + `x_prott5_missing` flag for these 3 (0.006%) instead; revisit if you want them computed.
- 2026-10-05 — M3.3 spectral embedding: 64 smallest non-trivial eigenvectors of the normalised Laplacian of the
  undirected BP DAG (all relation types), scaled by D^-1/2 and standardised per dimension. Shift-invert eigsh takes
  ~9 min on CPU. Child-parent cosine 0.96 vs 0.02 for random pairs. Text (MiniLM): 0.72 vs 0.23.
- 2026-10-05 — Release dates for L2 (manifest now has a `kind` column): BioGRID 4.4.234 = 2024-05-31 (timestamp of the
  zip member; supersedes the 2024-06-01 wiki date), STRING v12.0 = 2023-08-28 (server Last-Modified of the files;
  the earlier 2023-05-15 in `data.yaml` was a guess and is corrected). Both <= T0 (2024-06-14); `check_l2` asserts it.
- 2026-10-05 — M4 relations. (a) Degree cap: `union` mode by default (a node keeps its top-30 edges by weight; an edge
  survives if either endpoint keeps it), so hubs can exceed 30 (max degree 2.7k in BioGRID) but weakly connected
  proteins keep their strongest edge. `strict` mode (every node <= 30, greedy by weight) is in `configs/graph.yaml`
  (`degree_cap_mode`) for the yeast genetic-interaction check; it was not used for the first build.
  (b) `homology_x` = top 10 other-species hits per query with both other species pooled (plan wording ambiguous).
  (c) MMseqs2 all-vs-all: `-s 5.7 --max-seqs 300 -e 1e-3`, 2.2M hits. Ortholog RBH pairs: human-arabidopsis 2,736,
  human-yeast 1,702, arabidopsis-yeast 1,684. (d) STRING ids with several UniProt candidates: best alias source
  (UniProt_AC before Ensembl_UniProt before HGNC) then accession order; many STRING ids may share one accession
  (edges merged with max weight). (e) BioGRID interactor accession: first of Swiss-Prot then TrEMBL that maps into
  the protein index; 38,781 of 2.08M rows (1.9%) unmapped. (f) Config key is `enabled` (YAML 1.1 reads bare `on` as True).
- 2026-10-05 — STRING mapping losses: human 344 of 19,622 ids unmapped (1.8%); yeast 583 of 6,538 (8.9%) -> MMseqs2
  fallback mapped only 11; Arabidopsis 2,523 of 25,739 (9.8%) -> fallback mapped 2,282 (241 left). For yeast the 572
  remaining ids carry UniProt accessions that are simply not in the one-protein-per-gene reference proteome
  (dubious ORFs, Ty elements, ...): they touch 1.6% of link rows, so no further action.
- 2026-10-05 — Publication planning (`PUBLICATION_PLAN.md`, new PLAN.md milestone M7.5). Coverage check found: no
  figure code for F1–F8, no PR curves/training curves, no hypothesis scorecard, no multiple-comparison correction,
  M9/Definition of done covered only RQ1–RQ4/H1–H4 (now RQ1–RQ5/H1–H6), and the C2 "bar" excluded B3 although B3 beats
  all sequence-only baselines on val (now two bars: best sequence-only, best network baseline). H5/H6 are reported
  descriptively (n = 3 species). Open: whether to compare against an external method (Q1).
- 2026-10-05 — The publication target is a thesis, not a journal paper. No page limit: the main/supplement split is
  dropped, all F/S/T items go in the chapters, output is LaTeX (`thesis/`, `make thesis`), optional extras S6–S8 are
  welcome, external-method comparison stays optional. Chapter map in `PUBLICATION_PLAN.md` §3.
- 2026-10-05 — M5 baselines (validation split; selection metric = NK+LK wFmax macro over species; every config
  scored in memory with fast_metrics, prediction files written for the validation-best config of each group; the
  cafaeval cross-check was done in M2/M3). (a) **B3 per-term rescaling dropped by default.** The plan rescales
  propagated scores to [0,1] per term; on val this destroys the term-frequency prior (STRING-experimental graph:
  0.118 vs 0.233, combined graph 0.171 vs 0.249 at alpha 0.9). Propagated label mass is already in [0,1] (row-normalised
  S), so raw scores are the default; the rescaled variant stays in the sweep as `all_relations_term` and is reported.
  (b) B3 is computed only for the target rows: F^T = a^T S^T Y0 + (1-a) sum_{k<T} a^k S^k Y0 with S^k restricted to the
  target rows, shared across alphas (a unit test checks it against dense iteration); combined graph = sum of weighted
  adjacencies, row-normalised. (c) B1 uses MMseqs2 hits with e <= 1e-3 (max 300 prefilter hits per query) to
  training-annotated proteins; B2 variants k in {1,3,10}, all-species and same-species. (d) **B5** (MLP + term-dot head)
  uses term-encoder dimension 128 and recomputes the term encoder (with gradient) every 4th step, i.e. two of the
  plan's own CPU fallbacks: d = 256 cost 600-800 s/epoch (R-GCN over the 27k-term DAG each step; a leaner R-GCN that
  only transforms nodes receiving messages was written and tested against PyG but only gave 1.4x). The head also gets
  a *fixed* log-odds prior of each term's training frequency (training counts only, L5), like B4's bias init; B5 uses
  the head's species-conditioned bias, B4 has no species input. (e) **B6** = B4 + Correct & Smooth on the combined graph
  with a fixed correction scale of 1 (autoscale needs the L1 norm over all terms; the computation is chunked over terms);
  (alpha_correct, alpha_smooth) tuned on B4 seed 0 over {0.5, 0.8}^2: best (0.5, 0.5), 10 iterations, then reused for
  seeds 1 and 2. Seeds: B4/B5/B6 use 3 seeds each; B4 trains <= 100 epochs with patience 10 on the val metric.
  (f) Degree for the stratified analysis = number of distinct neighbours over all relations except plm_knn (plm_knn
  gives every protein degree >= 10). Identity = max MMseqs2 identity (%) to a training-annotated protein, 0 if no hit.
  (g) The "bar" is reported twice: the plan's (best of B1, B2, B4, B5, B6) and the strongest model including B3.
- 2026-10-05 — Development mode and compute options for baselines: `Task(split, species=...)` restricts a run to a subset
  (other species lose training labels and targets, vocabulary shrinks; `--dev` = yeast only, 1 seed, <= 15 epochs,
  output in `runs/baselines_dev/`, all of B0-B6 in ~12 min). B5 gained `--term-scope vocab` (term encoder over the
  training vocabulary: 53 s vs 67 s per epoch at full scale, 3 s/epoch in dev), `--device cpu|cuda|auto`, `--d-term`,
  `--term-cache`, and `--jobs N` (parallel seed processes). CPU parallelism barely helps (the cores are already
  saturated by one process); a GPU is the real fix. The CUDA path is untested (no GPU here).
- 2026-10-05 — M6 main model (code in `models/gnn.py`, `train.py`, configs in `configs/model/main.yaml` + `configs/exp/`).
  (a) Graph relations are read from `processed/edges/<rel>.parquet` (already degree-capped, weighted), not graph.pt, so
  E12/E13/E22 are just a `data.relations` override. Cross-species relations vanish automatically on a species
  subset (dev runs). (b) Aggregation = row-normalised weighted mean per relation (CSR SpMM, no E x d buffers) ->
  per-relation Linear -> node-level attention over relations (masked where a node has no edge in a relation) ->
  residual + LayerNorm; DropEdge drops undirected edges per relation per step and renormalises. (c) **Circular
  dependency in the plan's design**: prototypes need h0, h0 needs the label summary z = sum IA_t H_t.detach(), and H_t
  needs the prototypes. Resolved with a two-stage pass: H without prototype under no_grad -> z -> h0 -> prototypes
  (computed from detached h0, batch seeds subtracted) -> H with prototype (with gradient). The pre-pass doubles the
  term-encoder cost per step; the term encoder therefore cannot be cached across steps when prototypes are on.
  (d) Prototype gate n_t/(n_t+5), as in the plan. L3 (a seed's own labels never enter its input, even through the
  prototypes) and L4 (prototypes exclude the batch) have unit tests that perturb the seeds' labels / embeddings.
  (e) **Term-encoder fix found while testing the main model:** the raw scalar inputs (log-count, IA ~ 10) and the
  ID-embedding init (std 0.02) made every term-dot variant stall at the frequency prior (dev yeast E08: loss 0.029,
  val 0.22 -> 0.024, 0.265 after standardising all term inputs and using std-1 ID embeddings). **The B5 baseline in the
  C2 report was trained before this fix and is therefore pessimistic**; re-run it on the cluster
  (`--only B5 --device cuda --d-term 256 --term-cache 1`) before comparing against the main model.
  (f) Final retrain (M7.4) is `--split test`: exactly `fixed_epochs` epochs (default: rounded mean validation
  `best_epoch` of the same config hash), no per-epoch evaluation, so nothing is ever scored against locked ground truth
  during training; the config hash ignores seed, device, split and fixed_epochs so val and test runs share it.
  (g) Extra options built for the experiment matrix: loss bce/asl/iaw, MCM during training (E17), species-balanced
  sampling (E23), term-encoder input ablations and DAG on/off (E15), ESM-2 features (E18, `features/esm_hpc.py`, tested
  with the 8M model), text-model swap. Not built yet: E19, E20, E24-E27 (listed as TODO in the job matrix).
- 2026-10-05 — L10 non-circular ground truth (`noncircular.py`, run after M4: `python -m gobp.noncircular`). A direct
  IGI/IPI/HGI annotation is *circular* when a with/from partner (GAF column 8) is adjacent to the protein in one of the four
  interaction relations (STRING experimental, STRING co-expression, BioGRID physical, BioGRID genetic; not homology /
  orthology / PLM-kNN). Circular rows are dropped from the end-snapshot annotations and what is left is re-propagated; for
  PK only gains that survive count; targets with nothing left are dropped (val all-species: NK 115 -> 114, LK 343 -> 342,
  PK 2745 -> 2676). Partner IDs: UniProtKB directly (via sec_ac), `SGD:` IDs and `AGI_LocusCode:` through the STRING alias
  tables; 92% of partner tokens resolve (unresolved ones count as non-adjacent, i.e. the annotation is kept). On val 5,624
  of 9,607 partner-evidence rows (59%) are circular. Files: `targets_*_nc.tsv` / `gt_*_nc.tsv` in every split folder
  (categories NK_nc, LK_nc, NKLK_nc, PK_nc; `cafa.evaluate_all(..., noncircular=True)` and `--noncircular`).
- 2026-10-05 — M7.3/M7.4 machinery (`freeze.py`, `final.py`, `baselines --frozen`, `train --split test`). Freeze writes at most
  three hashes (main GNN, best sequence-only baseline, best network baseline; baselines are hashed from their family,
  selected config and training parameters) into `reports/frozen_configs.txt` (hash per line, `#` comments) and refuses to
  overwrite without `--force`. Test-time retraining uses exactly the rounded mean validation `best_epoch` of the frozen
  config (B6: of its B4) and never evaluates on the test split; `train_mlp` / `fit` raise if the test split is requested
  without fixed epochs. `final.py` evaluates the 5-seed predictions on standard and non-circular GT and runs the paired
  bootstrap (Holm over species x category) against the best sequence-only and best network baseline; it was
  rehearsed end-to-end on the yeast-only validation data (`reports/M7_final_rehearsal_dev.md`), so the test run is the
  same code path with `--split test --final --config-hash <frozen hash>`.
- 2026-10-05 — Split variants for E20 / E25 are encoded in the split name (`val@<variant>`, folder `splits_<variant>/val`,
  definitions in `configs/data.yaml: variants`; build with `python -m gobp.splits --variant ...`): label set and an excluded
  GAF qualifier prefix (`no_upstream` = `acts_upstream_of*`) change training labels, targets, ground truth, IA, term scalars and the
  non-circular GT together. Target counts shift accordingly (all-species val NK/LK/PK: default 115/343/2745, cafa_full
  133/341/2767, exp_strict 140/429/2434, no_upstream 105/377/2522), so variant results are only comparable as "each variant
  against its own ground truth" (T5, S3). Variants exist for the validation split only. E22 (one model per species) is a job
  per species/seed in the matrix; E27 (species-specific IA) is evaluation-only (`sections.ia_sensitivity`).
- 2026-10-05 — Publication generators have a *final mode* (`Ctx.mode = "final"`): they build the study from the frozen
  models only (main-model seeds + frozen baselines), with the roles (main, best sequence-only, best network baseline) taken from
  the freeze and never re-selected on the data being scored. `python -m gobp.analysis.registry --split test --final
  --config-hash <hash>` writes to `paper/test/`, `--rehearse` runs the same generators on validation data into `paper/rehearsal/`
  (done on the yeast dev runs). Pre-specified for the test phase (P4): F3, T3, F4, F7, S1, T7 (H1 and H2 only, since H3-H6 need
  runs that are not frozen) next to S5 and the final report. Everything else is validation-only.
- 2026-10-05 — Full-scale cost of the main model, measured once on this 8-core CPU (E11: 54,214 nodes, 13,591 vocabulary terms, all
  three species, whole GO DAG, batch 512): 9.9 M parameters, **~15 s per training step, 47 steps per epoch = ~12 min per epoch, peak
  RSS 6.6 GB**. That exceeds the plan's 5 min/epoch CPU target, so the full runs (E07-E26, 3 seeds, up to 100 epochs, patience 10) are meant
  for a GPU node; the plan's CPU fallbacks (d = 128, term-encoder caching) cannot be used with prototypes on (batch-dependent term
  encoder), so d = 128 is the CPU option (`model.d=128`). The training loop itself is device-agnostic (`train.device=cuda`) but was only run on CPU.
- 2026-10-05 — Slurm pipeline (`scripts/slurm/`). One generic job script (`stage.sbatch`) dispatches to `stages.sh`; `submit_pipeline.sh`
  chains setup -> data -> prepare -> {baselines (3 jobs), experiment array} -> analysis with `afterok` (the analysis uses `afterany` for the array so a
  failed run does not block the others) and stops at C3. The test phase is a separate script that requires `--approve-test-unlock`, a freeze,
  the C3 package, and refuses to run again once `reports/M7_test.md` exists. Tested with a fake sbatch (19 tests) and by running the `analysis`
  and `exp` stages locally in dev mode; not run on a real cluster. Fixes made for parallel jobs: MLflow errors no longer abort a run, and the
  frozen-baseline retrain keeps `--device`. A re-run of the analysis stage re-freezes only while `reports/final_runs.log` does not exist.
- 2026-10-05 — Decision (project owner: "chain all"): `submit_pipeline.sh` now chains the test phase behind the analysis by default.
  Rationale and trade-off: the frozen configs come from a rule fixed in advance, so the test split is still evaluated once and nothing is tuned
  on it, but the C3 review of validation results no longer precedes the test run (`--stop-at-c3` restores the pause). Safeguards moved from the
  submit script into the stages: `final_*` refuse without a freeze, a recorded approval (`reports/test_unlock_approval.txt`, written at
  submission and marked pre-approved), in dev mode, or after `reports/M7_test.md` exists; `--dev` never chains; test jobs use
  `--kill-on-invalid-dep=yes`. Consequence to remember: if the validation results show a problem (e.g. a bug found after the fact), the
  test run has already been spent and any re-run is post hoc.
- 2026-10-18 — Validation graph (rule L2 for the validation split). The first graph used STRING v12.0 (2023-08) and BioGRID
  4.4.234 (2024-05) for both splits. Both postdate the dev-train snapshot (2022-09-16), so they contain interactions curated
  from papers that also produced the new validation annotations (IMP/IDA/IPI from the same publication); the non-circular
  ground truth only removes partner-adjacent IPI/IGI/HGI, so validation favoured network models and the freeze picks configs
  on validation. Now two vintages (`graph_vintages` in `data.yaml`): `val` = STRING v11.5 (files dated 2021-06/2021-10) +
  BioGRID 4.4.212 (August 2022), edges in `processed/edges_val/`; `test` = the previous graph in `processed/edges/`.
  Homology, ortholog, homology_x and plm_knn use no interaction source and are shared. `edges_dir(split)` picks the vintage
  and raises when the validation graph is missing (no silent fall-back); B3 / B6 / GNN / non-circular GT / reports all take it
  from the split. Alternative kept out: dropping STRING for validation. Everything computed on validation before this change
  (B3, B6, E07-E11, non-circular `val` ground truth, M4 and M5 reports) used the newer graph and must be re-run.
- 2026-10-20 — Extra training species (planned, not implemented; `PLAN.md` M8, `cafa_plan.md` WP6). Five organisms are added as
  **training-only** species: mouse, rat, fly, *S. pombe*, *E. coli* K-12. They contribute labels and graph nodes but are never
  targets, never enter IA or any metric, and the locked test definition stays human / yeast / Arabidopsis. Basis (counted on
  dated files, direct experimental BP annotations with the `exp_noexpr` code set, 2022-09 -> 2024-06): mouse about 10.9k genes
  (654 new, 1,623 gaining terms), rat 4.2k (261 / 424), fly 5.3k (215 / 678), *S. pombe* 2.7k (171 / 549), *E. coli* 2.5k
  (146 / 293). Rejected: worm (49 new genes), zebrafish (GOA 186 -> 196 jumps from 1.1k to 4.6k proteins through an identifier
  migration, not new knowledge), chicken / cow / pig / dog / *Dictyostelium* (0.07-1.1k annotated proteins, no 2022 file in
  `old/`), *C. albicans* (1.4k, mixed strains, low priority). Mouse has no GOA file between 2021-11-08 and 2023-02-02, so its
  labels come from the MGI GAF of the GO release archive (2022-09-19 and 2024-06-17), as do *S. pombe* (PomBase) and *E. coli*
  (EcoCyc); rat and fly use GOA `old/` on the exact snapshot dates. Rows dated after the split snapshot are dropped (GAF
  column 14). IA stays estimated from the three core species so metrics remain comparable with and without the extra species.
  Pre-registered rule: the main model becomes the aux-species variant only if it beats E11 on validation NK+LK wFmax by a paired
  bootstrap (p < 0.05); the sequence-only baselines get the same extra labels first. Decided before any freeze.
- 2026-10-20 — ESM-2 in its own GPU stage (`cafa_plan.md` WP0). `prepare` is a CPU job but called `esm_hpc --device cuda`, which
  fails and cancels all later stages through `afterok`; and `matrix.py` scheduled E18 even without ESM features. Now: stage `esm`
  (GPU, `TIME_ESM`, resumable) runs only with `WITH_ESM=1`, after `prepare`; the experiment array depends on
  `afterok:prepare,afterany:esm`, so a failed `esm` job only costs E18/E18b; `matrix --with-esm` is the only way E18/E18b are
  scheduled; the data stage caches the weights in `data/raw/hf` (`esm_hpc --fetch-only`). New E18b (`features: prott5+esm2`,
  columns concatenated, a multi-PLM input; ProtBoost itself uses ProtT5 only), 1 seed, validation only. `WITH_ESM=0` behaviour is unchanged.
- 2026-10-20 — Seed average and score fusion are derived rows (`cafa_plan.md` WP1). `<exp>:seedavg` = element-wise mean of the
  seeds' score matrices (family `SEEDAVG`, never selected or frozen); tables keep mean ± sd of single seeds as the primary result.
  Fusion = weighted mean of the seed-averaged main model and the best sequence-only baseline (`--fusion-net` adds the best
  network baseline), on raw scores or global percentile ranks (`models/fusion.py`); mode and weights (grid 0.1, or 0.25 for three
  components; ties -> closest to uniform, raw before rank) are fitted on validation NK+LK wFmax (`Task.selection_metric`) by
  `gobp.freeze`, which writes `reports/fusion.json` (with the paired-bootstrap result vs main) and lists its hash in
  `frozen_configs.txt`/`.tsv` as a derived entry. The number of frozen *trained* configurations stays 3. `fit_*` raise on any split but
  `val`; `final` only applies the stored weights, checks the hash and refuses on the test split when the file is missing.
- 2026-10-20 — Unpublished-annotation categories `NK_pub`, `LK_pub`, `NKLK_pub`, `PK_pub` (`cafa_plan.md` WP2.1; `gobp.unpublished`,
  `gobp.pubdates`). GAF column 6 is now parsed (`reference`). A new direct end-snapshot BP annotation (protein, term; "new" =
  not already in the propagated start labels) is kept only if **every** supporting row cites only PMIDs and **all** are dated after
  the start snapshot S (val: 2022-09-16). Rows with a non-PMID reference (GO_REF, Reactome, DOI) or a PMID with no resolvable date
  are dropped (the conservative direction). The date of a PMID is the earliest of NCBI `sortpubdate`, `epubdate`, `pubdate` and the
  Entrez/PubMed history dates (year-only dates count as 1 January), so a paper is called new only if it was public for the first time
  after S. Kept direct annotations are propagated; PK keeps new terms only, targets without a kept annotation are dropped. Dates are
  cached in `data/interim/pmid_dates.parquet` (travels in the data tar; `prepare` skips the `_pub` files with a warning if there is
  neither internet nor cache). The test split builds its files inside `final` (behind the lock guard), validation in `prepare`.
  Validation coverage: 344 of 5,361 new direct annotations (6.4%; CAFA5: 5.3% over all aspects), targets kept NK 26/115, LK 65/343,
  PK 159/2,745. The raw counts are small: `_pub` numbers are reported with their n and are descriptive, not a selection criterion.
- 2026-10-20 — Score over time (`cafa_plan.md` WP2.2; `gobp.timeline`, figure F-time). Intermediate GOA releases verified under
  `old/` for all three species; the release numbers advance in lockstep (213/114/186 -> 223/124/196, ten releases for 21 months), so
  every second one is used: dev + 2, 4, 6, 8 = 2023-02-07, 2023-05-18, 2023-09-21, 2024-02-09 (dates from the GAF headers, identical
  across species). New download group `timeline` (12 files, about 80 MB, in the data stage), key `intermediate_snapshots` in
  `data.yaml`, annotation tables `ann_i02..i08.parquet` built by `gobp.annotations`. The validation predictions are not changed: only
  the ground truth is cut at each date (categories re-derived with `splits.classify` from the dev labels; IA and vocabulary stay those
  of the validation split; proteins outside the validation master list are dropped). The t0 row reproduces the validation table
  exactly (checked on the yeast dev runs). Early cutoffs have very few NK/LK targets (yeast dev: 1-2 until 2023-09), so the curves
  are meaningful for the pooled scope and for PK only; the table lists n for every point. Test-side time analysis is not built.
- 2026-10-20 — PK gap as a headline view (`cafa_plan.md` WP2.3; `analysis/pkgap.py`, validation report section 1c, table T8, thesis
  chapter 7). Per model and scope the relative change of wFmax on PK versus NK and versus LK, and the paired bootstrap E10 - E08
  (label-as-input) on PK with NK and LK for contrast. Scoring differs from CAFA5: PK uses the split-specific unconditional IA and
  our wFmax on new terms only, not CAFA5's conditional IA, so the size of the gap is comparable in spirit but not in value
  (see WP2.4). T8 is validation-only and not in the pre-specified test-phase item list.
- 2026-10-20 — Conditional IA for PK (`cafa_plan.md` WP2.4): **not implemented, documented.** The CAFA5 appendix with the derivation
  could not be read (bioRxiv answers every full-text, PDF and supplement request with HTTP 429 / Cloudflare 1015; Europe PMC lists
  the preprint PPR1212545 but serves no full text), and the abstract-level description does not determine the estimator (what is
  conditioned on, how the conditional probabilities are smoothed). We therefore keep the unconditional, split-specific IA for PK
  (`IA_<split>.txt`, estimated from the training labels) and state in the thesis that PK numbers differ in weighting from CAFA5.
  Revisit if the appendix becomes readable: `ia.conditional_ia` plus a `PK_wFmax_cond` column, validation only.
- 2026-10-20 — B7, the non-experimental reference baseline (`cafa_plan.md` WP3; CAFA5's "non-experimental annotations" baseline).
  `parse_gaf(all_codes=True)` keeps the rows with IEA, ISS, ISO, ISA, ISM, IGC, IBA, IBD, IKR, IRD, RCA, NAS, ND (NOT rows dropped as
  everywhere), stored as `ann_nonexp_dev.parquet` and `ann_nonexp_t0.parquet` only (the split starts; never t1, which would leak
  the future). B7 scores 1 for every propagated non-experimental term of a target at the start snapshot and runs through the normal
  evaluation path (`EXP_ID` E30, stage `bl_cpu`). It uses inferred GO annotations that no other model sees, so it is a labelled
  reference row in the M5 table, outside `SEQ_FAMILIES`/`NET_FAMILIES` (never the bar to beat, never frozen). **E28** (the GNN with
  non-experimental annotations as input) stays deferred: it changes the question from "sequence + network" to "what curators
  already infer"; decide after the first cluster validation results, label it like E13 if run, and never freeze it as the main model.
- 2026-10-20 — Evidence corrections from reading ProtBoost (arXiv 2412.04529) in full and verifying the bibliography
  (`cafa_plan.md` WP4). (1) ProtBoost uses ProtT5 embeddings and taxon features, not ESM-2 (ESM-2 is only named as an available
  model family); E18/E18b are therefore motivated by NetGO 3.0 (ESM-1b) and by the general question whether a second PLM helps, not
  by "both winners". (2) 0.62 in ProtBoost's ablation (Table 1) is a public-leaderboard score; its final score on newly annotated
  proteins is 0.58240 (rank 2; third 0.57276, fourth 0.56245), and it trained with random 5-fold GroupKFold CV plus a small recent
  holdout. The two numbers come from different test sets and only indicate that retrospective scores overstate prospective ones.
  (3) The external-data (GOA) step is +0.02, the GCN stacker step +0.03 (combined with the NN ensemble +0.02 in the same table).
  (4) The CAFA4 report title is "On the state of protein function prediction: a report on the fourth CAFA challenge"
  (bioRxiv 10.64898/2026.05.06.722942); LAFA is a Bioinformatics Advances 2026 paper (10.1093/bioadv/vbag221), not only a thesis.
  `thesis/references.bib` now holds verified entries (Crossref / Europe PMC / arXiv / CVF) for all cited works.
- 2026-10-20 — Timeline and source differences to CAFA5 (`cafa_plan.md` section 1; thesis chapter 3, "Relation to the CAFA5 protocol").
  CAFA5: training UniProt 2022_05, deadline 2023-08-21, ground truth to UniProt 2025_03 (23 months), 90 species, GO frozen
  2023-01-01, conditional IA for PK. Here: validation 2022-09-16 -> 2024-06-14 (21 months), test 2024-06-14 -> 2026-07-08 (25 months),
  three GOA species, `go-basic` 2024-06-17, unconditional split-specific IA. Scores are not comparable with CAFA5; it is cited for
  the protocol only. Note for the thesis: the CAFA4 preprint calls partial knowledge new in CAFA4, the CAFA5 paper says PK was
  introduced in CAFA5; we cite both as sources of the category without taking a side.
- 2026-10-20 — Training-only species, additions to the entry above (`cafa_plan.md` WP6; not implemented yet). Rule L11 (aux label
  dating: rows dated after the split snapshot S are dropped on top of choosing the nearest archive release, same `exp_noexpr`
  evidence set) and rule L12 (aux graph vintages follow the per-split STRING / BioGRID vintages of L2) are adopted as design rules to
  be added to the leakage table when WP6 is implemented. `data.aux_species: []` (default) must reproduce today's arrays bit-for-bit;
  the sequence-only baselines get the same extra labels (`B4a`, `B5a`) before the bar to beat is set; main-model rule: E29 replaces
  E11 only with a paired-bootstrap p < 0.05 on validation NK+LK wFmax.
- 2026-10-20 — GPU memory request. Every GPU job of the pipeline (`esm`, `bl_gpu`, `bl_b5`, the experiment array, `final_bl`,
  `final_main`; also the legacy `submit_all.sh` and `run_local.sh`'s GPU check) now asks for 24 GB of GPU memory: `GPU_MEM_GB=24`,
  requested as `--gres=gpu:1,gpumem:24G` (`GPU_MEM_GRES`, default `gpumem`) and/or `--constraint` (`GPU_MEM_CONSTRAINT`), because
  plain Slurm has no memory flag and the mechanism is site-specific. Independently of the request, `gpu_guard` runs
  `check_gpu.py --min-mem-gb` and stops with exit code 4 when the visible card has less than 97% of 24 GB (accepts A10, L4, A5000,
  RTX 3090/4090; rejects 16 GB and 20 GB cards). `GPU_MEM_GB=0` removes both the request and the check.
- 2026-10-20 — Training-only organisms implemented (`cafa_plan.md` WP6; `PLAN.md` M8; code in `aux_species.py`, `graph/aux_graph.py`,
  extended `Task`, E29 / E29a-c, B4a / B5a, `WITH_AUX=1`). Design choices that differ from or sharpen the plan:
  (1) **Separate tables instead of one enlarged index.** Core arrays are untouched: `proteins_aux.parquet` continues the index after the
  54,214 core proteins (120,891 in all), labels / features / joint graph live in their own files (`interim/aux_ann_{dev,t0}`,
  `x_prott5_aux.npy`, `processed/edges_aux[_val][_dev]/`). `Task(..., aux=())` is bit-identical to before; with `aux` it appends rows
  to `proteins` and `train` while targets, IA and the **vocabulary stay core-only** (terms seen only in training-only organisms have
  IA 0 and would not count anyway; every model keeps the same score width). `hash_of` drops empty `aux_species` / `aux_tag`, so existing
  config hashes are unchanged. (2) **Labels (L11).** Mouse: MGI GAF of the GO archive (2022-09-19 / 2024-06-17), PomBase and EcoCyc
  likewise, rat / fly from GOA 199 / 209 and 114 / 124; rows dated after the split snapshot (20220916 / 20240614) are dropped, rows
  without a date too. The PomBase GAF uses taxon 4896 next to 284812, so both are accepted. MGI / PomBase ids map through the
  proteome's UniProt ID-mapping file (an id mapping to several proteome entries labels all of them); EcoCyc and GOA rows are UniProt
  accessions already. Proteins with BP labels at dev (t0): mouse 10,093 (10,048), rat 4,435 (4,429), fly 5,139 (5,273), S. pombe
  2,347 (2,377), E. coli 2,558 (2,633); unmapped ids 1-6% (mouse 804 of 13,431 at dev). (3) **Graph (L12).** Core raw interaction tables
  are reused; training-only organisms add STRING and BioGRID of the same vintage (v11.5 / 4.4.212 for val, v12.0 / 4.4.234 for test; the
  manifest dates are checked by `check_l2`). STRING ids are mapped by alias, then by MMseqs2 sequence fallback above 5% unmapped; the
  rat fallback uses 90% identity / 70% coverage (98% / 90% left 22% of the rat ids unmapped, now 13% at val); E. coli in v11.5 only has
  `BLAST_UniProt_AC` aliases, accepted for the training-only organisms only. BioGRID organism ids: 10090, 10116, 7227, 284812,
  511145 (E. coli K-12 MG1655; 83333 has no rows). Sequence relations are recomputed over all proteins. (4) **Baselines.** B4a / B5a train
  on the same extra labels; `Study.best_seq(aux=True)` lets them compete for the bar only when the main model uses the extra data
  (`freeze` decides from the main config), so H1 for E11 keeps its original bar. (5) **Rule 9** is automated: `MAIN_EXP=auto` runs
  `gobp.analysis.aux_rule` in the analysis stage (E29 replaces E11 only for a positive NK+LK difference with p < 0.05); the test
  phase reads the frozen main model from `frozen_configs.tsv`. (6) **Not done / unmeasured.** The full 8-species build (MMseqs2 over
  120,891 proteins, ProtT5 for 9,974 of the 13,814 fly proteins that UniProt has no embedding for) and every E29 / B4a / B5a result
  need the cluster; fly coverage is 27.8% until `aux_embed` has run. Verified locally on a yeast + E. coli miniature (graph build for
  both vintages, an E29 dev run, B4a): peak RSS 1.7 GB for 10,469 nodes (E11 full scale on 54,214 nodes: 6.6 GB), so about 15 GB is to be
  expected for 120k nodes; GPU memory is unmeasured and `NeighborLoader` is not built.
- 2026-10-20 — Missing networks (WP7, `cafa_plan.md`): E30 transferred-network relations, E31 relation dropout, E32 hidden-network
  evaluation. Basis: validation targets with a STRING experimental edge are 83% (human NK), 93% (yeast NK) but only 38%
  (Arabidopsis NK); the model reaches a homolog's network only through two message-passing layers and training never removes a
  whole network. `net_transfer_x` (directed: interaction partners of cross-species counterparts, `S P`) and `interolog`
  (`S P S^T`, pairs within one species) are built from other species' networks only, with the split's own interaction vintage
  (L2) and no GO-derived channel (L1); written by `python -m gobp.graph.transfer` into each edge folder (1.00M and 0.72M edges on
  the validation graph; 62 / 81 / 60% of human / yeast / Arabidopsis proteins receive an edge). E31 hides every interaction relation of
  a random 25% of the nodes in each step (`model.rel_dropout`, absent in the default config so existing hashes stay). E32
  (`python -m gobp.hidenet`) re-scores finished validation runs with the networks of all targets, or of one species, removed from the
  edge tables and the transferred relations rebuilt from the reduced tables; validation runs only. Known limit: E31b trains with a
  second-order path (a counterpart's transferred edges still carry a hidden node's own interactions) that E32 removes at
  inference. E30 / E31 / E32 are ablations and robustness analyses; they are outside the pre-registered main-model rule, so the main
  model stays E11 (or E29 by that rule) unless a rule for them is added at C3.
- 2026-10-21 — Fly commented out of the training-only organisms. Reason: UniProt has no ProtT5 file for *D. melanogaster*, so only
  27.8% of its 13,814 proteins had an embedding and 9,974 would have needed local computation (hours on a GPU, a CPU run is not
  practical); training on mostly zero features would have hurt more than the 5.1k labelled fly proteins help. How: the fly lines are
  commented out in `configs/data.yaml` (species, `aux_label_snapshots`, the 10 downloads); `proteins.AUX_SPECIES` is now read from the
  `role: aux` entries of that file, so the registry follows the config. Consequences: the training-only set is mouse, rat, *S. pombe*,
  *E. coli* (species ids 3-6, 52,863 proteins; 107,077 with the core ones, 54,214 + 52,863), `E29` has four organisms, `E29b` (mammals +
  fly) moved to `configs/exp_disabled/`, the `aux` download group has 43 files (about 0.8 GB), and the ProtT5 coverage of the remaining
  four is 99.98-100% (3 proteins missing), so `aux_embed` computes almost nothing. Local aux tables, labels, features and the dev
  miniature were rebuilt (indices shifted). To bring the fly back: uncomment those lines, move E29b back, rebuild with
  `python -m gobp.proteins --aux`, `gobp.aux_species`, `gobp.features.protein --aux --compute-missing --device cuda`, `gobp.graph.aux_graph`.
  The 2026-10-20 entries above describe the five-organism design and the numbers measured with fly.
- 2026-10-21 — GPU memory request made opt-in. The default `--gres=gpu:1,gpumem:24G` (2026-10-20) was a guess at the site's gres name and
  made `sbatch` fail on the user's cluster with "invalid generic resource specification". `GPU_MEM_GRES` now defaults to empty (so does
  `GPU_MEM_CONSTRAINT`); `submit_pipeline.sh` prints a note when neither is set, and `scripts/slurm/probe_gpu.sh` shows how the site names
  its GPUs. The 24 GB guarantee itself is unchanged: `gpu_guard` checks the card's memory at run time in every GPU stage (exit 4).
- 2026-10-21 — Term text model robustness (MiniLM / PubMedBERT via the sentence-transformers package, unchanged in principle).
  The loader already used the Python package by model name (cache in `data/raw/hf`); an offline node without that cache failed with
  the hub client's "make sure you don't have a local directory with the same name" error. Now `features.term` reuses an existing
  `processed/term_text_<model>.npy` (one row per ontology term) and does not load the model at all, so `prepare` on nodes with
  `DATA_TAR` needs no cache; `--force` recomputes; the loader catches any exception type (httpx, requests, OSError) and raises the
  clear "run --fetch-only" message. Not reproduced locally (download and cached/offline loading both work here), so the exact failure
  on the cluster is still to be confirmed from its traceback.
- 2026-10-21 — Text model from a downloaded folder. `GOBP_TEXT_MODELS_DIR` (site.env, exported by `config.sh`) names a folder that holds
  sentence-transformers model folders by their hub name without the organisation (`/home/sentence-transformer/all-MiniLM-L6-v2`). If the
  folder has a `modules.json` it is loaded with the package first (`SentenceTransformer(path)`), before the `data/raw/hf` cache and the
  hub; a folder that fails to load only logs a warning and falls through. The package is still what loads and runs the model. `--fetch-only`
  (the data stage) then succeeds without internet as well, and the offline error names this option.
- 2026-10-21 — Text model folder, second pass. A downloaded sentence-transformers folder is now found without setting anything:
  `text_model_dirs: [/home/sentence-transformer]` in `configs/data.yaml` (plus `$GOBP_TEXT_MODELS_DIR`, colon-separated, searched first).
  An entry may be the folder that holds the model folders or the model folder itself (`.../all-MiniLM-L6-v2`), and the folder may be a
  full sentence-transformers one (`modules.json`) or a plain transformers one (`config.json` only; the package then adds mean pooling,
  and with `normalize_embeddings=True` the embeddings equal the original model's). Checked end to end with both layouts, a hub that is
  switched off (`HF_HUB_OFFLINE=1`) and an empty cache: the model loads through the package from the folder and encodes. The reported
  error ("not cached in ../data/raw/hf and could not be downloaded") is what a node without internet and without the `data/raw/hf`
  cache printed; the relative `../data` means `GOBP_DATA` was a relative path, which now prints as an absolute one in the message.
  Also seen in the relocated checkout: the conda environment's editable install still points at the old nested `gobp/` folder, so
  `python -m gobp...` needs `PYTHONPATH=<repo>/src` or a fresh `python -m pip install -e .`.
- 2026-10-21 — Text model: the package's default cache is searched too. The loader always used the `sentence-transformers` package, but
  it pinned the cache to `data/raw/hf`, so a model that the package had cached on its own (loaded once by name into
  `~/.cache/huggingface`, `HF_HOME` or `SENTENCE_TRANSFORMERS_HOME`) was invisible and, without internet, reported as missing. Order is now:
  downloaded folder (`GOBP_TEXT_MODELS_DIR` / `text_model_dirs`), `data/raw/hf`, the package's default cache, then the download into
  `data/raw/hf`. Verified: model cached by name in a fresh `HF_HOME`, hub switched off, empty project cache -> found and encodes.
- 2026-11-03 — Correction to the WP7 entry (2026-10-20): the coverage numbers 83 / 93 / 38% (human / yeast / Arabidopsis NK targets
  with a STRING experimental edge) came from the graph built before the per-split vintages. The validation graph (STRING v11.5,
  BioGRID 4.4.212, M4 report of the cluster run) gives 70 / 93 / 62% (STRING) and 76 / 93 / 38% (BioGRID). The motivation for
  E30-E32 stands, at a smaller scale.
- 2026-11-03 — M6 report: the `selection` column of B4 / B5 / B6 showed the best seed instead of the seed mean (B4 0.346 vs
  the mean 0.338). Fixed (`SEED_FAMILIES` use the mean); the metric columns were already seed means. M7 / freeze were not
  affected (they use `selection_scores`, a seed mean).
- 2026-11-03 — WP8 / E33: heterogeneous full-graph model (`models/hetero.py`, `cafa_plan.md` WP8). Node types genes, BP terms,
  Pfam domains, MF / CC terms; edges gene-gene (the run's relations), gene-BP (training labels; each seed's edges removed in
  every step), BP DAG, gene-domain (pyhmmer hmmsearch with gathering thresholds), domain-domain (same Pfam clan, degree cap 30),
  gene-MF/CC (experimental annotations of the split-start snapshot, default evidence set), domain-MF/CC (pfam2go), MF/CC DAG.
  New rules: L13 Pfam release and pfam2go dated no later than the split start (val: Pfam 35.0 of 2021-11 and the pfam2go of the
  2022-09-19 GO release, version date 2022-03-16; test: Pfam 37.0 of 2024-05-28, pfam2go of 2024-06-17); L14 no BP mapping from
  pfam2go enters (they are electronic BP predictions). E33 replaces label-as-input and prototypes. Design finding: the loss only
  sees seeds, whose own gene-BP edges are hidden, so a protein's own known terms -> own prediction pathway is never trained;
  E11's label-as-input has the same gap (its own-label input is only trained as neighbour context), a plausible cause of its PK
  drop (0.19 -> 0.14). E33 therefore hides the targets' own BP edges at inference unless `model.pk_train` > 0 (E33d), which
  trains that pathway by showing half of some seeds' terms and scoring the rest. Experiments: E33a (genes + BP), E33b
  (+ domains), E33c (+ MF/CC, 30% of genes lose their MF/CC edges per step since NK targets have none), E33 (all, 3 seeds), E33d
  (+ PK training); B4d = B4 with a 256-d SVD of the idf-weighted gene x domain matrix, the fair bar for the domain variants (not
  part of the pre-registered sequence-only bar). New CPU stage `domains` (WITH_DOMAINS=1 by default, needs pyhmmer); its
  failure only costs E33b-d and B4d. E33* are outside the pre-registered main-model rule. Not yet run on real data.
- 2026-11-04 — WP9 (E34 / E35), from the validation results of E07-E33: ProtT5 alone (B4) matches every GNN on NK+LK, label-as-input
  breaks PK (E10/E11/E33d ~0.14 vs 0.19 when a protein's own terms are hidden: E33), relation dropout (E31) is the best NK+LK model,
  domains add nothing, MF/CC a little (E33c). E34 tests whether the plain mean aggregation is what limits the network: learned
  attention over the individual neighbours of each relation (q.k + c log w, starting as the weighted mean), own and neighbour
  embeddings concatenated (W [h || m], GraphSAGE / HinSAGE style), a learned gate on the neighbour update; on the E33a graph (own BP
  labels hidden at inference, so no PK collapse). E34a = mean + concat + gate, E34b = + relation dropout, E34c = + MF/CC terms.
  E35 adds guilt by association to the head: per relation the share of a protein's neighbours annotated with each term (one hop,
  no self loops, only visible labels: a seed's own labels never enter), added to the logits with one learned weight per relation
  (start 0); E35 uses co-expression, PPI, BioGRID, homology and PLM neighbours, E35b co-expression only. The learned version of
  Correct & Smooth, the best network baseline (B6). E35 is skipped by E32 (its GBA scores read the full networks). Post-hoc: these
  experiments were designed after seeing validation results; they are outside the pre-registered main-model rule, and any change
  of the main model on their basis is a post-hoc decision that must be reported as such.
- 2026-11-04 — plan_next.md part B, merged annotation pool: **pre-registered before any pool run**. (1) Data: experimental GO labels
  of every taxon from the all-species UniProt-GOA GAF at each split start (release 211 = 2022-09-16 for validation, 221 =
  2024-06-14 for test), same evidence filter as the core labels (the split's label set, no NOT, UniProtKB), plus the L11 date cut
  (column 14 <= the split start, undated rows dropped); the core taxa (9606, 559292, 3702) and core accessions are excluded, their
  labels come from the species GAFs as before. Version 1 is Swiss-Prot only (sequences from `uniprot_sprot.fasta.gz`, ProtT5 from
  the Swiss-Prot per-protein file); TrEMBL rows are counted (`interim/pool_stats.json`) and dropped. Pool proteins follow the core
  ones in the index (`proteins_pool.parquet`), carry training labels only, are never targets, never in IA or any metric; the
  vocabulary stays the core one. Species id: the 8 taxa with most BP-annotated pool proteins at the validation start get their own
  id, the rest share one. (2) Baselines B0m, B1m (MMseqs2 core vs pool added to the core hits), B2m, B4m, B5m, B6m (B4m smoothed
  over the core graph; pool proteins are isolated nodes). The 3-species runs stay unchanged. (3) **H1 bar with the pool**: a main
  model trained with the pool (`data.pool: true`, E36 / E37 / E33m) is compared with the best sequence-only baseline over B1, B2,
  B4, B5, B1m, B2m, B4m, B5m (the 3-species bar alone would credit the extra labels to the graph); the freeze applies this
  automatically. A 3-species main model keeps the pre-registered 3-species bar. (4) Expected: B1m / B2m / B4m gain most for NK;
  the network gain over the pool bar shrinks. Both outcomes are reportable. (5) The pool cannot be combined with `aux_species`
  (WP6); the pool already holds those organisms' labels. Pipeline: `WITH_POOL=1` adds the CPU stage `merged` (download + stream
  + MMseqs2) and the GPU stage `bl_pool`.
- 2026-11-04 — Step 0 (plan_next.md A3-A6): `python -m gobp.analysis.step0` (run in the analysis stage) writes
  `reports/step0_diagnostics.md`: A4 B3 on the clean validation graph vs the later test-vintage graph, with the IA-weighted share
  of a target's validation ground truth that its neighbour already carries, for edges in both graphs vs only in the later one
  (the leakage signature); A5 training curves from `runs/*/log.csv`; A8 the validation runs ranked by NK+LK and by the mean of
  NK+LK and PK wFmax (the selection-rule decision itself is still open). A3: cached B5 runs older than the term-input fix
  (`MLP_VERSION` stamp in their config.json) are retrained by the next `bl_b5`.
- 2026-11-04 — E36 / E36b (part B, before any pool run): B4m scores enter the GNN as node features only **out of fold**. In-sample
  B4m scores of a training protein come from a model trained on its own labels, so the GNN would learn to copy them (the
  label-as-input leak again). `gobp.models.oof`: the BP-annotated training proteins (core + pool, PK targets included) are split
  into 5 folds, grouped by close homology (MMseqs2 identity >= 0.5, both coverages >= 0.8, connected components, whole groups
  into the smallest fold); fold model k trains on the other four and scores fold k; every other core protein (NK / LK targets,
  unannotated nodes) gets the mean of the five fold models, so all nodes carry scores of a model trained on 80% of the labels.
  Fold models early-stop on the validation targets like B4; the test run uses the rounded mean validation best epoch (stage
  `final_oof`, a no-op unless the frozen main model reads `b4m_oof`). E36 = E31 + `prott5+b4m_oof`, E36b = E34b + the same (own
  BP terms hidden, no PK collapse); 3 seeds each; `data.pool: true`, so the pool bar applies. The out-of-fold scores of the
  validation targets are themselves scored (`oof_selection` in `x_b4m_oof_val.json`).
- 2026-11-04 — E37, E33m, E33cm, B4dm (part B, before any pool run). **E37** (`models/stacker.py`): per term-frequency bucket (5
  quantile buckets of the training counts) a logistic combination of the out-of-fold B4m logit, the one-hop label share of each
  E35 relation (co-expression, STRING PPI, BioGRID, homology, PLM; row-normalised weights, no self loops) and a has-neighbour flag
  per relation; it starts as B4m (weight 1 on its logit, 0 elsewhere). Trained on the core training proteins with their training
  labels for a fixed 5 epochs: a training protein's inputs never contain its own labels (out-of-fold B4m, no self loops), and
  nothing is fitted on the validation targets, so its validation score is not optimistic. This replaces the plan's "weights on
  validation" (that would have needed a cross-fitted validation score). **E33m** = E33a with the pool's proteins as gene nodes
  (`data.pool_nodes`): no gene-gene edges, only their BP labels (hidden while they are seeds, like every seed); they are training
  seeds, never targets. **E33cm** = E33c + pool nodes with their MF / CC annotations at the split start (the pool GAF's
  experimental MF / CC rows under the same L11 date cut and label set) and Pfam hits (`python -m gobp.domains --pool`, the same
  dated Pfam release as the core). **B4dm** = B4m + the Pfam SVD of the pooled gene x domain matrix (fitted over core + pool), the
  fair bar for E33cm, outside the H1 bar like B4d. With `train.sampling: species_balanced` the pool taxa count as one group next to
  the three core species. All four carry `data.pool: true`, so the pool bar applies; E33cm and E37 get 3 seeds, E33m 1. New CPU
  stage `domains_pool` (WITH_POOL=1 and WITH_DOMAINS=1; gates E33cm / B4dm).
- 2026-11-08 — **Mouse, rat, fly and worm become core (evaluated) species**; one joint dataset of seven species (project owner's
  decision; every split, IA, feature, graph, run and freeze is rebuilt; the earlier three-species test unlock of 2026-10-21 belongs
  to the old protocol). Reason: the three-species validation NK+LK set is 458 proteins. CAFA's own BP NK+LK benchmarks are of the
  same order (CAFA2 about 1,350, CAFA3 2,145, all species together), the CAFA5 evaluation is 70% PK, and the extra targets have to
  come from more species. In CAFA5's training set (UniProt 2022_05) the four add about 32k BP-annotated proteins to the 25.5k of the
  original three. Details: (1) **Labels** from the GOA species files of the same release day as the other species (mouse / rat
  199-223 numbering, fly / worm 114-138); `data.yaml` lists them for dev, t0, t1 and the four intermediate snapshots. (2) **Mouse at
  dev**: GOA/old/MOUSE has no release between 193 (2021-11-08) and 200 (2023-02-02). Taking a later release and cutting rows dated
  after the snapshot (rule L11) was measured on releases where both exist and recovers only ~90% of the real snapshot (Jaccard of
  experimental BP pairs 0.90 for human 215 -> 213, yeast 116 -> 114, mouse 200 -> 193; for human 628 BP proteins would look new,
  i.e. spurious targets). So mouse at dev is read from the all-species UniProt-GOA GAF 211 (2022-09-16, the pool's source), new
  snapshot syntax `all:<n>`, streamed once per taxon into `interim/gaf_taxa/`. Because mouse then comes from two sources across the
  validation window, `gobp.annotations` compares its rows of the all-species GAF 221 with `goa_mouse.gaf.209` (both 2024-06-14) and
  stops below Jaccard 0.98 (`source_check_min_jaccard`; `interim/source_check.json`, reported in M1). `prepare` therefore needs the
  pool sources (`scripts/fetch_pool_sources.sh`) and checks them first. (3) **Zebrafish is not added**: its GOA feed (ZFIN import)
  is unstable, experimental-BP proteins 4,324 / 1,137 / 2,871 / 4,621 / 3,537 in 2021-11 / 2022-07 / 2023-02 / 2024-06 / 2026-07
  (release 186, the dev candidate, is a 739 KB file); 2024-06 -> 2026-07 loses 2,430 and gains 1,346 BP proteins, which would be
  scored as NK targets (the CAFA3 Candida artefact). Rat, fly, worm and mouse churn like human (tens to a few hundred proteins per
  window). (4) **ProtT5**: mouse, rat, worm from UniProt's per-proteome files; fly has none, so the Swiss-Prot file plus a new
  GPU stage `embed` between `data` and `prepare` (protein index + `features.protein --compute-missing`, resumable in blocks;
  `prepare` reuses its embeddings; skipped together with `prepare`; no local embedding in `--dev`). The `data` stage now always
  fetches the ProtT5 weights. (5) **Networks**: STRING v12.0 / v11.5 (links, aliases, sequences) and BioGRID rows of the four
  (BioGRID organism ids = taxa); the BioGRID cache name now carries the organism ids. Rat keeps its looser STRING fallback mapping
  (90% identity / 70% coverage), now also in the core graph build. (6) **Rule L10** partners: MGI / RGD / FB / WB ids in with/from
  resolve through the UniProt idmapping files (`partner_ids` in `data.yaml`). (7) **Training-only organisms** are now only *S.
  pombe* and *E. coli* (E29 = both); E29a (mammals) and E29b (+ fly) moved to `configs/exp_disabled/`, E29c too (it equals E29).
  (8) `gobp.proteins` refuses to rebuild over a protein index with another core species set: `data/processed` and `data/interim`
  must be moved aside first (keep `interim/pmid_dates.parquet`), since several stages reuse caches they find there. (9) The
  pre-registered H5 claim (yeast > human > arabidopsis) is still checked on those three; the full order is reported next to it.
- 2026-11-09 — One UniProt release for the seven-species rebuild: 2026_04. Every UniProt source (reference proteomes and their
  idmapping files, the per-proteome and Swiss-Prot ProtT5 files, `sec_ac`, the Swiss-Prot FASTA of the pool) uses a
  `current_release` URL; the three-species files on disk are 2026_03 (downloaded 2026-10-04), and UniProt keeps no per-species
  files of earlier releases (only whole-knowledgebase tarballs), so fly and worm can only be fetched at 2026_04. Rather than mix
  two releases in one dataset, all of them are fetched again at 2026_04 (about 2.2 GB; the 2026_03 folders are moved aside, the
  data stage and `fetch_pool_sources.sh` download what is missing). Labels are unaffected (they come from the dated GOA releases);
  every derived table is rebuilt anyway. `uniprot_release` in `data.yaml` records it for the paper assets.
- 2026-11-10 — E24 made memory-efficient, same model. E24 (one parameter set per within-species relation and species) splits each
  within-species relation into per-species copies; every layer built an (N x d) message matrix per copy and a softmax over all
  copies, so memory grew with relations x species (about 45 copies with seven species: GPU OOM on 24 GB cards). A protein only has
  edges in its own species' copy, so the copies of one relation now share one attention slot (`<base>@species`; the cross-species
  remainder of a both-scope relation keeps its own slot): each copy is computed on its receiving rows only
  (`GraphData.compact_adjacency`) and added into the slot. Same parameters (older checkpoints load), and the same function:
  outputs, attention and gradients equal the per-copy computation in eval and train mode (DropEdge / dropout with the same seed),
  with hidden networks and with empty copies (`tests/test_e24_slots.py`). Measured on a synthetic 20k-protein, 7-species graph
  (30 copies -> 6 slots, d = 256, 2 layers, forward + backward): 7.0 GB -> 1.7 GB extra peak memory. The attention summary of E24
  now reports slots (`ProteinEncoder.attention_names`).
- 2026-11-15 — **Shortlist and selection rule for the first seven-species validation round, recorded before any seven-species
  run** (project owner's decision). Reason: 55 experiment configs exist and about 25 were never run; selecting among all of them
  on one validation set invites a winner's curse, and the three-species results say the gains are in labels, PK handling and
  stacking, not in more graph relations. (1) **Round:** `WITH_POOL=1`, `WITH_DOMAINS=0`, `--stop-at-c3`; baselines B0-B7 and the
  pool baselines B0m-B6m; experiments E07, E11, E31, E38a, E38b, E38c, E38d, E38, E39a, E39, E37, E36 (3 seeds each) and E13
  (1 seed, leakage reference, never a main-model candidate): 13 experiments, 37 runs. (2) **Diagnostics after the runs:** D1
  `gobp.selfhide`, D2 `gobp.analysis.netsignal`, D3 `gobp.hidenet` + `gobp.analysis.netuse` (E11, E31), D4
  `gobp.analysis.negsignal`, and `gobp.analysis.selection_rank`. (3) **Deferred to a later round:** E40-E44 and the structure
  edges (E42 / E42r), gated on D2 (run only if the interaction neighbours carry signal beyond random, `enrich` clearly above 1);
  the E33 family, E34, E35 and the domains stage (domains added nothing on three species); E29, E18 / E18b, E22-E26 (thesis
  ablations that do not change which model predicts best). (4) **Selection rule:** early stopping on pooled NK+LK wFmax
  (`train.selection: pooled`) instead of the species-macro metric; the main model is the shortlisted candidate (E13 excluded)
  with the highest mean of pooled NK+LK wFmax and PK wFmax on validation, seed mean; differences inside the bootstrap CI count
  as ties, broken in favour of the simpler model (fewer of the E38 changes). Pool runs are compared with the pool bar (B4m and
  the other pool sequence-only baselines), as pre-registered on 2026-11-04. This replaces the species-macro NK+LK rule of the
  three-species protocol and is post-hoc with respect to those results, but precedes every seven-species result.
  (5) **Wiring (same day).** `selection: pooled` in `configs/data.yaml` is the project setting (`task.default_selection`;
  `macro` when the key is absent): every `Task` uses it, so the GNN runs, the MLP baselines, the baseline config choice, the
  out-of-fold models, the stacker, `Study.best_seq` / `best_net` and the fusion fit all select on pooled NK+LK wFmax.
  `train.load_config` writes it into `train.selection`, so the config hash carries it (every hash differs from the archived
  three-species ones; `train.selection=macro` on a run restores the old metric and the old hash). The main model is chosen by
  `gobp.analysis.main_rule` (`MAIN_EXP=rule`, now the pipeline default; result in `reports/main_rule.json`): front-runner =
  highest mean of pooled NK+LK and PK wFmax (seed means); a candidate is tied when the 95% paired-bootstrap interval of
  front-runner minus candidate includes 0 on NK+LK and on PK; the simplest tied candidate wins, in the fixed order E07, E11,
  E31, E38b, E38c, E38d, E38a, E36, E39a, E37, E38, E39 (plain GNN variants, single Phase 2 changes, then combinations);
  E13 is refused as a candidate; without any shortlisted run E11 stays. `MAIN_EXP=auto` (E29 vs E11) and a fixed id still
  work. `gobp.analysis.selection_rank` now reports the recorded `selection`, `pooled`, `pk` and their `mean`. Alternatives kept out: running the whole matrix; keeping the species-macro metric (on three species it gave 45
  Arabidopsis proteins a third of the weight and ignored PK, 86% of the validation targets).

- 2026-11-15 — **Network audit and four added experiments (E45a-c, E46), recorded before any seven-species run.** Question: the
  network "should" help, so is the implementation wrong? No bug found in `models/gnn.py` / `train.py`; the three-species
  evidence says the clean edges carry little for these targets: label propagation alone (B3, no GNN) scores 0.244 (STRING
  experimental), 0.232 (co-expression), 0.186 (BioGRID) against 0.209 naive and 0.357 for B4, although 92 / 93% of the human
  NK+LK targets have a STRING / BioGRID edge; every single-relation GNN (E12) lands at 0.34-0.36; the same model with the
  GO-derived channels (E13) reaches 0.380, so the machinery passes signal that is there. Design weaknesses found: (a) the
  row-normalised mean discards edge confidence (a protein with one STRING edge of 0.15 takes that neighbour at full weight;
  the cutoff is 150); (b) the relation attention sums to 1 and the message is always added, so the model cannot decline the
  graph (E34's gate, not run); (c) neighbour labels pass through one 256-d mean vector (E35 / E37 give exact one-hop shares,
  not run); (d) the stem is one linear layer to 256 while B4 has a 512-wide hidden layer (E38a). New, all on top of E31:
  **E45a / E45b** `data.min_edge_weight` cuts the STRING relations at 0.4 / 0.7 when the edges are loaded (equal to building
  with a higher threshold, since the tables keep each node's strongest edges); **E45c** `model.agg_shrink: 1.0`, edge weight /
  (sum of the receiver's weights + 1) (`GraphData(shrink=)`; also used by the hidden-network scoring); **E46** adds
  `context_string`: STRING gene neighbourhood, fusion and phylogenetic co-occurrence combined as 1 - prod(1 - s / 1000),
  threshold and degree cap as the other channels. It is computed from genomes, not from GO (rule L1 holds; like every STRING
  channel its scores are calibrated by STRING against KEGG), built for both vintages and the aux graph, `enabled: false` in
  `graph.yaml` (not in `graph.pt`, the graph statistics, D2 or node2vec), and counts as an interaction relation (relation
  dropout and E32 hide it). Both keys are absent from `main.yaml`, so no existing hash changes. Seeds: E45a, E45c, E46 three,
  E45b one. They are ablations added to the round of the entry above (17 experiments, 47 runs) and are **not** main-model
  candidates (`main_rule.CANDIDATES` is unchanged). The raw edge cache of an earlier build lacks `context_string`, so the
  graph stage rebuilds the STRING relations once.
- 2026-11-15 — **Profile-similarity relations `gi_profile`, `ppi_profile` (E47, E47r), recorded before any seven-species run**
  (`graph/profile.py`). Reason: a raw interaction edge links two proteins that interact; for genetic interactions the
  functional signal is in genes with *similar interaction profiles* (members of one pathway, usually without a direct
  interaction), and shared physical partners link members of a complex that were never tested against each other. The graph
  held raw edges only. Construction: binary partner sets from the raw (uncapped) tables of the same vintage (`gi_biogrid`
  for `gi_profile`; `ppi_biogrid` and `ppi_string_exp` at score >= 400 for `ppi_profile`), each partner weighted by
  log(N / degree) so hubs count little, cosine similarity, a pair needs >= 2 shared partners and similarity >= 0.1, every
  protein keeps its 30 best pairs, then the usual degree cap (`profile` block of `graph.yaml`). No new source, so L1 / L2
  hold as for the sources; within-species by construction. `enabled: false` (a run opts in through `data.relations`), built
  for both vintages and the aux graph, counted as interaction relations (relation dropout and E32 hide them). **E47** = E31
  + both relations (3 seeds), **E47r** = E47 without the raw BioGRID relations (1 seed); ablations, not main-model
  candidates. The round is now 19 experiments, 51 runs. Known limits: (1) E32 drops the hidden proteins' profile edges but
  does not recompute the similarities among the remaining proteins, so a pair of non-hidden proteins may still be linked
  through a hidden shared partner (`build_profiles(hide=)` exists for a strict rebuild, not wired into `hidenet`);
  (2) one specific shared partner plus a hub satisfies the two-partner minimum, the hub's low weight then decides through
  `min_sim`; (3) the parameters (400, 2, 0.1, 30) are set a priori, not tuned; (4) only toy tests so far, size and runtime
  on the real seven-species tables are unmeasured (dense chunked products per 2,000 proteins). Alternatives kept out for
  now: Pearson correlation of quantitative SGA scores (needs the Costanzo score files, yeast only), dedicated
  co-expression resources (COXPRESdb, ATTED-II) and curated complexes (Complex Portal, CORUM), each a new dated source.

- 2026-11-16 — CAFA5 track, K1 code started (branch `cafa5-track`, package `src/cafa5/`, no `gobp` change). (1) `cafa5.ontology.GoGraph`
  is multi-aspect (BPO / MFO / CCO) and takes the propagation relation set as a parameter (default: is_a, part_of, regulates,
  positively / negatively regulates, as in the CAFA5 evaluation); it reuses `gobp.ontology.parse_obo`, so the planned "one allowed
  `gobp` change" was not needed. (2) `cafa5.data` builds `proteins.parquet` and propagated label matrices per aspect from the Kaggle
  files; not run on real data (the Kaggle files are not downloaded). (3) `cafa5.evaluate` runs the Zenodo README command with
  CAFA-evaluator-PK from `data_cafa5/venv_pk` (no `-max_terms`) for NK / LK / PK and computes the ranking score (mean wFmax over
  aspects on NK + LK); predictions are capped at 500 terms per protein and aspect. Tests: `tests/test_cafa5.py` (synthetic OBO).
  Open: the official-baseline reproduction (needs `baselines.tar.gz`, 2.97 GB) and the Kaggle data, both waiting for the owner.
- 2026-11-16 — CAFA5 track scope: the owner dropped K5's DeepGraphGO and DeepGOZero retraining (`cafa5_plan.md` updated); NetGO stays a
  leaderboard comparison only. The data pull runs on the cluster: `scripts/cafa5_prep.sh` (Zenodo record 22381862 incl. the 3 GB
  baselines, md5-checked; CAFA-evaluator-PK at the pinned commit in `data_cafa5/venv_pk`; Kaggle files with the owner's own token;
  then `cafa5.data`). Official CAFA-evaluator-PK check on the Zenodo files: perfect predictions give Fmax = wFmax = 1.0 (limited
  knowledge, BPO); one setting at th_step 0.1 took about 13 minutes.
- 2026-11-17 — **E48, E49 and three seeds for E47r, recorded before their runs.** Validation results of the E45-E47 round (NK+LK wFmax,
  pooled): E11 0.370, E45c 0.375 (3 seeds), E47 0.373 (3 seeds), E47r 0.376 (1 seed), E46 0.369 (3 seeds, no gain). The differences
  are at the level of the seed spread (NK sd 0.002-0.01), so E47r gets seeds 1 and 2 (it is now a starred row) before it is read.
  **E48** = E47r + `agg_shrink: 1.0` (the profile relations replace the raw BioGRID edges, confidence-aware aggregation), 3 seeds.
  **E49** = E48 + `hide_self_at_inference` (E38b), 3 seeds: the PK fix already found (E38b PK 0.19 vs 0.14-0.17, NK+LK unchanged)
  applied on top of the best network setting. PK stays below the sequence-only bar (B4 0.185) in every run without it. Neither
  is a main-model candidate (`main_rule.CANDIDATES` unchanged); they decide whether the next round builds on E45c + E47r.
- 2026-11-17 — **B9, a DeepGOZero-style baseline, trained on this repo's labels and splits** (reverses, for the main benchmark only, the
  2026-11-16 drop of DeepGOZero in the CAFA5 track, which stays dropped; the owner asked for it). `ELHead` (`models/heads.py`): GO
  classes are balls (unit-norm centre, radius) in one space shaped by the ontology axioms, `C is_a D` -> `|c_C - c_D| + r_C - r_D <=
  margin`-style box losses, `C rel D` (part_of, regulates, ...) -> the same with a relation translation; a protein is a point
  (ProtT5 -> the B4 MLP encoder -> Linear -> unit norm) that has function t when `x + e_hasFunction` lies inside t's ball, logit =
  scale * (r_t - distance) + bias_t (bias = training log-odds, rule L5). Loss = BCE over the training vocabulary + `el_weight` x the
  axiom loss (2,048 axioms of each kind per step, all classes, so unseen classes are placed too). Same features, vocabulary,
  selection (NK+LK wFmax, patience 10), 3 seeds and prediction files as B4/B5; stage `bl_gpu` (`--only B4 B6 B9`). Differences from
  the published DeepGOZero, stated so the row is not read as a reproduction: no disjointness axioms and no intersection /
  existential-on-the-left normal forms (the ontology tables keep is_a, part_of and the three regulates edges only), no InterPro or
  PPI features (ProtT5 only, as every baseline here), scoring the training vocabulary only (so the zero-shot capacity is placed by the
  axioms but not scored at NK/LK evaluation). B9 is a reference row **outside the H1 bar** (like B8 / B8s): `m5_report` lists it but
  the best-sequence-only bar stays B1/B2/B4/B5. Not run yet.
- 2026-11-27 — **CAFA5 K5: DeepGraphGO and DeepGOZero on the CAFA5 data, as a separate package** (`src/cafa5ext`, `CAFA5EXT_RUN.md`; owner's
  go-ahead, with the frozen CAFA5 track untouched). (1) Reason for a new package: the CAFA5 results are final and feed the preprint, so nothing in
  `src/cafa5`, `reports/cafa5`, `CAFA5_RUN.md`, `scripts/cafa5_*` or `submit_cafa5.sh` is edited; the package imports their paths, ontology, labels, STRING
  reader and evaluation harness read-only and keeps its own final-run log. (2) **Reimplementation, not the authors' code**: DeepGraphGO needs Python 3.8, torch
  1.6 and DGL 0.4.3 (NodeFlow), DeepGOZero needs Groovy / OWL tooling; both are written again in PyTorch with the published architectures and settings, the
  original repositories are pinned for reference. The deviations are listed in `CAFA5EXT_RUN.md`; the ones that matter for reading the results are the
  reduced DeepGOZero axioms (is_a and relationships only), InterPro 94.0 instead of the authors' InterProScan, and a random 5% validation set. (3) **InterPro
  release 94.0 (2023-05-09)**: the last release before the CAFA5 deadline (2023-08-21); a later release would put post-deadline signature knowledge into the
  features. (4) **Controls**: DeepGraphGO with 0 graph layers and DeepGOZero without the axioms use the InterPro input alone, so what the graph and what the ontology
  add can be separated from what InterPro already gives. (5) **STRING variants**: `all` (the paper's setting, text mining and database included) and `clean`
  (without the GO-derived channels), the same question as E13 in the thesis. (6) Download and checks are part of the pipeline (`cafa5ext_prep.sh`,
  `cafa5ext.checks`): md5 of the InterPro file, coverage of the InterPro matrix, STRING coverage, and a format check of every prediction file before it is scored.
  (7) **Not run on real data** at the time of writing; every number of K5 is still to be produced on the cluster. (8) Found while building: the authors' `go.norm`
  parser replaces `_` by `:` on the whole line, relation names included; kept as it is, with a test.
- 2026-11-27 — CAFA5 K5, cost check (`python -m cafa5ext.bench`; 8-core CPU machine without a GPU, synthetic STRING-sized graph, real ontology). Findings: the
  EL loss over the real ontology's 84,805 axioms costs 6.3 s per step on that CPU (GPU time unmeasured), a batch of 40 DeepGraphGO seeds reaches about 58,000 nodes in
  two hops, and building those ego networks (CPU) takes 0.19 s per batch. Changes made because of it, neither altering the computation: ego batches are built in
  worker processes (`--workers`, 0.066 s per batch with 4; batches proven identical by a test), and DeepGOZero got `--el-every k` (default 1 = as published; k > 1 is a
  deviation, to be used only if the first GPU run shows the EL loss dominates). DeepGOZero's default job time raised to 48 h. Job times for the other stages remain guesses
  until a GPU step time is measured on the real data.
- 2026-11-27 — **CAFA6 K5: DeepGraphGO and DeepGOZero on the CAFA6 data (`src/cafa6ext`, `CAFA6EXT_RUN.md`)**, built like the CAFA5 version (`cafa5ext`) and
  separate from both tracks (own data, results, scripts; the CAFA5 and CAFA6 code is read, not edited). (1) The models are those of `cafa5ext`, imported unchanged;
  `cafa5ext` gained two parameters for this (`build_adjacency(source=)`: where the STRING files are; the InterPro release as a parameter of the download), defaults unchanged.
  (2) Output as in the CAFA6 track: components (top 200 per protein and aspect) and Kaggle files, nothing scored; all 224,309 target proteins are predicted in chunks. (3) Variants of
  the files fixed before any run: each method alone, and the CAFA6 sequence fusion plus DeepGraphGO, plus DeepGOZero (with its zero-shot terms), or both. (4) **Assumptions, not verified**:
  InterPro 106.0 (2025-06-18) and STRING v12.0 are allowed, known training terms are dropped, 100 terms per protein and aspect. (5) Every component and every file is checked before it
  counts; the submission check rejects a file that covers under 99% of the targets. (6) A bug found by the tests and fixed: with no zero-shot classes in an aspect, the DeepGOZero zero-shot
  component came out empty. (7) Checked on a slice of the real CAFA6 files (stand-ins for InterPro and STRING only); not run at full size.
- 2026-11-27 — **The third GNN: attention over relations + concat + gate on the protein side with the linear head (`cafa5ext.gnn_att`, `cafa6ext.gnn_att`)**, requested to complete the
  2 x 2 design of `cafa5.gnn` (residual messages, linear head), `cafa5.gnn_go` (attention + concat + gate, term-as-node link-prediction head) and this model. (1) Where: new modules in the K5
  packages, not edits of the frozen CAFA5 files; `src/cafa5`, `reports/cafa5` and the CAFA6 files are only called. (2) How: `make_net_att` has `gnn_go`'s protein side and `cafa5.gnn`'s head
  and is swapped in for `cafa5.gnn.make_net` while the frozen `cafa5.gnn.main` (CAFA5) or `cafa6.gnn.main` (CAFA6) runs, so data, graphs, labels, training and evaluation are identical by
  construction and nothing is copied; the swap and the redirected outputs (`cafa5.REPORTS`, `cafa6.COMPONENTS`) are context managers that restore the modules, even on an error. The CAFA5
  prediction file is checked before it is scored; the CAFA6 component is checked after the run. (3) Tests: the protein side equals `gnn_go`'s with the same weights (1e-6); the frozen `fit`
  trains the new network; the wrappers set up and restore everything. (4) Run against the real frozen `cafa6.gnn.main` in `--smoke` on real CAFA6 labels and real STRING of one small species
  (stand-in embeddings): it runs and its loss falls; no score. (5) Not run at full size; no result exists, so no claim about which cell is better. A comparison of the heads needs the
  uncommitted `gnn_go` run as well; the `(residual, term-dot)` cell is not built.
- 2026-11-30 — **STRING taxon mapping (`src/cafa5/string_species.py`), changing the frozen CAFA5 network results (requested by the user)**. Found when the STRING download answered 404 for
  `559292` (yeast S288C): STRING files genomes under other taxon ids than the proteins carry (S288C 559292 -> 4932; E. coli K-12 83333 -> 511145 in v11.5 and v12.0, also 316407 in v11.5), so those proteins had no network and
  the earlier CAFA5/CAFA6 graphs were built without them. (1) Rule: the taxon itself if STRING has it; else the STRING genomes below it (at most 10, only when the taxon is at or below the species); else the nearest ancestor up to
  the species; never a sibling strain, never a taxon above the species. Needs STRING's `species.<version>.txt` and NCBI `nodes.dmp` (both fetched by `cafa5_string.sh` / `cafa6_string.sh`; the NCBI taxonomy is the current one, not dated to the
  CAFA deadline); without them nothing is mapped (old behaviour). The mapping is written to `<STRING_DIR>/taxon_map.tsv`. (2) Edited: `choose_taxa` in `cafa5/string_net.py` and `cafa6/string_net.py` (now returns STRING genomes), nothing else
  of the frozen code; the `cafa5ext`/`cafa6ext` graph caches are rebuilt when the mapping state changed (`graph_<variant>.stamp`). (3) Check of the taxa the user listed (9606, 3702, 10090, 7227, 10116, 6239, 9913, 185431, 284812, 44689,
  39947, 224308): STRING has them under the same id in v11.5 and v12.0; 83333 and 559292 are the two that were missing; 7995 is an order (Siluriformes), not a genome, and maps to nothing (7955, zebrafish, was probably meant). On the CAFA6
  proteins (224,309): taxa with >= 200 proteins whose id STRING does not have: 19 (v11.5) / 23 (v12.0); after mapping, STRING taxa kept 85 -> 95 (v11.5), 81 -> 86 (v12.0), protein coverage 66.2% -> 73.2% (v11.5), 65.5% -> 71.8% (v12.0).
  Still unmapped, >= 200 proteins each: e.g. 321314, 316385, 595496, 271848, 3888, 283643, 209901, 9600, 2787, 2788 (v11.5); more in v12.0 (208963, 170187, 557722, 5270, 425011, 451804, 7245): other strains whose genomes STRING does not carry.
  (4) Consequence: every CAFA5 network-dependent result (`net`, `gnn`, `gnn_go`, `fuse_*`, `cafa5ext`) differs from the frozen numbers once the new STRING files are in; the old results are to be kept as `reports/cafa5_before_taxonmap`.
- 2026-12-01 — **CAFA5 K4 (stacker) and K6 (report): `src/cafa5stack` (requested by the user), nothing in `src/cafa5` or `reports/cafa5` edited** (`CAFA5STACK_RUN.md`). (1) Out-of-fold scores need components trained
  without the scored proteins, which the frozen track never produced (it has no internal split): five homology-grouped folds (MMseqs2 clusters at 30% identity) of the training proteins, 40,000 sampled annotated proteins; MLP,
  net_full and GNN reuse the frozen code with the labels of the fold hidden (context managers, restored afterwards); ProtT5 kNN and MMseqs2 best hits are new and are computed the same way for the evaluation proteins. (2) Stacker:
  gradient boosting per aspect over the union of the components' top 200 terms; **rule fixed before any run**: an aspect uses it only if it beats the best single component and the mean fusion on the out-of-fold proteins (paired
  bootstrap p < 0.05), else it keeps the mean fusion. The non-experimental annotations enter after the stacker with weight 0.2 (`stack_all`), because they have no out-of-fold version. (3) The plan's internal *time* split (K1.5) is not
  built: it needs dated GOA releases; the homology-grouped folds replace it and say nothing about the temporal shift. (4) `cafa5stack.metrics` re-implements CAFA-evaluator-PK's weighted Fmax per protein (so it can be bootstrapped);
  it equals the vendored evaluator to 1e-6 on a small ontology with known terms and alt ids (test), and the report compares every cell with the evaluator's own number and drops the interval where they differ by more than 0.002.
  (5) Not run on real data when written. The one look at the final ground truth is `run score` (logged in `reports/cafa5/final_runs.log`), run only with `--with-final`.
- 2026-12-01 — **Thesis: chapter on the CAFA5 data (`thesis/chapters/07b_cafa5_external.tex`) and its tables.** The thesis keeps its own three-species protocol and says its scores are not comparable with CAFA5; the new chapter runs the model family on the CAFA5 data
  with the official evaluator and is the place where numbers can be put next to the published scores. Tables come from `paper_cafa5/make_thesis_tables.py` (target `make cafa5-tables`, part of `make thesis`) into `paper_cafa5/tables/thesis_*.tex`
  and are included with `\cafatable`, which prints a red placeholder while a table does not exist (the K6 intervals and the stacker tables wait for those runs). The preprint's `make_tables.py` was not rerun: its abstract still carries numbers typed before
  the taxon mapping (the GNN gain over the MLP on BPO is now larger than the 0.027 written there). Statements in the chapter that depend on a number were checked against the tables on 2026-12-01 and are marked to be rechecked after any rerun. Not compiled
  (no LaTeX on this machine).
- 2026-12-01 — **`thesis_cafa5/`: a separate one-chapter document on the CAFA5 challenge (requested; the nine-chapter thesis felt too long for this track).** One chapter with sections: the challenge, data / harness / reproduction, models, results, uncertainty and the network split,
  the two published network methods, the stacker, discussion and limits. It reuses the generated tables (`paper_cafa5/tables/thesis_*.tex`, `make cafa5-tables`; `make thesis-cafa5` builds it) and its own `references.bib` (entries copied from the thesis and preprint
  bibliographies). The earlier chapter in `thesis/` (07b) and the edits to chapters 1 and 3 are left in place; they can be removed if this document replaces them. Not compiled (no LaTeX here).
- 2026-12-08 — **How the GNN uses its neighbours on CAFA5 (`cafa5ctrl.neighbours`), recorded before any run.** Three questions the CAFA5 track never
  tested: one hop against two (`gnn_1hop`; the thesis's E21_L1 had one layer, one seed, 0.362 against about 0.37 for the two-layer models on its validation data), attention over
  single neighbours (`gnn_e34`: E34's `attend`, q.k / sqrt(16) + c log w per edge, on the protein side of `cafa5ext.gnn_att`, scaled by the E45c
  factor sum w / (sum w + 1) with k = 0 and c = 1 at the start, so it starts as `gnn_att` exactly; E34 itself ran only in the thesis pipeline,
  0.368 NK+LK over three seeds against 0.363 for its mean control E34a), and term-conditioned neighbour attention (`gnn_rerank`, a port of
  `gobp.models.rerank` = E44 on the frozen GNN instead of E38a, with the controls `_blind` = E44b and `_shuffle` = E44s; term vectors are the
  rows of the output layer; gate 0 at the start, so it starts as the GNN; E44 never ran because E38a's out-of-fold inputs were never built).
  Each variant is the frozen `cafa5.gnn.main` with only the network factory swapped, three seeds, scored once (logged in
  `reports/cafa5ctrl/final_runs.log`). Reading rules (module docstring): a contrast matters if it exceeds the run-to-run spread (0.002 ranking,
  0.004 LK BPO) with a paired interval excluding 0; the reranker is term-specific only if it also beats both controls. Port details: the
  reranker gets its row ids through an extra column of h (the frozen training loop is not copied), and its attention and E34's edge scores
  run in checkpointed chunks (memory). Not run on real data when written; torch tests run where torch is installed.
- 2026-12-08 — **K8: the heterogeneous knowledge-graph GNN on CAFA5 (`src/cafa5het`, `CAFA5HET_RUN.md`), recorded before any run; post-hoc
  with respect to every CAFA5 result.** E33 ported and extended: proteins, all GO terms, InterPro 94.0 entries; protein-GO edges for the
  most specific experimental training annotations and for the non-experimental annotations of GOA 216 (IEA, homology, phylogenetic; one
  relation each); STRING v11.5 as in `cafa5.gnn` (or split into five channel groups). Every source predates the deadline (2023-08-21).
  Training views follow CAFA5: per step each loss protein loses its own experimental edges in the scored aspects, all three (p = 0.5,
  no knowledge) or one (limited knowledge, the other aspects stay visible); loss on hidden aspects only; 30% of hidden aspects also
  lose their non-experimental edges. Prediction: one pass per aspect, own edges of that aspect hidden for every evaluation protein.
  Output head as `cafa5.gnn` (vocabulary >= 5, log-prior bias, neighbour-label shares) plus a protein . GO-state term. Variants:
  het_full, het_noev, het_noexp, het_noipr, het_base, het_knn, het_channels, het_channels_clean; 3 seeds; each scored once and in two
  mean fusions (fuse_het, fuse_all_het), logged in `reports/cafa5het/final_runs.log`. Reading rule as the paper (spread 0.002 ranking,
  0.004 LK BPO, paired interval excluding 0). Not run when written; the torch parts were not executed here (no torch in the writing
  environment): `pytest tests/test_cafa5het.py` and `submit_cafa5het.sh --smoke` come first.
- 2026-12-08 — **ProtBoost's missing parts on the extension stacker (`cafa5stack.extensions.gostack`, `GOSTACK_RUN.md`), recorded before
  any run; post-hoc with respect to every CAFA5 result.** On top of `ext_plus` (same components, evidence and taxon features, same
  out-of-fold proteins): hierarchy features per component (max over term + descendants, max over parents, max over children);
  ProtBoost's GO-graph stacker (`gcn_stack`: nodes = terms with >= 10 training proteins closed under ancestors, features per component
  logit / max-up / min-down / present flag, GOA evidence, term frequency / IA / depth, learned 8-d term embedding; 3 layers with parent
  mean, child mean, child max; BCE; `plus_go` scores outside the nodes); the max / min post-processing with its weight chosen out of fold
  from {1, 0.7, 0.5, 0.3}; and, as a separate run (`--tag div`), the frozen MLP on ProtT5 | ESM-2 (`mlp_cat`) as an extra component.
  Selection rule: `gostack` takes per aspect the variant with the highest out-of-fold wFmax; every file (`go_pp`, `go_plus`, `go_gcn`,
  `go_mean`, `gostack`) is scored once and logged. Py-Boost and the conditional-probability models are not ported. The torch parts were
  not executed when written; `pytest tests/test_gostack.py` and `submit_cafa5_gostack.sh --smoke` come first.
- 2026-12-08 — **K8, two more variants before any run: how STRING channels are selected and weighed.** `het_channels_topk`: each channel
  from score 150, each protein's 50 strongest pairs per channel kept (union over both ends, as DeepGraphGO's top 30), cut into score
  bins < 400 / 400-699 / >= 700 with one learned weight per bin and channel (softplus, start 1): the threshold of each channel is learned.
  `het_channels_att`: the same plus per-protein attention over the protein relations (softmax, scorer weights start at 0 so it starts
  as the plain sum). Read against `het_channels` (fixed 400) and each other. The shared-partner graph keeps the experimental channel at
  400 in every variant. Neighbour-level attention stays with `cafa5ctrl.neighbours` (gnn_e34).
- 2026-12-08 — **Two more before any run.** (1) `cafa5stack.extensions.pyboost`: ProtBoost's multi-output booster as an extra stacker
  component (SketchBoost: one tree per round for all terms, split search on a 16-column random projection of the gradients, leaf values
  on all; py_boost when CuPy works, else an own PyTorch implementation; top 3000 / 1000 / 500 terms; ProtT5 + 30 taxon one-hots; early
  stopping on 5% held out). Used through `gostack --extra-components pyboost` in a separate run (`x_pyboost`), so `ext_plus`'s
  comparison is untouched. (2) `cafa5het --aspect` / `--merge` and `submit_cafa5het.sh --per-aspect`: each variant also trained once per
  aspect (own message passing, channel and bin weights, attention; the other aspects' annotations stay as graph input) and merged into
  `<variant>_split`, scored once; read against the joint `<variant>`.
- 2026-12-09 — **K8: sequence similarity and orthologs as protein relations, before any run.** One all-against-all MMseqs2 search of
  the CAFA5 sequences (e-value 1e-3, 200 hits per query, sensitivity 5.7; `cafa5het.homology`): `homology` = each protein's 20 best
  hits by bit score (weight = fraction identical, kept when either end chose it); `orthologs` = reciprocal best hits between species
  (proteins without a taxon excluded). Variants `het_homology` (het_full + both) and `het_all` (het_channels_att + both). Sequences only,
  so nothing to date-check.
- 2026-12-10 — **Zero-shot v4: weak labels and masked annotation modelling (`cafa5stack.extensions.weak`, `ZS4_RUN.md`), recorded
  before any run; post-hoc with respect to v3's out-of-fold results, not to any CAFA5 score of v4.** The GOA 216 non-experimental
  annotations (dated no later than the deadline; the stacker's evidence build) as weak labels of the zero-shot model, on top of
  v3's options and seeds: per-group cell features and neighbour shares added to the logit with weights shared by all terms
  (`v4f`); plus the protein's most specific weak terms as input with 30% entry dropout, and for half of each batch the scored
  aspect's weak annotations hidden and predicted by an auxiliary loss (weight 0.5, own bias) (`v4`); `v4` with electronic
  annotations only (`v4i`), because IBA / ISS can carry a held-out protein's own experimental annotation back to it. Read
  against v3 on the same folds (`zero_shot --compare v3`). Rule: a variant replaces v3 when its out-of-fold BPO wFmax (xcal) has a
  paired interval above 0 and no aspect has an interval below 0; if `v4` and `v4i` both qualify and `v4` is less than 0.002 better
  in BPO, `v4i` is taken. Only the chosen run gets the CAFA5 look (day 2: final training, gated hybrid, one logged scoring). The
  torch parts were not executed when written; `pytest tests/test_zero_shot_v4.py` and the smoke job of `submit_zs4.sh` come first.
- 2026-12-10 — **Graphlets of the STRING graph and BP term groups (`cafa5het.graphlets`, `GRAPHLETS_RUN.md`), recorded before any
  run; descriptive, not a model selection.** Per protein the 15 orbit counts of the 2-4 node graphlets (STRING combined score >= 700;
  400 as a sensitivity run). Population: training proteins in the graph with an experimental BP annotation. Groups: BP terms at
  depth 4 (shortest is_a / part_of path, as `term_groups.py`) with >= 30 member proteins. Per group and orbit: logistic regression
  of membership on log(1 + count), controlled for log degree, MF + CC annotation count and species (ridge 1, Benjamini-Hochberg
  over all tests). Per group: cross-validated AUC (stacker folds) of all orbits with the controls minus degree with the controls
  (delta AUC). The main readout is the Spearman correlation across groups between delta AUC (and each orbit's effect) and the
  GNN's out-of-fold AP gain over the MLP, with intervals from resampling groups. Training labels only; no ground truth read.
- 2026-12-10 — **Explanations, recorded before any run; they select nothing.** (1) Zero-shot `--explain-top 20` (on in
  `submit_zs4.sh`): for 3000 held-out proteins per fold, the logit of each top-20 term and each positive zero- / rare-count
  term split exactly into protein-term match, term bias, prior, neighbour labels and weak-label features; summarised by
  rarity and label in `EXPLAIN.md`. (2) Stacker: tree path attribution of the refitted `stack_all` models
  (`tree_contrib`; the parts add up to the log-odds), per explained case and for the top 20 terms of 2000 evaluation
  proteins by training count (`explain stacker`, `stacker_contrib.md`). (3) Heterogeneous GNN: neighbour-label weights per
  relation in `run.json`; with relation attention, each evaluation protein's attention per layer and relation
  (`attention.npz`, `attention_summary.tsv`).
- 2026-12-10 — **Stronger explanations, recorded before any run; they select nothing.** (1) Stacker: TreeSHAP
  (`tree_shap`, exact path-dependent Shapley values, C with a Python reference; agrees with enumerating every subset to
  1e-14) replaces the path attribution as the reported split (`logodds_*`, `method=shap`); the path attribution stays beside
  it (`path_*`, `method=path`). (2) GNN, on the saved models (`explain gnn --replay --channels --faithfulness`,
  `explain_faith`): integrated gradients over the seven STRING channel scores of every link (noisy-OR without the prior),
  replacing the dominant-channel approximation; deletion / insertion curves (k = 1, 2, 3, 5, 10, 20) for integrated
  gradients, GNNExplainer (100 steps), carriers first, link weight, degree and random (5 draws), AOPC over k as a share of the
  network part, predictions with a network part >= 0.1 logit, seed 0, 200 proteins; model randomisation (output, + message
  passing, + everything) on 100 proteins, Spearman with the trained model's attributions. Reported whatever the outcome.
- 2026-12-11 — **Graphlet association: logistic fit fixed, results to be regenerated.** The ridge logistic regression of
  `cafa5het.graphlets` took plain Newton steps; for groups that one species nearly separates, with collinear orbits, the
  steps oscillated and the fit did not reach the optimum (whole rows of |z| > 8 in the heatmap, cross-validated AUC with
  the orbits up to 0.35 below that without them). The fit now halves each step until the penalised likelihood does not
  drop (`test_logistic_converges_when_one_species_nearly_separates_a_group`). The 2026-12-11 graphlet tables (s700, s400)
  were made with the old fit and are replaced by a rerun of `cafa5het.graphlets associate`; the orbit counts are unaffected.
