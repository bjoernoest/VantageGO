# Zero-shot v4: weak labels and masked annotation modelling

v4 adds CAFA5-era non-experimental GO annotations to the zero-shot model (`src/cafa5stack/extensions/zero_shot.py`,
helpers in `weak.py`). Every v3 option stays as it was; without `--weak` the code trains v3 exactly.

## What it adds

| option | what the model gets |
|---|---|
| `--weak GROUPS` | per evidence group (iea, homology, phylogenetic, or `all`): 1 where the protein has a weak annotation on the scored term or below it. One learned weight per group and aspect, shared by all terms, so it also works for terms without training proteins. |
| `--weak-nbr` | the share of the protein's STRING neighbours with a weak annotation on the term (the protein itself excluded). |
| `--weak-input` | the protein's most specific weak terms (all three aspects) enter its first layer as the mean of their term embeddings. 30% of the entries are dropped in each step (`--weak-input-drop`). |
| `--weak-aux W` | masked annotation modelling: for half of each batch (`--weak-aux-frac`), the weak annotations of the scored aspect are hidden from the input and the cell features, and the model predicts them (auxiliary loss, weight W, its own bias). Terms without training proteins get a training signal whenever they have weak annotations. |
| `--compare RUN` | term AP by rarity (zero / rare / known) and paired out-of-fold wFmax against another run on the same folds. |

The weak labels are the GOA release 216 annotations of `cafa5stack.extensions.evidence`: rows dated no later than the CAFA5
deadline (2023-08-21), NOT rows dropped, experimental codes excluded. They exist for training and evaluation proteins alike, so
they are inputs, like InterPro. No experimental label of a held-out protein is used. One caveat: phylogenetic annotations (IBA)
are inferred from experimentally annotated members of a gene family, which can include the protein itself. Out of fold, they
can therefore show a gain that new proteins would not get. `v4i` (electronic annotations only) checks this.

## Runs

| run | options on top of v3 (`ZS_V3_ARGS` in `scripts/slurm/config.sh`) |
|---|---|
| `v4` | `--weak all --weak-nbr --weak-input --weak-aux 0.5` |
| `v4f` | `--weak all --weak-nbr` (features only: what the input and the loss add on top) |
| `v4i` | `--weak iea --weak-nbr --weak-input --weak-aux 0.5` (no IBA / ISS) |

All three use v3's three seeds, so they compare directly with v3.

## Steps

On the laptop:

```bash
chmod +x scripts/slurm/submit_zs4.sh scripts/slurm/stages_cafa5zs4.sh
python -m pytest tests/test_zero_shot_v4.py tests/test_zero_shot_v3.py -q   # 3 tests need torch: they train a toy model on CPU
git add src/cafa5stack/extensions/weak.py src/cafa5stack/extensions/zero_shot.py src/cafa5stack/extensions/__init__.py \
        tests/test_zero_shot_v4.py scripts/slurm/submit_zs4.sh scripts/slurm/stages_cafa5zs4.sh \
        scripts/slurm/stage_cafa5zs4.sbatch ZS4_RUN.md DECISIONS.md
git commit -m "Zero-shot v4: weak labels and masked annotation modelling" && git push
```

On the cluster, from the repository root after `git pull`:

```bash
scripts/slurm/submit_zs4.sh --gres gpu:nvidia_a30:1 --partition gpu --dry-run   # 22 jobs: check the chain
scripts/slurm/submit_zs4.sh --gres gpu:nvidia_a30:1 --partition gpu
```

The chain:

1. `zs4_smoke`: the full v4 options, one epoch, one seed, fold 0. Every fold waits for it and is cancelled if it fails.
2. 15 fold jobs on A30s, up to 36 h each.
3. Per run, `--evaluate --xcal`.
4. Per run, `--compare v3`.

None of these jobs reads the final ground truth.

Options:

- `--variants v4,v4f`: run only some of the variants.
- `--seeds 0`: three times faster, but then not comparable with v3.
- `--batch 2048`: use this if the smoke run runs out of GPU memory.
- `--time`, `--mem`: time and memory of the fold jobs.
- `--no-smoke`: the folds do not wait for the smoke run.

## Reading the results

- `reports/cafa5stack_ext/zero_shot/COMPARE_v3.md`: every v4 run against v3. Term AP change by aspect and rarity, with 95%
  intervals over GO terms, and the paired out-of-fold wFmax per score variant.
- `reports/cafa5stack_ext/zero_shot/<run>/zero_shot_summary.tsv`, `zero_shot_wfmax.tsv`: as for v3.
- Each fold log prints how many zero-count, rare and known terms have any weak annotation ("scored columns with a weak
  annotation"). The share of zero-count terms that have one bounds what the weak labels can do for them.
- `reports/cafa5stack_ext/zero_shot/<run>/EXPLAIN.md` and `explain_parts.tsv` show what the logit is made of. Each fold
  explains 3,000 held-out proteins: their top 20 terms and their positive zero- and rare-count terms. The logit is split
  exactly into the protein-term match, the term bias, the prior, the neighbours' labels and the weak-label features.
  The tables give the mean of each part and how often each part is the largest, by aspect, rarity and whether the
  protein has the term. Per pair: `data_cafa5stack/ext/zero_shot/<run>/fold<f>_explain_<aspect>.tsv.gz`. For rare
  terms, the three trained terms with the closest term vector: `fold<f>_explain_nn_<aspect>.tsv`.

Decision rule, fixed before any run (`DECISIONS.md` 2026-12-10). A v4 variant replaces v3 when two things hold:

- Its out-of-fold BPO wFmax (xcal) against v3 has a paired interval above 0.
- No aspect gets worse with an interval below 0.

If both `v4` and `v4i` qualify and `v4` is less than 0.002 better in BPO, `v4i` is taken. The CAFA5 look of the chosen run is day 2
with its options: final training, gated hybrid and one logged scoring. The submit script saved each run's options:

```bash
scripts/slurm/submit_day2.sh --zs-args "$(cat logs/<zs4 run id>/zs_args_v4.txt)"
```

## Not covered

- The explanation module (`explain.py`) retrains the v3 network. It does not use the weak features.
- The evidence build keeps only annotations to terms in the CAFA5 term lists (`terms_<aspect>.tsv`). An annotation to any other
  term is dropped, and it does not reach that term's ancestors either.
