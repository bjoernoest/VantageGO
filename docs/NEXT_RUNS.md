# Submissions after the improvement round (8–9 December 2026)

All of it is one command. The code has not run yet; the checks at the start of the chain are its first run.

## Laptop (once)

```bash
chmod +x scripts/slurm/submit_next.sh scripts/slurm/submit_cafa5het.sh scripts/slurm/submit_cafa5_gostack.sh \
         scripts/slurm/stages_cafa5het.sh scripts/slurm/stages_cafa5gostack.sh
python -m pytest tests/test_cafa5het.py tests/test_gostack.py -q      # 35 tests, all must pass (11 need torch)
git add src/cafa5het src/cafa5stack/extensions/{hierarchy,gcn_stack,gostack,diversity,pyboost}.py \
        tests/test_cafa5het.py tests/test_gostack.py scripts/slurm/*cafa5het* scripts/slurm/*gostack* scripts/slurm/submit_next.sh \
        CAFA5HET_RUN.md GOSTACK_RUN.md NEXT_RUNS.md DECISIONS.md
git commit -m "K8 heterogeneous GNN, ProtBoost parts, booster, homology" && git push
```

## Cluster

```bash
git pull
scripts/slurm/submit_next.sh --gres gpu:nvidia_a30:1 --partition gpu --big-partition debug --big-gres gpu:1
# add --with-esm if the ESM-2 embeddings exist (cafa5ctrl --with-esm)
```

What it submits (about 42 jobs; `--dry-run` prints the chain without submitting):

| block | jobs | waits for | results |
|---|---|---|---|
| checks | stats (CPU), heterogeneous smoke, stacker smoke, booster check (GPU) | nothing | logs |
| search | MMseqs2 all-against-all (CPU), only if `data_cafa5het/homology_hits.npz` is missing | nothing | `data_cafa5het/homology_hits.npz` |
| heterogeneous GNN | 12 variants, `het_full` and `het_all` also per aspect + merge, report | checks (+ search for het_homology, het_all) | `reports/cafa5het/RESULTS.md` |
| ProtBoost parts | 3 fits, predict, score | checks | `reports/cafa5stack_ext/gostack/RESULTS.md` |
| booster | 5 folds + targets, then the stacker again with it | checks | `reports/cafa5stack_ext/gostack/x_pyboost/RESULTS.md` |
| (`--with-esm`) | 5 folds + targets of the ProtT5 / ESM-2 MLP, then the stacker with both extras | checks | `.../gostack/x_mlp_cat_pyboost/RESULTS.md` |

If a check fails, every job waiting for it is cancelled (`squeue` shows them gone; `logs/<run id>/jobs.tsv` lists them). Send the
last 30 lines of the failed check's log and submit again after the fix.

`--gres` / `--partition` set every GPU job (the A30s); `--big-partition` / `--big-gres` set the memory-heavy variants
(`het_channels_att`, `het_all` and its per-aspect runs), here on the Blackwells.
`--per-aspect het_full,het_all` (default) chooses which variants are also trained per aspect; `--per-aspect none` for none.

## Send back

`reports/cafa5het/RESULTS.md`, `reports/cafa5stack_ext/gostack/{RESULTS.md,internal_*.tsv,paired_*.tsv,choice_*.json}`,
`reports/cafa5stack_ext/gostack/x_pyboost/RESULTS.md`, and the `run.json` of `het_channels_topk`, `het_channels_att`, `het_all`
(learned weight per STRING channel and score bin).

The separate scripts (`submit_cafa5het.sh`, `submit_cafa5_gostack.sh`) still work for re-running one part.
