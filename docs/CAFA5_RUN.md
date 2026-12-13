# CAFA5 track: how to run it

All commands from the repository root, in the `gobp` environment (on the cluster: the scratch env, `GOBP_PY=/mnt/hpc-scratch/hpc-rd-knowledgedisc/oesthans/conda/gobp/bin/python` if the script picks another python).

## 1. Data (login node, needs internet; resumable)

```bash
bash scripts/cafa5_prep.sh                 # Zenodo evaluation data + baselines, evaluator venv, Kaggle files, labels (SKIP="zenodo evaluator" to leave steps out)
DRY=1 bash scripts/cafa5_string.sh         # how many STRING species / how much; then without DRY=1 (STRING v11.5, before the 2023-08-21 deadline)
```

## 2. Smoke test of the GNN first (minutes, one GPU job)

```bash
scripts/slurm/submit_cafa5.sh --smoke   # both GNNs: cafa5_gnn_smoke and cafa5_gnn_go_smoke
```

Trains the GNN for 2 epochs on about 5000 proteins of the largest species (needs the label matrices; uses random features if `x_prott5.npy` does not exist yet; the STRING files of that species give it edges, without them it warns that the graph is empty). Look in `logs/cafa5_*/` for `smoke test ok` and a falling held-out loss. It scores nothing and writes no entry to `final_runs.log`.

## 3. Pipeline (submit from the login node)

```bash
scripts/slurm/submit_cafa5.sh --dry-run    # prints the sbatch calls
scripts/slurm/submit_cafa5.sh
```

| job | resources | what |
|---|---|---|
| `cafa5_repro` | CPU 16, 96 GB | the released baselines scored with the harness (`reports/cafa5/K1_repro.md`): the reproduction gate |
| `cafa5_embed` | GPU, 8 CPU, 96 GB | ProtT5 of all training + target proteins (resumable: submit again after a time-out, with `--skip repro,naive`) |
| `cafa5_mlp` | GPU, after embed | ProtT5 + taxon MLP per aspect, 3 seeds |
| `cafa5_gnn` | GPU, after embed; only with STRING files | the GNN on the STRING graph (E45c / E47r / E38b ideas), 3 seeds averaged (`GNN_SEEDS`, default 3) |
| `cafa5_gnn_go` | GPU, after embed; only with STRING files | the GNN with GO term nodes (`cafa5.gnn_go`): HinSAGE-style protein message passing + GO term encoder over the ontology graph + protein-GO dot-product link prediction; scores every GO term, so rare and unseen terms get a vector from their place in GO. 3 seeds. Next to `cafa5_gnn`, which stays |
| `cafa5_net` | CPU 16, 96 GB | STRING label propagation (E45c / E47r / E38b ideas); only submitted when the STRING files exist |
| `cafa5_fuse` | CPU 16, 96 GB, after mlp + repro (+ net) | fusions and `reports/cafa5/K2_results.md` next to the leaderboard |
| `cafa5_naive` | CPU 16, 96 GB, after repro | our Naive vs the released frequencies (gate: within 0.005) |

`--skip repro,embed,mlp,net,fuse,naive` leaves jobs out. Do not set `WITH_NAIVE=1`: the official Naive file is about 29 GB and does not fit.

## 4. Read the results in this order

1. `reports/cafa5/K1_repro.md`: do the released baselines match the paper / Zenodo numbers (within 0.002)? If not, stop: the leaderboard comparison is not valid.
2. `reports/cafa5/K1_naive.md`: our Naive within 0.005 of the released frequencies.
3. `reports/cafa5/K2_results.md`: the table. The headline is "fusion + GNN on STRING"; the rows above it are components and ablations, not alternatives to pick from.

## Memory (96 GB host, GPU memory only for the embedding and the MLP)

| step | peak (estimate) | why it fits |
|---|---|---|
| embed | host ~5 GB, GPU ~10 GB | fp16 model, batches under a 12,000-token budget, vectors kept as float16 (0.6 GB) |
| mlp | host ~15 GB, GPU ~2 GB | a 24k x 25k float32 score matrix (2.4 GB, twice while stacking), small per-aspect networks |
| gnn | host ~30 GB, GPU ~30 GB | whole graph on the GPU (284k x 512 activations, two sparse relations of ~100M entries), seed mini-batches of 4096 x 25k terms; neighbour shares kept as sparse rows on the host |
| net | host ~40 GB | STRING graphs as sparse matrices (about 100M entries), 24k x 28k dense scores (2.7 GB) |
| fuse | host ~25 GB | integer keys + float32 scores (12 bytes per row), no strings; 200M rows in total ~ 10 GB |
| repro / naive / fuse scoring | depends on `cafaeval` | it reads each prediction file, each at most 36M rows (top 500 per aspect), except the released baselines, whose sizes are not known here |

The estimates are not measurements. If a job is killed for memory, `sacct -j <id> --format=MaxRSS` shows the peak.

## Rules this track follows

* The final ground truth is scored once per frozen configuration; every scoring is appended to `reports/cafa5/final_runs.log`. Do not rerun with changed settings to improve a number: that is tuning on the test set.
* The fusion weights, the headline variants and the MLP settings were fixed before the first run.
