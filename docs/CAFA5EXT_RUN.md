# CAFA5 K5: DeepGraphGO and DeepGOZero on the CAFA5 data (how to run it)

`cafa5_plan.md` K5: the two methods the NetGO / DeepGO family is known for, trained on the CAFA5 training set and scored with the
**same harness, ground truth and cells** as the frozen CAFA5 track, so the numbers sit in one table with the frozen results and the
Kaggle leaderboard. The frozen track (`src/cafa5`, `reports/cafa5`, `CAFA5_RUN.md`) is not touched: this package imports from it
read-only and writes only to `data_cafa5ext/`, `runs_cafa5ext/` and `reports/cafa5ext/`.

All commands from the repository root, in the `gobp` environment (on the cluster `GOBP_PY` as in `CAFA5_RUN.md`).

The same methods on the CAFA6 data, ending in Kaggle submission files: `CAFA6EXT_RUN.md` (`src/cafa6ext`).

## 1. Prerequisites

The frozen track's data must exist: `bash scripts/cafa5_prep.sh` (Zenodo evaluation data, evaluator, Kaggle files, labels). Nothing
here downloads the Kaggle data. `mmseqs` on the PATH is needed only for the homolog step (optional, see deviations).

## 2. Run

```bash
bash scripts/cafa5ext_prep.sh                  # login node: checks the CAFA5 inputs, pins the reference repos, downloads InterPro 94.0 (18.8 GB,
                                               # gzip-checked) and the STRING files if missing, builds the InterPro matrix (SKIP="build" to leave it to a job)
scripts/slurm/submit_cafa5ext.sh --dry-run     # prints the sbatch calls
scripts/slurm/submit_cafa5ext.sh               # downloads + checks first, then the jobs below
```

| job | resources | what |
|---|---|---|
| `cafa5ext_interpro` | CPU 8, 64 GB | `protein2ipr.dat.gz` -> `processed/interpro.npz`; checks the download, then the coverage of the training and evaluation proteins |
| `cafa5ext_graph` | CPU 16, 128 GB | the two STRING networks (`all` channels / `clean`), their statistics and checks |
| `cafa5ext_homologs` | CPU 16, 64 GB | MMseqs2 best network homolog of each evaluation protein without edges (optional: the DeepGraphGO jobs wait for it with `afterany`) |
| `cafa5ext_dgg_all` | GPU, after interpro + graph | DeepGraphGO as published (STRING combined score), 3 seeds averaged |
| `cafa5ext_dgg_clean` | GPU | the same without the GO-derived STRING channels (database, text mining) |
| `cafa5ext_dgg_gcn0` | GPU | control: the same network with 0 graph layers, i.e. InterPro only |
| `cafa5ext_dgz` | GPU, after interpro | DeepGOZero; one training writes `deepgozero` (trained terms) and `deepgozero_zero` (+ zero-shot terms) |
| `cafa5ext_ipr_mlp` | GPU | control: DeepGOZero's network without the axioms (`--el-weight 0`) |
| `cafa5ext_gnn_att` | GPU | **the GNN with attention over relations + concat + gate and the linear head** (`cafa5ext.gnn_att`, see below); needs only the frozen track's embeddings and STRING files, not InterPro |
| `cafa5ext_compare` | CPU | `reports/cafa5ext/K5_results.{tsv,md}` next to the frozen results and the leaderboard |

`--skip interpro,graph,homologs,dgg_all,dgg_clean,dgg_gcn0,dgz,ipr_mlp,compare` leaves jobs out; `DGG_SEEDS` / `DGZ_SEEDS` (default 3) and `EL_EVERY` (DeepGOZero's EL loss every k-th step, default 1 = as published) are read from the environment (`site.env`); `--no-download` skips the downloads
(the pipeline's own checks still run). `GO_NORM=/path/go.norm` hands DeepGOZero the authors' normalised ontology (see deviations).

## The third GNN: attention + concat + gate with the linear head (`cafa5ext.gnn_att`)

The missing cell of a 2 x 2 design with the frozen `cafa5.gnn` and the uncommitted `cafa5.gnn_go`:

| protein side | linear head (classification) | term-as-node dot product (link prediction) |
|---|---|---|
| residual per-relation messages | `cafa5.gnn` | (not built) |
| attention over relations + concat + gate | **`cafa5ext.gnn_att`** | `cafa5.gnn_go` |

`gnn_go` against `gnn_att` isolates the head; `gnn_att` against `cafa5.gnn` isolates the protein side. The network (`make_net_att`) has exactly the protein side of
`gnn_go` (a test loads `gnn_go`'s weights into it and compares the protein vectors: equal to 1e-6) and exactly the head of `cafa5.gnn` (one linear column per term, the
neighbour-label term with one weight per relation and aspect). Nothing else is copied: `python -m cafa5ext.gnn_att` runs the frozen `cafa5.gnn.main` with its network factory
swapped for the new one, so the data, the STRING and profile relations (E45c, E47r), labels, relation dropout, training, early stopping and prediction are identical by
construction. The outputs go to `reports/cafa5ext/gnn/gnn_att/` and `reports/cafa5ext/final_runs.log` (the frozen reports folder is not written), and the prediction file is checked
before it is scored. `--smoke` runs 2 epochs on a few thousand proteins, `--seeds` and `--device` as in `cafa5.gnn`. It is scored once and appears as a row of `K5_results`.

## 3. Checks that stop the pipeline (`python -m cafa5ext.checks <stage>`)

| stage | what must hold (FAIL stops the job) |
|---|---|
| `download` | the InterPro file exists and it is a complete gzip file (`gzip -t`; no md5, EBI's checksum file does not match) |
| `inputs` | the frozen track's proteins, label matrices, term lists and ontology exist; the 24,405 evaluation proteins are in the index (warns below 100% / unexpected counts) |
| `interpro` | the matrix has entries; at least 50% of the evaluation proteins have one (warns below 85%), the same for the training proteins |
| `graph` | STRING link files exist; at least 20% of the evaluation proteins have an edge (warns below 50%) |
| `predictions FILE` | before a file is scored: scores in (0, 1], only current GO terms, at most 500 terms per protein and aspect, no duplicates, at least 99% of the evaluation proteins covered (a failure scores nothing) |

## 4. Reading the results

1. `reports/cafa5ext/K5_results.md`: the table. Read the **controls first**: `interpro_only_gcn0` and `interpro_mlp` use the InterPro input
   alone. DeepGraphGO's gain over its control is what the STRING graph adds; DeepGOZero's gain over its control is what the ontology axioms add.
2. `deepgraphgo_all` against `deepgraphgo_clean`: how much of the network gain comes from the GO-derived channels.
3. `deepgozero` against `deepgozero_zero`: what scoring terms without enough training annotations adds.
4. Per-run output: `reports/cafa5ext/<name>/{predictions.tsv,cells.tsv,eval/}`; every look at the final ground truth is one line in
   `reports/cafa5ext/final_runs.log`. As in the frozen track, a number is not improved by rerunning with changed settings (that is tuning on the test set).

## Deviations from the published methods (not the authors' code)

The original code does not run on a current GPU node: DeepGraphGO needs Python 3.8, torch 1.6 and DGL 0.4.3 (the removed `NodeFlow` API),
DeepGOZero needs Groovy / OWL tooling. Both are written again in PyTorch with the published architecture and hyper-parameters; the
original repositories are pinned in `data_cafa5ext/vendor` for reference. What differs:

| | published | here |
|---|---|---|
| InterPro features | InterProScan run by the authors | InterPro's own scan of UniProtKB, release 94.0 (2023-05-09, the last before the 2023-08-21 deadline), filtered to the CAFA5 proteins; proteins the release does not cover have an empty vector (`interpro_coverage.json`) |
| DeepGraphGO mini-batches | DGL NodeFlow, batch 40 | exact ego networks with every neighbour (same computation), scipy instead of DGL; batch 40 kept |
| DeepGraphGO network | STRING v11 combined score, top 100 per node | STRING v11.5 (before the deadline), same top 100 and normalisation (`propagation_matrix`, tested against a re-implementation of their `preprocessing.py`); links below score 150 do not exist in the files |
| `clean` network variant (not in the paper) | - | noisy-OR of neighbourhood, fusion, co-occurrence, co-expression, experiments; STRING's prior correction is not applied |
| proteins outside the network | best PSI-BLAST hit's node | best MMseqs2 hit's node (`homologs.py`); without `mmseqs`, the protein's own InterPro vector |
| validation | their own time slice | random 5% of the training proteins (as the frozen MLP) |
| terms | all terms of the training set | at least 5 training proteins (DeepGraphGO, as the frozen MLP) / 10 (DeepGOZero, their `terms_zero_10`) |
| DeepGOZero epochs | up to 256 | at most 30, patience 5 on the validation loss |
| DeepGOZero axioms | all four normal forms of the full `go.owl` | nf1 (`is_a`) and nf4 (relationships) from `go-basic.obo`; nf2 / nf3 empty (`axioms.py`). `GO_NORM` uses the authors' own normalised file instead |
| DeepGOZero BatchNorm | on the gathered axiom embeddings | the same, but skipped for a form that has a single axiom (training mode cannot normalise one row) |
| seeds | 3 bagged models (DeepGraphGO) / one model | 3 seeds averaged for both |

## What is verified and what is not

* Verified by tests (`tests/test_cafa5ext.py`, toy data): the propagation matrix equals the transpose of the authors' normalised matrix
  (a reference implementation of their loop); ego batches give the same output as the full-graph computation; the STRING reader and both network variants on
  STRING-format files (the clean variant ignores database and text mining); both models learn a separable toy problem; the EL loss decreases; zero-class
  scoring; InterPro filtering; axioms; checks; the comparison table; the Slurm dry run with the dependency chain.
* **Not run on the real data.** There is no Kaggle data on the machine this was written on. Memory, runtime and the quality of the results are unmeasured. Expect
  the first full run to need adjustment (job times in `site.env`: `TIME_CAFA5EXT_DGG`, `TIME_CAFA5EXT_DGZ`, `TIME_CAFA5EXT_HOMOLOGS`, `CPUS_CAFA5EXT`, `MEM_CAFA5EXT`).
* **Cost check** (`python -m cafa5ext.bench`, run on a laptop-class machine: 8 CPU cores, 19 GB RAM, **no GPU**, so only CPU timings and the GPU-independent parts):
  * DeepGOZero, real `go-basic.obo` (2023-01-01): 69,350 `is_a` + 15,455 relationship axioms and 36,479 zero classes; the embedding table is 190 MB (10k trained terms,
    1024 dims). **One EL-loss step over all axioms takes 6.3 s on this CPU** (forward + backward), against 0.6 s for the MLP; it is computed in every step, as published,
    and again in the model of each aspect. On a GPU this should be much faster but is **unmeasured**; if it is still the bottleneck, set `EL_EVERY=4` (the loss every
    4th step with 4 times the weight, a deviation) and `DGZ_SEEDS=1`. The default job time for DeepGOZero is 48 h for that reason.
  * DeepGraphGO, synthetic STRING-sized graph (284k nodes, 11.1M edges, heavy-tailed degrees, max degree about 7,000, 40k InterPro entries, 10k terms): building the
    propagation matrix takes 64 s and 92 MB; peak host memory 1.7 GB. **A batch of 40 seed proteins reaches about 58,000 nodes in two hops** (20% of the graph: the hubs), so
    the ego network, not the 40 seeds, sets the cost of a step. Building it (scipy, always on the CPU) takes 0.19 s per batch in one process and **0.066 s with 4 worker
    processes** (`--workers`, default: CPUs minus one, at most 6; no gain beyond 4 on 8 cores). The CPU forward + backward is 5 s per step (dominated by the 58k-node tensors and the 26M-parameter
    update), GPU time unmeasured. At about 100k training proteins an epoch is 2,500 steps, so batch building alone is about 3 minutes per epoch and the whole DeepGraphGO run
    (3 aspects x 3 seeds x 10 epochs) at least a few hours per network variant; the job time (24 h) is a guess until the GPU step time is known.
  * Synthetic degrees are an assumption: the real STRING graph, once built, can be measured with `python -m cafa5ext.bench dgg --real`.
* Open: how InterPro 94.0 differs from the authors' own InterProScan runs; whether the 5%-random validation set changes the epoch DeepGraphGO picks.
