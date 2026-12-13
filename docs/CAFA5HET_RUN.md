# K8: the heterogeneous knowledge-graph GNN on CAFA5 (`src/cafa5het`)

The thesis study's E33 (`gobp.models.hetero`), ported to CAFA5 and extended. One graph, four node types, messages between all of them,
and protein-GO links predicted on top.

| node type | what | source (all dated before the CAFA5 deadline, 2023-08-21) |
|---|---|---|
| protein | ProtT5 + taxon (as `cafa5.gnn`) | Kaggle CAFA5 files |
| GO term | every term of BPO / MFO / CCO, linked by parent / child | `go-basic.obo` of the CAFA5 evaluation |
| InterPro entry | entries matched by the protein | InterPro 94.0 (2023-05-09), `data_cafa5ext/processed/interpro.npz` |

| edge type | relation(s) | source |
|---|---|---|
| protein - protein | STRING combined >= 400; shared-partner graph; optional ProtT5 neighbours; or STRING split into channels | STRING v11.5 (2021) |
| protein - protein (sequence) | `homology`: each protein's 20 best MMseqs2 hits (weight = fraction identical); `orthologs`: reciprocal best hits between species | the CAFA5 sequences (`cafa5het.homology`, one all-against-all search) |
| protein - GO (experimental) | `exp`: the most specific training annotations | Kaggle `train_terms` (t0) |
| protein - GO (non-experimental) | `ev_iea`, `ev_homology` (ISS/ISO/...), `ev_phylogenetic` (IBA/IBD) | GOA 216 (2023-07-12), `data_cafa5stack/ext/evidence` |
| protein - InterPro | match | InterPro 94.0 |
| GO - GO | parent / child (is_a, part_of, regulates) | GO |

Only the most specific annotated terms become edges; the ontology layers carry them upwards.

## How a protein's own labels are kept out

Each training step hides, for every protein of the loss batch, its own experimental edges in the aspects it is scored on. Half of the
batch loses all three aspects (a CAFA5 **no-knowledge** protein); the other half loses one aspect and keeps the others (a
**limited-knowledge** protein: known MFO / CCO terms feed the BPO prediction, and the other way round). The loss covers only the hidden
aspects. In 30% of the hidden aspects the protein also loses its non-experimental edges, so the model does not lean on them alone.

At prediction there is one pass per aspect: the evaluation proteins lose their own experimental edges of that aspect (PK proteins
included, so nothing is echoed) and keep the others. Non-experimental and InterPro edges are always visible, as they were at the deadline.

`tests/test_cafa5het.py` checks this: adding a hidden edge of a protein leaves that protein's scores unchanged (two layers, GO nodes,
InterPro and all), while the same edge in a visible aspect changes them. The numpy tests run anywhere; the torch tests need torch.

## Running it (login node, repository root, after committing)

```bash
python -m pytest tests/test_cafa5het.py -q              # laptop or cluster: 24 tests (the 7 torch ones need torch)
scripts/slurm/submit_cafa5het.sh --stats                # CPU, minutes: every edge set, coverage of the evaluation proteins
scripts/slurm/submit_cafa5het.sh --smoke                # GPU, minutes: 5000 proteins, 2 epochs; must print 'smoke test ok'
scripts/slurm/submit_cafa5het.sh                        # all variants, 3 seeds each, then the report
scripts/slurm/submit_cafa5het.sh --variants het_full,het_noev --partition debug   # a subset, on the Blackwells
```

Read the `--stats` output (`reports/cafa5het/stats/edge_stats.json`) before the full run: it says which share of the evaluation
proteins has each kind of edge in each aspect. A relation can only help the proteins it reaches.

The smoke log prints the peak GPU memory. The default keeps memory low (checkpointed layers, weights applied before the sparse products);
on a large card `HET_ARGS="--no-checkpoint"` is faster.

## Variants (each is the full model minus one part, 3 seeds, scored once)

| variant | flags | question |
|---|---|---|
| `het_full` | | the whole graph |
| `het_noev` | `--no-ev` | what the non-experimental annotations add as graph edges |
| `het_noexp` | `--no-exp` | what passing messages over the known labels adds (incl. limited knowledge) |
| `het_noipr` | `--no-interpro` | what InterPro adds next to ProtT5 |
| `het_base` | all three off | proteins + GO nodes only: the bridge to `cafa5.gnn` (0.492) |
| `het_knn` | `--knn 10` | ProtT5 neighbours as a fourth protein relation |
| `het_channels` | `--string-channels all` | STRING split into experiments, database, text mining, co-expression, genomic context |
| `het_channels_clean` | `--string-channels experiments,coexpression,context` | the same without curated databases and text mining |
| `het_channels_topk` | channels from score 150, each protein's 50 strongest pairs per channel, score bins < 400 / 400-699 / >= 700 with one learned weight each | is a fixed 400 threshold right for every channel, or does a learned one do better? |
| `het_channels_att` | `het_channels_topk` + `--rel-attention` | does each protein weighing its own channels help? |
| `het_homology` | `--homology 20 --orthologs` | what sequence similarity and orthology add as graph relations (next to the annotations they explain) |
| `het_all` | `het_channels_att` + `--homology 20 --orthologs` | everything together |

`het_homology` and `het_all` need `data_cafa5het/homology_hits.npz`: the submit script runs the MMseqs2 search first (CPU, 32 threads,
`mmseqs` on the PATH as for `cafa5ext.homologs`) when the file is missing, and those variants wait for it.

How the channels are weighed, from coarse to fine: every channel has its own weight matrices and its own neighbour-label weight per
aspect (`het_channels`); every score bin of a channel has a learned weight, so the model sets each channel's threshold
(`het_channels_topk`; the bins start at weight 1, i.e. as a plain weighted mean); every protein weighs its channels with a softmax
(`het_channels_att`; it starts uniform, i.e. as the plain sum). Weighing single neighbours per protein (attention over edges) is
`cafa5ctrl.neighbours`' `gnn_e34`; it is not ported until that run shows a gain.

**Per aspect** (`--per-aspect`): every variant is also trained once per aspect (three GPU jobs) and merged into `<variant>_split`,
scored and fused once. Each aspect then has its own message passing, channel weights, score-bin weights and attention, while the other
aspects' annotations stay in the graph as input (limited knowledge). `<variant>_split` against `<variant>` is the joint-against-separate
question; the architecture controls showed joint training costing the MLP MFO accuracy. Three times the GPU time.

Every variant is also fused once with the frozen components, as in `cafa5.fuse`: `fuse_het` (MLP + BLAST + ProtT5 kNN + the
variant; compare `fuse_gnn`) and `fuse_all_het` (+ the released `all_evidence`; compare `fuse_all_gnn`).

Outputs: `reports/cafa5het/<variant>/{predictions.tsv, cells.tsv, run.json, edge_stats.json, fusion/*/cells.tsv}`;
`reports/cafa5het/RESULTS.md` (ranking score and the six NK / LK cells next to the frozen GNN rows); every scoring is logged in
`reports/cafa5het/final_runs.log`.

Reading rule (as the paper): a difference counts only if it exceeds the run-to-run spread (0.002 ranking, 0.004 LK BPO) and the paired
protein bootstrap interval excludes zero.

## What the models learned about their relations

Every run also writes to its `run.json`:

- `label_weights`: per protein relation and aspect, the weight of the neighbours' labels, as a mean over seeds.
- `bin_weights`: with score bins, the learned weight of each score bin of each channel.

Runs with `--rel-attention` (`het_channels_att`, `het_all`) also write two files:

- `attention.npz`: for every evaluation protein, the attention weight of each protein relation in each layer, as a
  mean over seeds. It is computed in one pass with the protein's own experimental BP edges hidden.
- `attention_summary.tsv`: per layer and relation, the mean and SD of the weight, and the share of proteins for which
  the relation weighs most.

## Not in this version

* **Predicted MFO / CCO as input for BPO (no-knowledge proteins).** Needs out-of-fold predictions for every training protein (the
  stacker's out-of-fold files cover a sample only), then a weighted `pred` relation. Limited-knowledge proteins already get their
  *known* MFO / CCO terms.
* **Reactome pathways.** Allowed (release 84, March 2023, or 85, June 2023, are before the deadline), but Reactome is itself a source
  of GO annotations and STRING's database channel already includes it; `het_channels` measures the database channel first.
* **Out-of-fold scores for the stacker.** The variants are scored directly and in mean fusions; the stacker needs fold runs.
