# VantageGO

Code to reproduce the results of the CAFA5 paper (`paper_cafa5/main.tex`) and the **prediction explorer**: pick a protein, see its
top GO predictions and why they were made.

**Explorer:** <https://bjoernoest.github.io/VantageGO/> (source: [`explorer/index.html`](explorer/index.html), one self-contained
page that also works offline).

## Layout

| Folder | Content |
|---|---|
| `pipeline/` | numbered scripts, one per step of the paper, each a thin call of the real script (read them in order) |
| `src/cafa5*/` | the code: `cafa5` (frozen track: MLP, GNN, label propagation, fusion), `cafa5stack` (stacker, extensions: zero-shot, explanations, retrieval, cross-aspect), `cafa5ext` (DeepGraphGO / DeepGOZero), `cafa5ctrl` (network controls), `cafa5het` (heterogeneous GNN, graphlets) |
| `src/gobp/` | the part of the underlying library these import (ontology, evaluation, features, graph) |
| `scripts/` and `scripts/slurm/` | data download scripts and the Slurm submission chain (`submit_*.sh`, `stages_*.sh`; settings in `scripts/slurm/site.env`, copy `site.env.example`) |
| `paper_cafa5/` | generators of every table and figure (`make_paper.py`, `paper_data.py`, `paper_review.py`, `fig_*.py`, `term_groups.py`), the explorer exporter and the LaTeX sources |
| `docs/` | the run guides (`CAFA5*_RUN.md`, ...) and `DECISIONS.md`, the log of every design decision |
| `configs/`, `data_cafa5/processed/terms_*.tsv`, `data_cafa5stack/folds.tsv.gz` | the small inputs the pipeline needs and cannot rebuild bit for bit |
| `explorer/`, `.github/workflows/pages.yml` | the explorer page and its GitHub Pages deployment |

Not included: data, embeddings, predictions, logs and the result tables (`reports/`); the pipeline creates them. Included, at the
paths the explanation run writes them, are the tables the explorer is built from: `reports/cafa5stack_ext/explain/` and
`data_cafa5stack/ext/explain/` (neighbours, stacker members, label propagation, kNN, saved stacker models; about 45 MB).

## Reproduce

All commands from the repository root. Steps 02 to 15 submit Slurm jobs (login node); each takes `--dry-run`, and most take `--smoke`.
Paths in the scripts are relative to the root, so keep this layout.

```bash
cp scripts/slurm/site.env.example scripts/slurm/site.env      # partitions, account, GPU type, python
bash pipeline/00_environment.sh
bash pipeline/01_data.sh
bash pipeline/02_frozen_track.sh --dry-run                    # then without --dry-run
```

| Step | Script | Paper content | Guide |
|---|---|---|---|
| 00 | `00_environment.sh` | environment | |
| 01 | `01_data.sh` | CAFA5 data, labels, STRING v11.5 | `docs/CAFA5_RUN.md` |
| 02 | `02_frozen_track.sh` | reproduction gate, MLP, GNN, label propagation, fusion | `docs/CAFA5_RUN.md` |
| 03 | `03_stacker.sh` | stacker, then the single look at the ground truth (`--with-final`) | `docs/CAFA5STACK_RUN.md` |
| 04 | `04_baselines_ext.sh` | DeepGraphGO, DeepGOZero | `docs/CAFA5EXT_RUN.md` |
| 05 | `05_stacker_ext.sh` | extension stacker (`ext_plus`), zero-shot v2 | `docs/CAFA5STACK_EXT_RUN.md` |
| 06-07 | `06_retrieval.sh`, `07_cross_aspect.sh` | retrieval gate, MF/CC profile for BP | same, sections 3.9, 3.11 |
| 08 | `08_controls.sh` | network controls: empty and rewired graphs, clean STRING, ESM-2, architecture, neighbours | `docs/CAFA5CTRL_RUN.md` |
| 09 | `09_heterogeneous_gnn.sh` | heterogeneous GNN variants | `docs/CAFA5HET_RUN.md` |
| 10-11 | `10_protboost_parts.sh`, `11_combo.sh` | GO-hierarchy stacker, booster, pre-declared fusion | `docs/GOSTACK_RUN.md` |
| 12-13 | `12_zero_shot_v3_folds.sh`, `13_zero_shot_v3_final.sh` | zero-shot v3 and the gated hybrid | `docs/CAFA5STACK_EXT_RUN.md` 3.7.2 |
| 14 | `14_paper_runs.sh` | term groups, zero-shot v4, explanation runs | `docs/ZS4_RUN.md` |
| 15 | `15_graphlets.sh` | graphlets of the STRING graph | `docs/GRAPHLETS_RUN.md` |
| 16 | `16_paper_figures.sh` | every table and figure from `reports/` | |
| 17 | `17_explorer.sh` | the explorer page | `docs/CAFA5STACK_EXT_RUN.md` 3.10 |
| 18 | `18_calibration.sh` | how often each score is right, on the held-out folds (for the explorer) | |

Order matters where a step needs the previous one's output (03 after 02, 05 to 07 after 03, 11 after 10, 13 after 12). Every
ground-truth look is pre-declared in the guides and logged in `reports/*/final_runs.log`; nothing is tuned on it.

## Explorer

```bash
bash pipeline/17_explorer.sh            # writes explorer/index.html (about 6 MB)
```

Nothing has to run on the cluster for this page: the tables above are the output of one earlier run of `pipeline/14_paper_runs.sh`
(its explanation part, `scripts/slurm/submit_cafa5_explain.sh`), and `17_explorer.sh` rebuilds the page from them in seconds.
Rerun the explanation job only to explain other proteins or models; it needs the frozen runs of steps 02, 03 and 05 first.

`18_calibration.sh` is the one explorer input that does need the cluster: it retrains the stacker fold by fold and counts how
many predictions in each score band are true, writing `paper_cafa5/explorer_calibration.tsv` (a few kilobytes, kept in git).
With that file the page says, beside every score, how often scores like it were right; without it that line is left out.

Push `explorer/index.html` to `main`; the workflow publishes it (set Settings > Pages > Source to GitHub Actions once). Without the
cluster-only tables the stacker and GNN-logit panels read "not exported".

## Author

Bjoern Oest Hansen ([@bjoernoest](https://github.com/bjoernoest)).

## Rebuilding this folder

This folder is generated from the development tree by `scripts/build_vantago.py`; changes belong there, then run it again. The
builder keeps `.git`, so a rebuild appears as `git status` here.
