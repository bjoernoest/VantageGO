# Graphlets: network position of the BP term groups

The question: which groups of BP terms do proteins with a particular position in the STRING graph belong to,
and is that where the GNN gains over the sequence MLP? The approach follows graphlet degree signatures
(Pržulj 2007; Milenković and Pržulj 2008).

## What is computed

1. **Orbit counts** (`src/cafa5het/graphlets.py`, `src/cafa5het/orbits.c`). For every CAFA5 protein, the counts of
   the 15 orbits of the connected 2- to 4-node graphlets in the STRING graph (combined score ≥ 700). Examples:
   orbit 0 = degree, 3 = triangle, 7 = star centre (hub), 8 = 4-cycle, 14 = 4-clique. The C program counts
   non-induced subgraphs. An exact integer conversion turns them into the usual induced counts, and the tests
   check both against brute force on random graphs. A graph with 20,000 nodes and 420,000 edges takes under a
   second.
2. **Orbit effects per group.** The population is the training proteins in the graph with an experimental BP
   annotation. The groups are the BP terms at depth 4, the same groups as `paper_cafa5/term_groups.py --depth 4`,
   kept when they have at least 30 member proteins. For each group and orbit, a logistic regression of membership
   on log(1 + orbit count), controlled for:
   - log degree;
   - the MF and CC annotation count (how well studied the protein is);
   - species.
   Benjamini-Hochberg corrects over all tests.
3. **Topology signal per group (delta AUC).** The cross-validated AUC (the stacker's folds) of all 15 orbits with
   the controls, minus that of degree with the controls. This is how much the local wiring tells you beyond how
   connected the protein is.
4. **Link to the GNN** (`paper_cafa5/fig_graphlets.py`, on the laptop). Per group, delta AUC and each orbit's
   effect are compared with the GNN's gain over the MLP from `term_groups_d4.tsv`. Spearman correlations come
   with 95% intervals from resampling groups.

Only training labels are used, and nothing reads the final CAFA5 ground truth.

## Steps

On the laptop:

```bash
chmod +x scripts/slurm/submit_graphlets.sh
python -m pytest tests/test_graphlets.py -q
git add src/cafa5het/graphlets.py src/cafa5het/orbits.c tests/test_graphlets.py paper_cafa5/fig_graphlets.py \
        scripts/slurm/submit_graphlets.sh scripts/slurm/stages_cafa5het.sh GRAPHLETS_RUN.md DECISIONS.md
git commit -m "Graphlet orbits of the STRING graph and BP term groups" && git push
```

On the cluster (one CPU job per score; counting the orbits takes minutes, the regressions a few more):

```bash
scripts/slurm/submit_graphlets.sh --scores 700,400     # 400 = the GNN's own threshold, as a sensitivity run
```

The job compiles `orbits.c` on its node. If it reports "no C compiler", load one (for example `module load gcc`)
in `scripts/slurm/site.env` or `env.sh`.

Back on the laptop, after `git pull` of `reports/`:

```bash
python paper_cafa5/term_groups.py --depth 4      # if term_groups_d4.tsv is not there yet
python paper_cafa5/fig_graphlets.py --depth 4
```

## Outputs

- `reports/cafa5het/graphlets/s700/RESULTS.md` contains:
  - orbit statistics;
  - per orbit, how many groups are enriched or depleted at q < 0.05;
  - the 15 groups with the highest and the lowest delta AUC, with their enriched and depleted orbits.
- `reports/cafa5het/graphlets/s700/assoc_d4.tsv` and `groups_d4.tsv` hold all numbers. Copies go to
  `reports/cafa5/fig_data/`.
- `paper_cafa5/figures/fig_graphlets_d4.pdf` has three panels:
  - (a) the orbit effects of the 12 groups with the highest delta AUC and the 12 with the lowest;
  - (b) delta AUC against the GNN gain;
  - (c) per orbit, the correlation of its effect with the GNN gain.
- `paper_cafa5/tables/graphlets_d4.md` and `graphlets_d4_corr.tsv` hold the same numbers as tables.

## How to read it

The orbit effects describe the network position of a group's proteins. They are not causes. Examples of reading
them:

- 4-clique and diamond orbits enriched: members of protein complexes.
- Star centre enriched: hubs, for example regulators.
- Star leaf or paw tail enriched: the periphery.

The controls remove the plain effects of degree, study intensity and species. They cannot remove every study
bias: a well-studied pathway also gets more curated edges in STRING.
