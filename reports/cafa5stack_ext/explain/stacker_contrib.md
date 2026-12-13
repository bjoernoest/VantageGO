# Stacker log-odds by input (top 20 terms of 2000 evaluation proteins)

TreeSHAP of the refitted stack_all models (cafa5stack.extensions.tree_shap, exact Shapley values; the tree path attribution of tree_contrib for comparison): the parts add up to the log-odds. share = share of the summed absolute parts; count = training proteins of the term.

Agreement of the two methods (share of |log-odds| per input, all terms): BPO max difference 0.074, CCO max difference 0.045, MFO max difference 0.107

## BPO: share of |log-odds| per input

| count | agreement | blast | gnn | knn | mlp | net | protein | term |
|---|---|---|---|---|---|---|---|---|
| 1-9 | 0.50 | 0.11 | 0.14 | 0.01 | 0.01 | 0.17 | 0.03 | 0.03 |
| 10-99 | 0.52 | 0.11 | 0.15 | 0.01 | 0.01 | 0.15 | 0.03 | 0.01 |
| 100-999 | 0.48 | 0.09 | 0.15 | 0.01 | 0.01 | 0.18 | 0.03 | 0.04 |
| >=1000 | 0.49 | 0.07 | 0.16 | 0.01 | 0.01 | 0.23 | 0.02 | 0.01 |
| all | 0.49 | 0.07 | 0.16 | 0.01 | 0.01 | 0.23 | 0.02 | 0.01 |

## MFO: share of |log-odds| per input

| count | agreement | blast | gnn | knn | mlp | net | protein | term |
|---|---|---|---|---|---|---|---|---|
| 1-9 | 0.75 | 0.05 | 0.02 | 0.01 | 0.02 | 0.05 | 0.03 | 0.06 |
| 10-99 | 0.80 | 0.04 | 0.02 | 0.01 | 0.02 | 0.05 | 0.02 | 0.04 |
| 100-999 | 0.82 | 0.03 | 0.02 | 0.01 | 0.02 | 0.05 | 0.02 | 0.03 |
| >=1000 | 0.83 | 0.02 | 0.02 | 0.01 | 0.02 | 0.06 | 0.02 | 0.02 |
| all | 0.82 | 0.02 | 0.02 | 0.01 | 0.02 | 0.06 | 0.02 | 0.02 |

## CCO: share of |log-odds| per input

| count | agreement | blast | gnn | knn | mlp | net | protein | term |
|---|---|---|---|---|---|---|---|---|
| 1-9 | 0.52 | 0.02 | 0.10 | 0.01 | 0.03 | 0.15 | 0.05 | 0.12 |
| 10-99 | 0.55 | 0.04 | 0.20 | 0.01 | 0.02 | 0.10 | 0.02 | 0.06 |
| 100-999 | 0.56 | 0.04 | 0.21 | 0.01 | 0.03 | 0.10 | 0.02 | 0.04 |
| >=1000 | 0.56 | 0.03 | 0.22 | 0.01 | 0.04 | 0.12 | 0.02 | 0.02 |
| all | 0.56 | 0.03 | 0.21 | 0.01 | 0.04 | 0.12 | 0.02 | 0.02 |

