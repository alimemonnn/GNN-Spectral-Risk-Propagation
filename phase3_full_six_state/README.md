# Phase 3: Full six-state verification of bridge-weight restart mass

This is a separate, reproducible controlled experiment. It does not overwrite or modify the original research repository.

## Model

The graph has two triangles, with unit weights on all six within-triangle edges and bridge weight `beta > 0` on edge (3,4). The restart seed is `x0=(1,0,0,0,0,0)^T`. The transition convention is column-stochastic: `P[i,j] = w[i,j] / s[j]`.

The script solves the full six-state fixed-point equation

`(I - alpha P) x = (1-alpha) x0`

and compares `x[3]+x[4]+x[5]` with

`alpha^2 beta / (4 + 2 beta - 2 alpha - 2 alpha^2 + alpha beta - alpha^2 beta)`.

## Run

```bash
python -m pip install -r requirements.txt
python src/controlled_experiment.py
python -m unittest discover -s tests -v
```

The experiment uses four restart values and nine bridge weights (36 configurations). The CSV records the full-system mass, formula value, absolute discrepancy, fixed-point residual, total mass, and separate node-1/node-2 scores. The latter two columns explicitly show why block aggregation must not be confused with equality of individual node scores.

## Scope

This verifies the formula for the stated synthetic six-node graph and seed. It does not establish that the formula applies to the differently weighted illustrative financial graph in the existing manuscript.
