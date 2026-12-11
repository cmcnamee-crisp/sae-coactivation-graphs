# ising_train/ — binarize, fit, tune λ

CPU only. Takes the sparse codes from `setup/` and produces a symmetric sparse
coupling matrix **J**.

```
data.py        →  lambda_sweep.py   →  merge_node_shards.py  →  inspect_graph.py
binarize +        one-vs-rest L1       parts → one             check
alive band        PML, λ grid          symmetric J
```

## The model

For each alive feature *i*, an L1-penalised logistic regression predicting
whether *i* fires at a token, from every other alive feature's firing indicator:

```
P(x_i = 1 | x_{-i})  =  sigmoid( a_i + Σ_{j≠i} J_ij x_j )
```

This is **pseudolikelihood**: instead of the intractable joint Ising likelihood,
fit each node's conditional and reconcile. It is the standard estimator for
high-dimensional Ising models and the only one that scales to 15k nodes.

**One-vs-rest** means every other alive feature is a predictor — ~15,500 of them.
L1 is what makes that tractable *and* meaningful: a dense 15k × 15k graph is
neither estimable at 1M tokens nor interpretable.

### Symmetrisation

Node *i*'s fit gives `J_ij`; node *j*'s gives `J_ji`; they disagree. Options:

- **mean** averages a real coefficient against whatever the other side produced,
  including an estimated zero — which halves the coupling.
- **AND** keeps an edge only where both found it, discarding the disagreement.

This pipeline uses **AND with a sign condition**, then averages the surviving
pair. `and_retention` in the output records what fraction survived. At λ=4e-4 on
gemma-2-2b L14 it is 0.62.

### Encoding

Data is `{0,1}` (indicator), not `{-1,+1}` (spin). A reparameterisation recovers
the `{-1,+1}` coupling matrix from a `{0,1}`-coded sparse logistic regression
without ever densifying the design — which is what makes the gather-based solver
possible. The output records `convention=spin_pm1`: **J is in spin units.**

## Why the solver is custom

`sklearn.LogisticRegression(penalty="l1", solver="liblinear")` fits **one**
penalty per node at ~10.2 s/node (~44 core-h/layer). A λ grid of 6 would be 6×
that. `lasso_path.py` instead walks a descending grid with:

1. **Warm starts** — λ_k's solution initialises λ_{k+1}'s, so later fits converge
   in 2–4 outer iterations instead of ~40.
2. **The strong rule** — at λ_k only coordinates with `|grad_j| > 2λ_k − λ_{k−1}`
   can enter; a full KKT check catches violations.
3. **Active-set coordinate descent** — the inner loop touches only currently
   nonzero coordinates.

Measured: 1 λ cold = 3.0 s/node, 18 λ warm = 8.9 s/node — **0.116× per extra λ**.

It is fast in pure numpy (no numba, no C extension) because the design is a
`{0,1}` indicator, column-standardised but not centred, so every stored entry of
column *j* is the same number and every inner product is a gather-and-sum over
the rows where *j* fires.

## Files

| file | role |
|---|---|
| `data.py` | `load_layer_binary()` — the `{0,1}` CSR matrix and the alive band. |
| `lasso_path.py` | The warm-started L1 logistic path. |
| `lambda_sweep.py` | The driver: load, fit every node over the λ grid, emit one graph per λ. Logs ETA per chunk. |
| `calibration.py` | Memory planning and reporting. |
| `merge_node_shards.py` | Combines node strides; **refuses unless the parts cover every node exactly once**. |
| `inspect_graph.py` | Post-fit checks, including the λ-out-of-range warning. |
| `run_fit.sh` | Runs the fit for one layer on this machine. To split a layer across SLURM array tasks, see `slurm/submit_fit.sh`. |

## λ

`LAMBDA=4e-4` is the value every result in the paper's main text uses. On
gemma-2-2b L14 (16k SAE, 2M tokens) it gives mean degree ~153, no isolated
nodes, and ~3% negative couplings.

The fit walks a descending, warm-started path `LAM_GRID` and writes one graph
per λ on it. The defaults in `config.sh` are the paths the paper's graphs were
fitted along, stopped at 4e-4 (`2.5e-3 … 4e-4` for the Gemma models,
`1e-3 … 4e-4` for gpt2-small and llama-3.1-8b), so the 4e-4 solution starts
from the same warm start the paper's did. Add smaller values to the grid for the
λ-robustness graphs in the appendix.

Smaller λ gives a denser graph and a slower, hungrier fit. One thing to know if
you move it: the negative-edge fraction falls much faster than the total edge
count — 7.9% of edges at λ=2.5e-4 against 0.19% at 2.5e-3. L1 prunes the
negative tail first, so fitting sparse discards exactly the edges that
`graph_analysis/` is about.

## Reading the output

**Rows and columns of J are alive positions; `alive_idx[pos]` is the SAE feature
id.** Not interchangeable. **The λ grid differs between runs, so the file index
is not the λ** — open the file and read its stored `lam`.
