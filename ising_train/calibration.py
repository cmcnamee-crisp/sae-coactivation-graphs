"""ising_train/calibration.py — set lambda from a MEASURED false-positive rate.

WHY THIS REPLACED THE MEINSHAUSEN-BUHLMANN BOUND
================================================
An earlier stability-selection pipeline chose lambda by solving the MB stability-selection bound

        E[V]  <=  q^2 / ( (2*Pi - 1) * (P-1) )

for q, then reading lambda off a measured q(lambda) curve. That bound is MB
(2010) Theorem 1, and it bounds the falsely-selected variables IN THE
Pi-THRESHOLDED SET. Pi is in the formula because the bound *is* about the
Pi-threshold.

The 2026-09-13 result killed the Pi-threshold: stability selection reproduced
99.7% of the single-lambda 2M fit's edges on 8/8 layers while making the
rate confound strictly worse (mean rho +0.801 vs +0.673 for the plain fit and
-0.100 for a density-matched |J| threshold). With the replicates gone there is
no Pi, so THE BOUND NO LONGER APPLIES AT ALL. Plugging Pi=1 does not rescue it:
that is the bound for "selected in 100% of subsamples", and one fit on all the
data is not an instance of it. The theorem also assumes subsamples of size n/2
(we used T/4) and exchangeability of the noise variables, which was never
checked.

Calibrating to "q = 97" without the replicates is a DENSITY target wearing an
error rate's clothes. It is a perfectly good way to pick lambda; it is not a
false-positive rate, and calling it one would be the kind of borrowed rigour
this project exists to avoid.

THE REPLACEMENT: MEASURE IT
===========================
Permute each feature's activation column independently across tokens. This
destroys every between-feature dependence while preserving each feature's
marginal firing rate EXACTLY (it is a permutation, so the column sum is
untouched). Fit the same node-wise L1 logistic regression on the permuted
design at the same lambda grid. Every edge it selects is a false positive by
construction, because there is no true edge left to find.

That gives, per lambda:

    q_null(lam)   measured false partners per node         <- the FP rate
    q_real(lam)   partners per node on the real data
    FDR(lam)      q_null / q_real, an estimated false discovery proportion

No theorem, no exchangeability assumption, no Pi. And because permutation
preserves firing rates, q_null can be reported PER FIRING-RATE DECILE — which
is the number needed to interpret the rate confound at all, and which the MB
route could never produce.

*** THE NULL IS NOT A SANITY CHECK, IT IS THE CALIBRATION. *** If q_null is
~0 across the whole grid, the estimator is not making false edges at any
lambda in range and the binding constraint is something else (power, or the
grid is too sparse); the report says so rather than returning the smallest
lambda on the grid.

WHAT THE NULL DOES NOT MODEL
============================
Independent column permutation treats tokens as exchangeable, which is exactly
the assumption the Ising pseudolikelihood already makes — so the null is
matched to the estimator, not to the corpus. Real token streams are
autocorrelated within a document, and a feature that fires in bursts has fewer
effective independent samples than its raw count suggests. A cyclic-shift null
(roll each column by a random offset) would preserve that burstiness and is
the stricter test; it is not implemented here, and if the FP rates below ever
look implausibly low that is the first thing to try.

"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

# The numerical core lives in lasso_path.py, next to this file.
_CORE = Path(__file__).resolve().parent
if str(_CORE) not in sys.path:
    sys.path.insert(0, str(_CORE))

from lasso_path import BinaryDesign, _loglik, fit_node_path  # noqa: E402

log = logging.getLogger(__name__)


def permute_columns(X, seed: int = 0):
    """Independently permute every column of a binary CSR/CSC matrix.

    Column j keeps exactly its number of ones — it is a permutation, not a
    resample — so `p_j`, and therefore the per-row `alpha` tilt computed from
    it, is bit-identical between the real and null designs. That is what makes
    the comparison at a given lambda meaningful: the ONLY thing that changed is
    the dependence between columns.

    `rng.choice(T, k, replace=False)` uses Floyd's algorithm for k << T, which
    is the regime here (p ~ 5e-3). Measured 0.12 ms for k=5,000 at T=2e6, so a
    15,709-column layer permutes in a few seconds — the fit dominates by orders
    of magnitude.
    """
    Xc = sparse.csc_matrix(X)
    T, P = Xc.shape
    rng = np.random.default_rng(2_000_003 + int(seed))
    indptr = Xc.indptr
    new_idx = np.empty_like(Xc.indices)
    for j in range(P):
        lo, hi = int(indptr[j]), int(indptr[j + 1])
        k = hi - lo
        if k == 0:
            continue
        rows = rng.choice(T, size=k, replace=False)
        rows.sort()                      # CSC wants sorted row indices
        new_idx[lo:hi] = rows
    # *** RETURNS CSC, AND SHARES THE DATA ARRAY. *** This used to end
    # `sparse.csc_matrix((Xc.data.copy(), ...)).tocsr()`, which at L19/2M
    # (152M nnz) meant a 1.13 GiB data copy plus a 1.70 GiB CSR rebuild on top
    # of the 1.70 GiB CSC it already held — a 5.1 GiB transient spike for a
    # result nobody needed in CSR form. `BinaryDesign.__init__` does
    # `sparse.csc_matrix(X)`, so handing it a CSC is free, and it never reads
    # `.data` (it builds its own `np.ones`), so sharing the input's data array
    # is safe as long as nothing mutates it — nothing does. Contributed to the
    # 2026-09-14 OOM at --mem=96G.
    return sparse.csc_matrix((Xc.data, new_idx, indptr), shape=(T, P))


def row_lambda(p: np.ndarray, lam_ref: float, alpha: float) -> np.ndarray:
    """lambda_i = lam_ref * (v_i / median v)^(alpha/2), v_i = p_i(1-p_i).

    This is the paper's lambda_i = lambda * sd_i / median(sd) at alpha=+1
    (sd_i = sqrt(v_i)): a RARE feature gets a WEAKER penalty.
    """
    v = np.asarray(p, float) * (1.0 - np.asarray(p, float))
    return float(lam_ref) * (v / np.median(v)) ** (0.5 * float(alpha))


def mem_now() -> str:
    """This JOB's memory. Tries the cgroup, then falls back to the PROCESS TREE.

    The first version read only the two well-known cgroup paths and, when
    neither existed, reported `ru_maxrss` — the PARENT's peak. Once
    a run printed "2.4 GiB (parent peak only — cgroup unreadable)" while
    32 spawned workers held the memory that actually matters, so the one number
    we were logging to diagnose OOMs was the one number guaranteed not to show
    them. A cgroup path is also not fixed: under SLURM it is usually nested, and
    /proc/self/cgroup is what says where.

    Order: cgroup v2 unified -> the path named in /proc/self/cgroup -> summed
    RSS over this process and every descendant. The label says which was used,
    because "2.4 GiB" means very different things across the three.
    """
    # *** REPORT THE HIGH-WATER MARK, NOT JUST THE INSTANT. ***
    # memory.current is sampled at chunk boundaries and the real usage is a
    # sawtooth: rows_cache and wcache are allocated and freed per NODE FIT, so
    # the boundary sample catches a random phase. 2b L4 logged
    # 14.9 -> 36.9 -> 67.5 -> 58.8 -> 36.9 -> 80.7 -> 32.5 GiB across seven
    # chunks -- not a leak, just aliasing. The consequence is that the logged
    # number badly UNDERSTATES the peak, which is how 9b L19 showed 144.5 GiB
    # and still died against a 192 GiB cap. memory.peak is the cumulative
    # maximum and is what --mem should be sized against.
    for cur, peak in (("/sys/fs/cgroup/memory.current",
                       "/sys/fs/cgroup/memory.peak"),
                      ("/sys/fs/cgroup/memory/memory.usage_in_bytes",
                       "/sys/fs/cgroup/memory/memory.max_usage_in_bytes")):
        try:
            with open(cur) as fh:
                now = int(fh.read().strip()) / 2 ** 30
            try:
                with open(peak) as fh:
                    return (f"{now:.1f} GiB now / "
                            f"{int(fh.read().strip()) / 2 ** 30:.1f} GiB PEAK (cgroup)")
            except OSError:
                return f"{now:.1f} GiB (cgroup, no peak counter)"
        except Exception:  # noqa: BLE001
            pass
    # SLURM nests the cgroup; /proc/self/cgroup names the relative path
    try:
        with open("/proc/self/cgroup") as fh:
            for line in fh:
                parts = line.strip().split(":", 2)
                rel = parts[-1].lstrip("/")
                for base, leaf in (("/sys/fs/cgroup", "memory.current"),
                                   ("/sys/fs/cgroup/memory",
                                    "memory.usage_in_bytes")):
                    cand = os.path.join(base, rel, leaf)
                    if os.path.exists(cand):
                        with open(cand) as g:
                            return (f"{int(g.read().strip()) / 2 ** 30:.1f} GiB "
                                    f"(cgroup {rel})")
    except Exception:  # noqa: BLE001
        pass
    # process tree: the parent plus every descendant, which IS what the job uses
    try:
        me = os.getpid()
        ppid, rss = {}, {}
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open(f"/proc/{d}/stat") as fh:
                    ppid[int(d)] = int(fh.read().split(") ", 1)[1].split()[1])
                with open(f"/proc/{d}/statm") as fh:
                    rss[int(d)] = int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
            except Exception:  # noqa: BLE001 - process died mid-scan
                continue
        tree, frontier = {me}, [me]
        while frontier:
            nxt = [p for p, q in ppid.items() if q in frontier and p not in tree]
            tree.update(nxt)
            frontier = nxt
        tot = sum(rss.get(p, 0) for p in tree)
        return f"{tot / 2 ** 30:.1f} GiB ({len(tree)} procs, summed RSS)"
    except Exception:  # noqa: BLE001
        return "unavailable"


def support_curve(design: BinaryDesign, lam_grid: np.ndarray, alpha: float,
                  nodes: np.ndarray, n_jobs: int = 1, tol: float = 1e-7,
                  dfmax: int = 3000, temp_folder: str | None = None
                  ) -> np.ndarray:
    """Selected support per (node, lambda). Shape (len(nodes), len(lam_grid)).

    -1 marks a grid point the path never reached because `dfmax` cut it short.
    Padding those with 0 would read as "selected nothing" at exactly the lambdas
    where the node selected most, which would drag q_mean down and pick a
    lambda that is too small.
    """
    from joblib import Parallel, delayed

    lam_grid = np.asarray(lam_grid, float)
    tilt = row_lambda(design.p, 1.0, alpha)          # per-node multiplier

    def one(i: int) -> np.ndarray:
        grid_i = np.sort(lam_grid * tilt[i])[::-1]   # descending: warm starts
        r = fit_node_path(design, int(i), lambdas=grid_i, tol=tol,
                          dfmax=dfmax, early_stop=None)
        out = np.full(len(lam_grid), -1, np.int32)
        if not r.get("ok", False):
            return out
        B = r["beta"].tocsr()
        n = int(r["n_visited"])
        counts = np.diff(B.indptr)[:n]
        # grid_i is descending in lambda; lam_grid as given may not be, so map
        # back by position in the sorted order rather than assuming.
        order = np.argsort(lam_grid)[::-1]
        out[order[:n]] = counts.astype(np.int32)
        return out

    if n_jobs == 1:
        return np.vstack([one(i) for i in nodes])

    # *** temp_folder AND max_nbytes ARE THE POINT, NOT DECORATION. ***
    # `design` is captured in this closure, so joblib has to get it to every
    # worker. If it does NOT memmap, each of 32 workers unpickles its own
    # 1.70 GiB copy — 60 GiB, which is what OOM-killed an early run. If it DOES
    # memmap, the default temp folder is /dev/shm, which is RAM and counts
    # against the SLURM cgroup just the same.
    #
    # Naming a temp_folder on real disk forces the arrays into page cache the
    # kernel can evict, and max_nbytes="1M" makes sure the big ones actually go
    # there rather than through the pickle. mmap_mode="r" keeps them read-only
    # and shared. Do not remove these to "simplify" the call.
    with Parallel(n_jobs=n_jobs, prefer="processes", batch_size=8,
                  max_nbytes="1M", mmap_mode="r",
                  temp_folder=temp_folder) as par:
        rows = par(delayed(one)(int(i)) for i in nodes)
    return np.vstack(rows)


def _q(sup: np.ndarray) -> np.ndarray:
    """Mean support per lambda, ignoring the -1 (unvisited) entries."""
    import warnings
    m = np.where(sup < 0, np.nan, sup.astype(float))
    with warnings.catch_warnings():
        # an all-unvisited column is legitimately undefined, not an error
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(m, axis=0)


def choose_lambda(lam_grid: np.ndarray, q_null: np.ndarray,
                  fp_target: float, q_real: np.ndarray | None = None,
                  fdr_max: float = 0.5) -> tuple[float, str]:
    """Smallest lambda whose measured false-partner count is <= fp_target.

    Interpolated in log-log, and REFUSES TO EXTRAPOLATE. A target outside the
    measured range returns the endpoint with a reason string, because a lambda
    nobody measured is exactly the kind of number that does not look wrong
    downstream.

    *** IT ALSO REFUSES THE SATURATED REGIME. *** Pass `q_real` and the chosen
    lambda is rejected if the estimated FDR there exceeds `fdr_max`. Measured in
    tests/test_calibration.py::test_3b: once lambda is loose enough, q_null
    OVERTAKES q_real and FDR goes above 1. That is not the null misbehaving —
    real columns are collinear, so the lasso picks one representative from a
    correlated group, while in the null every column is independent noise and
    nothing suppresses anything. SAE features are correlated in exactly that
    way, so expect the crossover on real layers too. Past it the ratio measures
    collinearity, not error, and a lambda read off it means nothing.
    """
    lam = np.asarray(lam_grid, float)
    q = np.asarray(q_null, float)
    ok = np.isfinite(q)
    lam, q = lam[ok], q[ok]
    o = np.argsort(q)                       # q increases as lambda decreases
    # *** log1p, NOT log. *** q_null is EXACTLY 0 at strict lambda whenever the
    # null found no false edge at all, which is common — and log(0) clamped to
    # log(1e-12) makes the interpolant near-vertical there, so lam_star lands
    # essentially at random. Caught 2026-09-13 by the pipeline smoke test, where
    # a target of 0.05 was interpolated onto a lambda whose FDR was 0.67.
    # log1p is monotone, maps 0 -> 0, and still compresses the dense high end.
    lq, ll = np.log1p(q[o]), np.log(lam[o])
    if fp_target <= q.min():
        return float(lam[np.argmin(q)]), (
            f"target {fp_target:.3g} is at or below the smallest measured "
            f"q_null ({q.min():.3g}); returning the largest lambda on the grid "
            f"— WIDEN THE GRID UP rather than trusting this")
    if fp_target >= q.max():
        return float(lam[np.argmax(q)]), (
            f"target {fp_target:.3g} exceeds the largest measured q_null "
            f"({q.max():.3g}); returning the smallest lambda on the grid — "
            f"WIDEN THE GRID DOWN rather than trusting this")
    lam_star = float(np.exp(np.interp(np.log1p(fp_target), lq, ll)))
    if q_real is not None:
        qr = np.asarray(q_real, float)[ok]
        fdr = np.asarray(q_null, float)[ok] / np.maximum(qr, 1e-12)
        # FDR at lam_star, interpolated on the same log-lambda axis
        oo = np.argsort(lam)
        fdr_star = float(np.interp(np.log(lam_star), np.log(lam[oo]), fdr[oo]))
        if not np.isfinite(fdr_star) or fdr_star > fdr_max:
            return lam_star, (
                f"REFUSED: FDR at lambda={lam_star:.4e} is {fdr_star:.2f} > "
                f"{fdr_max:.2f}. The estimator is saturating there and the "
                f"null/real ratio is measuring collinearity, not error. Use a "
                f"SMALLER --fp_target, or widen the grid upward in lambda.")
        return lam_star, f"interpolated (FDR {fdr_star:.3f})"
    return lam_star, "interpolated"


def decile_table(sup_null: np.ndarray, p_nodes: np.ndarray,
                 lam_idx: int) -> list[tuple]:
    """Measured false partners per node, by firing-rate decile, at one lambda.

    THE POINT OF THE WHOLE NULL. Permutation preserves firing rates exactly, so
    this says how the estimator's error rate varies with how often a feature
    fires — the confound, measured directly on data with no true edges in it,
    rather than inferred from the degree distribution of a real graph where
    degree and rate are confounded by construction.
    """
    col = sup_null[:, lam_idx].astype(float)
    col[col < 0] = np.nan
    edges = np.nanpercentile(p_nodes, np.arange(0, 101, 10))
    rows = []
    for d in range(10):
        m = (p_nodes >= edges[d]) & (p_nodes <= edges[d + 1] if d == 9
                                     else p_nodes < edges[d + 1])
        if m.sum() == 0:
            continue
        rows.append((d + 1, float(edges[d]), int(m.sum()),
                     float(np.nanmean(col[m]))))
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# THE OTHER CRITERION: HELD-OUT PREDICTIVE PSEUDOLIKELIHOOD
# ============================================================================
# The permutation null answers "which edges are distinguishable from noise".
# Held-out likelihood answers a different question — "which model predicts
# best" — and the two are known to disagree, in a direction that is a theorem
# rather than an accident.
#
# *** IN-SAMPLE LIKELIHOOD IS USELESS HERE. *** The penalised objective's
# unpenalised log-likelihood at the solution is monotone non-decreasing as
# lambda falls, so maximising training likelihood picks lambda -> 0 and a
# complete graph. There is nothing to select. The non-degenerate version is
# held-out likelihood, and that is what this computes.
#
# *** IT WILL GIVE A DENSER GRAPH, AND THAT IS EXPECTED, NOT A BUG. *** The
# lasso's prediction-optimal lambda is not its selection-consistent one:
# cross-validation overselects (Meinshausen & Buhlmann 2006 showed exactly this
# for neighbourhood-selection graph estimation; see also Zhao & Yu 2006 on the
# irrepresentable condition). A weak true edge that improves prediction a little
# is worth keeping for prediction and is not individually distinguishable from
# noise. So lambda_cv < lambda_fp, and the GAP between them is itself a
# measurement: how many edges are predictively useful but not individually
# defensible.
#
# *** ONE GLOBAL LAMBDA, NOT ONE PER NODE. *** This is the trap that killed
# EBIC on 2026-08-31. Per-node model selection equalises the CRITERION across
# nodes, not the POWER: a high-firing node has more events, so more of its
# edges clear whatever per-node bar is set, so degree tracks firing rate even
# harder (EBIC measured rho +0.934 against the fixed-lambda +0.889). AIC and
# per-node CV have exactly the same shape and would fail the same way. So the
# held-out losses are SUMMED ACROSS NODES and one lambda_ref is chosen for the
# layer, keeping the alpha tilt as the only per-node adjustment.
#
# THE SPLIT LEAKS, AND THAT BIASES TOWARD DENSER. A random token split puts
# autocorrelated neighbours on both sides, so held-out tokens are not fully
# independent of training ones and the held-out loss understates true
# out-of-sample error — which pushes lambda_cv DOWN, i.e. denser still. A
# document-blocked split would fix it; the dump does not carry document
# boundaries. Read lambda_cv as a lower bound on the prediction-optimal lambda.


def heldout_pl_curve(design_tr: BinaryDesign, X_te, lam_grid: np.ndarray,
                     alpha: float, nodes: np.ndarray, n_jobs: int = 1,
                     tol: float = 1e-7, dfmax: int = 3000) -> np.ndarray:
    """Mean held-out negative log-likelihood per (node, lambda). Lower is better.

    `fit_node_path` returns coefficients on the RAW {0,1} indicator (it
    multiplies by design.v on the way out), so held-out eta is just
    `a + X_te @ beta` with no rescaling — and beta[i] is 0 by construction, so
    a node never predicts itself.

    The (T_te x n_lam) score matrix is built as ONE sparse-sparse product per
    node rather than a matvec per lambda. The product only touches columns with
    a nonzero coefficient (~1,500 (lambda, column) pairs per node against
    15,709 columns), which is the difference between minutes and days.
    """
    from joblib import Parallel, delayed

    Xte = sparse.csc_matrix(X_te)
    T_te = Xte.shape[0]
    lam_grid = np.asarray(lam_grid, float)
    tilt = row_lambda(design_tr.p, 1.0, alpha)
    order = np.argsort(lam_grid)[::-1]

    def one(i: int) -> np.ndarray:
        grid_i = np.sort(lam_grid * tilt[i])[::-1]
        r = fit_node_path(design_tr, int(i), lambdas=grid_i, tol=tol,
                          dfmax=dfmax, early_stop=None)
        out = np.full(len(lam_grid), np.nan)
        if not r.get("ok", False):
            return out
        n = int(r["n_visited"])
        if n == 0:
            return out
        B = r["beta"].tocsr()[:n]
        a = np.asarray(r["intercept"], float)
        y = np.zeros(T_te)
        y[Xte.indices[Xte.indptr[i]:Xte.indptr[i + 1]]] = 1.0
        E = (Xte @ B.T).tocsc()
        for k in range(n):
            eta = np.full(T_te, a[k])
            lo, hi = int(E.indptr[k]), int(E.indptr[k + 1])
            eta[E.indices[lo:hi]] += E.data[lo:hi]
            out[order[k]] = -_loglik(y, eta) / T_te
        return out

    rows = ([one(int(i)) for i in nodes] if n_jobs == 1 else
            Parallel(n_jobs=n_jobs, prefer="processes", batch_size=8)(
                delayed(one)(int(i)) for i in nodes))
    return np.vstack(rows)


def choose_lambda_cv(lam_grid: np.ndarray, loss: np.ndarray) -> tuple[float, str]:
    """The lambda minimising total held-out loss, summed over nodes.

    REFUSES AN ENDPOINT MINIMUM. If the best lambda on the grid is the smallest
    or largest one, the grid does not bracket the optimum and the answer is
    "widen", not "here is your lambda".
    """
    lam = np.asarray(lam_grid, float)
    L = np.asarray(loss, float)
    o = np.argsort(lam)                      # ascending lambda
    lam, L = lam[o], L[o]
    ok = np.isfinite(L)
    if ok.sum() < 3:
        return float(lam[np.nanargmin(L)]), "too few usable grid points"
    k = int(np.nanargmin(np.where(ok, L, np.inf)))
    if k == 0:
        return float(lam[0]), ("minimum at the SMALLEST lambda on the grid — "
                               "WIDEN THE GRID DOWN; the prediction optimum is "
                               "denser than anything measured")
    if k == len(lam) - 1:
        return float(lam[-1]), ("minimum at the LARGEST lambda on the grid — "
                                "WIDEN THE GRID UP")
    # parabolic refinement in log-lambda, so lambda* is not pinned to the grid
    x = np.log(lam[k - 1:k + 2])
    y = L[k - 1:k + 2]
    denom = (y[0] - 2 * y[1] + y[2])
    shift = 0.0 if abs(denom) < 1e-18 else 0.5 * (y[0] - y[2]) / denom
    shift = float(np.clip(shift, -1.0, 1.0))
    return float(np.exp(x[1] + shift * (x[2] - x[1]))), "interpolated (parabolic)"


def bootstrap_lambda_se(lam_grid: np.ndarray, sup_null: np.ndarray,
                        fp_target: float, n_boot: int = 400,
                        seed: int = 0) -> dict:
    """How much does lambda* move if we had drawn different calibration nodes?

    *** THE NODE COUNT WAS SIZED FOR THE WRONG TARGET. *** n_cal_nodes=1000 was
    inherited from the MB route, where the quantity being estimated was q ~ 97
    partners per node. The permutation null targets q_null ~ 1. The standard
    error of a mean scales as

        rel_sd(q_bar)  ~  sqrt( dispersion / (q_bar * n) )

    so at the SAME node count, estimating a mean of 1 is ~10x noisier than
    estimating a mean of 97. Measured on the stored L3/L9/L19 calibrations, node
    support is heavily overdispersed (var/mean = 20-45, against 1.0 for
    Poisson), because the degree distribution is heavy-tailed — a handful of
    hub nodes carry most of the support and whether they land in the sample
    moves the mean.

    Measured consequence, bootstrapping those files at the q~97 target:

        n      lam* rel sd      implied degree error
        500      1.7 - 2.2%          2.2 - 3.4%
        1000     1.1 - 1.6%          1.4 - 2.5%
        2000     0.8 - 1.1%          1.1 - 1.7%

    At a q_null target of 1.0 the same formula gives 4.5-7.1% on q_bar at
    n=1000, i.e. ~4x worse. So this is REPORTED rather than assumed: it is a
    resample of the node sample we actually drew, not a rule of thumb.

    Returns {se_rel, lo, hi, n_nodes, n_ok} — percentiles are 5/95.
    """
    rng = np.random.default_rng(seed)
    N = sup_null.shape[0]
    out = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, N, size=N)          # bootstrap, same size
        lam_b, why_b = choose_lambda(lam_grid, _q(sup_null[idx]), fp_target)
        if why_b.startswith("interpolated"):
            out.append(lam_b)
    out = np.asarray(out, float)
    if len(out) < max(20, n_boot // 10):
        return dict(se_rel=float("nan"), lo=float("nan"), hi=float("nan"),
                    n_nodes=N, n_ok=len(out))
    return dict(se_rel=float(out.std() / out.mean()),
                lo=float(np.percentile(out, 5)),
                hi=float(np.percentile(out, 95)), n_nodes=N, n_ok=len(out))


def plan_workers(nnz: int, P: int, T: int, n_jobs: int, budget_gb: float,
                 matvec: bool = True) -> tuple[int, str]:
    """How many workers fit in the memory budget? Cap n_jobs and SAY SO.

    *** THE 2026-09-14 OOM. *** Stage 1 was moved to the full 2M tokens (the
    right call — a lambda calibrated at T/4 lands at the wrong density) but
    --mem was left at the 96G an earlier pipeline used when calibration ran at
    T/4. At T/4 the layer is 38M nnz and a design is 0.43 GiB; at 2M it is
    152M nnz and 1.70 GiB. joblib ships the design to each worker, so 32
    workers went from ~15 GiB to ~60 GiB and the job was OOM-killed before the
    first lambda.

    Memory here is dominated by the DESIGN, which scales with nnz, not by the
    node count — `--n_cal_nodes 2000` costs time, not memory.

        per worker  = indices (4B/nnz) + the float64 ones array (8B/nnz)
                      + ~12 dense (T,) float64 scratch arrays
        parent      = the loaded layer + the permuted copy + both designs

    Returns (n_jobs, a human-readable accounting) and never returns 0.
    """
    design = nnz * 4 + (nnz * 8 if matvec else 0) + P * 8 * 4
    scratch = 12 * T * 8

    # *** THE OVERHEAD FACTOR IS EMPIRICAL, AND THE NAIVE SUM IS NOT ENOUGH. ***
    # design + scratch comes to 1.88 GiB/worker at L19/2M, which predicts that
    # 32 workers fit in 96 GiB. They do not — that is exactly the run that was
    # OOM-killed. So the model is anchored to that observation rather than to
    # the arithmetic: the job died with 32 workers at 96 GiB and ~6.8 GiB of
    # parent, so the true per-worker cost is at least (96 - 6.8 - 5.1)/32 =
    # 2.6 GiB. What the sum misses is the interpreter and numpy footprint of
    # each spawned process (loky SPAWNS, so nothing is shared with the parent),
    # joblib's memmap staging in /dev/shm (RAM-backed, and it counts against
    # the cgroup), and the serialized task buffers in flight.
    #
    # 1.5x + a 6 GiB parent reserve reproduces the observed failure (it allows
    # 29 workers at 96 GiB, and the run died at 32) without being so
    # conservative that a healthy node is left idle. If a job still OOMs with
    # this in place, RAISE THE FACTOR rather than assuming the sum was right.
    OVERHEAD = 1.5
    RESERVE = 6 * 2 ** 30

    # *** THE 2026-09-19 OOM: THE TERM THIS MODEL WAS MISSING. ***
    # A run (9b L19, -c 32, --mem=192G, five lambdas) reached 144.5 GiB
    # at the end of chunk 1 and was OOM-killed. The model above predicted it
    # would fit, because every term in it scales with the DESIGN -- which joblib
    # memmaps read-only and therefore SHARES between workers -- and none of them
    # scales with the CANDIDATE SET, which does not.
    #
    # Inside fit_node_path each worker builds two per-column caches:
    #
    #   rows_cache[j] = design.rows(j).astype(np.intp)   int64, |S_j| entries
    #   wcache[c]     = w[rows_of(cand[c])]              float64, |S_j| entries
    #
    # Both are keyed by COLUMN, so when the candidate set is the whole feature
    # set they hold one entry per column and their total size is
    #
    #     sum_j |S_j| * 8 bytes  ==  nnz * 8   ... each, so 16 B/nnz per worker.
    #
    # And the candidate set IS the whole feature set at k=0: the strong rule is
    # |g| > 2*lam - lam_prev with lam_prev = lam_max at the first point, and
    # since lam_max >= max|g| that threshold is negative. Every coordinate
    # passes. It is harmless for TIME there (k=0 is the sparsest lambda, so the
    # active-set loop converges at once) but not for MEMORY, which is allocated
    # per candidate regardless of how quickly it converges.
    #
    # Check against the observation: 9b L19 is ~250M nnz, so 16 B/nnz = 4.0 GiB
    # per worker, times 32 workers = 128 GiB of caches on top of ~14 GiB of
    # parent and design. 142 GiB predicted against 144.5 GiB measured.
    #
    # This is also why 2b L19 survived the same shape: 151M nnz is 2.4 GiB per
    # worker, 77 GiB at 32 workers, comfortably inside 192G. The old model was
    # not right there either -- it was lucky.
    CACHES_PER_WORKER = 16 * nnz
    per_worker = int((design + scratch) * OVERHEAD) + CACHES_PER_WORKER
    parent = 2 * (nnz * 4 + nnz * 8) + 2 * design        # layer + null + designs
    budget = budget_gb * 2 ** 30
    avail = budget - parent - RESERVE
    n_fit = max(1, int(avail // per_worker)) if avail > 0 else 1
    n_use = int(max(1, min(n_jobs, n_fit)))
    gb = lambda b: b / 2 ** 30                            # noqa: E731
    msg = (f"caches {gb(CACHES_PER_WORKER):.2f} GiB/worker (16 B/nnz, "
           f"rows_cache + wcache) + "
           f"design {gb(design):.2f} + scratch {gb(scratch):.2f} GiB, x{OVERHEAD} "
           f"overhead = {gb(per_worker):.2f} GiB/worker; parent ~"
           f"{gb(parent):.2f} + {gb(RESERVE):.0f} GiB reserve; budget "
           f"{budget_gb:.0f} GiB -> {n_fit} workers fit, using {n_use} of "
           f"{n_jobs} requested")
    if n_use < n_jobs:
        msg += ("\n      *** CAPPED. Raise --mem (memory scales with nnz and "
                "n_jobs, NOT with --n_cal_nodes) or lower --n_jobs. ***")
    return n_use, msg


# ═══════════════════════════════════════════════════════════════════════════
# TOKEN-STRATIFIED NULL  (added 2026-11-06; `permute_columns` above is UNCHANGED
# and is the null the paper uses)
# ═══════════════════════════════════════════════════════════════════════════
# The reviewer's objection: ME features are token-pure, one position holds one
# token, so "3" and "4" features cannot co-fire and the negative coupling is a
# measurement consequence. `permute_columns` cannot answer it -- it treats
# tokens as exchangeable. Here a feature's firing pattern is permuted ONLY AMONG
# POSITIONS HOLDING THE SAME TOKEN (stratum = token id). That keeps each
# feature's firing rate AND its per-token firing profile exactly, and destroys
# only the within-token (i.e. contextual) dependence between features.
#
#   * token-disjoint pair  -> no stratum where both can fire -> the null has zero
#     variance and a point mass at n11 = 0. Reported as DEGENERATE, never dropped.
#   * overlapping pair     -> variance survives; a deficit of co-firing that
#     persists is exclusivity carried by context.
#
# WHAT IS TESTED. For a pair (i, j) the statistic is n11, the number of
# positions where both fire. Permuting j within strata with i fixed gives
# n11 = sum_s Hypergeom(N_s, a_s, b_s) EXACTLY, (a_s, b_s = firings of i, j in
# stratum s, N_s = positions with token s), so the lower-tail p-value is computed
# by exact (truncated) convolution -- deterministic, no Monte-Carlo noise. This
# is a PAIRWISE (marginal-within-token) test. The lasso J_ij the ME catalogue is
# built from is CONDITIONAL on the other ~15k features; refitting the full
# pseudolikelihood under `permute_columns_stratified` is possible (that function
# returns a drop-in design) but was not run: this test asks "is there a
# co-firing deficit beyond token identity", not "does J_ij survive".

def permute_columns_stratified(X, strata, seed: int = 0):
    """Permute every column of a binary matrix independently WITHIN strata.

    `strata[t]` is the stratum (token id) of row t. Column j keeps exactly its
    number of ones in every stratum, so p_j and its per-token profile are
    bit-identical to the real design. Returns CSC like `permute_columns`.
    One python-level draw per (column, occupied stratum): fine for the
    ME-feature subsets and the selftest, slow if applied to all 16k columns.
    """
    Xc = sparse.csc_matrix(X)
    T, P = Xc.shape
    strata = np.asarray(strata)
    if strata.shape != (T,):
        raise ValueError(f"strata has shape {strata.shape}, X has {T} rows")
    order = np.argsort(strata, kind="stable")
    s_sorted = strata[order]
    uniq, start, size = np.unique(s_sorted, return_index=True, return_counts=True)
    where = {int(u): (int(a), int(n)) for u, a, n in zip(uniq, start, size)}
    rng = np.random.default_rng(3_000_017 + int(seed))
    cols = []
    for j in range(P):
        rows = Xc.indices[Xc.indptr[j]:Xc.indptr[j + 1]]
        out = []
        if len(rows):
            ss, cnt = np.unique(strata[rows], return_counts=True)
            for s, k in zip(ss, cnt):
                a, n = where[int(s)]
                pick = rng.choice(n, size=int(k), replace=False)
                out.append(order[a + pick])
        cols.append(np.sort(np.concatenate(out)) if out else np.empty(0, np.int64))
    indptr = np.concatenate([[0], np.cumsum([len(c) for c in cols])])
    indices = np.concatenate(cols).astype(Xc.indices.dtype) if cols else Xc.indices
    return sparse.csc_matrix((np.ones(len(indices), Xc.dtype), indices, indptr),
                             shape=(T, P))


def stratified_pair_test(a_s, b_s, N_s, n11: int, kmax: int = 400) -> dict:
    """Exact lower-tail test of co-firing under the stratified null.

    a_s, b_s, N_s : per-stratum firings of i, of j, and positions (arrays over
    every stratum where at least one fires; strata with a_s=0 or b_s=0 or
    a_s=N_s... are accepted and handled). n11: observed co-firings.
    Pass a single stratum (N_s=[T]) for the GLOBAL null -- this reproduces what
    `permute_columns` implies for the pair, so the two nulls are compared on one
    statistic.

    Returns dict: E (null mean), var, n_inf (strata with variance), mass_i/j
    (share of each feature's firings sitting in strata with variance), p0
    (P[n11_null = 0] -- the smallest p ANY outcome could earn at the 0/min end;
    if p0 > alpha the pair is UNDERPOWERED: perfect exclusivity cannot reject),
    p (P[n11_null <= n11]), cls in {"degenerate", "underpowered", "testable"}.
    `p` is NaN for degenerate pairs. For n11 > kmax the normal approximation
    is used and `approx` is True (never the case for genuine ME pairs).
    """
    from scipy.stats import hypergeom, norm
    a = np.asarray(a_s, np.int64); b = np.asarray(b_s, np.int64)
    N = np.asarray(N_s, np.int64)
    if not (len(a) == len(b) == len(N)):
        raise ValueError("a_s, b_s, N_s must have equal length")
    if np.any(a > N) or np.any(b > N) or np.any(a < 0) or np.any(b < 0):
        raise ValueError("per-stratum counts exceed stratum size")
    E = float(np.sum(a.astype(float) * b / np.maximum(N, 1)))
    # variance-bearing strata: both features fire, neither fires everywhere
    inf = (a > 0) & (b > 0) & (a < N) & (b < N)
    Ni, ai, bi = N[inf], a[inf], b[inf]
    Nf, af, bf = (x.astype(float) for x in (Ni, ai, bi))   # float: int64 overflows at N~2e6
    var = float(np.sum(af * bf * (Nf - af) * (Nf - bf) / (Nf ** 2 * np.maximum(Nf - 1, 1))))
    out = dict(E=E, var=var, n_inf=int(inf.sum()), n_strata=int(len(a)),
               n_degenerate_strata=int(len(a) - inf.sum()),
               mass_i=float(a[inf].sum() / max(a.sum(), 1)),
               mass_j=float(b[inf].sum() / max(b.sum(), 1)),
               n11=int(n11), approx=False)
    if not inf.any():
        out.update(p0=1.0, p=float("nan"), cls="degenerate")
        return out
    K = int(min(n11, kmax))
    conv = np.zeros(K + 1); conv[0] = 1.0
    # strata where a_s=N_s or b_s=N_s are deterministic: n11_s = other count
    det = (a > 0) & (b > 0) & ~inf
    shift = int(np.sum(np.where(a[det] == N[det], b[det], a[det])))
    for n_, a_, b_ in zip(Ni, ai, bi):
        k = np.arange(0, min(a_, b_, K) + 1)
        pmf = hypergeom.pmf(k, n_, a_, b_)
        conv = np.convolve(conv, pmf)[:K + 1]
    p0 = float(conv[0]) if shift == 0 else 0.0
    out["E"] = E; out["p0"] = p0
    if n11 > kmax:
        out["approx"] = True
        out["p"] = float(norm.cdf((n11 + 0.5 - E) / np.sqrt(var)))
    else:
        kk = n11 - shift
        out["p"] = float(conv[:kk + 1].sum()) if kk >= 0 else 0.0
    out["cls"] = "underpowered" if p0 > 0.05 else "testable"
    return out


def pair_test_from_positions(pos_i, pos_j, tok, stratum_size, kmax: int = 400,
                             stratified: bool = True) -> dict:
    """`stratified_pair_test` from sorted firing-position arrays.

    tok[t] is the token id at position t; stratum_size[token] its corpus count.
    stratified=False uses one stratum (the `permute_columns` null).
    """
    pos_i = np.asarray(pos_i); pos_j = np.asarray(pos_j)
    n11 = int(len(np.intersect1d(pos_i, pos_j, assume_unique=True)))
    if not stratified:
        T = int(np.sum(stratum_size))
        return stratified_pair_test([len(pos_i)], [len(pos_j)], [T], n11, kmax)
    ti, ci = np.unique(tok[pos_i], return_counts=True)
    tj, cj = np.unique(tok[pos_j], return_counts=True)
    allt = np.union1d(ti, tj)
    a = np.zeros(len(allt), np.int64); b = np.zeros(len(allt), np.int64)
    a[np.searchsorted(allt, ti)] = ci
    b[np.searchsorted(allt, tj)] = cj
    return stratified_pair_test(a, b, np.asarray(stratum_size)[allt], n11, kmax)


# ── burstiness-preserving version: cyclic shift WITHIN token strata ─────────
# The hypergeometric null above treats same-token positions as exchangeable. Real
# features fire in bursts (a topic, a document), so two independent bursty features
# are over-dispersed in n11 and the exchangeable null rejects too often. Here j's
# firing pattern is rolled by an independent random offset inside each token
# stratum by a corpus-time offset shared across strata (strata ordered by corpus
# position). Rows adjacent in the stream stay
# adjacent, so j's within-stratum clustering survives; only its alignment to i is
# broken. This is the "cyclic-shift null" the module docstring called the stricter
# test. Caveats: strata with very few occurrences admit few distinct shifts, and
# the null is Monte-Carlo (p >= 1/(B+1)).

class StratumIndex:
    """Corpus positions sorted by token (stable), so a stratum is a contiguous
    block ordered by position. g[t] = index of position t in that order."""

    def __init__(self, tok):
        tok = np.asarray(tok)
        self.tok = tok
        self.order = np.argsort(tok, kind="stable")
        self.g = np.empty(len(tok), np.int64)
        self.g[self.order] = np.arange(len(tok))
        self.size = np.bincount(tok, minlength=int(tok.max()) + 1).astype(np.int64)
        self.start = np.concatenate([[0], np.cumsum(self.size)[:-1]])
        self.keys = tok[self.order].astype(np.int64) * len(tok) + self.order
        self._mark = np.zeros(len(tok), bool)


def shift_pair_test(pos_i, pos_j, sx: "StratumIndex", B: int = 400, seed: int = 0,
                    chunk_elems: int = 4_000_000) -> dict:
    """Lower-tail p for co-firing of (i, j) under within-token cyclic shifts of j.

    Returns dict(n11, E (mean of the shifted null), p, cls). cls is "degenerate"
    when no token hosts both features (no null variance), else "testable".
    p = (1 + #{null n11 <= observed}) / (B + 1).
    """
    pos_i = np.asarray(pos_i); pos_j = np.asarray(pos_j)
    n11 = int(len(np.intersect1d(pos_i, pos_j, assume_unique=True)))
    ti = np.unique(sx.tok[pos_i])
    keep = np.isin(sx.tok[pos_j], ti)
    pj = pos_j[keep]
    if len(pj) == 0 or len(pos_i) == 0:
        return dict(n11=n11, E=0.0, p=float("nan"), cls="degenerate")
    rng = np.random.default_rng(5_000_011 + int(seed))
    mark = sx._mark; mark[sx.g[pos_i]] = True
    try:
        s = sx.tok[pj]; T = len(sx.tok)
        end = sx.start[s] + sx.size[s]; st = sx.start[s]
        counts = np.empty(B)
        step = max(1, chunk_elems // max(len(pj), 1))
        for a in range(0, B, step):
            b = min(B, a + step)
            # ONE corpus-time offset per replicate. Each firing of j at time t (token s)
            # is moved to the token-s position nearest after time (t + delta) mod T and
            # compared with i there. Time alignment is exact to the gap between
            # same-token positions, so a document's burst stays coupled across token
            # strata. Rank-based cyclic shifts within a stratum (tried first, both with
            # independent and with proportionally-mapped offsets) drift off the time axis
            # by ~sqrt(N_s) ranks, understate the null variance, and rejected
            # bursty-independent pairs 20-30% of the time. delta=0 is the identity, so
            # the observed n11 is one member of the null family.
            delta = rng.integers(0, T, size=(b - a, 1))
            tau = (pj[None, :] + delta) % T
            gn = np.searchsorted(sx.keys, s[None, :] * T + tau)
            gn = np.where(gn >= end[None, :], st[None, :], gn)
            counts[a:b] = mark[gn].sum(1)
    finally:
        mark[sx.g[pos_i]] = False
    return dict(n11=n11, E=float(counts.mean()), p=float((1 + (counts <= n11).sum()) / (B + 1)),
                cls="testable")


def _selftest() -> None:
    """Planted-effect checks. The two failure classes this is built to catch:
    (1) a null that cannot tell token-driven from contextual exclusivity;
    (2) a p-value estimator that is unstable or miscalibrated on an identical
        planted effect (the lab once shipped p=0.022 on two bootstrap samples of
        one effect). Hence: exactness vs brute-force permutation, uniformity
        under a true null, and replicate agreement under a planted effect."""
    from scipy.stats import kstest
    rng = np.random.default_rng(7)

    def tokens(T, V=40):
        return rng.integers(0, V, size=T)

    def sizes(tok, V=40):
        return np.bincount(tok, minlength=V)

    def run(pi, pj, tok, strat=True):
        sz = sizes(tok)
        return pair_test_from_positions(np.flatnonzero(pi), np.flatnonzero(pj),
                                        tok, sz, stratified=strat)

    # -- 0. permute_columns_stratified keeps margins per stratum, moves rows --
    T = 4000; tok = tokens(T)
    X = sparse.csc_matrix((rng.random((T, 6)) < 0.05).astype(np.float32))
    Xp = permute_columns_stratified(X, tok, seed=1)
    for j in range(6):
        r0 = X.indices[X.indptr[j]:X.indptr[j+1]]; r1 = Xp.indices[Xp.indptr[j]:Xp.indptr[j+1]]
        assert np.array_equal(np.bincount(tok[r0], minlength=40), np.bincount(tok[r1], minlength=40))
    assert (Xp != X).nnz > 0, "permutation did not move anything"

    # -- 1. exactness: exact p == brute-force stratified permutation ----------
    T = 6000; tok = tokens(T, 12)
    pi = rng.random(T) < 0.08
    pj = (rng.random(T) < 0.10) & ~(pi & (rng.random(T) < 0.2))   # mild exclusion
    res = pair_test_from_positions(np.flatnonzero(pi), np.flatnonzero(pj), tok,
                                   np.bincount(tok, minlength=12))
    n11 = int((pi & pj).sum())
    Xm = sparse.csc_matrix(np.stack([pi, pj], 1).astype(np.float32))
    B = 3000; cnt = np.empty(B)
    for b in range(B):
        Xq = permute_columns_stratified(Xm, tok, seed=b)
        cnt[b] = len(np.intersect1d(Xq.indices[Xq.indptr[0]:Xq.indptr[1]],
                                    Xq.indices[Xq.indptr[1]:Xq.indptr[2]]))
    p_mc = (cnt <= n11).mean(); se = np.sqrt(max(p_mc * (1 - p_mc), 1e-4) / B)
    assert abs(cnt.mean() - res["E"]) < 4 * np.sqrt(res["var"] / B) + 1e-9, (cnt.mean(), res["E"])
    assert abs(cnt.var() / res["var"] - 1) < 0.15, (cnt.var(), res["var"])
    assert abs(p_mc - res["p"]) < 4 * se + 1e-3, (p_mc, res["p"])
    print(f"[1] exact vs brute-force permutation: E {res['E']:.2f}/{cnt.mean():.2f}  "
          f"p {res['p']:.4f}/{p_mc:.4f}  OK")

    # -- 2. TRUE NULL (independent features, overlapping support): p ~ U(0,1) -
    ps = []
    for _ in range(600):
        T = 8000; tok = tokens(T, 10)
        pi = rng.random(T) < 0.03 * (1 + (tok < 3)); pj = rng.random(T) < 0.03 * (1 + (tok > 6))
        ps.append(run(pi, pj, tok)["p"])
    ps = np.array(ps); ps = ps[~np.isnan(ps)]
    # discrete lower-tail p is conservative; require not anti-conservative
    rej = (ps < 0.05).mean(); assert rej < 0.07, f"stratified null anti-conservative: {rej:.3f}"
    print(f"[2] true-null rejection rate at 0.05: {rej:.3f} (n={len(ps)})  OK")

    # -- 3. PLANTED TOKEN-DRIVEN: disjoint token support, perfectly exclusive --
    T = 60000; tok = tokens(T)
    A = tok < 8; Bset = (tok >= 20) & (tok < 28)
    pi = A & (rng.random(T) < 0.5); pj = Bset & (rng.random(T) < 0.5)
    g = run(pi, pj, tok, strat=False); s = run(pi, pj, tok)
    assert g["p"] < 1e-6, "global null should call token-disjoint features exclusive"
    assert s["cls"] == "degenerate" and s["n_inf"] == 0, s
    print(f"[3] token-driven: global p={g['p']:.1e} (calls it ME), stratified -> {s['cls']}  OK")
    # leaky version: j also fires (independently) on i's tokens at low rate. Still
    # no contextual exclusivity -> stratified must NOT reject, in replicates.
    rej = 0; R = 100
    for _ in range(R):
        tok = tokens(T)
        pi = (tok < 8) & (rng.random(T) < 0.5)
        pj = ((tok >= 20) & (tok < 28) & (rng.random(T) < 0.5)) | ((tok < 8) & (rng.random(T) < 0.1))
        r = run(pi, pj, tok); rej += (r["cls"] == "testable" and r["p"] < 0.05)
        gg = run(pi, pj, tok, strat=False)
    assert rej / R < 0.10, f"stratified null rejects token-driven coupling: {rej/R}"
    assert gg["p"] < 1e-3, "global null should still be fooled by the leaky token-driven pair"
    print(f"[3b] leaky token-driven: stratified rejection {rej/R:.2f}, global p={gg['p']:.1e}  OK")

    # -- 4. PLANTED CONTEXTUAL: same tokens, exclusion carried by context -----
    # all positions can host both features; j is suppressed 90% of the time when i fires
    ps_s, ps_g = [], []
    for _ in range(40):
        T = 60000; tok = tokens(T)
        pi = rng.random(T) < 0.08
        pj = (rng.random(T) < 0.08) & ~(pi & (rng.random(T) < 0.9))
        ps_s.append(run(pi, pj, tok)["p"]); ps_g.append(run(pi, pj, tok, strat=False)["p"])
    ps_s, ps_g = np.array(ps_s), np.array(ps_g)
    assert (ps_s < 1e-3).mean() >= 0.95, f"stratified null lost a contextual effect: {ps_s}"
    # replicate agreement on an IDENTICAL planted effect: the exact test's log10 p
    # must be of the same order across replicates (not 0.022 vs 1e-6)
    # (moderate effect, so p is not pinned at 1e-100: all replicates must reject, and
    # the spread of log10 p must be what sampling noise allows, not 0.022 vs 1e-6)
    lp = []
    for _ in range(40):
        T = 60000; tok = tokens(T)
        pi = rng.random(T) < 0.03
        pj = (rng.random(T) < 0.03) & ~(pi & (rng.random(T) < 0.7))
        lp.append(np.log10(max(run(pi, pj, tok)["p"], 1e-300)))
    lp = np.array(lp)
    # log p is exponentially sensitive to z: ~9 decades of spread is Poisson noise at z=5..7
    assert lp.max() < -4 and (lp.max() - lp.min()) < 12, lp
    print(f"[4] contextual: stratified power {(ps_s<1e-3).mean():.2f}; moderate effect "
          f"log10p in [{lp.min():.1f},{lp.max():.1f}] over 40 replicates  OK")

    # -- 5. MIXED: token-driven edge AND contextual edge in one dataset -------
    T = 80000; tok = tokens(T)
    i1 = (tok < 8) & (rng.random(T) < .5); j1 = (tok >= 20) & (tok < 28) & (rng.random(T) < .5)
    i2 = rng.random(T) < .08; j2 = (rng.random(T) < .08) & ~(i2 & (rng.random(T) < .9))
    assert run(i1, j1, tok)["cls"] == "degenerate"
    r2 = run(i2, j2, tok); assert r2["cls"] == "testable" and r2["p"] < 1e-6, r2
    print("[5] mixed dataset: token edge degenerate, contextual edge survives  OK")

    # -- 6. UNDERPOWERED is distinguished from 'fails': tiny overlap sliver ----
    T = 40000; tok = tokens(T)
    pi = (tok < 8) & (rng.random(T) < .5)
    pj = ((tok >= 20) & (tok < 28) & (rng.random(T) < .5))
    pi = pi | ((tok == 39) & (rng.random(T) < .05)); pj = pj | ((tok == 39) & (rng.random(T) < .05))
    r = run(pi & ~(pi & pj & (tok == 39)), pj, tok)
    assert r["cls"] in ("underpowered", "testable") and r["E"] < 20
    print(f"[6] sliver overlap: E={r['E']:.1f}, class={r['cls']}  OK")

    # -- 7. BURSTY BUT INDEPENDENT: exchangeable null falsely rejects, shift null must not --
    # documents of 100 tokens; each feature is "on" in a random 25% of documents (independently
    # across features), firing at 0.4 per token when on. No dependence between i and j at all.
    def bursty(T=40000, V=6, doc=100, on=0.25, rate=0.4, excl=0.0):
        tok = rng.integers(0, V, T); nd = T // doc
        di = np.repeat(rng.random(nd) < on, doc); dj = np.repeat(rng.random(nd) < on, doc)
        pi = di & (rng.random(T) < rate)
        pj = dj & (rng.random(T) < rate) & ~(pi & (rng.random(T) < excl))
        return tok, pi, pj
    R = 300; rh = rs = 0; ns = 0
    for r_ in range(R):
        tok, pi, pj = bursty(); sx = StratumIndex(tok)
        h = pair_test_from_positions(np.flatnonzero(pi), np.flatnonzero(pj), tok, np.bincount(tok))
        sh = shift_pair_test(np.flatnonzero(pi), np.flatnonzero(pj), sx, B=200, seed=r_)
        if h["cls"] == "testable": rh += h["p"] < 0.05
        if sh["cls"] == "testable": rs += sh["p"] < 0.05; ns += 1
    rh /= R; rs /= max(ns, 1)
    assert rh > 0.10, f"setup too weak: exchangeable null rejects only {rh:.2f} on bursty-independent data"
    assert rs < 0.11, f"shift null rejects bursty-independent pair at {rs:.2f}"  # measured 0.07-0.10 at nominal 0.05 (slightly liberal for small strata)
    print(f"[7] bursty-independent: exchangeable null rejects {rh:.2f}, shift null {rs:.2f}  OK")
    # genuine within-document exclusivity (j suppressed 90% when i fires) must survive the shift null
    ok = 0
    for r_ in range(30):
        tok, pi, pj = bursty(T=80000, on=0.5, excl=0.9); sx = StratumIndex(tok)
        ok += shift_pair_test(np.flatnonzero(pi), np.flatnonzero(pj), sx, B=300, seed=r_)["p"] < 0.01
    assert ok >= 27, f"shift null lost genuine bursty exclusivity ({ok}/30)"
    print(f"[7b] bursty + genuine exclusivity: shift null rejects {ok}/30  OK")
    # token-disjoint is still degenerate under the shift null
    tok = rng.integers(0, 40, 30000); sx = StratumIndex(tok)
    pi = (tok < 8) & (rng.random(30000) < .5); pj = (tok >= 20) & (tok < 28) & (rng.random(30000) < .5)
    assert shift_pair_test(np.flatnonzero(pi), np.flatnonzero(pj), sx)["cls"] == "degenerate"
    print("[7c] token-disjoint -> degenerate under shift null  OK")
    print("calibration token-stratified selftest: ALL PASSED")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print("usage: python calibration.py --selftest   (token-stratified null)")
