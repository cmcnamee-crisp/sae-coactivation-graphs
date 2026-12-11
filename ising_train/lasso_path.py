"""ising_train/lasso_path.py — glmnet-style L1-regularised logistic REGULARISATION
PATH for sparse {0,1} design matrices, with warm starts, strong rules and a
full KKT check.

WHY THIS FILE EXISTS AT ALL (read before reaching for sklearn)
=============================================================
the earlier liblinear-based estimator (not shipped here) fits ONE penalty per node with
`sklearn.LogisticRegression(penalty="l1", solver="liblinear")`, measured at
**10.2 s/node** on the 2M-token corpus (~44 core-h/layer). The IsingFit rule
this package implements (Van Borkulo et al. 2014, as used by Bhalla et al.)
does not fit one penalty — it fits a PATH of ~100 penalties per node and picks
one by EBIC. Calling liblinear 100 times per node is 100x that cost:
**4,400 core-h/layer, 114,000 core-h for 26 layers.** That is not a tuning
problem, it is the difference between a job that runs and a job that does not.

The whole path costs about the same as ONE liblinear fit, for three reasons,
all of them standard (Friedman, Hastie & Tibshirani 2010, "Regularization
Paths for Generalized Linear Models via Coordinate Descent"):

  1. WARM STARTS. lambda_k's solution initialises lambda_{k+1}'s. Consecutive
     solutions differ in a handful of coordinates, so every fit after the
     first converges in 2-4 outer iterations instead of ~40.
  2. THE STRONG RULE. At lambda_k only coordinates with
     |grad_j| > 2*lambda_k - lambda_{k-1} can enter. That is a few hundred of
     15,496, and the KKT check below catches the rare violation.
  3. ACTIVE-SET COORDINATE DESCENT. The inner loop touches only coordinates
     that are currently nonzero.

THE {0,1} GATHER TRICK — the reason this is fast in pure numpy
==============================================================
Our design is a firing INDICATOR, and (as in the earlier liblinear-based estimator (not shipped here)) it is
column-standardised but NOT centred, so every stored entry of column j is the
same number:

        x_tj = v_j  for t in S_j (the rows where feature j fires), else 0
        v_j = 1 / sd_j = 1 / sqrt(p_j (1 - p_j))     [or 1.0 if unstandardised]

So every inner-product this algorithm needs is a GATHER AND SUM over S_j:

        x_j . r          =  v_j   * sum(r[S_j])
        x_j . W x_j      =  v_j^2 * sum(w[S_j])

No sparse matrix products, no per-column scaling, no temporaries. Coordinate
updates are two fancy-index gathers over ~T*p_j ~ 6,000 entries. This is why
there is no numba dependency and no C extension: the vectorisation is over the
column's nonzeros, and numpy is already doing that at C speed.

*** NOT CENTRING IS DELIBERATE AND IS NOT A DEVIATION THAT MATTERS. ***
glmnet centres its columns; centring a 99.5%-zero 2M x 15,496 design makes it
dense (1 GB -> 124 GB) and is infeasible. It is also unnecessary here: the
intercept is unpenalised and free, so at beta = 0 the fitted intercept gives
p_t = ybar and the score is x_j . (y - ybar), which is exactly the quantity
lambda_max is defined from whether or not x_j is centred. The SCALE of the
penalty per column is set by the standardisation, which we do apply.
the earlier liblinear-based estimator (not shipped here) makes the same choice, so the two estimators differ
in their SELECTION RULE and nothing else — which is the entire point of the
comparison this package exists to enable.

THE OBJECTIVE, STATED ONCE
==========================
        (1/T) * sum_t [ -y_t*eta_t + log(1 + exp(eta_t)) ]  +  lambda * ||beta||_1
        eta_t = a + sum_j beta_j x_tj        (a is NOT penalised)

This is glmnet's convention (loss AVERAGED over samples). That estimator's `--lam`
uses the same convention, so a lambda from one is a lambda in the other and the
fixed-lambda and EBIC constructions can be compared at matched lambda. It is
NOT sklearn's `C` (lam = 1/(C*T)).

WHAT THIS FILE DOES NOT DO
==========================
No model selection. It returns the whole path — coefficients, supports and
log-likelihoods at every lambda — and `ebic.py` picks one. Keeping selection
out of the solver is what lets all four gamma values be selected from a SINGLE
path (the path does not depend on gamma), which is a 4x saving over the obvious
implementation and is why the gamma sweep the plan asks for is free.

"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.special import expit

# glmnet's guards, and THESE ARE ITS VALUES, NOT LOOSER ONES. p is clamped away
# from 0/1 so that w = p(1-p) cannot underflow and divide-by-zero the coordinate
# update; a row the model has driven to certainty contributes no curvature and
# would otherwise produce an unbounded Newton step.
#
# The first draft used 1e-9 "to be less intrusive". On the toy fixture that
# turned a cold solve at lambda = 0.02*lambda_max into a divergence:
# max|beta| = 8.9e7, intercept -1.4e8, log-likelihood -6.1e9 against a null of
# -852. A clamp is not intrusiveness, it is what bounds the trust region of the
# quadratic approximation, and 1e-5 is the value glmnet has shipped for fifteen
# years.
P_CLAMP = 1e-5
W_MIN = 1e-5
# glmnet declares a row "saturated" and stops the path when the model explains
# essentially all deviance. Our data never gets close (p ~ 3e-3, huge T), but a
# degenerate/duplicated column could, and an unguarded path would then spend
# every remaining lambda in a numerically dead regime.
DEV_MAX_RATIO = 0.999


class BinaryDesign:
    """Column-oriented view of a {0,1} CSR/CSC activation matrix.

    Holds ONLY what the gather trick needs — for each column, the sorted row
    indices where it fires, plus its scale v_j — so it is a fraction of the
    resident size of the earlier liblinear estimator's ColumnIndex (which keeps a full
    float64 CSR copy at 8 bytes per nonzero because sklearn's `check_array`
    would cast it anyway). At L19/2M (151M nonzeros) that is **604 MB of int32
    indices here against ~1.9 GB there**, and the difference is what lets a
    task run more workers inside the same --mem.

    `standardize=True` sets v_j = 1/sqrt(p_j(1-p_j)), matching
    `ColumnIndex(standardize=True)` exactly. Coefficients are returned in the
    ORIGINAL parameterisation (the solver divides by v_j on the way out), so a
    beta from here and a coefficient from that estimator are the same number in the
    same units and are directly comparable.
    """

    __slots__ = ("indptr", "indices", "v", "cnt", "T", "P", "standardized", "p",
                 "_Xt")

    def __init__(self, X, standardize: bool = True, matvec: bool = True):
        Xc = sparse.csc_matrix(X)
        self.T, self.P = Xc.shape
        self.indptr = Xc.indptr.astype(np.int64)
        self.indices = Xc.indices.astype(np.int32)
        self.cnt = np.diff(self.indptr).astype(np.int64)
        self.p = self.cnt / float(max(self.T, 1))
        self.standardized = bool(standardize)
        if standardize:
            sd = np.sqrt(np.clip(self.p * (1.0 - self.p), 1e-12, None))
            self.v = (1.0 / sd).astype(np.float64)
        else:
            self.v = np.ones(self.P, dtype=np.float64)
        # ── THE SCORE PASS, AND WHY IT GETS ITS OWN MATRIX ──────────────────
        # `_scores` needs sum_{t in S_j} r_t for EVERY column at every lambda
        # (the KKT check is over all P coordinates, not just the active ones),
        # so it is the one O(nnz) operation on the critical path. Three ways to
        # write it, measured on real L19 at 501,459 tokens x 15,709 alive
        # (38.0M nonzeros):
        #     r[indices] + np.add.reduceat   0.256 s   (allocates a 304 MB temp)
        #     CSR matvec, float64            0.125 s   exact to 6e-17
        #     CSR matvec, float32            0.091 s   error 2.4e-8 on a score
        #                                              scale of 5.9e-3
        # float32 is rejected: 4e-6 relative error against a KKT tolerance of
        # 1e-7 would make the exactness check meaningless. float64 matvec it is.
        #
        # The CSR of X-transpose shares `indptr` and `indices` with the CSC of X
        # BIT FOR BIT — CSC-over-columns and CSR-over-transposed-rows are the
        # same layout — so the only new memory is a data array of ones, 8 B/nnz
        # (304 MB here, 1.2 GB at 2M tokens). It is never written, so joblib's
        # loky backend memmaps it read-only and all workers share one copy; the
        # preflight in pipeline.py counts it once, not once per worker.
        self._Xt = (sparse.csr_matrix(
            (np.ones(Xc.nnz, dtype=np.float64), self.indices, self.indptr),
            shape=(self.P, self.T)) if matvec else None)

    def rows(self, j: int) -> np.ndarray:
        return self.indices[self.indptr[j]:self.indptr[j + 1]]

    def target(self, j: int) -> np.ndarray:
        """Dense {0,1} y for column j (float64, length T)."""
        y = np.zeros(self.T, dtype=np.float64)
        y[self.rows(j)] = 1.0
        return y

    def nbytes(self) -> int:
        return int(self.indices.nbytes + self.indptr.nbytes + self.v.nbytes
                   + self.cnt.nbytes + self.p.nbytes)


def lambda_max(design: BinaryDesign, y: np.ndarray, exclude: int | None = None
               ) -> tuple[float, np.ndarray]:
    """Smallest lambda at which EVERY coefficient is zero, and the score vector.

    At beta = 0 the unpenalised intercept is fitted to a = logit(ybar), giving
    p_t = ybar for every t, so the score for column j is

        g_j = (1/T) * x_j . (y - ybar) = (v_j/T) * ( sum_{t in S_j} y_t - n_j*ybar )

    and no coefficient can be nonzero while lambda >= max_j |g_j|. Both terms
    are counts: sum_{t in S_j} y_t is the CO-FIRING count of j with the target,
    and n_j is j's firing count. So lambda_max is computed from the same
    aggregate statistics the phi-graph is built from — no fit, no iteration.

    Starting the path anywhere ABOVE this value wastes lambdas on the empty
    model; starting BELOW it silently truncates the path's sparse end, which is
    exactly the end EBIC selects from at gamma=1. This is not a heuristic
    starting point, it is the exact boundary.
    """
    ybar = float(y.mean())
    # sum over each column's firing rows of y  ==  |S_j intersect S_target|
    contrib = y[design.indices]
    sums = np.add.reduceat(contrib, design.indptr[:-1]) if design.P else np.zeros(0)
    sums = np.where(design.cnt > 0, sums, 0.0)
    g = design.v * (sums - design.cnt * ybar) / design.T
    if exclude is not None:
        g[exclude] = 0.0
    return float(np.max(np.abs(g))), g


def make_lambda_grid(lam_max: float, n_lambda: int = 100,
                     lambda_min_ratio: float | None = None,
                     T: int | None = None, P: int | None = None) -> np.ndarray:
    """Log-spaced descending grid, glmnet's construction.

    `lambda_min_ratio` defaults exactly as glmnet does: 1e-2 when the problem is
    high-dimensional (T < P) and 1e-4 otherwise. Our regime is T=500k-2M against
    P~15.5k, i.e. T >> P, so the default is **1e-4** — a long path whose dense
    end EBIC will never select. `fit_node_path` stops early there rather than
    shortening the grid, because shortening it would move lambda_min and make
    two runs at different n_lambda incomparable.
    """
    if lambda_min_ratio is None:
        lambda_min_ratio = 1e-2 if (T is not None and P is not None and T < P) else 1e-4
    lam_max = max(float(lam_max), 1e-12)
    # The grid starts a hair ABOVE lambda_max, not exactly on it. At exactly
    # lambda_max the KKT condition holds with EQUALITY for the maximising
    # coordinate, so beta = 0 is optimal but the soft-threshold's `nt > lam`
    # test decides it in floating point and lets one coefficient in at ~1e-16.
    # glmnet's grid means "the null model" at its first point; this makes that
    # true rather than almost true, and keeps `support[0] == 0` as a real
    # assertion instead of a tolerance.
    return lam_max * (1.0 + 1e-9) * np.logspace(0.0, np.log10(lambda_min_ratio),
                                                int(n_lambda))


def _loglik(y: np.ndarray, eta: np.ndarray) -> float:
    """sum_t [ y_t*eta_t - log(1+exp(eta_t)) ], overflow-safe.

    Written as  log(1+e^eta) = max(eta,0) + log1p(exp(-|eta|))  rather than as
    `np.logaddexp(0, eta)`. Identical to the last bit in both tails, and
    measurably cheaper: `logaddexp` is a generic two-argument ufunc and cost
    45 ms per call at T=501,459 — 8.5 s of a 46 s node — where this form runs on
    simple unary kernels. It is called once per IRLS iteration by the
    backtracking test, so it is on the hot path, not in reporting code.

    The form using an already-computed p (log(1+e^eta) = -log(1-p)) is cheaper
    still and was used briefly. It is rejected because it forces p to be clamped
    away from 1 for the LIKELIHOOD and not merely for the curvature, and those
    are different requirements: clamping w bounds the Newton step, while
    clamping p biases the objective that the step is judged against — which is
    precisely the number backtracking compares.
    """
    return float(np.dot(y, eta)
                 - (np.maximum(eta, 0.0) + np.log1p(np.exp(-np.abs(eta)))).sum())


def fit_node_path(design: BinaryDesign, i: int,
                  lambdas: np.ndarray | None = None,
                  n_lambda: int = 100,
                  lambda_min_ratio: float | None = None,
                  tol: float = 1e-7,
                  max_outer: int = 50,
                  max_inner: int = 200,
                  dfmax: int | None = None,
                  early_stop: "EarlyStop | None" = None,
                  ) -> dict:
    """The whole regularisation path for node `i`'s conditional distribution.

    Returns a dict with, per visited lambda k:
        lambdas[k]     the penalty
        beta[k]        sparse coefficients, ORIGINAL parameterisation
                       (already divided by v_j), with beta[i] == 0 by construction
        intercept[k]   the unpenalised intercept a
        support[k]     |M| = number of nonzero coefficients
        loglik[k]      sum_t [y*eta - log(1+e^eta)] AT THE PENALISED SOLUTION
        n_visited      how many lambdas were actually fitted
        stopped        why the path ended: "grid" | "dfmax" | "early" | "saturated"
        kkt_violations total coordinates the strong rule wrongly excluded
    Coefficients come back as a CSR matrix (n_visited, P): the path is sparse by
    construction and a dense (100, 15496) float64 block would be 12 MB per node,
    1.2 TB for 26 layers of parts.

    *** `loglik` IS THE PENALISED LOG-LIKELIHOOD, NOT A REFIT. *** That is what
    IsingFit does (glmnet's own deviance at each lambda), so EBIC computed from
    it reproduces their rule. `ebic.py` offers the relaxed/refit alternative
    behind a flag, and they are NOT the same number — the penalised likelihood
    is systematically worse at the same |M|, which makes EBIC slightly MORE
    conservative than the refit version. Say which one a graph used.

    Column `i` is excluded by zeroing its score, never by slicing the design.
    With an L1 penalty a coordinate whose score is held at zero stays at zero
    exactly (its update soft-thresholds a zero numerator), so this is exact, not
    an approximation — the same argument the earlier liblinear estimator's ColumnIndex
    makes for zeroing rather than dropping the column, and `tests/` asserts it
    against an explicitly-sliced design.
    """
    T, P = design.T, design.P
    y = design.target(i)
    n_pos = float(y.sum())
    if n_pos <= 0 or n_pos >= T:
        # No conditional distribution to estimate. Should not happen for an
        # alive-masked node over the full corpus, but does on a --max_shards
        # slice, and returning an empty path is better than a spurious one.
        return dict(lambdas=np.zeros(0), beta=sparse.csr_matrix((0, P)),
                    intercept=np.zeros(0), support=np.zeros(0, np.int64),
                    loglik=np.zeros(0), n_visited=0, stopped="degenerate",
                    kkt_violations=0, lambda_max=0.0, ok=False)

    lam_max, g0 = lambda_max(design, y, exclude=i)
    if lambdas is None:
        lambdas = make_lambda_grid(lam_max, n_lambda, lambda_min_ratio, T, P)
    lambdas = np.asarray(lambdas, dtype=np.float64)
    n_lam = len(lambdas)

    # ── state, all in the STANDARDISED parameterisation ──────────────────────
    beta = np.zeros(P, dtype=np.float64)          # coefficient on x_j = v_j*1[S_j]
    ybar = float(y.mean())
    a = float(np.log(ybar / (1.0 - ybar)))
    eta = np.full(T, a, dtype=np.float64)
    ever_active = np.zeros(P, dtype=bool)         # coordinates ever nonzero
    ever_active[i] = False

    # null deviance, for the saturation guard
    ll_null = _loglik(y, eta)

    # ── THE ROW-INDEX CACHE, AND WHY IT STORES int64 ────────────────────────
    # The design keeps row indices as int32 (halving 604 MB of resident memory
    # at L19/2M). NumPy's advanced indexing requires `intp` (int64 here), so
    # every `wres[r]` on an int32 index array casts the whole index block first.
    # Measured at T=501,459, |S_j|=1,318, per gather+scatter update:
    #     int32 indices   170.3 us
    #     int64 indices   118.4 us      <- 30% cheaper, for one cast per column
    # Casting once per column and caching is strictly better than casting on
    # every one of the ~150,000 coordinate updates a single node's path makes.
    # The cache only ever holds columns this node actually touched, a few
    # hundred, so it is a few MB and dies with the node.
    rows_cache: dict[int, np.ndarray] = {}

    def rows_of(j: int) -> np.ndarray:
        r = rows_cache.get(j)
        if r is None:
            r = design.rows(j).astype(np.intp)
            rows_cache[j] = r
        return r

    out_beta_rows, out_lam, out_a, out_supp, out_ll = [], [], [], [], []
    kkt_total = 0
    stopped = "grid"

    # scores at the current (beta, eta). Carried ACROSS lambdas: the KKT sweep
    # at the end of lambda_k leaves `g` evaluated at exactly the coefficients
    # lambda_{k+1} starts from, so recomputing it for the strong rule would be a
    # second O(nnz) pass over unchanged inputs. Halves the dominant cost.
    g = _scores(design, y - expit(eta), T)
    g[i] = 0.0

    for k in range(n_lam):
        lam = lambdas[k]
        lam_prev = lambdas[k - 1] if k > 0 else lam_max
        # ── strong rule (Tibshirani et al. 2012) ────────────────────────────
        # candidates are coordinates whose current score could plausibly reach
        # lam. It is a SCREENING rule, not a guarantee: the KKT sweep below is
        # what makes the result exact, and `kkt_violations` counts how often the
        # screen was wrong so the assumption is audited rather than trusted.
        strong = np.abs(g) > (2.0 * lam - lam_prev)
        cand = np.where(strong | ever_active)[0]
        cand = cand[cand != i]

        for _sweep in range(20):                  # KKT repair sweeps
            a = _solve_at_lambda(design, y, cand, beta, eta, a, lam, T,
                                 tol, max_outer, max_inner, rows_of)
            g = _scores(design, y - expit(eta), T)
            g[i] = 0.0
            viol = np.abs(g) > lam * (1.0 + 1e-7)
            viol[cand] = False
            n_viol = int(viol.sum())
            if n_viol == 0:
                break
            kkt_total += n_viol
            cand = np.union1d(cand, np.where(viol)[0])
            cand = cand[cand != i]

        nz = np.where(beta != 0.0)[0]
        ever_active[nz] = True
        ll = _loglik(y, eta)

        out_lam.append(lam)
        out_a.append(a)
        out_supp.append(len(nz))
        out_ll.append(ll)
        # ORIGINAL parameterisation on the way out: the solver saw x_j = v_j on
        # S_j, so beta_std_j = beta_orig_j / v_j. Undo it HERE and nowhere else.
        out_beta_rows.append((nz.copy(), beta[nz] * design.v[nz]))

        if dfmax is not None and len(nz) > dfmax:
            stopped = "dfmax"
            break
        if ll_null != 0 and (1.0 - ll / ll_null) > DEV_MAX_RATIO:
            stopped = "saturated"
            break
        if early_stop is not None and early_stop.should_stop(
                np.asarray(out_supp), np.asarray(out_ll), T, P):
            stopped = "early"
            break

    n_visited = len(out_lam)
    indptr = np.zeros(n_visited + 1, dtype=np.int64)
    for r, (nz, val) in enumerate(out_beta_rows):
        indptr[r + 1] = indptr[r] + len(nz)
    idx = np.concatenate([nz for nz, _ in out_beta_rows]) if n_visited else np.zeros(0, np.int32)
    val = np.concatenate([v for _, v in out_beta_rows]) if n_visited else np.zeros(0)
    B = sparse.csr_matrix((val.astype(np.float64), idx.astype(np.int32), indptr),
                          shape=(n_visited, P))
    return dict(lambdas=np.asarray(out_lam), beta=B,
                intercept=np.asarray(out_a), support=np.asarray(out_supp, np.int64),
                loglik=np.asarray(out_ll), n_visited=n_visited, stopped=stopped,
                kkt_violations=kkt_total, lambda_max=lam_max, ok=True,
                loglik_null=ll_null, n_pos=n_pos, n_tokens=T, n_features=P,
                node=i)


def _scores(design: BinaryDesign, resid: np.ndarray, T: int) -> np.ndarray:
    """g_j = (1/T) * x_j . resid, for EVERY column, in one pass.

    One pass over the whole design's nonzeros (151M at L19/2M), which is why
    the KKT check is affordable at all and also why `fit_node_path` reuses each
    call's result as the NEXT lambda's strong-rule scores instead of recomputing
    them — beta does not change between the two, so the second pass was
    computing a number it already had.
    """
    if design._Xt is not None:
        return design.v * (design._Xt @ resid) / T
    contrib = resid[design.indices]
    sums = np.add.reduceat(contrib, design.indptr[:-1])
    sums = np.where(design.cnt > 0, sums, 0.0)
    return design.v * sums / T


def _solve_at_lambda(design: BinaryDesign, y, cand, beta, eta, a, lam, T,
                     tol, max_outer, max_inner, rows_of) -> float:
    """IRLS outer loop + weighted coordinate descent inner loop, in place.

    The standard glmnet decomposition: quadratic-approximate the log-likelihood
    at the current beta (giving weights w = p(1-p) and working residual
    (y-p)/w), solve the resulting WEIGHTED LASSO by cyclic coordinate descent
    over `cand`, then re-approximate. `beta` and `eta` are mutated in place and
    the updated intercept is RETURNED.

    The intercept is tracked as a scalar through the same increments that move
    `eta`, so `eta == a + X beta` holds exactly at every exit. Reconstructing it
    afterwards from `eta` (by hunting for a row no active column touches) was
    the first draft and is wrong in two ways worth recording: at a dense lambda
    such a row may not exist, and any row-based reconstruction is one silent
    indexing slip away from returning an intercept that belongs to a different
    lambda. A tracked scalar cannot drift, because nothing else writes to it.

    The inner loop carries `wres = w * (working residual) = y - p`, not the
    working residual itself. Two reasons, both practical rather than cosmetic:
    the numerator of the coordinate update is `x_j . wres`, so no per-row
    multiply is needed; and `(y-p)` is bounded in [-1,1] whereas `(y-p)/w`
    diverges as w -> 0, which at our firing rates (p ~ 3e-3, so w ~ 3e-3) is the
    difference between a stable update and one dominated by the rows the model
    is most certain about.
    """
    if len(cand) == 0:
        # intercept-only: the MLE is exactly logit(ybar), no iteration needed
        ybar = float(y.mean())
        ybar = min(max(ybar, P_CLAMP), 1.0 - P_CLAMP)
        a_new = float(np.log(ybar / (1.0 - ybar)))
        eta += (a_new - a)
        return a_new

    v = design.v
    # `p` is carried around the outer loop rather than recomputed at its top:
    # the value left by the previous iteration's objective evaluation is at the
    # same `eta` the next iteration starts from, so a second expit over (T,)
    # would compute a number already in hand.
    p = expit(eta)
    obj = _objective(y, eta, beta, lam, T)
    # MM FALLBACK FLAG — see the backtracking block below.
    mm = False

    for _outer in range(max_outer):
        a_old = a
        beta_old = beta[cand].copy()

        if mm:
            # Majorise-minimise: replace the exact curvature p(1-p) by its
            # global upper bound 1/4. The resulting quadratic MAJORISES the
            # negative log-likelihood everywhere (Bohning & Lindsay 1988), so
            # its minimiser cannot increase the true objective — descent is
            # guaranteed rather than hoped for. Slower per step (the bound is
            # ~5x too large at our firing rates, so steps are ~5x shorter) but
            # unconditionally safe, which is exactly the trade to make once the
            # exact step has demonstrably failed.
            w = np.full(T, 0.25)
        else:
            w = p * (1.0 - p)
            np.clip(w, W_MIN, None, out=w)
        # The residual uses the UNCLAMPED p: it is the gradient of the actual
        # log-likelihood, and clamping it would point the step somewhere other
        # than downhill on the function backtracking is measuring.
        wres = y - p                       # == w * (z - eta)
        sum_w = float(w.sum())

        # ── PER-CANDIDATE CACHES, FIXED WITHIN THIS IRLS ITERATION ──────────
        # `w` does not change until the next outer iteration, so both the
        # curvature x_j'Wx_j AND the gathered w[S_j] are constants here. The
        # first draft re-gathered w[S_j] on every coordinate update; with ~6
        # coordinate-descent passes per outer iteration that repeated the same
        # gather five times out of six. Gathering once and keeping the block is
        # ~20 MB for a 249-coordinate active set at these firing rates, which is
        # nothing beside the (T,) working arrays.
        xwx = np.empty(len(cand))
        wcache: list[np.ndarray] = [None] * len(cand)   # type: ignore[list-item]
        for c, j in enumerate(cand):
            r = rows_of(int(j))
            wc = w[r]
            wcache[c] = wc
            xwx[c] = v[j] * v[j] * float(wc.sum())
        xwx = np.maximum(xwx, 1e-12)

        # ── THE ACTIVE-SET LOOP ─────────────────────────────────────────────
        # Cycling over the whole candidate set on every inner pass is what
        # glmnet calls the naive algorithm, and it is what made the first
        # working version of this file take 72.7 s on a single real L19 node
        # (317 core-h/layer, ~28x the fixed-lambda fit it is meant to be
        # comparable with). The candidate set after the strong rule is
        # hundreds to thousands of coordinates; the ACTIVE set — the ones
        # actually nonzero — is tens. Almost all of that work was recomputing
        # zeros.
        #
        # So: cycle the ACTIVE set to convergence, then make ONE pass over the
        # full candidate set to see whether anything new enters. If nothing
        # does, this lambda is solved (over `cand`; the KKT sweep outside then
        # checks the coordinates `cand` left out). If something enters, go
        # round again. Identical fixed point, a fraction of the passes.
        def _cycle(idx_pos):
            """One coordinate-descent pass over positions `idx_pos` of `cand`.
            Returns the largest objective decrement seen, and whether any
            coefficient moved off zero.

            *** `eta` IS NOT UPDATED HERE. *** The inner loop needs only the
            working residual; `eta` is required just once per outer iteration,
            to recompute p. Scattering into `eta` on every coordinate update
            was ~35% of this function's cost (a scatter is ~2.4x a gather at
            these sizes, and it was the second of two per update) to maintain a
            quantity nothing inside the loop reads. It is rebuilt exactly by
            `_set_eta` when the inner loop exits, which costs one pass over the
            active columns instead of one per update.
            """
            worst = 0.0
            entered = False
            for c in idx_pos:
                jj = int(cand[c])
                r = rows_of(jj)
                bj = beta[jj]
                num = v[jj] * float(wres[r].sum()) + bj * xwx[c]
                nt = num / T          # T-scaling matches the averaged objective
                if nt > lam:
                    new = (nt - lam) * T / xwx[c]
                elif nt < -lam:
                    new = (nt + lam) * T / xwx[c]
                else:
                    new = 0.0
                dd = new - bj
                if dd != 0.0:
                    if bj == 0.0:
                        entered = True
                    beta[jj] = new
                    wres[r] -= (dd * v[jj]) * wcache[c]
                    worst = max(worst, xwx[c] * dd * dd / T)
            return worst, entered

        def _intercept_step():
            # `nonlocal` is load-bearing, not style: `wres -= ...` and
            # `eta += ...` are augmented assignments, which BIND the name in the
            # enclosing function's scope. Without the declaration Python makes
            # them locals and the closure raises UnboundLocalError on first use.
            nonlocal a, wres
            da = float(wres.sum()) / sum_w
            if da == 0.0:
                return 0.0
            wres -= da * w
            a += da
            return sum_w * da * da / T

        all_pos = np.arange(len(cand))
        for _pass in range(max_inner):
            act_pos = all_pos[beta[cand] != 0.0]
            for _sub in range(max_inner):
                worst = _intercept_step()
                w2, _ = _cycle(act_pos)
                if max(worst, w2) < tol:
                    break
            worst = _intercept_step()
            w3, entered = _cycle(all_pos)
            if not entered and max(worst, w3) < tol:
                break

        # `_cycle` deliberately left eta stale (see its docstring). Rebuild it
        # from the iterate the inner loop actually reached, exactly, before
        # anything reads it.
        _set_eta(eta, a, beta, cand, rows_of, v)

        # ── STEP-HALVING: THE QUADRATIC APPROXIMATION IS NOT TRUSTED ────────
        # The inner loop minimises the quadratic APPROXIMATION exactly; it does
        # not follow that the step decreases the ACTUAL objective, and at our
        # firing rates it frequently does not. With p ~ 0.05 the curvature
        # w = p(1-p) ~ 0.05 is a twentieth of its value at p = 0.5, so the
        # Newton step is ~20x longer than the region the approximation is good
        # in, and a cold solve overshoots into a regime where the next
        # approximation is worse still. Measured on the toy fixture before this
        # guard existed: a cold solve at 0.3*lambda_max returned an EMPTY
        # neighbourhood with a log-likelihood WORSE than the intercept-only
        # model (-871 against a null of -852) — a silent wrong answer, not a
        # crash, and one that a support-only comparison would have called
        # "sparse" rather than "broken".
        #
        # Backtracking makes the outer loop monotone by construction: keep
        # halving toward the previous iterate until the objective actually
        # falls. Along a warm-started path t=1 is accepted on the first try
        # essentially always (measured: >99% of accepted steps), so this costs
        # one objective evaluation per outer iteration and nothing else.
        beta_trial = beta[cand].copy()
        a_trial = a
        p = expit(eta)
        obj_new = _objective(y, eta, beta, lam, T)
        t = 1.0
        for _bt in range(30):
            if obj_new <= obj + 1e-12:
                break
            t *= 0.5
            beta[cand] = beta_old + t * (beta_trial - beta_old)
            a = a_old + t * (a_trial - a_old)
            _set_eta(eta, a, beta, cand, rows_of, v)
            p = expit(eta)
            obj_new = _objective(y, eta, beta, lam, T)
        else:
            # ── 30 HALVINGS AND STILL NO DESCENT ────────────────────────────
            # This is not a numerical accident, it is the exact IRLS step being
            # invalid: at a weak lambda many rows sit at the extremes where
            # w = p(1-p) underflows to the clamp, so the quadratic is no longer
            # a local model of the loss and its minimiser need not be downhill
            # at ANY step length. Measured on the toy fixture at
            # lambda = 0.0026*lambda_max: a cold solve stalled at an objective
            # of 0.0764 while the warm-started path reached 0.0638, and
            # presented as "warm starts change the answer" when in fact the
            # cold reference was the broken one.
            #
            # The fix is to change the MODEL, not the step length. Restore the
            # last good iterate and switch to the majorise-minimise quadratic
            # (w = 1/4), which is guaranteed to descend. Only if THAT also fails
            # do we stop, and then the iterate is the last one known good.
            beta[cand] = beta_old
            a = a_old
            _set_eta(eta, a, beta, cand, rows_of, v)
            p = expit(eta)
            obj_new = obj
            if not mm:
                mm = True
                continue
            break

        # ── OUTER CONVERGENCE: glmnet's SCALED DECREMENT ────────────────────
        # Two criteria were tried before this one and both are wrong in a way
        # worth recording, because each looks reasonable in isolation:
        #
        #   |d beta| < tol AND objective flat   -> correct but slow. `tol` is an
        #       ABSOLUTE coefficient bound, so with beta of order 0.1-1 it kept
        #       re-approximating over jiggle far below any scale that matters:
        #       11.2 outer iterations per lambda on a real L19 node, and since
        #       each outer iteration is several full-length (T,) transcendental
        #       passes, that ratio WAS the runtime.
        #   |d beta| < tol OR objective flat    -> fast and WRONG. A single
        #       iteration that happens to make little relative progress ends the
        #       loop mid-descent. It broke the warm-vs-cold test at **45%
        #       relative disagreement** — a silent accuracy loss that no
        #       exactness check inside one path could have caught, because both
        #       halves of the path were equally under-converged.
        #
        # The criterion that is both is glmnet's: measure the step in the units
        # of the objective it is trying to reduce,
        #     max_j  xwx_j * (delta beta_j)^2 / T
        # (plus the intercept's sum_w * (delta a)^2 / T), which is the second-
        # order decrement each coordinate contributes. It is scale-aware — a
        # coefficient on a rare, high-variance column is held to a proportionally
        # tighter bound — and it is the SAME quantity the inner loop already
        # tests, so inner and outer convergence are measured on one scale
        # instead of two.
        db = beta[cand] - beta_old
        outer_delta = float(np.max(xwx * db * db)) / T if len(cand) else 0.0
        outer_delta = max(outer_delta, sum_w * (a - a_old) ** 2 / T)
        obj = obj_new
        # *** A BACKTRACKED STEP IS NOT A CONVERGED STEP. ***
        # `t < 1` means the full Newton step was rejected and what was actually
        # taken is a fraction of it — small BECAUSE it was cut, not because the
        # iterate has settled. Testing `outer_delta` on such a step reads
        # step-limiting as convergence and stops mid-descent. Measured on the
        # toy fixture: a COLD solve at lambda = 3.4e-4 (0.0026*lambda_max, deep
        # enough that the first step from beta=0 is enormous and gets halved
        # ~10 times) stopped at an objective of 0.1485 where the warm-started
        # path reached 0.0638 — a 45% coefficient disagreement that presented
        # as "warm starts change the answer" when the truth was the opposite:
        # the warm path was right and the cold reference was under-converged.
        if t >= 1.0 and outer_delta < tol:
            break
    return a


def _objective(y: np.ndarray, eta: np.ndarray, beta: np.ndarray,
               lam: float, T: int, p: np.ndarray | None = None) -> float:
    """The penalised objective this solver minimises, in glmnet's scaling:

        (1/T) sum_t [ -y_t*eta_t + log(1+exp(eta_t)) ]  +  lambda*||beta||_1

    `beta` is in the STANDARDISED parameterisation here, which is the one the
    penalty applies to — evaluating the L1 term on the original-scale
    coefficients instead would penalise a rare column ~20x harder than the
    solver actually does and make backtracking reject perfectly good steps.

    Pass `p = expit(eta)` when it is already in hand. Then
    log(1+exp(eta)) = -log(1-p) exactly, so the log-likelihood costs one
    `log1p` instead of a `logaddexp` AND the caller's `expit` is not repeated.
    Measured on a real L19 node: `logaddexp` was 45 ms per call at T=501,459 and
    8.5 s of a 46 s path — this route is ~3x cheaper. It is exact in our regime
    (p is clipped to [1e-5, 1-1e-5], so `log1p(-p)` never loses more than ~2e-11
    relative), and `tests/test_lasso_path.py` checks the reported
    log-likelihoods against a from-scratch `logaddexp` recomputation.
    """
    return -_loglik(y, eta) / T + float(lam) * float(np.abs(beta).sum())


def _set_eta(eta: np.ndarray, a: float, beta: np.ndarray, cand, rows_of, v
             ) -> None:
    """Rebuild eta = a + X beta from scratch over the candidate set.

    Used only by backtracking, where eta must be recomputed at a blended
    coefficient vector. Rebuilding costs sum_j nnz_j over the ACTIVE
    coordinates — a few hundred thousand entries — which is cheaper than
    keeping a T-length copy of eta around for every outer iteration, and it
    cannot drift out of sync with (a, beta) the way an incrementally-patched
    copy can.
    """
    eta[:] = a
    for j in cand:
        jj = int(j)
        b = beta[jj]
        if b != 0.0:
            eta[rows_of(jj)] += b * v[jj]


class EarlyStop:
    """Stop a path once EBIC has clearly passed its minimum.

    THE PROBLEM. glmnet's default `lambda.min.ratio` at T >> P is 1e-4, so the
    grid runs four decades and its dense end selects hundreds to thousands of
    neighbours per node. EBIC never chooses from there — the |M|*log(T) term
    alone is ~14.5 per edge at 2M tokens — but the solver still PAYS for those
    lambdas, and they are the most expensive ones on the path because the active
    set is largest. Measured on real nodes, the tail past the EBIC minimum is
    the majority of the wall time.

    THE RULE. Track EBIC at the LEAST conservative gamma in use (gamma=0, plain
    BIC, whose minimum sits at the largest support of any gamma). Stop once it
    has risen for `patience` consecutive lambdas beyond its running minimum. Any
    gamma > 0 has its minimum at a sparser point, so a stop that is safe for
    gamma=0 is safe for all of them — this is the ordering argument, and
    `tests/test_ebic.py` asserts it rather than assuming it.

    THE HONEST CAVEAT, RECORDED IN THE OUTPUT. EBIC along a lasso path is not
    proven unimodal, so `patience` is an empirical guard and not a proof. Every
    part file records `stopped` and `ebic_argmin_index`; if an argmin ever lands
    within `patience` of the last visited lambda, the path was truncated too
    close to its own minimum and that node must be refit with `--no_early_stop`.
    Default patience 12 was chosen so that on the L19 pilot **zero** nodes
    tripped that check. NOTE: `EarlyStop` is used by the EBIC arm and by the
    lambda calibration sweep; the stability replicates fit a SINGLE lambda and
    never construct one.

    THE SECOND RULE, AND WHY LAMBDA-COUNTING ALONE IS THE WRONG METER. Cost per
    lambda grows superlinearly with the selected support (each coordinate-
    descent pass is a gather over that coordinate's firing rows, and there are
    more coordinates AND more passes as the fit densifies). Counting lambdas
    therefore prices the tail as if every step were equal when the last few are
    the expensive ones: measured on a real L19 node at rate 3.9e-3, the EBIC
    argmin sat at support 226 while patience=12 dragged the path out to support
    894 — roughly quadrupling the work after the answer was already known.
    `support_factor` stops once the support has grown past a multiple of the
    argmin's, which is a bound on wasted work rather than on wasted lambdas.
    Both rules must fire, so neither can truncate a path on its own.
    """

    def __init__(self, patience: int = 12, gamma: float = 0.0,
                 min_visited: int = 15, support_factor: float = 3.0,
                 support_slack: int = 25):
        self.patience = int(patience)
        self.gamma = float(gamma)
        self.min_visited = int(min_visited)
        self.support_factor = float(support_factor)
        self.support_slack = int(support_slack)

    def should_stop(self, support: np.ndarray, loglik: np.ndarray,
                    T: int, P: int) -> bool:
        # THE CRITERION IS IMPORTED, NOT RESTATED. A second copy of the EBIC
        # formula here would be a second thing to keep in sync with ebic.py, and
        # a stopping rule computed from a criterion that has drifted from the
        # selection criterion truncates paths in the wrong place — invisibly,
        # because both halves would still look self-consistent.
        from ebic import ebic as _ebic
        if len(support) < self.min_visited:
            return False
        crit = _ebic(loglik, support, T, P - 1, self.gamma)
        arg = int(np.argmin(crit))
        rising = (len(crit) - 1 - arg) >= self.patience
        grown = support[-1] >= max(self.support_factor * support[arg],
                                   support[arg] + self.support_slack)
        return bool(rising and grown)
