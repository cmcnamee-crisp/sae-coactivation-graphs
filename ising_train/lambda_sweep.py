"""ising_train/lambda_sweep.py — one graph per lambda, from ONE path fit.

WHY THIS EXISTS INSTEAD OF THE CALIBRATION STAGE
================================================
Calibration answers "which single lambda is defensible". A robustness study
answers a different and, for a claim about feature neighbourhoods, more useful
question: does the result survive the choice at all? If a mutually-exclusive
feature keeps the same neighbours whether the graph is at mean degree 15 or 210,
the finding does not rest on a tuning decision, and no false-positive target has
to be argued for.

*** THE WHOLE POINT IS THE WARM-STARTED PATH. *** Running N fixed lambdas as N
jobs costs Nx. `fit_node_path` walks a descending lambda grid reusing the
previous solution, and that was MEASURED on this solver, real L19, 501,459
tokens:

      1 lambda,  cold solve  3.0 s/node
     18 lambdas, warm path   8.9 s/node      = 2.97x, i.e. 0.116x per extra lambda

So six lambdas cost ~1.6x a single fit, not 6x — a 3.8x saving, and the whole
26-layer sweep comes in CHEAPER than the single-lambda pipeline it replaces
(~2,100 core-h against ~3,200), because there is no calibration stage and no
magnitude refit.

WHAT IT DOES NOT DO
  * no permutation null, no lambda selection — the grid is fixed and shared
    across every layer, which is itself part of the claim
  * no low-lambda magnitude refit. The refit debiases |J| on a FIXED support
    (median 0.105 -> 0.267 on L19), and it does not move the support at all —
    so it changes nothing about neighbourhoods and is pure cost here. Run
    pipeline.py --lam_ref <chosen> for the final graph once a lambda is picked.

THE GRID, AND WHY THESE VALUES. Interpolated from the stored L3/L9/L19
calibrations, 2.5e-4 .. 2.5e-3 spans mean AND degree ~210 down to ~7-16:
neither a graph that is all hubs nor one that has fallen apart. Six points a
factor 1.59 apart cover one decade. The SAME grid runs on every layer on
purpose — L0-L4 are anomalously dense and will land at different degrees for
the same lambda, and the summary reports the achieved degree so that is visible
rather than hidden.

"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from data import ALIVE_HI, ALIVE_LO, load_layer_binary  # noqa: E402
from lasso_path import BinaryDesign, fit_node_path  # noqa: E402

import calibration as CAL  # noqa: E402


def _require(mod, names: list[str]) -> None:
    """Fail NOW, not after a 3-minute load, if the shared module is stale.

    `lambda_sweep` imports helpers from `calibration`. If a copy of this repo
    on a remote machine is half-updated, the failure would otherwise come
    minutes in, after the data has loaded. A one-line check here is cheaper.
    """
    missing = [n for n in names if not hasattr(mod, n)]
    if missing:
        raise SystemExit(
            f"\nSTALE MODULE: {mod.__name__} at {getattr(mod, '__file__', '?')}\n"
            f"  missing: {', '.join(missing)}\n"
            f"  This copy of the repo is out of date or partially synced.\n"
            f"  Re-sync it and resubmit. Nothing was computed, so nothing was lost.")


_require(CAL, ["mem_now", "plan_workers", "row_lambda"])


def _default_mem_gb() -> float:
    """Memory budget for the fit: the SLURM allocation when inside one,
    otherwise 85% of physical RAM (Linux and macOS alike)."""
    slurm = float(os.environ.get("SLURM_MEM_PER_NODE", 0) or 0)
    if slurm:
        return slurm / 1024
    try:
        phys = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return 0.85 * phys / 1024 ** 3
    except (ValueError, OSError, AttributeError):
        return 16.0

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

DEFAULT_GRID = "2.5e-4,4e-4,6.3e-4,1e-3,1.6e-3,2.5e-3"


def _chunk_dir(out_dir, layer): return Path(out_dir) / "_chunks"


def _chunk_path(out_dir, layer, ci):
    return _chunk_dir(out_dir, layer) / f"l{layer}_chunk{ci:04d}.npz"


def _to_per_lam(res, n_lam):
    """[(node, [(cols, vals)] * n_lam)] -> [{rows, cols, vals}] * n_lam."""
    out = []
    for k in range(n_lam):
        rows, cols, vals = [], [], []
        for i, o in res:
            c, v = o[k]
            if len(c):
                rows.append(np.full(len(c), i, np.int32))
                cols.append(c)
                vals.append(v)
        out.append(dict(
            rows=np.concatenate(rows) if rows else np.zeros(0, np.int32),
            cols=np.concatenate(cols) if cols else np.zeros(0, np.int32),
            vals=np.concatenate(vals) if vals else np.zeros(0)))
    return out


def _save_chunk(path, per_lam, ident):
    """Atomically, because a wall-clock kill can land mid-write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    d = {"n_lam": len(per_lam), "ident": np.array(json.dumps(ident))}
    for k, dd in enumerate(per_lam):
        d[f"lam{k}_rows"] = dd["rows"]
        d[f"lam{k}_cols"] = dd["cols"]
        d[f"lam{k}_vals"] = dd["vals"]
    # The tmp name MUST end in .npz: np.savez_compressed APPENDS '.npz' to any
    # filename that doesn't, so `foo.npz.tmp` gets written as `foo.npz.tmp.npz`
    # and the os.replace below then fails on a path that was never created.
    # Caught by tests/test_sweep_resume.py::test_1 before it ran on a cluster.
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **d)
    os.replace(tmp, path)


def _load_chunk(path, ident):
    """Return the chunk, or None if absent/unreadable/from a different run."""
    if not path.exists():
        return None
    try:
        z = np.load(path, allow_pickle=False)
        if json.loads(str(z["ident"])) != ident:
            log.warning("  %s is from a different run -> recomputing",
                        path.name)
            return None
        return [dict(rows=z[f"lam{k}_rows"], cols=z[f"lam{k}_cols"],
                     vals=z[f"lam{k}_vals"]) for k in range(int(z["n_lam"]))]
    except Exception as e:                       # noqa: BLE001
        log.warning("  %s unreadable (%s) -> recomputing", path.name,
                    type(e).__name__)
        return None


def gate(degree, p) -> tuple[float, float]:
    from scipy.stats import spearmanr
    s, q = np.asarray(degree, float), np.asarray(p, float)
    m = (s > 0) & (q > 0)
    slope = (float(np.polyfit(np.log(q[m]), np.log(s[m]), 1)[0])
             if m.sum() >= 3 else float("nan"))
    return float(spearmanr(s, q).statistic), slope


def sweep(design: BinaryDesign, grid: np.ndarray, alpha: float, n_jobs: int,
          temp_folder: str | None, tol: float = 1e-7, dfmax: int = 4000,
          chunk: int = 1000, nodes: np.ndarray | None = None,
          out_dir=None, layer: int = 0, ident: dict | None = None,
          force: bool = False):
    """Every node, every lambda, ONE path each. Returns a list of edge dicts.

    *** CHUNKED, BECAUSE A SILENT MULTI-HOUR BLOCK IS NOT DEBUGGABLE. *** The
    first version handed all 15,709 nodes to a single `Parallel` call, which
    prints nothing until the last one finishes: hours with no output and no way
    to tell "working" from "hung".

    Now the nodes go out in chunks of `chunk`, and after each one the log gets
    nodes done, rate, ETA, and memory. A stall is localised to a chunk, a dead
    worker shows up as a rate collapse, and partial progress is visible.

    THE STRAGGLER PROBLEM IS REAL, NOT HYPOTHETICAL. Cost per node scales with
    its active set, and at the loosest lambda a hub feature can approach
    `dfmax`. Chunks are dispatched in node order, so the per-chunk rate also
    shows whether the expensive nodes are clustered.
    """
    from joblib import Parallel, delayed

    P = design.P
    nodes = np.arange(P) if nodes is None else np.asarray(nodes, np.int64)
    tilt = CAL.row_lambda(design.p, 1.0, alpha)
    order = np.argsort(grid)[::-1]              # descending: the warm direction
    n_lam = len(grid)

    def one(i: int):
        grid_i = grid[order] * tilt[i]
        r = fit_node_path(design, int(i), lambdas=grid_i, tol=tol,
                          dfmax=dfmax, early_stop=None)
        out = [(np.zeros(0, np.int32), np.zeros(0)) for _ in range(n_lam)]
        if not r.get("ok", False):
            return int(i), out
        B = r["beta"].tocsr()
        for k in range(int(r["n_visited"])):
            sl = slice(B.indptr[k], B.indptr[k + 1])
            c = B.indices[sl].astype(np.int32)
            v = B.data[sl]
            keep = v != 0.0
            out[order[k]] = (c[keep], v[keep])
        return int(i), out

    # ── EVERY CHUNK IS CHECKPOINTED ───────────────────────────────────────
    # A measured layer takes ~15 h against a 24 h wall, and this used to write
    # nothing until the last node finished: a timeout, a preemption or a node
    # failure threw away the entire layer. 42 of those is not a plan. Each
    # chunk's results now land in _chunks/ atomically as they complete, keyed
    # by an identity so a chunk from a different grid is never silently reused.
    # Resubmitting the same job skips what is done and continues.
    parts = [None] * len(range(0, len(nodes), chunk))
    t0 = time.time()
    N = len(nodes)
    bounds = list(range(0, N, chunk))
    todo = []
    for ci, lo in enumerate(bounds):
        got = None if force else _load_chunk(_chunk_path(out_dir, layer, ci),
                                             ident)
        if got is not None:
            parts[ci] = got
        else:
            todo.append(ci)
    if len(todo) < len(bounds):
        log.info("  RESUMING: %d/%d chunks already on disk, %d to do",
                 len(bounds) - len(todo), len(bounds), len(todo))
    if todo:
        with Parallel(n_jobs=n_jobs, prefer="processes", batch_size=8,
                      max_nbytes="1M", mmap_mode="r",
                      temp_folder=temp_folder) as par:
            for done, ci in enumerate(todo):
                lo = bounds[ci]
                hi = min(lo + chunk, N)
                tc = time.time()
                res = par(delayed(one)(int(i)) for i in nodes[lo:hi])
                pl = _to_per_lam(res, n_lam)
                _save_chunk(_chunk_path(out_dir, layer, ci), pl, ident)
                parts[ci] = pl
                el = time.time() - t0
                rate = (done + 1) * chunk / max(el, 1e-9)
                eta = (len(todo) - done - 1) * chunk / max(rate, 1e-9)
                log.info("  chunk %2d/%d  nodes %5d-%5d  %5.1f s  |  %6.1f "
                         "nodes/s  elapsed %5.1f min  ETA %5.1f min  |  %s",
                         ci + 1, len(bounds), lo, hi - 1, time.time() - tc,
                         rate, el / 60, eta / 60, CAL.mem_now())

    per_lam = []
    for k in range(n_lam):
        per_lam.append(dict(
            rows=np.concatenate([p[k]["rows"] for p in parts]),
            cols=np.concatenate([p[k]["cols"] for p in parts]),
            vals=np.concatenate([p[k]["vals"] for p in parts])))
    return per_lam


def and_symmetrise(rows, cols, vals, P):
    """AND-with-sign, then mean the two directions. Same rule the rest uses."""
    S = sparse.csr_matrix((np.sign(vals).astype(np.int8), (rows, cols)),
                          shape=(P, P))
    K = sparse.csr_matrix((vals, (rows, cols)), shape=(P, P))
    agree = sparse.triu(S.multiply(S.T), k=1).tocoo()
    keep = agree.data == 1
    er = agree.row[keep].astype(np.int32)
    ec = agree.col[keep].astype(np.int32)
    M = sparse.csr_matrix((np.ones(len(er), bool), (er, ec)), shape=(P, P))
    M = M + M.T
    Ks = K.multiply(M)
    Ks = ((Ks + Ks.T) * 0.5).tocsr()
    return er, ec, (Ks / 4.0).tocsr()           # K_ij = 4 J_ij


def insample_and_estimate(rows, cols, vals, nodes, P):
    """Post-AND degree and negative fraction from a node SAMPLE, not a guess.

    *** WHY THIS EXISTS. *** A restricted run fits node i's regression for every
    i in `nodes` and nothing else, so for an edge (i, j) with j outside the
    sample there is no reciprocal regression and AND is undefined. The branch
    below used to give up there and report DIRECTED degree with
    `and_retention = nan`. That makes a calibration probe incomparable with the
    full sweeps it is meant to calibrate against, which are all post-AND: on 9b
    the retention runs 0.48 to 0.68 and RISES with lambda, so the directed
    number overstates the answer by 1.5-2x and not by a constant. Picking a
    lambda off it would pick the wrong lambda.

    *** THE FIX IS EXACT WHERE IT MATTERS, NOT A FUDGE. *** For the subset of
    directed edges whose BOTH endpoints fall in the sample, both regressions
    were fitted, so those edges can be AND-symmetrised exactly by the same
    `and_symmetrise` the full path uses. That subset gives the retention rate,
    and the retention rate is the only thing needed to convert:

        mean_AND_degree = mean_directed_out_degree x and_retention

    which is an identity, not an approximation: globally
    D = sum_i d_i^out = P * mean_dout and E_AND = r*D/2, so
    2*E_AND/P = r * mean_dout.

    *** WHERE THE ESTIMATE IS UNBIASED, AND WHERE IT IS NOT. *** Under a sample
    drawn independently of graph structure, an ordered pair (i, j) with i in the
    sample has its partner in the sample with probability |S|/P regardless of
    whether the reciprocal edge exists, so the retention measured on those pairs
    is unbiased for the global rate. `--node_part i/N` is a STRIDED systematic
    sample, which satisfies this (striding is used precisely because hub
    features cluster in id order). A hand-picked `--nodes` list does NOT: ME
    features are selected on their couplings, so their reciprocation rate is
    not the population's. The caller passes `unbiased` accordingly and the
    estimate is withheld when it is False.

    `n_pairs` and the binomial SE are returned so the noise is visible rather
    than implied. At |S|/P = 1/32 and directed degree ~100, expect a few
    thousand pairs -> SE on the retention around 1%.
    """
    in_s = np.zeros(P, bool)
    in_s[np.asarray(nodes, np.int64)] = True
    both = in_s[rows] & in_s[cols]
    n_pairs = int(both.sum())
    out = dict(and_retention=float("nan"), and_retention_se=float("nan"),
               and_pairs=n_pairs, and_edges_insample=0,
               mean_degree_and=float("nan"), frac_negative_and=float("nan"))
    if n_pairs == 0:
        return out
    er, ec, J = and_symmetrise(rows[both], cols[both], vals[both], P)
    ret = 2.0 * len(er) / n_pairs
    out["and_retention"] = float(ret)
    out["and_retention_se"] = float(np.sqrt(max(ret * (1.0 - ret), 0.0)
                                            / n_pairs))
    out["and_edges_insample"] = int(len(er))
    if len(er):
        jv = np.asarray(J[er, ec]).ravel()
        out["frac_negative_and"] = float((jv < 0).mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard_dir", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--lam_grid", default=DEFAULT_GRID,
                    help="comma-separated, FIXED across layers on purpose")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--alive_lo", type=float, default=ALIVE_LO)
    ap.add_argument("--alive_hi", type=float, default=ALIVE_HI)
    ap.add_argument("--max_shards", type=int, default=None)
    ap.add_argument("--n_jobs", type=int, default=1)
    ap.add_argument("--nodes", default="all",
                    help="'all', a comma list of feature ids, or a path to a "
                         "file of ids (.txt one per line, or .npy). RESTRICTING "
                         "THIS IS THE BIG LEVER: cost is per NODE, so a "
                         "robustness study on ~200 ME features costs ~200/15709 "
                         "= 1.3%% of the full sweep — minutes, not 15 hours. A "
                         "restricted run emits DIRECTED neighbourhoods "
                         "(nbr_l<L>_lam<k>.npz), because AND-symmetrising needs "
                         "both endpoints and only one was fitted")
    ap.add_argument("--node_part", default=None, metavar="i/N",
                    help="fit only part i of N of the node set, for splitting "
                         "ONE layer across N array tasks. The parts are "
                         "STRIDED (i::N), not contiguous blocks: cost per node "
                         "scales with its active set and hub features cluster "
                         "in id order, so contiguous blocks would finish at "
                         "wildly different times. Emits directed "
                         "neighbourhoods; combine with "
                         "ising_train/merge_node_shards.py, which REFUSES "
                         "unless the parts cover every node exactly once")
    ap.add_argument("--chunk", type=int, default=1000,
                    help="nodes per logged chunk. Smaller = more\n                         frequent progress, negligible overhead")
    ap.add_argument("--joblib_temp", default=None)
    ap.add_argument("--mem_budget_gb", type=float,
                    default=_default_mem_gb(),
                    help="memory the fit may use; caps the worker count. "
                         "Default: the SLURM allocation if inside one, else "
                         "85%% of this machine's physical RAM")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--debug_nodes", type=int, default=None)
    args = ap.parse_args()

    grid = np.array([float(x) for x in args.lam_grid.split(",")], float)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.joblib_temp is None:
        args.joblib_temp = str(out / ".joblib")
    Path(args.joblib_temp).mkdir(parents=True, exist_ok=True)
    L = args.layer

    # A node PART must never write the whole-layer marker: a resubmit would
    # then skip a layer that is only 1/N fitted.
    done = out / (f"l{L}_sweep_summary.tsv"
                  if args.nodes == "all" and not args.node_part
                  else f"l{L}_sweep_summary_nodes.tsv")
    if done.exists() and not args.force:
        log.info("already done: %s (use --force to redo)", done)
        return

    log.info("=" * 72)
    log.info("LAYER %d  alpha=%+.1f  %d lambdas: %s", L, args.alpha, len(grid),
             " ".join(f"{g:.3g}" for g in grid))
    log.info("=" * 72)

    t0 = time.time()
    X, alive = load_layer_binary(args.shard_dir, L, args.alive_lo,
                                 args.alive_hi, max_shards=args.max_shards)
    if args.debug_nodes:
        n = min(int(args.debug_nodes), X.shape[1])
        X, alive = X[:, :n].tocsr(), alive[:n]
        log.warning("--debug_nodes: TRUNCATED to %d features, not a result", n)
    T, P = X.shape
    log.info("loaded in %.0fs: %d tokens x %d alive (%.0fM nnz)",
             time.time() - t0, T, P, X.nnz / 1e6)

    # ── WHICH NODES ───────────────────────────────────────────────────────
    if args.nodes == "all":
        nodes = np.arange(P)
    elif Path(args.nodes).exists():
        pth = Path(args.nodes)
        nodes = (np.load(pth) if pth.suffix == ".npy"
                 else np.loadtxt(pth, dtype=np.int64, ndmin=1))
        nodes = np.unique(np.asarray(nodes, np.int64))
    else:
        nodes = np.unique(np.array([int(x) for x in args.nodes.split(",")],
                                   np.int64))
    # Ids in the file are LOCAL alive-indices unless they match alive_idx, in
    # which case they are global feature ids. Guessing wrong would silently
    # sweep the wrong features, so say which reading was used.
    if args.nodes != "all":
        as_global = np.isin(nodes, alive)
        if as_global.all() and nodes.max() > P:
            nodes = np.searchsorted(alive, nodes)
            log.info("nodes: read as GLOBAL feature ids -> local indices")
        else:
            log.info("nodes: read as LOCAL alive indices")
        bad = nodes[(nodes < 0) | (nodes >= P)]
        if len(bad):
            raise SystemExit(f"node ids out of range for P={P}: {bad[:10]}")
    # ── NODE-RANGE SHARDING ───────────────────────────────────────────────
    # Applied AFTER --nodes, so the two compose: --nodes <ME file> --node_part
    # 0/4 shards a restricted run too.
    if args.node_part:
        try:
            pi, pn = (int(x) for x in args.node_part.split("/"))
        except ValueError:
            raise SystemExit(f"--node_part wants i/N, got {args.node_part!r}")
        if not 0 <= pi < pn:
            raise SystemExit(f"--node_part {pi}/{pn}: need 0 <= i < N")
        nodes = nodes[pi::pn]
        if len(nodes) == 0:
            raise SystemExit(
                f"--node_part {pi}/{pn} selects no nodes out of {P}: more "
                f"parts than nodes.")
        log.info("node_part %d/%d (STRIDED): %d nodes, first few %s",
                 pi, pn, len(nodes), nodes[:5])

    restricted_run = args.nodes != "all" or bool(args.node_part)
    # The post-AND estimate is only unbiased for a sample drawn independently
    # of graph structure. --node_part is STRIDED systematic sampling, which
    # qualifies. An explicit --nodes list does not: ME features are chosen ON
    # their couplings, so their reciprocation rate is not the population's, and
    # reporting an estimate from them would be worse than reporting none.
    and_unbiased = bool(args.node_part) and args.nodes == "all"
    log.info("sweeping %d of %d nodes%s", len(nodes), P,
             "" if not restricted_run else
             ("  (RESTRICTED -> directed neighbourhoods on disk; summary "
              "carries a post-AND ESTIMATE from in-sample pairs)"
              if and_unbiased else
              "  (RESTRICTED, hand-picked --nodes -> directed only; a "
              "post-AND estimate would be biased by the selection)"))

    n_jobs, plan = CAL.plan_workers(int(X.nnz), P, T, args.n_jobs,
                                    args.mem_budget_gb)
    # Only ONE design here (no permuted null), so the parent estimate in
    # plan_workers is conservative by ~2 designs. Left conservative on purpose.
    log.info("memory: %s", plan)
    log.info("joblib temp_folder=%s | job memory %s", args.joblib_temp,
             CAL.mem_now())

    design = BinaryDesign(X, standardize=True, matvec=True)
    p = design.p.copy()
    del X
    gc.collect()

    # ── CHUNK IDENTITY ────────────────────────────────────────────────────
    # Everything that changes what a chunk CONTAINS. A resumed run differing in
    # any of these must recompute rather than splice two different sweeps
    # together. `nodes` enters as a hash plus its length: the full 15,709-id
    # list does not belong in every chunk file, but a different node SELECTION
    # of the same length has to be caught.
    ident = dict(
        lam_grid=[float(g) for g in grid],
        alpha=float(args.alpha), layer=int(L),
        n_tokens=int(T), n_alive=int(P), chunk=int(args.chunk),
        n_nodes=int(len(nodes)), node_part=args.node_part,
        nodes_sha=hashlib.sha1(
            np.ascontiguousarray(nodes, np.int64).tobytes()).hexdigest()[:16],
        alive_lo=float(args.alive_lo), alive_hi=float(args.alive_hi),
        max_shards=(None if args.max_shards is None else int(args.max_shards)),
    )

    t0 = time.time()
    per_lam = sweep(design, grid, args.alpha, n_jobs, args.joblib_temp,
                    chunk=args.chunk, nodes=nodes,
                    out_dir=out, layer=L, ident=ident, force=args.force)
    log.info("swept %d nodes x %d lambdas in %.0f min | job memory %s",
             P, len(grid), (time.time() - t0) / 60, CAL.mem_now())
    del design
    gc.collect()

    restricted = restricted_run
    rows_out = []
    for k, lam in enumerate(grid):
        d = per_lam[k]
        if restricted:
            # DIRECTED neighbourhoods on disk, because AND needs node j's
            # regression and j was not fitted for every edge — emitting a
            # one-sided edge list labelled as a graph would be the kind of
            # quiet wrongness that survives review. But the SUMMARY now also
            # carries a post-AND ESTIMATE from the pairs where both endpoints
            # WERE fitted, so a calibration probe is comparable with the full
            # sweeps it calibrates against. See insample_and_estimate().
            name = f"nbr_l{L}_lam{k}.npz"
            deg = np.zeros(P, np.int64)
            np.add.at(deg, d["rows"].astype(np.int64), 1)
            mdout = float(deg[nodes].mean())
            est = insample_and_estimate(d["rows"], d["cols"], d["vals"],
                                        nodes, P) if and_unbiased else dict(
                and_retention=float("nan"), and_retention_se=float("nan"),
                and_pairs=0, and_edges_insample=0,
                mean_degree_and=float("nan"), frac_negative_and=float("nan"))
            if np.isfinite(est["and_retention"]):
                est["mean_degree_and"] = mdout * est["and_retention"]
            np.savez_compressed(
                out / name, rows=d["rows"], cols=d["cols"],
                vals=(d["vals"] / 4.0), nodes=nodes, degree=deg[nodes],
                p=p.astype(np.float32), alive_idx=alive,
                estimator="lambda_sweep_DIRECTED", convention="spin_pm1",
                k_to_j_divisor=4, layer=L, lam=float(lam), lam_index=k,
                lam_grid=grid, alpha=args.alpha, n_tokens=T, n_alive=P,
                symmetrised=False,
                and_retention_est=est["and_retention"],
                and_retention_se=est["and_retention_se"],
                and_pairs=est["and_pairs"],
                mean_degree_and_est=est["mean_degree_and"],
                frac_negative_and_est=est["frac_negative_and"],
                and_estimate_unbiased=bool(and_unbiased),
                selection="fixed_lambda_no_calibration_restricted_nodes")
            rows_out.append(dict(layer=L, k=k, lam=float(lam),
                                 edges=int(len(d["rows"])),
                                 mean_degree=est["mean_degree_and"],
                                 mean_degree_directed=mdout,
                                 median_degree=float(np.median(deg[nodes])),
                                 isolated=int((deg[nodes] == 0).sum()),
                                 and_retention=est["and_retention"],
                                 and_retention_se=est["and_retention_se"],
                                 and_pairs=est["and_pairs"],
                                 gate_rho=float("nan"),
                                 gate_slope=float("nan"),
                                 median_absJ=float(np.median(np.abs(d["vals"]/4.0)))
                                 if len(d["vals"]) else float("nan"),
                                 frac_negative=est["frac_negative_and"],
                                 frac_negative_directed=float((d["vals"] < 0).mean())
                                 if len(d["vals"]) else float("nan")))
            # mean_degree / frac_negative carry the AND ESTIMATE so the column
            # means the same thing it does in a full sweep; the directed
            # numbers keep their own columns rather than being overwritten.
            log.info("  lam=%.3e -> %8d directed edges over %d nodes | "
                     "out-deg %6.1f -> AND %6.1f (retention %.3f +/- %.3f "
                     "on %d pairs) | neg %.2f%%",
                     lam, len(d["rows"]), len(nodes), mdout,
                     est["mean_degree_and"], est["and_retention"],
                     est["and_retention_se"], est["and_pairs"],
                     100 * est["frac_negative_and"])
            continue
        er, ec, J = and_symmetrise(d["rows"], d["cols"], d["vals"], P)
        J.eliminate_zeros()
        deg = np.diff(J.indptr)
        g = gate(deg, p)
        ret = 2 * len(er) / max(len(d["rows"]), 1)
        name = f"J_l{L}_lam{k}.npz"
        np.savez_compressed(
            out / name, data=J.data, indices=J.indices, indptr=J.indptr,
            shape=np.array(J.shape), p=p.astype(np.float32), degree=deg,
            alive_idx=alive, rows=er, cols=ec,
            estimator="lambda_sweep_AND_mean", convention="spin_pm1",
            k_to_j_divisor=4, layer=L, lam=float(lam), lam_index=k,
            lam_grid=grid, alpha=args.alpha, n_tokens=T, n_alive=P,
            directed_support=len(d["rows"]), and_retention=ret,
            gate_rho=g[0], gate_slope=g[1],
            standardized_selection=True, standardized_fit=False,
            selection="fixed_lambda_no_calibration")
        rows_out.append(dict(layer=L, k=k, lam=float(lam), edges=len(er),
                             mean_degree=float(deg.mean()),
                             median_degree=float(np.median(deg)),
                             isolated=int((deg == 0).sum()),
                             and_retention=ret, gate_rho=g[0],
                             gate_slope=g[1],
                             median_absJ=float(np.median(np.abs(J.data)))
                             if J.nnz else float("nan"),
                             frac_negative=float((J.data < 0).mean())
                             if J.nnz else float("nan")))
        log.info("  lam=%.3e -> %8d edges, mean deg %6.1f, isolated %5d, "
                 "gate rho %+.3f slope %+.3f", lam, len(er), deg.mean(),
                 int((deg == 0).sum()), g[0], g[1])

    cols_ = list(rows_out[0])
    with open(done, "w") as fh:
        fh.write("\t".join(cols_) + "\n")
        for r in rows_out:
            fh.write("\t".join(str(r[c]) for c in cols_) + "\n")
    (out / f"l{L}_sweep.json").write_text(json.dumps(rows_out, indent=2))
    log.info("wrote %s and %d graphs", done.name, len(grid))

    # The chunks exist to survive a kill, and the graphs are now on disk, so
    # they are dead weight — and NOT small: they hold the same directed edges
    # the graphs do, uncompacted, ~2-4 GB/layer at the loose end. Deleted only
    # after the summary is written, so a crash before this point still resumes.
    cd = _chunk_dir(out, L)
    if cd.exists() and not os.environ.get("KEEP_CHUNKS"):
        n = len(list(cd.glob("*.npz")))
        shutil.rmtree(cd, ignore_errors=True)
        log.info("removed %d checkpoint chunks (KEEP_CHUNKS=1 to keep)", n)


if __name__ == "__main__":
    main()
