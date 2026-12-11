"""ising_train/merge_node_shards.py — one layer, split across array tasks.

WHY THIS EXISTS
===============
A 9b layer takes ~15 h on 32 cores and the sweep is very likely MEMORY
BANDWIDTH BOUND, not compute bound. From lasso_path.py's own measurement of the
score pass (38.0M nnz, CSR float64 matvec, 0.125 s single core):

    bytes per nonzero = 4 (int32 index) + 8 (float64 data) + 8 (gather of r[t])
                      = 20 B/nnz
    single core       = 38.0e6 * 20 / 0.125 = 6.1 GB/s
    x32 workers       = 195 GB/s demanded

A two-socket server has roughly 200-400 GB/s. So 32 workers on ONE node are
already at or near the memory wall, and the classic responses do not work:

    more cores on the same node   -> shares the SAME DRAM. Little to gain.
    a bigger --mem               -> capacity was never the constraint.
    a GPU                        -> real (H100 HBM3 is ~11x the bandwidth), but
                                    it is a solver rewrite; see README.

What DOES scale is more NODES, because each one brings its own memory system.
The nodes of the GRAPH are independent — node-wise regression is P separate
problems — so a layer splits across array tasks with no communication at all,
and the only duplicated work is loading the design (a few minutes each).

    1 task  x 15,709 nodes = 15.0 h
    8 tasks x  1,964 nodes =  1.9 h + load, on 8 separate memory systems

THE CORRECTNESS PROBLEM THIS SOLVES
===================================
`lambda_sweep --nodes` already fits a subset. But it deliberately emits
DIRECTED neighbourhoods (`symmetrised=False`), because AND-symmetrisation needs
BOTH endpoints' regressions and a restricted run has only one. Symmetrising a
partial run would silently delete every edge whose other endpoint was in a
different shard.

So this merges first and symmetrises after — and REFUSES unless the shards
cover every node exactly once. A missing node is not a smaller graph; it is a
graph with a hole in it that nothing downstream can see.

    python ising_train/merge_node_shards.py \\
        --out_dir results/ising_sweep_9b_l8 \\
        --shards results/ising_sweep_9b_l8_p0 ... _p7 \\
        --layer 8

Gates: tests/test_merge_shards.py, including a split-vs-whole case asserting the
merged graph is BIT-IDENTICAL to the same layer fitted in one job.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from lambda_sweep import and_symmetrise, gate  # noqa: E402

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# Fields that MUST agree across shards: they define what was fitted. `nodes`
# and `degree` obviously differ; so do the file-level bookkeeping fields.
_MUST_MATCH = ("layer", "lam", "lam_index", "alpha", "n_tokens", "n_alive")


def _load(p: Path) -> dict:
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def merge_lambda(shards: list[Path], layer: int, k: int, out_dir: Path,
                 write: bool = True) -> dict:
    parts = []
    for sd in shards:
        p = sd / f"nbr_l{layer}_lam{k}.npz"
        if not p.exists():
            raise SystemExit(
                f"MISSING: {p}\n  Every shard must have finished this lambda. "
                f"A merge over a partial set would silently drop the nodes "
                f"that shard was responsible for.")
        parts.append((sd, _load(p)))

    ref = parts[0][1]
    # `symmetrised` is checked on EVERY part including the first: with a single
    # input, `parts[1:]` is empty, so putting it in the pairwise loop below let
    # a whole-graph output through as if it were a shard. Caught by
    # tests/test_merge_shards.py::test_5.
    for sd, d in parts:
        if bool(d.get("symmetrised", False)):
            raise SystemExit(
                f"{sd.name} is already symmetrised — that is a WHOLE-graph "
                f"run, not a node shard, and its edges cannot be merged.")
    for sd, d in parts[1:]:
        for f in _MUST_MATCH:
            a, b = ref.get(f), d.get(f)
            if a is None or b is None:
                continue
            if not np.array_equal(np.atleast_1d(a), np.atleast_1d(b)):
                raise SystemExit(
                    f"SHARD MISMATCH on '{f}': {parts[0][0].name} has {a}, "
                    f"{sd.name} has {b}. These are not shards of one fit.")
        if not np.array_equal(ref["alive_idx"], d["alive_idx"]):
            raise SystemExit(
                f"{sd.name} has a DIFFERENT ALIVE SET from "
                f"{parts[0][0].name}. Feature ids would not line up; the "
                f"merged graph would connect features that are not the ones "
                f"it names. Re-run the shards with identical --alive_lo/hi "
                f"and the same --max_shards.")

    P = int(ref["n_alive"])

    # ── COVERAGE: EXACTLY ONCE, NO GAPS, NO OVERLAPS ─────────────────────
    # This is the guard the whole file exists for. AND-symmetrisation keeps an
    # edge only when BOTH endpoints selected it, so a node missing from every
    # shard does not lose its own row — it silently deletes every edge that
    # touches it, anywhere in the graph. An overlap is just as bad in the other
    # direction: a duplicated row makes that node's edges survive the AND
    # against themselves.
    allnodes = np.concatenate([d["nodes"] for _, d in parts]).astype(np.int64)
    uniq, counts = np.unique(allnodes, return_counts=True)
    dup = uniq[counts > 1]
    missing = np.setdiff1d(np.arange(P, dtype=np.int64), uniq,
                           assume_unique=False)
    if len(dup) or len(missing):
        raise SystemExit(
            f"NODE COVERAGE IS NOT A PARTITION of 0..{P - 1}:\n"
            f"  {len(missing)} node(s) in NO shard (e.g. {missing[:8]})\n"
            f"  {len(dup)} node(s) in MORE THAN ONE (e.g. {dup[:8]})\n"
            f"  AND-symmetrisation needs both endpoints, so a gap deletes "
            f"every edge touching it and a duplicate makes edges survive the "
            f"AND against themselves. Refusing to write a graph with a hole.")

    rows = np.concatenate([d["rows"] for _, d in parts])
    cols = np.concatenate([d["cols"] for _, d in parts])
    # The restricted writer already divided by 4 (K -> J); and_symmetrise
    # divides again, so undo it here rather than silently emitting J/4.
    vals = np.concatenate([d["vals"] for _, d in parts]) * 4.0

    er, ec, J = and_symmetrise(rows, cols, vals, P)
    J.eliminate_zeros()
    deg = np.diff(J.indptr)
    g = gate(deg, ref["p"].astype(np.float64))
    ret = 2 * len(er) / max(len(rows), 1)
    lam = float(np.atleast_1d(ref["lam"])[0])

    log.info("  lam[%d]=%.3e -> %8d directed -> %8d edges, mean deg %6.1f, "
             "isolated %5d, AND retention %.3f, gate rho %+.3f",
             k, lam, len(rows), len(er), deg.mean(), int((deg == 0).sum()),
             ret, g[0])

    if write:
        np.savez_compressed(
            out_dir / f"J_l{layer}_lam{k}.npz",
            data=J.data, indices=J.indices, indptr=J.indptr,
            shape=np.array(J.shape), p=ref["p"], degree=deg,
            alive_idx=ref["alive_idx"], rows=er, cols=ec,
            estimator="lambda_sweep_AND_mean", convention="spin_pm1",
            k_to_j_divisor=4, layer=layer, lam=lam, lam_index=k,
            lam_grid=ref["lam_grid"], alpha=ref["alpha"],
            n_tokens=ref["n_tokens"], n_alive=P,
            directed_support=len(rows), and_retention=ret,
            gate_rho=g[0], gate_slope=g[1],
            standardized_selection=True, standardized_fit=False,
            selection="fixed_lambda_no_calibration",
            merged_from_n_shards=len(shards))
    return dict(layer=layer, k=k, lam=lam, edges=len(er),
                mean_degree=float(deg.mean()),
                median_degree=float(np.median(deg)),
                isolated=int((deg == 0).sum()), and_retention=ret,
                gate_rho=g[0], gate_slope=g[1],
                median_absJ=float(np.median(np.abs(J.data))) if J.nnz else float("nan"),
                frac_negative=float((J.data < 0).mean()) if J.nnz else float("nan"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", required=True,
                    help="the per-task output dirs to merge")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_lambda", type=int, default=None,
                    help="default: inferred from the first shard's lam_grid")
    args = ap.parse_args()

    shards = [Path(s) for s in args.shards]
    for s in shards:
        if not s.is_dir():
            raise SystemExit(f"not a directory: {s}")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    n_lam = args.n_lambda
    if n_lam is None:
        probe = sorted(shards[0].glob(f"nbr_l{args.layer}_lam*.npz"))
        if not probe:
            raise SystemExit(
                f"no nbr_l{args.layer}_lam*.npz in {shards[0]} — did those "
                f"tasks run with --nodes (a restricted run), or did they run "
                f"the whole layer?")
        n_lam = len(np.atleast_1d(_load(probe[0])["lam_grid"]))

    log.info("merging %d shards x %d lambdas for layer %d -> %s",
             len(shards), n_lam, args.layer, out)
    rows_out = [merge_lambda(shards, args.layer, k, out) for k in range(n_lam)]

    cols_ = list(rows_out[0])
    done = out / f"l{args.layer}_sweep_summary.tsv"
    with open(done, "w") as fh:
        fh.write("\t".join(cols_) + "\n")
        for r in rows_out:
            fh.write("\t".join(str(r[c]) for c in cols_) + "\n")
    (out / f"l{args.layer}_sweep.json").write_text(json.dumps(rows_out, indent=2))
    log.info("wrote %s and %d graphs", done.name, n_lam)


if __name__ == "__main__":
    main()
