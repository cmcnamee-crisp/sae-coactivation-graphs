#!/usr/bin/env python3
"""ising_train/inspect_graph.py — is the fitted graph sane?

Run after the merge. Reports the properties that decide whether a graph is
usable, and warns when lambda has put you somewhere the published work never
measured.

    python ising_train/inspect_graph.py --graph_dir results/graphs_gemma-2-2b_pile/l14 \
        --layer 14 --lam 4e-4

REFERENCE, MEASURED (gemma-2-2b, layer 14, 16k SAE, 2M tokens, whole pile):

    lambda     mean degree   frac negative   isolated
    2.5e-4         246.5        0.079            0
    4.0e-4         153.0        0.033            0      <- the default
    6.3e-4          96.2        0.014            0
    1.0e-3          57.9        0.0064           2
    1.6e-3          32.6        0.0032          21
    2.5e-3          17.3        0.0019         140

That is a SANITY REFERENCE, not a target. It was measured on 2M tokens of the
whole pile; a different corpus or token count is a different design and will
not land on these numbers exactly. What should transfer is the order of magnitude -- a
default run landing at mean degree 15 or 1500 means something went wrong
upstream, not that lambda needs tuning.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy import sparse

OK, WARN, FAIL = "  ok  ", " warn ", " FAIL "
_bad = 0

# (lambda, mean degree) measured on gemma-2-2b L14 / 16k / 2M tokens / whole pile
REFERENCE = [(2.5e-4, 246.5), (4.0e-4, 153.0), (6.3e-4, 96.2),
             (1.0e-3, 57.9), (1.6e-3, 32.6), (2.5e-3, 17.3)]
PUBLISHED_LAM = 4e-4


def say(status: str, name: str, detail: str = "") -> None:
    global _bad
    if status == FAIL:
        _bad += 1
    print(f"[{status}] {name}" + (f"\n         {detail}" if detail else ""))


def find_J(graph_dir: str, layer: int, lam: float | None):
    """The lambda grid differs between runs, so the FILE INDEX IS NOT THE
    LAMBDA. Open every candidate and check its stored `lam`. Guessing from the
    filename is how you analyse a different graph than the one you meant."""
    cands = sorted(glob.glob(os.path.join(graph_dir, f"J_l{layer}_lam*.npz")))
    if not cands:
        return None, None, cands
    if lam is None:
        return cands[0], np.load(cands[0]), cands
    best, bz, bd = None, None, np.inf
    for p in cands:
        try:
            z = np.load(p)
            d = abs(float(z["lam"]) - lam)
        except Exception:
            continue
        if d < bd:
            best, bz, bd = p, z, d
    if best is not None and bd > 1e-9:
        print(f"         (no file at lam={lam:g}; closest is "
              f"lam={float(bz['lam']):g} in {os.path.basename(best)})")
    return best, bz, cands


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--lam", type=float, default=None,
                    help="which lambda's graph to inspect; default the first on disk")
    args = ap.parse_args()

    print("=" * 72)
    print(f"INSPECT GRAPH  {args.graph_dir}  layer {args.layer}")
    print("=" * 72)

    path, z, cands = find_J(args.graph_dir, args.layer, args.lam)
    if z is None:
        say(FAIL, "graph file", f"no J_l{args.layer}_lam*.npz in {args.graph_dir}. "
            "The merge did not run, or ran into a different directory.")
        return 1
    say(OK, "graph file", f"{os.path.basename(path)}  ({len(cands)} lambda(s) on disk)")

    lam = float(z["lam"])
    J = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]),
                          shape=tuple(z["shape"]))
    n = J.shape[0]
    J = J.tocoo()
    iu = J.row < J.col                      # upper triangle = undirected edges
    w = J.data[iu]
    n_edges = int(iu.sum())
    deg = np.asarray(z["degree"]).astype(float) if "degree" in z.files else None
    if deg is None:
        deg = np.bincount(np.concatenate([J.row[iu], J.col[iu]]), minlength=n).astype(float)

    # ── provenance ───────────────────────────────────────────────────────────
    say(OK, "provenance",
        f"lam={lam:g}  alpha={float(z['alpha']):+g}  n_tokens={int(z['n_tokens']):,}  "
        f"n_alive={int(z['n_alive']):,}\n"
        f"         estimator={str(z['estimator'])}  convention={str(z['convention'])}  "
        f"selection={str(z['selection'])}")
    if "and_retention" in z.files:
        ar = float(z["and_retention"])
        say(OK if ar > 0.3 else WARN, "AND retention",
            f"{ar:.3f} of directed edges survived AND-symmetrisation. "
            "Low retention means the two node-wise fits disagree a lot.")

    # ── size and density ─────────────────────────────────────────────────────
    mean_deg = 2.0 * n_edges / max(n, 1)
    say(OK, "nodes / edges", f"{n:,} nodes, {n_edges:,} undirected edges")
    say(OK, "mean degree", f"{mean_deg:.1f}  (median {np.median(deg):.0f}, "
        f"max {deg.max():.0f})")
    iso = int((deg == 0).sum())
    say(OK if iso < 0.02 * n else WARN, "isolated nodes",
        f"{iso:,} ({iso/max(n,1):.2%}) have no edge at this lambda")

    # ── the lambda warning ───────────────────────────────────────────────────
    lo_lam = min(l for l, _ in REFERENCE)
    if lam < lo_lam:
        say(WARN, "lambda is below the calibrated grid",
            f"lam={lam:g} < {lo_lam:g}, the densest point ever measured here "
            f"(mean degree {REFERENCE[0][1]:.0f}). Observed mean degree is "
            f"{mean_deg:.0f}. This is a dense graph by choice; if you did not "
            f"intend that, {PUBLISHED_LAM:g} is the value the published work used.")
    else:
        near = min(REFERENCE, key=lambda r: abs(np.log(r[0]) - np.log(lam)))
        say(OK, "lambda in range",
            f"nearest reference point lam={near[0]:g} gave mean degree "
            f"{near[1]:.0f}; this run gives {mean_deg:.0f}")

    # ── couplings ────────────────────────────────────────────────────────────
    if n_edges:
        neg = float((w < 0).mean())
        say(OK, "coupling sign",
            f"{neg:.3%} negative, {1-neg:.3%} positive  "
            f"(negative couplings are the mutually-exclusive candidates)")
        a = np.abs(w)
        say(OK, "|J| quantiles",
            f"p50={np.median(a):.4f}  p90={np.percentile(a,90):.4f}  "
            f"p99={np.percentile(a,99):.4f}  max={a.max():.4f}")
        if neg < 1e-4:
            say(WARN, "almost no negative couplings",
                "at high lambda the negative tail is pruned first. If you are "
                "looking for mutual exclusivity, fit denser.")
    else:
        say(FAIL, "edges", "the graph is empty — lambda is far too large")

    # ── symmetry, the invariant the merge must preserve ──────────────────────
    Jc = J.tocsr()
    asym = abs(Jc - Jc.T)
    say(OK if asym.nnz == 0 or asym.max() < 1e-9 else FAIL, "symmetry",
        f"max |J - J^T| = {(asym.max() if asym.nnz else 0.0):.2e} (must be 0)")

    # ── alive_idx, the coordinate trap ───────────────────────────────────────
    if "alive_idx" in z.files:
        ai = np.asarray(z["alive_idx"])
        say(OK, "alive_idx", f"{len(ai):,} entries, SAE ids {ai.min()}..{ai.max()}\n"
            "         Rows/cols of J are ALIVE POSITIONS. alive_idx[pos] is the "
            "SAE feature id. These are NOT interchangeable.")

    print("=" * 72)
    print(f"{'FAILED' if _bad else 'OK'}: {_bad} failure(s)")
    if not _bad:
        print("\nNEXT: bash graph_analysis/run_analysis.sh")
    return 1 if _bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
