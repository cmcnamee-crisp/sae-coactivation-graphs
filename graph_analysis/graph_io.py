#!/usr/bin/env python3
"""graph_analysis/graph_io.py — load a fitted J, once, the same way everywhere.

Every script in graph_analysis/ goes through load_J so that the two traps this
repo keeps warning about are handled in exactly one place:

  THE COORDINATE TRAP.  Rows and columns of J are ALIVE POSITIONS, 0..P-1.
  alive_idx[pos] is the SAE feature id. Both are integers in a similar range,
  so confusing them gives a plausible answer about the wrong features. Nothing
  here reports a feature id that did not come through alive_idx.

  THE FILE-INDEX TRAP.  J_l14_lam0.npz is the first lambda OF THAT RUN'S GRID,
  not lambda=0 and not any particular value. find_J opens every candidate and
  checks the stored `lam`.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
from scipy import sparse

META_KEYS = ("layer", "lam", "lam_index", "n_tokens", "n_alive", "alpha",
             "and_retention", "estimator", "convention", "selection")


def find_J(graph_dir, layer, lam=None, log=print):
    """The .npz in graph_dir for this layer whose STORED lam matches.

    With lam=None, returns the only candidate, or fails loudly if there are
    several -- an ambiguous graph directory is a bug, not a default.
    """
    cands = sorted(glob.glob(os.path.join(graph_dir, f"J_l{layer}_lam*.npz")))
    if not cands:
        raise SystemExit(f"no J_l{layer}_lam*.npz in {graph_dir}")
    found = []
    for c in cands:
        with np.load(c, allow_pickle=False) as z:
            found.append((c, float(z["lam"]) if "lam" in z.files else float("nan")))
    if lam is None:
        if len(found) == 1:
            return found[0][0]
        raise SystemExit(
            f"{len(found)} graphs in {graph_dir}; pass --lam to pick one:\n  " +
            "\n  ".join(f"{os.path.basename(c)}  lam={l:g}" for c, l in found))
    hit = [c for c, l in found if abs(l - float(lam)) <= 1e-12 * max(1.0, abs(l))]
    if not hit:
        raise SystemExit(
            f"no graph with lam={lam:g} in {graph_dir}. Present:\n  " +
            "\n  ".join(f"{os.path.basename(c)}  lam={l:g}" for c, l in found))
    log(f"[J] {os.path.basename(hit[0])}  (lam={float(lam):g}, {len(found)} on disk)")
    return hit[0]


def load_J(path):
    """-> (J csr float64, p firing rates or None, meta dict with alive_idx)."""
    z = np.load(path, allow_pickle=False)
    J = sparse.csr_matrix((z["data"].astype(np.float64), z["indices"], z["indptr"]),
                          shape=tuple(z["shape"]))
    J.eliminate_zeros()
    # The pair-removed cosine in me_pairs.py assumes J_ii = 0; a self-coupling
    # would silently inflate every similarity that node takes part in.
    assert not J.diagonal().any(), "nonzero diagonal in J"
    asym = abs(J - J.T)
    assert asym.nnz == 0 or asym.max() < 1e-9, "J is not symmetric; was the merge run?"

    meta = {}
    for k in META_KEYS:
        if k in z.files:
            v = z[k]
            meta[k] = v.item() if v.ndim == 0 else v.tolist()
    for k in ("estimator", "convention", "selection"):
        if k in meta and isinstance(meta[k], bytes):
            meta[k] = meta[k].decode()

    p = z["p"].astype(np.float64) if "p" in z.files else None
    if "alive_idx" in z.files:
        meta["alive_idx"] = z["alive_idx"].astype(np.int64)
    else:
        # Self-test graphs and hand-built ones have no mapping; identity is the
        # honest fallback, and it is recorded so a report cannot claim SAE ids
        # it never had.
        meta["alive_idx"] = np.arange(J.shape[0], dtype=np.int64)
        meta["alive_idx_is_identity"] = True
    assert len(meta["alive_idx"]) == J.shape[0], "alive_idx length != n nodes"
    return J, p, meta


def meta_json(meta):
    """meta without the big array, ready for json.dump."""
    return {k: v for k, v in meta.items() if k != "alive_idx"}


def write_json(obj, path, log=print):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    log(f"  -> {path}")
