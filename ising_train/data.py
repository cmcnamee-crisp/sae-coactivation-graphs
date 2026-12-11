"""ising_train/data.py — binary activation matrices for Ising fitting, plus a
synthetic ground-truth sampler for smoke tests.

WHAT IT READS
-------------
`load_layer_binary()` reads the PER-TOKEN sparse activation dump
(`sparse_acts.py` shard format, written by `setup/dump_sparse_acts.py`). The
pseudolikelihood fit needs the actual joint sample s^(t), not just pairwise
counts.

ENCODING CONVENTION
--------------------
Data loaded here is kept in {0,1} (firing indicator), NOT the paper's
{-1,+1} spin convention. This is deliberate — see `lasso_path.py`'s
module docstring for the reparameterization that lets a {0,1}-coded sparse
logistic regression recover the {-1,+1} coupling matrix J without ever
densifying the design matrix. `synthetic_ising_sample()` below samples in the
true {-1,+1} model (so the smoke tests have an unambiguous ground-truth J)
and returns both the spins and the {0,1} indicator actually consumed by the
estimators.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import sparse

# Sibling import: these are scripts in a plain directory, not a package.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sparse_acts import (N_FEATURES, n_features, read_manifest,  # noqa: E402
                         load_shard, load_stats)

ALIVE_LO = 3e-4    # same convention as betweenness_stability.phi_matrix / sparse_acts.alive_mask
ALIVE_HI = 0.99


# ── real data: per-token binary matrix from the sparse activation dump ───────
def alive_indices_for_layer(shard_dir: str | Path, layer: int,
                             alive_lo: float = ALIVE_LO,
                             alive_hi: float = ALIVE_HI) -> np.ndarray:
    """Alive LOCAL feature indices (0..16383) for one layer, from stats_l{l}.npz."""
    s = load_stats(shard_dir, layer)
    p = s["firing_counts"] / float(s["n_tokens"])
    return np.where((p > alive_lo) & (p < alive_hi))[0]


def load_layer_binary(shard_dir: str | Path, layer: int,
                       alive_lo: float = ALIVE_LO, alive_hi: float = ALIVE_HI,
                       max_shards: Optional[int] = None,
                       ) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Assemble the full-corpus (T, n_alive) {0,1} CSR matrix for one layer.

    Reads every shard's `shard{k:04d}_l{layer:02d}.npz` (indptr/idx/val, see
    sparse_acts.py), thresholds `val > 0` (already guaranteed true for every
    stored entry — the dump only stores nonzero codes — so this is really
    just "restrict columns to the alive set"), and vstacks the per-shard
    blocks. Returned matrix is boolean-valued float32 (0.0/1.0), NOT the raw
    fp16 activation magnitude — Eq. 4 in the paper only uses the firing sign.

    `max_shards` truncates the corpus (for a quick local test against a
    partial download); omit for the full corpus.
    """
    man = read_manifest(shard_dir)
    alive = alive_indices_for_layer(shard_dir, layer, alive_lo, alive_hi)
    # WIDTH COMES FROM THE DUMP'S MANIFEST, not from the module constant.
    # Sizing this map with a hardcoded 16,384 against a 65k dump would index
    # out of bounds at best and, once the alive mask is also mis-sized, quietly
    # drop every feature above 16,383 at worst.
    W = n_features(shard_dir)
    col_of_local = -np.ones(W, dtype=np.int64)
    col_of_local[alive] = np.arange(len(alive))

    n_shards = man["n_shards"] if max_shards is None else min(max_shards, man["n_shards"])
    blocks = []
    for s in range(n_shards):
        indptr, idx, val = load_shard(shard_dir, s, layer)
        n_rows = len(indptr) - 1
        # keep only alive columns; remap to the dense 0..n_alive-1 index space
        keep = col_of_local[idx.astype(np.int64)] >= 0
        new_col = col_of_local[idx[keep].astype(np.int64)]
        # rebuild indptr for the filtered entries (row-by-row counts)
        row_of_entry = np.repeat(np.arange(n_rows), np.diff(indptr))[keep]
        new_indptr = np.zeros(n_rows + 1, dtype=np.int64)
        np.add.at(new_indptr[1:], row_of_entry, 1)
        np.cumsum(new_indptr, out=new_indptr)
        data = np.ones(new_col.shape[0], dtype=np.float32)
        blocks.append(sparse.csr_matrix((data, new_col, new_indptr),
                                        shape=(n_rows, len(alive))))
    X = sparse.vstack(blocks, format="csr")
    return X, alive


# ── synthetic ground truth for smoke tests (no GPU, no hub, no cluster) ──────
def sample_planted_ising(n: int, J: np.ndarray, h: np.ndarray, n_samples: int,
                          n_chains: int = 200, burn_in: int = 200,
                          thin: int = 5, rng: Optional[np.random.Generator] = None,
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Gibbs-sample the TRUE {-1,+1} pairwise Ising model p(s) ~ exp(sum J_ij
    s_i s_j + sum h_i s_i), for validating the estimators against a known J.

    Runs `n_chains` independent chains in parallel (vectorized over chains,
    sequential over sites — the standard systematic-scan Gibbs sweep), and
    collects one sample from every chain every `thin` sweeps after `burn_in`.
    Small-n only (this is a test fixture, not a sampler meant to scale to
    16,384 nodes): n ~ 50-200 is the intended range.

    Returns (S, X): S is the true {-1,+1} sample matrix (n_samples, n); X is
    the {0,1} indicator `(S+1)/2` in the same encoding the real pipeline uses.
    """
    rng = rng or np.random.default_rng(0)
    s = rng.choice([-1.0, 1.0], size=(n_chains, n)).astype(np.float32)
    order = np.arange(n)
    collected = []
    n_sweeps = burn_in + thin * int(np.ceil(n_samples / n_chains))
    for sweep in range(n_sweeps):
        rng.shuffle(order)
        for i in order:
            u = h[i] + s @ J[:, i]              # (n_chains,) effective field
            p1 = 1.0 / (1.0 + np.exp(-2.0 * u))  # P(s_i = +1 | rest)
            s[:, i] = np.where(rng.random(n_chains) < p1, 1.0, -1.0)
        if sweep >= burn_in and (sweep - burn_in) % thin == 0:
            collected.append(s.copy())
    S = np.concatenate(collected, axis=0)[:n_samples]
    X = (S + 1.0) / 2.0
    return S, X


def planted_block_J(n: int, block_sizes: dict, rng: Optional[np.random.Generator] = None,
                     ) -> np.ndarray:
    """Build a small planted J with named blocks for the capture-vs-tiling
    smoke test: `block_sizes = {"capture": (lo, hi, +0.3), "tiling": (lo, hi, -0.3)}`
    (index ranges [lo, hi) get all-pairs coupling of the given sign/magnitude;
    everything outside any block is 0, i.e. no spurious edges to recover).
    """
    rng = rng or np.random.default_rng(0)
    J = np.zeros((n, n), dtype=np.float32)
    for lo, hi, val in block_sizes.values():
        idx = np.arange(lo, hi)
        J[np.ix_(idx, idx)] = val
    np.fill_diagonal(J, 0.0)
    J = np.triu(J, 1)
    J = J + J.T
    return J


# ── submit-time helper: the SLURM array bound ────────────────────────────────
def array_bound(shard_dir, layer, node_chunk, alive_lo=ALIVE_LO,
                alive_hi=ALIVE_HI):
    """-> (n_alive, n_tasks, "0-<last>") for `sbatch --array=`.

    Must be computed per layer at SUBMIT time, never hardcoded. The array size
    is ceil(n_ALIVE / chunk), not ceil(16384 / chunk): node indices are
    positions in the alive array. At L20, n_alive=15,784 -> 79 tasks (0-78),
    where the SAE width would wrongly give 82 and leave tasks 79-81 each
    allocating 32 GB, loading a 350 MB matrix, and fitting zero nodes.
    Reads only stats_l{layer}.npz, so it is instant.
    """
    n_alive = len(alive_indices_for_layer(shard_dir, layer, alive_lo, alive_hi))
    n_tasks = int(np.ceil(n_alive / node_chunk))
    return n_alive, n_tasks, f"0-{n_tasks - 1}"


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="print the array bound for a node-chunked fit")
    ap.add_argument("--shard_dir", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--node_chunk", type=int, default=200)
    a = ap.parse_args()
    n_alive, n_tasks, spec = array_bound(a.shard_dir, a.layer, a.node_chunk)
    print(f"layer {a.layer}: n_alive={n_alive}, chunk={a.node_chunk} -> "
          f"{n_tasks} tasks")
    print(f"--array={spec}")
