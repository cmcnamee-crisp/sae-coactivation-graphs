"""sparse_acts.py — the concatenated sparse SAE-activation record.

THE OBJECT
---------------------------
One binary/valued matrix

    A  :  T tokens  x  (L * 16384) global features,      g = l * 16384 + f

i.e. for every token, ONE sparse vector holding that token's SAE code at every
layer, concatenated. Measured density is 0.48% on 2b (L0=79/layer x 26) and
0.72% on 9b (118 x 42), so the whole 500k-token record is 1.9 GB (2b) /
4.6 GB (9b) with uint16 local indices. Every co-activation statistic in the
cross-layer project is then a slice of A^T A.

WHY THE PHYSICAL LAYOUT IS COLUMN-PARTITIONED
---------------------------------------------
A is stored as one CSR shard PER (shard, layer) rather than as a single wide
CSR. It is the same logical matrix -- a column partition on the layer axis --
but every consumer we have reads a LAYER GROUP, not all layers:

    pilot            reads 3 of 26 layers
    block-pair sweep reads 2 layer groups at a time
    within-layer     reads 1 layer

A single wide CSR forces a full 1.9 GB read (and a filter) to get 3 layers;
the partition reads 3/26 of it. `load_concat()` reassembles the wide global-id
view on demand for anything that genuinely wants it, so the mental model and
the bytes on disk stay in sync.

ROW ALIGNMENT IS THE LOAD-BEARING INVARIANT
-------------------------------------------
Row r of shard s means THE SAME TOKEN in every layer's file. It is guaranteed
by construction (one forward pass, one token counter, all layers flushed at the
same boundary) and re-checked by `assert_aligned()`. If it ever breaks, every
cross-layer phi is silently garbage -- there is no downstream symptom.

FILES
-----
    <dir>/manifest.json                  layers, n_tokens, shard boundaries, meta
    <dir>/shard{k:04d}_l{l:02d}.npz      indptr int32, idx uint16, val float16
    <dir>/stats_l{l:02d}.npz             firing_counts, act_sum, act_sq_sum, n_tokens

`stats_*` are accumulated during the dump so that firing rates (and hence the
alive mask and the phi denominator) never require a second pass over A.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# ── SAE WIDTH ────────────────────────────────────────────────────────────────
# This is the DEFAULT and the LEGACY value, not "the" width. Every dump written
# before 2026-09-11 is 16,384-wide and records nothing else; every dump written
# after records `n_features_per_layer` in its manifest, and readers take it from
# there via `n_features()`.
#
# *** DO NOT EDIT THIS NUMBER TO CHANGE WIDTH. *** It is not only a writer
# constant: `load_concat` packs global ids as `l*N_FEATURES + f`, and
# `ising_train/data.py` sizes its local->column map with it. Changing it in place
# would silently REINTERPRET every 16k shard already on disk — the same class of
# failure as the manifest overwrite that made the 26-layer artefacts
# untrustworthy after the 2026-07-27 cleanup. Pass the width instead; it travels
# in the manifest, so each dump is self-describing and the two cannot be mixed.
N_FEATURES = 16_384

# THE HARD CEILING OF THIS FILE FORMAT. `idx` is stored as uint16, which holds
# 0..65,535 — so a 65,536-wide SAE fits EXACTLY, with zero headroom, and 262k or
# 524k would silently wrap to garbage with no error anywhere. `ShardWriter.add`
# asserts this rather than trusting it. Widening past 2^16 means changing the
# on-disk dtype (uint32 doubles the index bytes), which is a format change, not
# a parameter change.
MAX_N_FEATURES = 65_536


# ── writing ───────────────────────────────────────────────────────────────────
class ShardWriter:
    """Buffers one shard's worth of rows for one layer, then flushes to npz.

    Indices are uint16 LOCAL feature ids (0..n_features-1). The global id is
    recovered as l * n_features + idx; storing it locally halves the index bytes
    and costs one add at read time.

    `n_features` defaults to 16,384 so that every existing call site keeps its
    exact behaviour. Pass 65_536 for the 65k SAEs — and note the uint16 ceiling
    documented at MAX_N_FEATURES, which that width sits exactly on.
    """

    def __init__(self, out_dir: str | Path, layer: int,
                 n_features: int = N_FEATURES):
        if not 0 < n_features <= MAX_N_FEATURES:
            raise ValueError(
                f"n_features={n_features} does not fit the uint16 index this "
                f"format stores (max {MAX_N_FEATURES}). Widening past 2^16 "
                f"requires changing the on-disk index dtype.")
        self.dir = Path(out_dir)
        self.layer = layer
        self.n_features = int(n_features)
        self.reset()
        self.fire = np.zeros(self.n_features, dtype=np.float64)
        self.act_sum = np.zeros(self.n_features, dtype=np.float64)
        self.act_sq = np.zeros(self.n_features, dtype=np.float64)
        self.n_tokens_total = 0

    def reset(self):
        self._idx: list[np.ndarray] = []
        self._val: list[np.ndarray] = []
        self._counts: list[int] = []

    def add(self, z: np.ndarray):
        """z: (B, n_features) float32 SAE codes for B tokens, this layer."""
        if z.shape[1] != self.n_features:
            raise ValueError(
                f"this writer was built for {self.n_features} features but got "
                f"codes of width {z.shape[1]}. A width mismatch here writes a "
                f"shard whose indices mean something different from its stats, "
                f"and nothing downstream can detect it.")
        zb = z > 0
        self.fire += zb.sum(0)
        self.act_sum += z.sum(0, dtype=np.float64)
        self.act_sq += (z.astype(np.float64) ** 2).sum(0)
        self.n_tokens_total += z.shape[0]
        rows, cols = np.nonzero(zb)
        self._idx.append(cols.astype(np.uint16))
        self._val.append(z[rows, cols].astype(np.float16))
        self._counts.append(z.shape[0])
        # per-row nnz, for indptr
        self._counts[-1] = z.shape[0]
        if not hasattr(self, "_rownnz"):
            self._rownnz = []
        self._rownnz.append(np.bincount(rows, minlength=z.shape[0]))

    def flush(self, shard_id: int) -> int:
        rownnz = np.concatenate(self._rownnz)
        indptr = np.zeros(len(rownnz) + 1, dtype=np.int64)
        np.cumsum(rownnz, out=indptr[1:])
        np.savez(
            self.dir / f"shard{shard_id:04d}_l{self.layer:02d}.npz",
            indptr=indptr.astype(np.int64),
            idx=np.concatenate(self._idx),
            val=np.concatenate(self._val),
        )
        n_rows = len(rownnz)
        self.reset()
        self._rownnz = []
        return n_rows

    def restore_stats(self) -> bool:
        """Reload this layer's accumulators from stats_l<L>.npz, for RESUME.

        `fire`, `act_sum`, `act_sq` and `n_tokens_total` are running sums over
        every token seen, so a preempted job can pick them up exactly where it
        stopped — but ONLY if they were saved at the same shard boundary the
        shard files stop at. `dump_sparse_acts` writes the stats and the
        checkpoint together at every flush for that reason; restoring stats that
        are ahead of or behind the shards would double-count or drop tokens and
        nothing downstream would notice.

        Returns False when there is nothing to resume from.
        """
        p = self.dir / f"stats_l{self.layer:02d}.npz"
        if not p.exists():
            return False
        z = np.load(p)
        got = int(z["n_features"]) if "n_features" in z.files else N_FEATURES
        if got != self.n_features:
            raise ValueError(
                f"stats_l{self.layer:02d}.npz holds {got} features but this "
                f"writer is built for {self.n_features}. Refusing to resume a "
                f"dump of a different width into this one.")
        self.fire = z["firing_counts"].astype(np.float64)
        self.act_sum = z["act_sum"].astype(np.float64)
        self.act_sq = z["act_sq_sum"].astype(np.float64)
        self.n_tokens_total = int(z["n_tokens"])
        return True

    def save_stats(self):
        np.savez(
            self.dir / f"stats_l{self.layer:02d}.npz",
            firing_counts=self.fire,
            act_sum=self.act_sum,
            act_sq_sum=self.act_sq,
            n_tokens=self.n_tokens_total,
            n_features=self.n_features,
        )


# ── reading ───────────────────────────────────────────────────────────────────
def read_manifest(shard_dir: str | Path) -> dict:
    with open(Path(shard_dir) / "manifest.json") as f:
        return json.load(f)


def n_features(shard_dir: str | Path) -> int:
    """The SAE width of THIS dump, from its manifest.

    *** ALWAYS USE THIS RATHER THAN THE MODULE CONSTANT. *** A dump is
    self-describing; the constant is only a fallback for the pre-2026-09-11 16k
    dumps, which predate the field. Reading a 65k dump with the constant would
    mis-size every alive mask and mis-pack every global id, and would do it
    silently.
    """
    man = read_manifest(shard_dir)
    return int(man.get("n_features_per_layer", N_FEATURES))


def load_shard(shard_dir: str | Path, shard_id: int, layer: int):
    """-> (indptr int64 (n_rows+1,), idx uint16 (nnz,), val float16 (nnz,))"""
    d = np.load(Path(shard_dir) / f"shard{shard_id:04d}_l{layer:02d}.npz")
    return d["indptr"], d["idx"], d["val"]


def load_stats(shard_dir: str | Path, layer: int) -> dict:
    d = np.load(Path(shard_dir) / f"stats_l{layer:02d}.npz")
    return {k: d[k] for k in d.files}


def firing_rate(shard_dir: str | Path, layer: int) -> np.ndarray:
    s = load_stats(shard_dir, layer)
    return s["firing_counts"] / float(s["n_tokens"])


def alive_mask(shard_dir: str | Path, layer: int,
               alive_lo: float = 3e-4, alive_hi: float = 0.99) -> np.ndarray:
    """Same convention as betweenness_stability.phi_matrix. Returns INDICES."""
    p = firing_rate(shard_dir, layer)
    return np.where((p > alive_lo) & (p < alive_hi))[0]


def load_concat(shard_dir: str | Path, layers: list[int], shard_id: int):
    """The wide view: one CSR block with GLOBAL column ids g = l*W + f, where W
    is THIS DUMP'S width, read from its manifest (not the module constant).

    Returns a scipy.sparse.csr_matrix of shape (n_rows, len(layers)*W) whose
    column j corresponds to global feature `layers[j // W] * W + j % W`.
    Columns within a row come out sorted (layer-major), because the
    layers are concatenated in ascending order and each layer's own indices are
    already sorted by np.nonzero.

    This is the object described at the top of the file. Nothing in the hot path
    uses it -- the block sweep works layer-pair at a time -- but it is what the
    format MEANS, and `verify_concat_matches_blocks()` checks the two agree.
    """
    from scipy.sparse import csr_matrix

    W = n_features(shard_dir)
    layers = sorted(layers)
    parts = [load_shard(shard_dir, shard_id, l) for l in layers]
    n_rows = len(parts[0][0]) - 1
    for indptr, _, _ in parts:
        if len(indptr) - 1 != n_rows:
            raise ValueError("row-count mismatch across layers in this shard "
                             "-- the alignment invariant is broken")

    rownnz = np.zeros(n_rows, dtype=np.int64)
    for indptr, _, _ in parts:
        rownnz += np.diff(indptr)
    out_indptr = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(rownnz, out=out_indptr[1:])

    nnz = int(out_indptr[-1])
    out_idx = np.empty(nnz, dtype=np.int32)
    out_val = np.empty(nnz, dtype=np.float32)

    cursor = out_indptr[:-1].copy()
    for k, (indptr, idx, val) in enumerate(parts):
        off = k * W
        counts = np.diff(indptr)
        # destination slots for this layer's entries, row by row
        dest = np.repeat(cursor, counts) + (
            np.arange(len(idx)) - np.repeat(indptr[:-1], counts))
        out_idx[dest] = idx.astype(np.int32) + off
        out_val[dest] = val.astype(np.float32)
        cursor += counts

    return csr_matrix((out_val, out_idx, out_indptr),
                      shape=(n_rows, len(layers) * W))


def assert_aligned(shard_dir: str | Path, layers: list[int]):
    """Every layer must report identical row counts in every shard."""
    man = read_manifest(shard_dir)
    for s, expect in enumerate(man["shard_rows"]):
        for l in layers:
            indptr, _, _ = load_shard(shard_dir, s, l)
            got = len(indptr) - 1
            if got != expect:
                raise AssertionError(
                    f"shard {s} layer {l}: {got} rows, manifest says {expect}. "
                    "Row alignment across layers is broken; every cross-layer "
                    "phi computed from this dump would be silently wrong.")
    return True
