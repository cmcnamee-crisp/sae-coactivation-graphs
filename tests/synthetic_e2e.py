#!/usr/bin/env python3
"""tests/synthetic_e2e.py — the CPU half of the pipeline on data with a known answer.

    python tests/synthetic_e2e.py            # ~1-3 minutes on a laptop

No GPU, no model, no network. It writes a fake activation dump in the real shard
format, with mutually exclusive (ME) cliques PLANTED in it, then runs the real
scripts on it:

    lambda_sweep.py (whole layer)        -> J
    lambda_sweep.py --node_part i/2 x2   -> merge_node_shards.py -> J'
    me_pairs.py, me_cliques.py           on J

and checks that
  1. the split-and-merged graph is IDENTICAL to the single-process one (the
     SLURM path and the local path produce the same graph);
  2. every planted ME pair is recovered as a negative coupling;
  3. the ME selection recovers the planted cliques at FDR 0.05.

THE PLANTED STRUCTURE. Each token belongs to one of several "contexts". A
context switches on a shared set of features and EXACTLY ONE member of its ME
clique (e.g. one digit out of four), chosen at random. So clique members never
co-fire, and they share their co-activation neighbourhood: the definition of an
ME pair the paper uses. Background features fire independently.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "setup"))
from sparse_acts import ShardWriter  # noqa: E402

LAYER = 0
N_FEAT = 512                # "SAE width"; fits the uint16 format trivially
T = 60_000                  # tokens
SHARD = 10_000
N_CTX, K, N_SHARED = 6, 4, 6
LAM = "1e-3,4e-4"


def make_dump(out: Path, seed: int = 0):
    rng = np.random.default_rng(seed)
    feats = rng.permutation(N_FEAT)
    cliques, shared, ptr = [], [], 0
    for _ in range(N_CTX):
        cliques.append(feats[ptr:ptr + K].tolist()); ptr += K
        shared.append(feats[ptr:ptr + N_SHARED].tolist()); ptr += N_SHARED
    background = feats[ptr:ptr + 250]
    bg_rate = rng.uniform(0.002, 0.05, len(background))

    writer = ShardWriter(out, LAYER, n_features=N_FEAT)
    rows, sid = [], 0
    for s0 in range(0, T, SHARD):
        b = min(SHARD, T - s0)
        z = np.zeros((b, N_FEAT), np.float32)
        ctx = rng.integers(-1, N_CTX, b)            # -1 = no context
        for c in range(N_CTX):
            on = np.where(ctx == c)[0]
            for f in shared[c]:                     # shared neighbourhood, noisy
                hit = on[rng.random(len(on)) < 0.8]
                z[hit, f] = rng.uniform(0.5, 2.0, len(hit))
            pick = rng.integers(0, K, len(on))      # exactly one clique member
            for m in range(K):
                hit = on[pick == m]
                z[hit, cliques[c][m]] = rng.uniform(0.5, 2.0, len(hit))
        for f, r in zip(background, bg_rate):
            hit = np.where(rng.random(b) < r)[0]
            z[hit, f] = rng.uniform(0.1, 1.0, len(hit))
        writer.add(z)
        rows.append(writer.flush(sid)); sid += 1
    writer.save_stats()
    (out / "manifest.json").write_text(json.dumps(dict(
        layers=[LAYER], n_tokens=int(sum(rows)), n_shards=sid, shard_rows=rows,
        mode="synthetic", n_features_per_layer=N_FEAT, sae_width="synthetic")))
    return cliques


def run(*args):
    cmd = [sys.executable, *map(str, args)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:]); print(r.stderr[-3000:])
        raise SystemExit(f"FAILED: {' '.join(cmd)}")
    return r.stdout + r.stderr


def load(path):
    z = np.load(path, allow_pickle=False)
    from scipy import sparse
    J = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    return J, z["alive_idx"]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="coact_e2e_"))
    try:
        acts, g1, g2 = tmp / "acts", tmp / "graph", tmp / "graph_merged"
        acts.mkdir()
        cliques = make_dump(acts)
        print(f"[1/4] synthetic dump: {T:,} tokens, {N_CTX} planted ME cliques of {K}")

        common = ["--shard_dir", acts, "--layer", LAYER, "--lam_grid", LAM,
                  "--n_jobs", 2, "--chunk", 100, "--mem_budget_gb", 4]
        run("ising_train/lambda_sweep.py", *common, "--out_dir", g1)
        for i in range(2):
            run("ising_train/lambda_sweep.py", *common, "--out_dir", f"{g2}_p{i}",
                "--node_part", f"{i}/2")
        run("ising_train/merge_node_shards.py", "--layer", LAYER, "--out_dir", g2,
            "--shards", f"{g2}_p0", f"{g2}_p1")
        print("[2/4] fitted whole-layer and 2-part split + merge")

        f1 = sorted(g1.glob(f"J_l{LAYER}_lam*.npz"))
        f2 = sorted(g2.glob(f"J_l{LAYER}_lam*.npz"))
        assert len(f1) == len(f2) == 2, (f1, f2)
        for a, b in zip(f1, f2):
            Ja, ia = load(a); Jb, ib = load(b)
            assert np.array_equal(ia, ib), "alive sets differ"
            d = abs(Ja - Jb)
            assert Ja.nnz == Jb.nnz and (d.max() if d.nnz else 0) < 1e-9, \
                f"split+merge != whole-layer fit ({a.name}: {Ja.nnz} vs {Jb.nnz} nnz)"
        print("      split + merge is identical to the single-process fit")

        J, alive = load(next(p for p in f1 if float(np.load(p)["lam"]) == 4e-4))
        pos = {int(f): i for i, f in enumerate(alive)}
        neg_found = total = 0
        for c in cliques:
            for a in range(K):
                for b in range(a + 1, K):
                    total += 1
                    neg_found += J[pos[c[a]], pos[c[b]]] < 0
        assert neg_found == total, f"only {neg_found}/{total} planted pairs negative"
        print(f"[3/4] all {total} planted ME pairs carry a negative coupling")

        out = run("graph_analysis/me_pairs.py", "--graph_dir", g1, "--layer", LAYER,
                  "--lam", 4e-4, "--out", tmp / "me", "--n_null_pairs", 20000)
        run("graph_analysis/me_cliques.py", "--graph_dir", g1, "--layer", LAYER,
            "--lam", 4e-4, "--pairs_json", tmp / "me" / "me_pairs.json",
            "--out", tmp / "cl")
        found = {frozenset(q["members"]) for q in
                 json.loads((tmp / "cl" / "me_cliques.json").read_text())["cliques"]}
        want = {frozenset(c) for c in cliques}
        hit = len(want & found)
        assert hit >= N_CTX - 1, f"recovered {hit}/{N_CTX} planted cliques exactly"
        print(f"[4/4] ME selection recovered {hit}/{N_CTX} planted cliques exactly")
        print("\nSYNTHETIC END-TO-END PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
