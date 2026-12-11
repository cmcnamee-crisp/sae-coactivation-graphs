#!/usr/bin/env python3
"""setup/inspect_acts.py — did the activation dump come out right?

Run this after the dump and BEFORE spending CPU-hours on a fit. Every number
printed is one you would otherwise discover was wrong by reading a strange
graph three days later.

    python setup/inspect_acts.py --shard_dir results/acts_gemma-2-2b_pile --layer 14

WHAT IT CHECKS, AND WHAT EACH FAILURE MEANS
  manifest present / complete   a half-written dump: the job died before the
                                manifest, so n_shards is unknown and every
                                downstream loader will silently read fewer
  token count vs requested      short dump = the stream ran out (a rare subset
                                filter) or the job hit its wall clock
  pile acceptance rate          with --pile_subset, how many rows were read to
                                get the kept ones. A rate near 0 means the
                                subset name does not match any row's
                                meta.pile_set_name -- check the spelling
  firing rates                  the distribution that decides the alive band.
                                If almost nothing is inside [ALIVE_LO,
                                ALIVE_HI], the graph will have almost no nodes
  dead / saturated features     a feature on at EVERY token is not a feature,
                                it is a bias term, and it couples to everything
  nnz per token                 ~88/layer on gemma-2-2b 16k. An order of
                                magnitude off means the SAE or the hook is
                                wrong, not that the text was unusual
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sparse_acts import load_stats, n_features, read_manifest  # noqa: E402

OK, WARN, FAIL = "  ok  ", " warn ", " FAIL "
_bad = 0


def say(status: str, name: str, detail: str = "") -> None:
    global _bad
    if status == FAIL:
        _bad += 1
    print(f"[{status}] {name}" + (f"\n         {detail}" if detail else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard_dir", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--alive_lo", type=float, default=3e-4)
    ap.add_argument("--alive_hi", type=float, default=0.99)
    ap.add_argument("--expect_tokens", type=int, default=None)
    args = ap.parse_args()

    d = Path(args.shard_dir)
    print("=" * 72)
    print(f"INSPECT  {d}  layer {args.layer}")
    print("=" * 72)

    mp = d / "manifest.json"
    if not mp.exists():
        say(FAIL, "manifest.json", f"missing from {d}. The dump did not finish; "
            "re-run it (it resumes from its shards).")
        return 1
    man = read_manifest(d)
    say(OK, "manifest.json", f"{man.get('n_shards')} shards, "
        f"{man.get('n_tokens'):,} tokens, model={man.get('model')}")

    # ── provenance the manifest carries ──────────────────────────────────────
    sub = man.get("pile_subset")
    say(OK, "corpus", f"subset={sub or '<whole pile>'}  max_seq_len={man.get('max_seq_len')}")
    if sub:
        seen, kept = man.get("pile_rows_seen"), man.get("pile_rows_kept")
        rate = man.get("pile_accept_rate")
        if rate is None or not seen:
            say(WARN, "subset accounting", "manifest predates the counters")
        elif rate < 1e-4:
            say(FAIL, "subset accounting",
                f"kept {kept:,} of {seen:,} rows ({rate:.2%}). Almost nothing "
                f"matched {sub!r} — check the spelling against meta.pile_set_name.")
        else:
            say(OK, "subset accounting",
                f"kept {kept:,} of {seen:,} rows ({rate:.2%}) — "
                f"{1/rate:.0f} rows read per row used")

    n_tok = int(man.get("n_tokens", 0))
    want = args.expect_tokens
    if want:
        frac = n_tok / want
        say(OK if frac >= 0.99 else (WARN if frac >= 0.90 else FAIL),
            "token count", f"{n_tok:,} of {want:,} requested ({frac:.1%})")

    layers = man.get("layers", [])
    if args.layer not in layers:
        say(FAIL, "layer present", f"layer {args.layer} not in dump (has {layers})")
        return 1
    say(OK, "layer present", f"layer {args.layer} of {len(layers)} dumped")

    # ── firing rates and the alive band ──────────────────────────────────────
    try:
        fire, _ = load_stats(d, args.layer)
    except Exception as e:
        say(FAIL, "per-feature stats", f"{type(e).__name__}: {e}")
        return 1
    W = n_features(d)
    rate = np.asarray(fire, dtype=np.float64) / max(n_tok, 1)

    dead = int((rate == 0).sum())
    below = int(((rate > 0) & (rate < args.alive_lo)).sum())
    alive = int(((rate >= args.alive_lo) & (rate <= args.alive_hi)).sum())
    above = int((rate > args.alive_hi).sum())

    say(OK, "dictionary width", f"{W:,} features")
    say(OK if alive > 0.5 * W else WARN, "alive band",
        f"{alive:,} of {W:,} ({alive/W:.1%}) inside [{args.alive_lo}, {args.alive_hi}] "
        f"— these are the GRAPH NODES\n"
        f"         dead (rate 0): {dead:,}   below LO: {below:,}   above HI: {above:,}")
    if alive < 1000:
        say(FAIL, "node count",
            f"only {alive:,} nodes. At 1M tokens a feature needs >= "
            f"{args.alive_lo * n_tok:.0f} firings to clear ALIVE_LO; a short dump "
            f"pushes the rare tail below it. Either dump more tokens or lower "
            f"--alive_lo (and say so, because the band is part of the graph's identity).")

    if above:
        idx = np.argsort(-rate)[:5]
        say(WARN, "saturated features",
            f"{above} above {args.alive_hi}: " +
            ", ".join(f"f{int(i)}@{rate[i]:.3f}" for i in idx))

    q = np.percentile(rate[rate > 0], [50, 90, 99, 99.9])
    say(OK, "firing-rate quantiles (nonzero)",
        f"p50={q[0]:.2e}  p90={q[1]:.2e}  p99={q[2]:.2e}  p99.9={q[3]:.2e}")

    nnz = float(fire.sum())
    per_tok = nnz / max(n_tok, 1)
    say(OK if 10 <= per_tok <= 400 else WARN, "nnz per token (this layer)",
        f"{per_tok:.1f}  (gemma-2-2b 16k measures ~88)")

    # ── what the fit will cost ───────────────────────────────────────────────
    print("-" * 72)
    print(f"The Ising fit will have {alive:,} nodes and {n_tok:,} rows.")
    print(f"Design nnz ~ {nnz:.3e}; at 4 B/nnz the binary matrix is "
          f"~{nnz * 4 / 1024**3:.2f} GiB resident.")
    print("=" * 72)
    print(f"{'FAILED' if _bad else 'OK'}: {_bad} failure(s)")
    if not _bad:
        print("\nNEXT: bash ising_train/run_layer.sh   (fit the graph)")
    return 1 if _bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
