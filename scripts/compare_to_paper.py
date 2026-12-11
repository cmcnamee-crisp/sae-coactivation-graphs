#!/usr/bin/env python3
"""scripts/compare_to_paper.py — set one reproduced layer beside the paper's numbers.

    python scripts/compare_to_paper.py --model gemma-2-2b --layer 12 \
        --graph_dir results/graphs_gemma-2-2b_pile/l12
    python scripts/compare_to_paper.py --model gemma-2-2b --all \
        --graphs_root results/graphs_gemma-2-2b_pile        # every layer present

Reads the lambda = 4e-4 graph, `analysis/me_pairs/me_pairs.json` and
`analysis/me_cliques/me_cliques.json`, and compares them with
reference/paper_graphs_lam4e-4.tsv: the numbers behind the paper's figures for
all 112 (model, layer) graphs.

WHAT TO EXPECT. The corpus, the alive band and the estimator are deterministic,
so the token count and the alive node set should match exactly. The fit is a
convex problem solved to a tolerance, in parallel, on a particular machine:
re-running it gives the same graph up to solver tolerance, which moves a small
number of near-zero edges in and out. Edge counts and degrees should land
within a percent or two. The ME selection is deterministic GIVEN a graph (fixed
seed), but its threshold is a rank statistic over the graph's negative pairs,
so a graph that differs slightly selects a slightly different set: expect the
ME pair and clique counts within ~10%, and the same large cliques.

The tolerances below encode that. A column outside its tolerance is flagged,
not failed; --strict makes any flag a non-zero exit.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "graph_analysis"))
from graph_io import find_J, load_J  # noqa: E402

REF = ROOT / "reference" / "paper_graphs_lam4e-4.tsv"

# column -> (relative tolerance, absolute tolerance). Flag if BOTH are exceeded.
TOL = {
    "n_tokens":          (0.0,   0),
    "n_alive":           (0.0,   0),
    "n_edges":           (0.02,  0),
    "mean_degree":       (0.02,  0),
    "frac_negative":     (0.05,  0.0005),
    "and_retention":     (0.02,  0.005),
    "n_neg_edges":       (0.05,  0),
    "n_me_pairs":        (0.10,  10),
    "threshold":         (0.03,  0.1),
    "n_maximal_cliques": (0.10,  10),
    "n_cliques_ge3":     (0.20,  5),
    "largest_clique":    (0.0,   1),
}
ALIASES = {"2b": "gemma-2-2b", "9b": "gemma-2-9b", "gpt2": "gpt2-small",
           "llama": "llama-3.1-8b", "8b": "llama-3.1-8b"}


def load_reference():
    out = {}
    with open(REF) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            out[(r["model"], int(r["layer"]))] = {
                k: float(v) for k, v in r.items() if k not in ("model", "layer")}
    return out


def measure(graph_dir, layer, lam, analysis_dir=None):
    J, p, meta = load_J(find_J(graph_dir, layer, lam, log=lambda *a: None))
    n = J.shape[0]
    n_edges = J.nnz // 2
    got = dict(n_tokens=meta.get("n_tokens"), n_alive=n, n_edges=n_edges,
               mean_degree=2 * n_edges / n,
               frac_negative=float((J.data < 0).mean()) if J.nnz else float("nan"),
               and_retention=meta.get("and_retention"),
               n_neg_edges=int((J.data < 0).sum() // 2))
    adir = Path(analysis_dir or Path(graph_dir) / "analysis")
    pj = adir / "me_pairs" / "me_pairs.json"
    if pj.exists():
        s = json.loads(pj.read_text())
        got.update(n_me_pairs=s["n_selected"], threshold=s["threshold"])
    cj = adir / "me_cliques" / "me_cliques.json"
    if cj.exists():
        c = json.loads(cj.read_text())
        ks = [q["k"] for q in c["cliques"]]
        got.update(n_maximal_cliques=c.get("n_cliques", len(ks)),
                   n_cliques_ge3=sum(k >= 3 for k in ks),
                   largest_clique=max(ks, default=0))
    return got


def compare(model, layer, got, ref):
    flags = 0
    print(f"\n{model}  layer {layer}")
    print(f"  {'quantity':18s} {'paper':>12s} {'yours':>12s} {'diff':>9s}")
    for k, (rt, at) in TOL.items():
        if k not in ref:
            continue
        a = ref[k]
        b = got.get(k)
        if b is None:
            print(f"  {k:18s} {a:12.6g} {'—':>12s}")
            continue
        d = b - a
        rel = abs(d) / abs(a) if a else (0.0 if d == 0 else float("inf"))
        bad = rel > rt and abs(d) > at
        flags += bad
        rs = f"{100 * d / a:+.2f}%" if a else f"{d:+.3g}"
        print(f"  {k:18s} {a:12.6g} {float(b):12.6g} {rs:>9s}"
              + ("   <-- outside tolerance" if bad else ""))
    return flags


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--layer", type=int)
    ap.add_argument("--graph_dir")
    ap.add_argument("--analysis_dir")
    ap.add_argument("--all", action="store_true",
                    help="every l<L>/ directory under --graphs_root")
    ap.add_argument("--graphs_root")
    ap.add_argument("--lam", type=float, default=4e-4)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    model = ALIASES.get(args.model, args.model)
    ref = load_reference()

    jobs = []
    if args.all:
        root = Path(args.graphs_root or f"results/graphs_{model}_pile")
        for d in sorted(root.glob("l*"), key=lambda p: int(p.name[1:]) if p.name[1:].isdigit() else -1):
            if d.name[1:].isdigit():
                jobs.append((int(d.name[1:]), d, None))
    else:
        if args.layer is None or not args.graph_dir:
            ap.error("--layer and --graph_dir are required (or --all)")
        jobs.append((args.layer, Path(args.graph_dir), args.analysis_dir))

    flags = 0
    for layer, gdir, adir in jobs:
        if (model, layer) not in ref:
            print(f"\n{model} layer {layer}: not in the paper's reference table")
            continue
        try:
            got = measure(gdir, layer, args.lam, adir)
        except Exception as e:                                      # noqa: BLE001
            print(f"\n{model} layer {layer}: could not read ({type(e).__name__}: {e})")
            continue
        flags += compare(model, layer, got, ref[(model, layer)])
    print(f"\n{flags} quantity(ies) outside tolerance"
          + ("" if flags else " — consistent with the paper"))
    return 1 if (flags and args.strict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
