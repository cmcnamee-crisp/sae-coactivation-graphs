#!/usr/bin/env python3
"""graph_analysis/me_cliques.py — every maximal ME clique, and the feature ledger.

    python graph_analysis/me_cliques.py --graph_dir results/graphs_gemma-2-2b_pile/l14 \
        --layer 14 --lam 4e-4
    python graph_analysis/me_cliques.py --selftest

THIS IS THE DELIVERABLE. Everything before it exists to produce this file.

Takes the ME pairs selected at FDR <= 0.05 by me_pairs.py, treats them as the
edges of the ME GRAPH, and enumerates its MAXIMAL cliques -- every set of
features that are pairwise mutually exclusive and that no further feature can be
added to.

LONE PAIRS ARE INCLUDED. A maximal clique of size 2 is an ME pair whose two
features share no common ME partner, and it is a real finding: two features that
compete with each other and with nothing else. Excluding them would silently
restrict the ledger to the features that happen to sit in larger groups. They are
reported as k=2 and can be filtered out downstream with --min_k 3.

WHAT MAXIMAL MEANS HERE, AND WHY A FEATURE APPEARS TWICE
  Maximal cliques overlap. A feature in a 4-clique {a,b,c,d} and also mutually
  exclusive with e (where e is not exclusive with all of b,c,d) belongs to both
  {a,b,c,d} and some clique containing e. That is not a bug and not double
  counting: a feature can compete in more than one contest. The ledger reports
  every maximal clique a feature belongs to, and `n_cliques` per feature is how
  you see it.

READING THE SIZES
  k=2 lone pairs are usually the majority by count. The interesting mass is
  k>=3: a 3-clique required three independent pairwise selections to survive,
  which the FDR calibration has already priced, so it is a much stronger object
  than a single pair at the same threshold.

OUTPUTS, under --out (default <graph_dir>/analysis/me_cliques/)
    LEDGER.md        the artifact to read: every clique, largest first, with its
                     members as SAE feature ids, firing rates and couplings
    me_cliques.tsv   one row per maximal clique, machine-readable
    me_features.tsv  one row per feature: its partners, its cliques, its largest
    me_cliques.json  everything above, structured

*** MEMBERS ARE SAE FEATURE IDS. *** Every id in every output has been mapped
through alive_idx. The alive POSITIONS are carried alongside, named idx_*, for
anything that needs to index back into J.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from graph_io import find_J, load_J, meta_json, write_json  # noqa: E402


def maximal_cliques(edges, max_cliques=None, log=print):
    """Every maximal clique of the undirected graph given by `edges`.

    networkx.find_cliques when importable (Bron-Kerbosch with pivoting, in C-ish
    Python); the explicit fallback is the same algorithm. Enumeration is
    worst-case exponential, so max_cliques stops it rather than letting a job
    run for a day on a pathologically dense ME graph.
    """
    try:
        import networkx as nx
        G = nx.Graph(); G.add_edges_from(edges)
        out = []
        for c in nx.find_cliques(G):
            out.append(sorted(int(v) for v in c))
            if max_cliques and len(out) >= max_cliques:
                log(f"  WARNING: stopped at --max_cliques={max_cliques}; the ME "
                    f"graph is denser than this enumeration expects.")
                break
        return out
    except ImportError:
        pass
    adj = collections.defaultdict(set)
    for a, b in edges:
        adj[a].add(b); adj[b].add(a)
    out = []

    def bk(R, P, X):
        if max_cliques and len(out) >= max_cliques:
            return
        if not P and not X:
            out.append(sorted(R)); return
        u = max(P | X, key=lambda v: len(adj[v] & P))
        for v in list(P - adj[u]):
            bk(R | {v}, P & adj[v], X & adj[v])
            P.discard(v); X.add(v)
    bk(set(), set(adj), set())
    return out


def build(pairs, alive_idx, p, meta, args, log=print):
    """pairs: list of dicts with idx_i, idx_j, J, sim, score (alive positions)."""
    if not pairs:
        raise SystemExit("no ME pairs were selected; nothing to build a ledger from")
    edges = [(q["idx_i"], q["idx_j"]) for q in pairs]
    pair_of = {(min(a, b), max(a, b)): q for (a, b), q in zip(edges, pairs)}
    nodes = sorted({v for e in edges for v in e})
    log(f"  ME graph: {len(nodes):,} features, {len(edges):,} ME pairs")

    cliques = maximal_cliques(edges, max_cliques=args.max_cliques, log=log)
    cliques.sort(key=lambda c: (-len(c), c))
    sizes = collections.Counter(len(c) for c in cliques)
    log(f"  {len(cliques):,} maximal cliques; sizes " +
        ", ".join(f"k={k}: {sizes[k]:,}" for k in sorted(sizes)))

    rows = []
    for cid, c in enumerate(cliques):
        qs = [pair_of[(min(a, b), max(a, b))]
              for ia, a in enumerate(c) for b in c[ia + 1:]
              if (min(a, b), max(a, b)) in pair_of]
        if not qs:
            continue
        J = np.array([q["J"] for q in qs]); S = np.array([q["sim"] for q in qs])
        Z = np.array([q["score"] for q in qs])
        rows.append(dict(
            clique_id=cid, k=len(c),
            members=[int(alive_idx[v]) for v in c], idx=[int(v) for v in c],
            n_pairs=len(qs),
            strength_mean=float(-J.mean()), strength_min=float(-J.max()),
            sim_mean=float(S.mean()), sim_min=float(S.min()),
            score_mean=float(Z.mean()), score_min=float(Z.min()),
            rate=[float(p[v]) for v in c] if p is not None else None))

    # ── per feature ──
    partners = collections.defaultdict(set)
    for a, b in edges:
        partners[a].add(b); partners[b].add(a)
    in_cliques = collections.defaultdict(list)
    for r in rows:
        for v in r["idx"]:
            in_cliques[v].append(r["clique_id"])
    feats = []
    for v in nodes:
        cl = in_cliques[v]
        feats.append(dict(
            feature=int(alive_idx[v]), idx=int(v),
            rate=float(p[v]) if p is not None else None,
            n_me_partners=len(partners[v]),
            partners=sorted(int(alive_idx[u]) for u in partners[v]),
            n_cliques=len(cl), clique_ids=cl,
            largest_clique=max((rows[c]["k"] for c in cl), default=0)))
    feats.sort(key=lambda f: (-f["largest_clique"], -f["n_me_partners"], f["feature"]))

    ge3 = [r for r in rows if r["k"] >= 3]
    log(f"  {len(ge3):,} cliques of k>=3 covering "
        f"{len({m for r in ge3 for m in r['members']}):,} features; "
        f"{sizes.get(2,0):,} lone pairs")
    return rows, feats, sizes


def write_outputs(rows, feats, sizes, meta, pair_meta, out, args, log=print):
    os.makedirs(out, exist_ok=True)

    with open(os.path.join(out, "me_cliques.tsv"), "w") as f:
        f.write("clique_id\tk\tn_pairs\tstrength_mean\tstrength_min\tsim_mean\t"
                "sim_min\tscore_mean\tscore_min\tmembers\tidx\n")
        for r in rows:
            f.write(f"{r['clique_id']}\t{r['k']}\t{r['n_pairs']}\t"
                    f"{r['strength_mean']:.6f}\t{r['strength_min']:.6f}\t"
                    f"{r['sim_mean']:.6f}\t{r['sim_min']:.6f}\t"
                    f"{r['score_mean']:.4f}\t{r['score_min']:.4f}\t"
                    f"{','.join(map(str, r['members']))}\t"
                    f"{','.join(map(str, r['idx']))}\n")
    log(f"  -> {out}/me_cliques.tsv")

    with open(os.path.join(out, "me_features.tsv"), "w") as f:
        f.write("feature\tidx\tfiring_rate\tn_me_partners\tn_cliques\t"
                "largest_clique\tclique_ids\tpartners\n")
        for q in feats:
            rate = "" if q["rate"] is None else f"{q['rate']:.6g}"
            f.write(f"{q['feature']}\t{q['idx']}\t{rate}\t"
                    f"{q['n_me_partners']}\t{q['n_cliques']}\t{q['largest_clique']}\t"
                    f"{','.join(map(str, q['clique_ids']))}\t"
                    f"{','.join(map(str, q['partners']))}\n")
    log(f"  -> {out}/me_features.tsv")

    n_feat = len(feats)
    ge3 = [r for r in rows if r["k"] >= 3]
    with open(os.path.join(out, "LEDGER.md"), "w") as f:
        f.write("# Mutually exclusive cliques\n\n")
        m = meta
        f.write(f"**Graph** — layer {m.get('layer')}, λ={m.get('lam')}, "
                f"{m.get('n_alive')} alive features, {m.get('n_tokens')} tokens  \n")
        f.write(f"**Selection** — {pair_meta.get('method',{}).get('null')} permutation null "
                f"×{pair_meta.get('method',{}).get('n_perm')}, "
                f"FDR ≤ {pair_meta.get('method',{}).get('fdr_target')}, "
                f"score threshold {pair_meta.get('threshold',float('nan')):.4f} "
                f"(achieved FDR {pair_meta.get('fdr_achieved',float('nan')):.4f})  \n")
        f.write(f"**Similarity** — `{pair_meta.get('method',{}).get('sim')}`, "
                f"pair-removed, on J⁺  \n\n")
        f.write(f"{pair_meta.get('n_selected',0):,} ME pairs over "
                f"{pair_meta.get('n_negative_pairs',0):,} negative pairs → "
                f"**{len(rows):,} maximal cliques** over **{n_feat:,} features**.\n\n")
        f.write("| k | cliques |\n|---:|---:|\n")
        for k in sorted(sizes):
            f.write(f"| {k} | {sizes[k]:,} |\n")
        f.write(f"\n`k=2` are lone pairs: both features mutually exclusive with each "
                f"other and with nothing else. {len(ge3):,} cliques have k≥3.\n\n")
        f.write("Members are **SAE feature ids**. `idx` is the alive position in J.\n\n")

        f.write("---\n\n## Cliques\n\n")
        shown = rows if args.ledger_max in (0, None) else rows[:args.ledger_max]
        for r in shown:
            f.write(f"### Clique {r['clique_id']} — k={r['k']}\n\n")
            f.write(f"Features: `{', '.join(map(str, r['members']))}`  \n")
            f.write(f"Mean −J {r['strength_mean']:.4f} (min {r['strength_min']:.4f}) · "
                    f"mean sim {r['sim_mean']:.4f} (min {r['sim_min']:.4f}) · "
                    f"mean score {r['score_mean']:.3f}\n\n")
            if r["rate"]:
                f.write("| feature | idx | firing rate |\n|---:|---:|---:|\n")
                for mm, ii, rr in zip(r["members"], r["idx"], r["rate"]):
                    f.write(f"| {mm} | {ii} | {rr:.3g} |\n")
                f.write("\n")
        if args.ledger_max and len(rows) > args.ledger_max:
            f.write(f"\n_{len(rows) - args.ledger_max:,} further cliques omitted from "
                    f"this file; all of them are in `me_cliques.tsv`._\n")

        f.write("\n---\n\n## Features in more than one clique\n\n")
        multi = [q for q in feats if q["n_cliques"] > 1][:200]
        if multi:
            f.write("| feature | largest k | cliques | ME partners |\n|---:|---:|---:|---:|\n")
            for q in multi:
                f.write(f"| {q['feature']} | {q['largest_clique']} | "
                        f"{q['n_cliques']} | {q['n_me_partners']} |\n")
        else:
            f.write("_None: every feature sits in exactly one maximal clique._\n")
    log(f"  -> {out}/LEDGER.md")

    write_json(dict(meta=meta_json(meta), pair_selection=pair_meta,
                    n_cliques=len(rows), n_features=n_feat,
                    size_histogram={str(k): int(v) for k, v in sorted(sizes.items())},
                    cliques=rows, features=feats),
               os.path.join(out, "me_cliques.json"), log=log)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph_dir")
    ap.add_argument("--layer", type=int)
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--pairs_json", default=None,
                    help="default: <graph_dir>/analysis/me_pairs/me_pairs.json")
    ap.add_argument("--out", default=None, help="default: <graph_dir>/analysis/me_cliques")
    ap.add_argument("--min_k", type=int, default=2,
                    help="2 keeps lone pairs (the default and the honest one)")
    ap.add_argument("--max_cliques", type=int, default=2000000)
    ap.add_argument("--ledger_max", type=int, default=500,
                    help="cliques written to LEDGER.md; 0 for all. The TSV always "
                         "has every one.")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    print("=" * 72)
    if args.selftest:
        print("SELFTEST: planted ME cliques")
        import me_pairs as mp
        J, p, meta, planted = mp.planted_graph()
        alive_idx = meta["alive_idx"]
        pairs = [dict(idx_i=int(a), idx_j=int(b), J=-0.8, sim=0.9, score=5.0)
                 for m in planted for ia, a in enumerate(m) for b in m[ia + 1:]]
        pair_meta = dict(n_selected=len(pairs), n_negative_pairs=len(pairs),
                         threshold=0.0, fdr_achieved=0.0,
                         method=dict(null="value", n_perm=3, fdr_target=0.05, sim="cos_pos"))
        args.out = args.out or os.path.join(
            os.environ.get("TMPDIR", "/tmp"), "coact_me_cliques_selftest")
    else:
        if not args.graph_dir or args.layer is None:
            ap.error("--graph_dir and --layer are required (or use --selftest)")
        J, p, meta = load_J(find_J(args.graph_dir, args.layer, args.lam))
        alive_idx = meta["alive_idx"]
        pj = args.pairs_json or os.path.join(args.graph_dir, "analysis", "me_pairs",
                                             "me_pairs.json")
        if not os.path.exists(pj):
            raise SystemExit(f"no ME pairs at {pj}\n  run graph_analysis/me_pairs.py first")
        pair_meta = json.load(open(pj))
        pairs = pair_meta.pop("selected_pairs")
        pair_meta.pop("me_features", None)
        print(f"layer {meta.get('layer')}  lam {meta.get('lam')}  "
              f"{len(pairs):,} ME pairs at FDR<={pair_meta.get('method',{}).get('fdr_target')}")
        args.out = args.out or os.path.join(args.graph_dir, "analysis", "me_cliques")
    print("=" * 72)

    rows, feats, sizes = build(pairs, alive_idx, p, meta, args)
    if args.min_k > 2:
        keep = {r["clique_id"] for r in rows if r["k"] >= args.min_k}
        rows = [r for r in rows if r["clique_id"] in keep]
        for q in feats:
            q["clique_ids"] = [c for c in q["clique_ids"] if c in keep]
            q["n_cliques"] = len(q["clique_ids"])
        feats = [q for q in feats if q["n_cliques"]]
        sizes = collections.Counter(r["k"] for r in rows)
        print(f"  --min_k {args.min_k}: {len(rows):,} cliques, {len(feats):,} features")
    write_outputs(rows, feats, sizes, meta, pair_meta, args.out, args)
    print("=" * 72)
    if args.selftest:
        assert len(rows) == 10, f"expected 10 maximal cliques, got {len(rows)}"
        assert all(r["k"] == 4 for r in rows), "every planted clique has k=4"
        assert len(feats) == 40
        print("SELFTEST PASSED")
    else:
        print(f"LEDGER: {args.out}/LEDGER.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
