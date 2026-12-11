#!/usr/bin/env python3
"""graph_analysis/graph_stats.py — what kind of graph is this?

    python graph_analysis/graph_stats.py --graph_dir results/graphs_gemma-2-2b_pile/l14 \
        --layer 14 --lam 4e-4
    python graph_analysis/graph_stats.py ... --quick      # skip the nulls (~20x faster)
    python graph_analysis/graph_stats.py --selftest       # planted graph, no data

Writes <out>/graph_stats.json and prints the same numbers as a report.

*** THIS STAGE IS DESCRIPTIVE, NOT INFERENTIAL. *** Nothing downstream depends
on it. It exists so that the ME selection in the next stage is read against a
known background: "2% of edges are negative" means something very different if
those edges sit on 60% of nodes than if they sit on 3%.

That is also why every structural number here comes with a NULL. A modularity of
0.7 is not a finding until an equivalent random graph is shown to score 0.3, and
a degree distribution is not heavy-tailed because a log-log plot looks straight.

WHAT IT COMPUTES

  degree distribution   quantiles, isolated nodes, giant component. The giant
                        component matters first: modularity on a shattered graph
                        is not comparable to modularity on a connected one.

  power law             Clauset-Shalizi-Newman, properly: discrete MLE for alpha,
                        x_min chosen by minimising the KS distance, a GOF p-value
                        from synthetic resampling, and a likelihood-ratio test
                        against a lognormal on the same tail.
                        *** READ THE p-VALUE AND THE LR TEST, NOT alpha. ***
                        Fitting a power law always returns an alpha. p <= 0.1
                        means the power law is REJECTED; a lognormal that wins
                        the LR test means "heavy-tailed", not "scale-free". Most
                        empirical degree distributions lose both tests, and this
                        one is a graph whose density was set by a penalty, so
                        there is no reason to expect otherwise.

  modularity            max Louvain Q over --n_louvain runs (Louvain is
                        stochastic and one run understates), against two nulls:
                        Erdos-Renyi matched on (n, m), and a DEGREE-PRESERVING
                        rewiring of the graph itself. Both, because degree
                        heterogeneity alone inflates Q and ER cannot separate
                        that from real community structure.
                        *** RUN ON THE POSITIVE SUBGRAPH. *** Modularity is
                        defined for affinity; handing a community detector
                        negative edges asks it to read suppression as weak
                        attraction.

  clustering            global transitivity and mean local clustering, with the
                        same two nulls. Computed by sparse block matmul, not by
                        networkx: at mean degree ~150 the per-node Python loop
                        is minutes and this is seconds.

  sign structure        positive/negative counts, |J| by sign, and the two
                        numbers the next stage actually rests on:
                        frac_nodes_with_neg  -- share of features carrying at
                        least one negative edge, and the DISTRIBUTION of
                        negative degree, including its concentration (what share
                        of all negative edges sit on the top 1% of nodes).
                        A negative mass concentrated on a few hub features is a
                        different object from one spread thinly over many.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from scipy import sparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from graph_io import find_J, load_J, meta_json, write_json  # noqa: E402


# ── triangles, without networkx ──────────────────────────────────────────────
def triangles_blocked(A, block=256, log=print):
    """Per-node triangle count of the unweighted undirected graph A (csr 0/1).

    t_i = (A^3)_ii / 2 = sum_j (A^2)_ij A_ij / 2, done in row blocks so the
    dense A^2 is never formed. A[R] @ A has ~|R| * dbar^2 nonzeros, which at
    dbar~150 and |R|=256 is a few million -- fine, where the full product would
    be hundreds of millions.
    """
    n = A.shape[0]
    t = np.zeros(n)
    t0 = time.time()
    for s in range(0, n, block):
        e = min(s + block, n)
        Ab = A[s:e]
        t[s:e] = np.asarray((Ab @ A).multiply(Ab).sum(1)).ravel() / 2.0
    log(f"    triangles in {time.time()-t0:.0f}s")
    return t


def clustering_stats(A, log=print):
    deg = np.asarray(A.sum(1)).ravel().astype(np.int64)
    t = triangles_blocked(A, log=log)
    triples = deg * (deg - 1) / 2.0
    transitivity = float(3 * t.sum() / (3 * triples.sum())) if triples.sum() else float("nan")
    ok = deg >= 2
    local = np.zeros(len(deg))
    local[ok] = t[ok] / triples[ok]
    return dict(transitivity=transitivity,
                mean_local_clustering=float(local[ok].mean()) if ok.any() else float("nan"),
                n_triangles=float(t.sum() / 3.0))


# ── power law, the Clauset-Shalizi-Newman way ────────────────────────────────
def _discrete_mle_alpha(x, xmin, amin=1.01, amax=25.0, tol=1e-4):
    """alpha maximising the discrete power-law likelihood above xmin, by golden
    section on the (unimodal) log-likelihood. Uses the Hurwitz zeta normaliser
    zeta(alpha, xmin), which is the exact discrete constant -- the continuous
    closed form 1 + n/sum(ln(x/xmin)) is biased for small x, and degrees are
    small integers."""
    from scipy.special import zeta
    x = np.asarray(x, float)
    s = np.log(x).sum()
    n = len(x)

    def nll(a):
        return n * np.log(zeta(a, xmin)) + a * s

    gr = (np.sqrt(5) - 1) / 2
    lo, hi = amin, amax
    c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
    while hi - lo > tol:
        if nll(c) < nll(d):
            hi, d = d, c
            c = hi - gr * (hi - lo)
        else:
            lo, c = c, d
            d = lo + gr * (hi - lo)
    return float((lo + hi) / 2)


def _discrete_cdf(alpha, xmin, xs):
    from scipy.special import zeta
    return 1.0 - zeta(alpha, xs) / zeta(alpha, xmin)


def _ks(x, alpha, xmin):
    xs = np.unique(x)
    emp = np.searchsorted(np.sort(x), xs, side="right") / len(x)
    emp_lo = np.searchsorted(np.sort(x), xs, side="left") / len(x)
    th = _discrete_cdf(alpha, xmin, xs)
    return float(max(np.abs(emp - th).max(), np.abs(emp_lo - th).max()))


def fit_power_law(deg, n_boot=100, seed=0, log=print):
    """alpha, xmin, KS, a GOF p-value, and a lognormal comparison.

    p is Clauset's: simulate n_boot datasets from the FITTED model (with the
    below-xmin part resampled from the data), refit each, and ask how often the
    synthetic KS is at least the observed one. SMALL p REJECTS the power law.
    """
    x = np.asarray(deg, int)
    x = x[x >= 1]
    if len(x) < 50:
        return dict(ok=False, reason="fewer than 50 nodes with degree >= 1")
    cand = np.unique(x)
    cand = cand[(cand >= 1) & (cand <= np.percentile(x, 99))]
    if len(cand) > 60:                       # cap the search; KS is smooth in xmin
        cand = np.unique(np.round(np.geomspace(cand[0], cand[-1], 60)).astype(int))

    best = None
    for xm in cand:
        tail = x[x >= xm]
        if len(tail) < 50:
            continue
        a = _discrete_mle_alpha(tail, xm)
        d = _ks(tail, a, xm)
        if best is None or d < best[2]:
            best = (a, int(xm), d, len(tail))
    if best is None:
        return dict(ok=False, reason="no xmin leaves a 50-point tail")
    alpha, xmin, ks, ntail = best

    # ── lognormal on the SAME tail, via likelihood ratio (Vuong) ──
    tail = x[x >= xmin].astype(float)
    lt = np.log(tail)
    mu, sig = lt.mean(), lt.std(ddof=0) + 1e-12
    from scipy.special import zeta
    from scipy.stats import norm
    ll_pl = -np.log(zeta(alpha, xmin)) - alpha * lt
    # discrete lognormal normalised over [xmin, inf) by its continuous tail mass
    ll_ln = norm.logpdf(lt, mu, sig) - lt - np.log(
        max(1.0 - norm.cdf((np.log(xmin) - mu) / sig), 1e-300))
    R = float((ll_pl - ll_ln).sum())
    sd = float(np.std(ll_pl - ll_ln, ddof=0))
    p_vuong = float(2 * norm.sf(abs(R) / (np.sqrt(len(tail)) * sd))) if sd > 0 else float("nan")

    # ── GOF p-value ──
    p_gof = None
    if n_boot:
        rng = np.random.default_rng(seed)
        below = x[x < xmin]
        frac_tail = ntail / len(x)
        xs = np.arange(xmin, xmin + 100000)
        pmf = xs.astype(float) ** (-alpha)
        pmf /= pmf.sum()
        cdf = np.cumsum(pmf)
        worse = 0
        t0 = time.time()
        for _ in range(n_boot):
            ntl = rng.binomial(len(x), frac_tail)
            syn_tail = xs[np.searchsorted(cdf, rng.random(ntl))]
            syn = np.concatenate([syn_tail,
                                  rng.choice(below, len(x) - ntl, replace=True)]) \
                if len(below) else syn_tail
            sb = None
            for xm in cand:
                st = syn[syn >= xm]
                if len(st) < 50:
                    continue
                a2 = _discrete_mle_alpha(st, xm)
                d2 = _ks(st, a2, xm)
                if sb is None or d2 < sb[1]:
                    sb = (a2, d2)
            if sb is not None and sb[1] >= ks:
                worse += 1
        p_gof = worse / n_boot
        log(f"    power-law GOF: {n_boot} synthetic fits in {time.time()-t0:.0f}s")

    rejected = (p_gof is not None and p_gof <= 0.1)
    # alpha pinned at the search bound is not an estimate, it is the optimiser
    # running out of room: the tail is falling off faster than ANY power law,
    # which is itself the answer. Say so rather than reporting the bound.
    at_bound = alpha > 24.0
    return dict(ok=True, alpha=alpha, xmin=xmin, ks=ks, n_tail=int(ntail),
                frac_in_tail=float(ntail / len(x)),
                alpha_at_search_bound=bool(at_bound),
                p_gof=p_gof, n_boot=int(n_boot),
                lognormal_loglik_ratio=R, lognormal_p=p_vuong,
                favoured=("neither: the power law is rejected" if rejected
                          else "power law" if R > 0 else "lognormal"),
                rejected=rejected)


# ── modularity ───────────────────────────────────────────────────────────────
def _nx_graph(A):
    import networkx as nx
    U = sparse.triu(A, k=1).tocoo()
    G = nx.Graph()
    G.add_nodes_from(range(A.shape[0]))
    G.add_edges_from(zip(U.row.tolist(), U.col.tolist()))
    return G


def louvain_max_Q(G, n_runs, seed=0):
    import networkx as nx
    best, parts = -1.0, None
    for r in range(n_runs):
        pr = nx.community.louvain_communities(G, seed=seed + r)
        q = nx.community.modularity(G, pr)
        if q > best:
            best, parts = q, pr
    return float(best), parts


def rewired_copy(G, seed=0, swap_mult=1.0):
    """Degree-preserving double-edge-swap copy. igraph when importable (same
    operation in C, ~50x faster); networkx otherwise."""
    import networkx as nx
    n, m = G.number_of_nodes(), G.number_of_edges()
    nswap = int(swap_mult * m)
    try:
        import random
        import igraph as ig
        random.seed(seed)
        g = ig.Graph(n=n, edges=list(G.edges()))
        g.rewire(n=nswap, mode="simple")
        H = nx.Graph(); H.add_nodes_from(range(n)); H.add_edges_from(g.get_edgelist())
    except ImportError:
        H = G.copy()
        nx.double_edge_swap(H, nswap=nswap, max_tries=nswap * 20, seed=seed)
    assert H.number_of_edges() == m, "rewiring must keep m"
    assert sorted(d for _, d in H.degree()) == sorted(d for _, d in G.degree()), \
        "rewiring must keep the degree sequence"
    return H


# ── the report ───────────────────────────────────────────────────────────────
def analyse(J, p, meta, args, log=print):
    n = J.shape[0]
    U = sparse.triu(J, k=1).tocoo()
    w = U.data
    m = len(w)
    neg_mask = w < 0
    log(f"  {n:,} nodes, {m:,} edges, {int(neg_mask.sum()):,} negative "
        f"({neg_mask.mean():.3%})")

    # unweighted adjacency, and the positive-only one Louvain runs on
    A = sparse.csr_matrix((np.ones(m), (U.row, U.col)), shape=J.shape)
    A = (A + A.T).tocsr()
    pos = ~neg_mask
    Ap = sparse.csr_matrix((np.ones(int(pos.sum())), (U.row[pos], U.col[pos])), shape=J.shape)
    Ap = (Ap + Ap.T).tocsr()

    deg = np.asarray(A.sum(1)).ravel().astype(np.int64)
    out = dict(meta=meta_json(meta), n_nodes=int(n), n_edges=int(m),
               density=float(2 * m / (n * (n - 1))))

    # ── degree ──
    qs = [0, 1, 5, 25, 50, 75, 95, 99, 100]
    out["degree"] = dict(
        mean=float(deg.mean()), std=float(deg.std()),
        quantiles={f"p{q}": float(np.percentile(deg, q)) for q in qs},
        n_isolated=int((deg == 0).sum()), frac_isolated=float((deg == 0).mean()))
    ncomp, lab = sparse.csgraph.connected_components(A, directed=False)
    sizes = np.bincount(lab)
    out["components"] = dict(n=int(ncomp), giant=int(sizes.max()),
                             frac_in_giant=float(sizes.max() / n))
    log(f"  degree: mean {deg.mean():.1f}  median {np.median(deg):.0f}  "
        f"max {deg.max()}  isolated {int((deg==0).sum()):,}")
    log(f"  components: {ncomp:,}, giant holds {sizes.max()/n:.2%} of nodes")

    # ── power law ──
    log("  power-law fit (Clauset-Shalizi-Newman) ...")
    pl = fit_power_law(deg, n_boot=0 if args.quick else args.n_boot,
                       seed=args.seed, log=log)
    out["power_law"] = pl
    if pl.get("ok"):
        log(f"    alpha={pl['alpha']:.3f}  xmin={pl['xmin']}  KS={pl['ks']:.4f}  "
            f"tail={pl['n_tail']:,} nodes ({pl['frac_in_tail']:.1%})")
        if pl["p_gof"] is None:
            log("    GOF p: skipped (--quick). alpha alone does NOT establish a power law.")
        elif pl["rejected"]:
            log(f"    GOF p={pl['p_gof']:.2f} <= 0.1  ->  POWER LAW REJECTED for this tail.")
        else:
            log(f"    GOF p={pl['p_gof']:.2f}  ->  power law not rejected (not the same as supported)")
        if pl.get("alpha_at_search_bound"):
            log("    alpha is at the search bound: the tail falls off faster than "
                "any power law.")
        log(f"    vs lognormal: LR={pl['lognormal_loglik_ratio']:+.1f} "
            f"(p={pl['lognormal_p']:.3f})  favours {pl['favoured']}")
        if pl["rejected"]:
            log("    (a likelihood ratio only says which of two bad fits is less "
                "bad; the GOF test is the one that decides.)")

    # ── clustering ──
    log("  clustering ...")
    out["clustering"] = clustering_stats(A, log=log)
    log(f"    transitivity {out['clustering']['transitivity']:.4f}  "
        f"mean local {out['clustering']['mean_local_clustering']:.4f}")

    # ── modularity, on the positive subgraph ──
    try:
        import networkx as nx  # noqa: F401
    except ImportError:
        log("  modularity: SKIPPED (networkx not installed; pip install networkx)")
        out["modularity"] = dict(ok=False, reason="networkx not installed")
    else:
        log(f"  louvain on the POSITIVE subgraph ({int(pos.sum()):,} edges), "
            f"best of {args.n_louvain} ...")
        G = _nx_graph(Ap)
        Q, parts = louvain_max_Q(G, args.n_louvain, seed=args.seed)
        comm = np.empty(n, int)
        for ci, c in enumerate(parts):
            for v in c:
                comm[v] = ci
        mod = dict(Q=Q, n_communities=len(parts),
                   community_sizes=sorted((len(c) for c in parts), reverse=True)[:50])
        if not args.quick:
            import networkx as nx
            er = nx.gnm_random_graph(G.number_of_nodes(), G.number_of_edges(), seed=args.seed)
            mod["Q_null_er"] = louvain_max_Q(er, max(1, args.n_louvain // 2), seed=args.seed)[0]
            log(f"    rewiring null ({args.swap_mult}x m swaps) ...")
            H = rewired_copy(G, seed=args.seed, swap_mult=args.swap_mult)
            mod["Q_null_rewired"] = louvain_max_Q(H, max(1, args.n_louvain // 2), seed=args.seed)[0]
            mod["excess_over_rewired"] = Q - mod["Q_null_rewired"]
            log(f"    Q={Q:.4f}  ER null {mod['Q_null_er']:.4f}  "
                f"rewired null {mod['Q_null_rewired']:.4f}  "
                f"excess {mod['excess_over_rewired']:+.4f}")
            cl = clustering_stats(_adj_from_nx(H, n), log=lambda *a: None)
            out["clustering"]["transitivity_null_rewired"] = cl["transitivity"]
            out["clustering"]["excess_transitivity"] = \
                out["clustering"]["transitivity"] - cl["transitivity"]
            log(f"    transitivity {out['clustering']['transitivity']:.4f} vs rewired "
                f"{cl['transitivity']:.4f}  excess "
                f"{out['clustering']['excess_transitivity']:+.4f}")
        else:
            log(f"    Q={Q:.4f}  (nulls skipped: --quick. Q alone is not a finding.)")

        # where do the negative edges fall relative to that partition?
        if neg_mask.any():
            same = comm[U.row[neg_mask]] == comm[U.col[neg_mask]]
            same_all = comm[U.row] == comm[U.col]
            mod["neg_within_community"] = float(same.mean())
            mod["all_within_community"] = float(same_all.mean())
            log(f"    negative edges within a community: {same.mean():.2%} "
                f"(all edges: {same_all.mean():.2%})")
        out["modularity"] = mod

    # ── sign structure ──
    a = np.abs(w)
    negdeg = np.asarray((J < 0).sum(1)).ravel().astype(np.int64)
    srt = np.sort(negdeg)[::-1]
    top1 = max(1, int(0.01 * n))
    sign = dict(
        n_positive=int(pos.sum()), n_negative=int(neg_mask.sum()),
        frac_negative=float(neg_mask.mean()),
        absJ_quantiles_pos={f"p{q}": float(np.percentile(a[pos], q)) for q in (50, 90, 99, 100)},
        absJ_quantiles_neg=({f"p{q}": float(np.percentile(a[neg_mask], q)) for q in (50, 90, 99, 100)}
                            if neg_mask.any() else None),
        n_nodes_with_neg=int((negdeg > 0).sum()),
        frac_nodes_with_neg=float((negdeg > 0).mean()),
        neg_degree=dict(mean=float(negdeg.mean()), max=int(negdeg.max()),
                        quantiles={f"p{q}": float(np.percentile(negdeg, q)) for q in qs}),
        neg_mass_on_top_1pct_nodes=float(srt[:top1].sum() / max(negdeg.sum(), 1)),
    )
    out["sign_structure"] = sign
    log(f"  negative edges sit on {sign['n_nodes_with_neg']:,} nodes "
        f"({sign['frac_nodes_with_neg']:.2%} of all)")
    log(f"  negative degree: mean {negdeg.mean():.2f}  max {negdeg.max()}  "
        f"p99 {np.percentile(negdeg,99):.0f}")
    log(f"  top 1% of nodes carry {sign['neg_mass_on_top_1pct_nodes']:.1%} of all "
        f"negative edge endpoints")
    if neg_mask.any():
        log(f"  |J| median: positive {np.median(a[pos]):.4f}  "
            f"negative {np.median(a[neg_mask]):.4f}")

    if p is not None:
        out["firing_rate"] = {f"p{q}": float(np.percentile(p, q)) for q in qs}
    # the raw distributions, for plotting later without a refit
    out["histograms"] = dict(
        degree_counts=np.bincount(deg).tolist(),
        neg_degree_counts=np.bincount(negdeg).tolist())
    return out


def _adj_from_nx(G, n):
    import networkx as nx
    return nx.to_scipy_sparse_array(G, nodelist=range(n), format="csr", dtype=float)


# ── selftest ─────────────────────────────────────────────────────────────────
def planted_graph(n=1200, deg=12, n_blocks=6, seed=0):
    """Block-structured graph with a few negative edges, so every branch runs and
    modularity has something real to find."""
    rng = np.random.default_rng(seed)
    blk = np.arange(n) % n_blocks
    rows, cols = [], []
    for i in range(n):
        same = np.where(blk == blk[i])[0]
        pick = rng.choice(same, size=min(deg, len(same) - 1), replace=False)
        for j in pick:
            if j != i:
                rows.append(min(i, j)); cols.append(max(i, j))
    for _ in range(n * 2):                     # a few cross-block edges
        i, j = rng.integers(0, n, 2)
        if i != j:
            rows.append(min(i, j)); cols.append(max(i, j))
    e = sorted(set(zip(rows, cols)))
    r = np.array([a for a, _ in e]); c = np.array([b for _, b in e])
    v = rng.gamma(2, 0.05, len(e))
    v[rng.random(len(e)) < 0.05] *= -1          # 5% negative
    J = sparse.csr_matrix((v, (r, c)), shape=(n, n))
    J = (J + J.T).tocsr()
    return J, rng.random(n) * 0.01, dict(layer=0, lam=4e-4, alive_idx=np.arange(n))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph_dir")
    ap.add_argument("--layer", type=int)
    ap.add_argument("--lam", type=float, default=None,
                    help="the STORED lam to select; the file index is not the lambda")
    ap.add_argument("--out", default=None, help="default: <graph_dir>/analysis")
    ap.add_argument("--n_louvain", type=int, default=5)
    ap.add_argument("--n_boot", type=int, default=100, help="power-law GOF resamples")
    ap.add_argument("--swap_mult", type=float, default=1.0)
    ap.add_argument("--quick", action="store_true", help="skip every null")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    print("=" * 72)
    if args.selftest:
        print("SELFTEST: planted block graph, 1200 nodes")
        J, p, meta = planted_graph()
        args.out = args.out or os.path.join(
            os.environ.get("TMPDIR", "/tmp"), "coact_graph_stats_selftest")
        args.n_boot = min(args.n_boot, 20)
    else:
        if not args.graph_dir or args.layer is None:
            ap.error("--graph_dir and --layer are required (or use --selftest)")
        J, p, meta = load_J(find_J(args.graph_dir, args.layer, args.lam))
        args.out = args.out or os.path.join(args.graph_dir, "analysis")
        print(f"layer {meta.get('layer')}  lam {meta.get('lam')}  "
              f"n_tokens {meta.get('n_tokens')}")
    print("=" * 72)

    out = analyse(J, p, meta, args)
    write_json(out, os.path.join(args.out, "graph_stats.json"))
    print("=" * 72)
    if args.selftest:
        assert out["n_nodes"] == 1200
        assert out["modularity"]["Q"] > 0.3, "planted blocks should be found"
        assert out["sign_structure"]["n_negative"] > 0
        assert out["clustering"]["transitivity"] > 0
        print("SELFTEST PASSED")
    else:
        print("NEXT: graph_analysis/me_pairs.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
