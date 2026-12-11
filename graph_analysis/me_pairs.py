#!/usr/bin/env python3
"""graph_analysis/me_pairs.py — which negatively coupled pairs are MUTUALLY EXCLUSIVE?

    python graph_analysis/me_pairs.py --graph_dir results/graphs_gemma-2-2b_pile/l14 \
        --layer 14 --lam 4e-4
    python graph_analysis/me_pairs.py ... --fdr 0.05 --n_perm 3
    python graph_analysis/me_pairs.py --selftest        # planted ME cliques, no data

This is the selection the ICLR paper makes, on your graph. It takes the fitted
J and returns the set of pairs whose (suppression, neighbourhood-similarity)
combination a null graph does not produce, at a controlled false discovery rate.

────────────────────────────────────────────────────────────────────────────────
THE IDEA

A pair of features is mutually exclusive if they SUPPRESS each other (J_ij < 0)
*and* they live in the SAME co-activation neighbourhood (they fire with the same
other features). Suppression alone is not enough -- two features in unrelated
parts of the model can carry a negative coupling for uninteresting reasons.
Similarity alone is not enough either -- that is just two features that co-occur.
It is the CONJUNCTION that says "these two compete for the same slot".

So each negative pair gets two coordinates:

  strength     -J_ij, for J_ij < 0.

  similarity   cos_pos(i,j): the cosine of the two coupling rows over the OTHER
               features, computed on J+ = max(J, 0) and with the pair's own
               coupling removed from both norms.

               WHY J+ AND NOT J.  On the full J, two members of a clique share a
               third member m with J_im < 0 and J_jm < 0, whose PRODUCT is
               positive in the dot product -- so cliques are handed extra
               similarity simply for being cliques, and the clique-vs-lone-pair
               difference partly measures that. On J+ shared suppression targets
               cannot contribute, and "neighbourhood" means the co-activation
               neighbourhood, which is what the claim is about.

               WHY PAIR-REMOVED.  i and j are themselves coupled; leaving J_ij in
               the norms lets a strong pair inflate its own similarity.

────────────────────────────────────────────────────────────────────────────────
PUTTING THE TWO ON ONE SCALE: THE RANK-Z SUM

The old rule was a corner: J_ij < 0 AND cos > 0.4. A corner calls a pair at
(-1.2, 0.39) nothing and a pair at (-0.05, 0.41) mutually exclusive. A boundary
that TRADES the two -- stronger suppression buys a lower similarity floor --
is the level set of a single score.

    z(x) = Phi^-1(F(x))      F = the EMPIRICAL cdf over the reference pairs
    score = z_strength + z_similarity

This is Stouffer's combination of two one-sided tests. It is rank-based, so it
is distribution-free: z = 2 means the 97.7th percentile whatever the shape. That
matters here because |J| is heavy-tailed while a cosine is bounded in [-1, 1] --
a moment-based z would be dominated by the very tail it is meant to measure, and
a single pair at J = -3 would move the sd that everyone else is divided by.

The reference population is the NEGATIVE pairs (--ref neg): the population one
actually selects from, so the score reads "how extreme is this pair among the
pairs it is competing with".

────────────────────────────────────────────────────────────────────────────────
WHERE THE THRESHOLD COMES FROM: A PERMUTATION NULL, NOT AN EYEBALL

Shuffle the SIGNED VALUES of J over its fixed support -- take the upper triangle,
permute the values, mirror it back. Each J_ij travels as one unit, so:

    every edge is kept           the support and every degree are unchanged
    the joint (sign, |J|) law    is preserved EXACTLY, negative count included
    value <-> neighbourhood      is destroyed, which is the thing being tested

Recompute both coordinates and the score on the permuted graph, pool --n_perm
draws, and take

    FDR(c) = (#null pairs with score >= c) / n_perm / (#real pairs with score >= c)

then the SMALLEST c whose FDR is within budget -- the largest selected set that
stays inside the error rate (the Benjamini-Hochberg step-up argument).

A pair that clears c therefore has a (suppression, similarity) combination that a
graph with the same edges and the same values, randomly assigned, produces at a
rate of at most --fdr. That is the claim, and it is the only claim.

ONE HONEST CAVEAT, worth knowing before quoting the number: in the real graph
strong edges of EITHER sign sit between similar nodes (Spearman(|J|, cos) ~ +0.24
at 2b L19). The value permutation flattens that to ~0, so part of what strength
buys against this null is that generic edge property rather than exclusivity as
such. `--null sign_strat` is the stricter alternative: it keeps every magnitude
on its own edge and shuffles only signs within |J| strata, so strength alone can
never clear it and the test becomes purely "are negative pairs more similar than
other pairs of the same |J|". Expect noticeably fewer selected pairs.

NOT a "random unlinked pairs" null. That draws cosines between NON-ADJACENT
nodes, has no J coordinate at all, and sits far lower -- adjacent pairs share
neighbours by construction. It is reported as a reference line, never used to
select.

OUTPUTS, under --out (default <graph_dir>/analysis/me_pairs/)
    pairs.npz        every coupled pair: i, j (alive positions), feat_i, feat_j
                     (SAE ids), J, cos_pos, cos_excl, score, selected
    null_pairs.npz   the null pairs, plus score_pooled -- the array the threshold
                     was ACTUALLY computed from. Without it the published c
                     cannot be reproduced from disk.
    me_pairs.json    the threshold, the counts, the selected pairs
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from scipy import sparse
from scipy.special import ndtri                      # probit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from graph_io import find_J, load_J, meta_json, write_json  # noqa: E402


# ── the two coordinates ──────────────────────────────────────────────────────
def all_pair_cosines(J, block=1000, log=print):
    """For every coupled pair i<j: J_ij, cos_excl (on J), cos_pos (on J+).

    float64 throughout. float32 accumulation over ~15k products once put 15 of
    202 pairs over the 0.40 line spuriously, which is the kind of error that
    survives review because every number still looks reasonable.
    """
    n = J.shape[0]
    Jp = J.copy(); Jp.data = np.where(Jp.data > 0, Jp.data, 0.0); Jp.eliminate_zeros()

    def rownorm(M):
        nrm2 = np.asarray(M.multiply(M).sum(1)).ravel()
        nrm = np.sqrt(nrm2)
        return nrm2, (sparse.diags(1.0 / np.where(nrm > 0, nrm, 1.0)) @ M).tocsr()

    nrm2_all, Jn = rownorm(J)
    nrm2_pos, Jpn = rownorm(Jp)

    U = sparse.triu(J, k=1).tocoo()
    I, Jd, Jv = U.row, U.col, U.data.astype(np.float64)
    o = np.argsort(I, kind="stable"); I, Jd, Jv = I[o], Jd[o], Jv[o]
    dot_all = np.empty(len(I)); dot_pos = np.empty(len(I))
    t0 = time.time()
    for s in range(0, n, block):
        e = min(s + block, n)
        sel = (I >= s) & (I < e)
        if not sel.any():
            continue
        blk = np.asarray((Jn[s:e] @ Jn.T).todense())
        dot_all[sel] = blk[I[sel] - s, Jd[sel]] * np.sqrt(nrm2_all[I[sel]] * nrm2_all[Jd[sel]])
        blk = np.asarray((Jpn[s:e] @ Jpn.T).todense())
        dot_pos[sel] = blk[I[sel] - s, Jd[sel]] * np.sqrt(nrm2_pos[I[sel]] * nrm2_pos[Jd[sel]])
    log(f"    cosines for {len(I):,} pairs in {time.time()-t0:.0f}s")

    # pair-removed norms. On J+ the pair's own edge is present only if J_ij > 0.
    den_all = np.sqrt(np.maximum(nrm2_all[I] - Jv ** 2, 1e-12) *
                      np.maximum(nrm2_all[Jd] - Jv ** 2, 1e-12))
    Jvp = np.where(Jv > 0, Jv, 0.0)
    den_pos = np.sqrt(np.maximum(nrm2_pos[I] - Jvp ** 2, 1e-12) *
                      np.maximum(nrm2_pos[Jd] - Jvp ** 2, 1e-12))
    deg = np.diff(J.indptr)
    return dict(i=I, j=Jd, J=Jv,
                cos_excl=dot_all / den_all,
                cos_pos=np.where(den_pos > 1e-6, dot_pos / den_pos, 0.0),
                deg_i=deg[I], deg_j=deg[Jd])


# ── the nulls ────────────────────────────────────────────────────────────────
def value_permuted(J, rng):
    """Same support; the SIGNED values shuffled among edges, then mirrored.

    Each value travels as one unit, so the joint (sign, |J|) distribution and
    the negative count are preserved exactly; what is destroyed is the relation
    between an edge's value and where it sits.
    """
    U = sparse.triu(J, k=1).tocoo()
    vals = U.data[rng.permutation(len(U.data))]
    Jp = sparse.csr_matrix((vals, (U.row, U.col)), shape=J.shape)
    Jp = (Jp + Jp.T).tocsr(); Jp.eliminate_zeros()
    assert Jp.nnz == J.nnz and (Jp.data < 0).sum() == (J.data < 0).sum()
    return Jp


def sign_permuted(J, rng, n_strata=50):
    """Stricter null: magnitudes stay on their edges, only SIGNS are shuffled,
    within |J| quantile strata so each sign keeps its magnitude distribution.
    Strength alone can never clear this one.

    (A plain sign shuffle with no strata hands the null negatives the positive
    edges' magnitudes, which are larger, and is not offered.)
    """
    U = sparse.triu(J, k=1).tocoo()
    mag = np.abs(U.data); sgn = np.sign(U.data).copy()
    edges = np.quantile(mag, np.linspace(0, 1, n_strata + 1)[1:-1])
    strat = np.searchsorted(edges, mag)
    for b in range(n_strata):
        idx = np.where(strat == b)[0]
        if len(idx) > 1:
            sgn[idx] = sgn[rng.permutation(idx)]
    Jp = sparse.csr_matrix((mag * sgn, (U.row, U.col)), shape=J.shape)
    Jp = (Jp + Jp.T).tocsr(); Jp.eliminate_zeros()
    assert Jp.nnz == J.nnz and (Jp.data < 0).sum() == (J.data < 0).sum()
    return Jp


# ── scoring ──────────────────────────────────────────────────────────────────
def _ecdf_upper(ref):
    """x -> P_ref(X >= x), floored at 0.5/n so ln p stays finite."""
    r = np.sort(np.asarray(ref, float)); n = len(r)

    def p(x):
        return np.maximum((n - np.searchsorted(r, x, side="left")) / n, 0.5 / n)
    return p


def rank_z_transforms(ref_strength, ref_sim):
    """The two maps behind the score: x -> Phi^-1(P_ref(X < x)). Exposed so the
    boundary can be drawn as the straight line z_J + z_sim = c."""
    ps, pc = _ecdf_upper(ref_strength), _ecdf_upper(ref_sim)
    return (lambda s: ndtri(1 - ps(s))), (lambda c: ndtri(1 - pc(c)))


def make_scorer(ref_strength, ref_sim):
    ps, pc = _ecdf_upper(ref_strength), _ecdf_upper(ref_sim)
    return lambda s, c: ndtri(1 - ps(s)) + ndtri(1 - pc(c))


def fdr_threshold(score_real, score_null, fdr, n_perm=1):
    """Smallest c with (#null >= c)/n_perm / (#real >= c) <= fdr: the largest
    selected set inside the budget. Returns (c, achieved_fdr, n_selected)."""
    sr = np.sort(score_real); sn = np.sort(score_null)
    cs = sr[::-1]                                   # candidates = the real scores
    nr = np.arange(1, len(sr) + 1)
    nn = (len(sn) - np.searchsorted(sn, cs, side="left")) / n_perm
    f = nn / nr
    ok = np.where(f <= fdr)[0]
    if len(ok) == 0:
        return float("inf"), float("nan"), 0
    t = ok.max()
    return float(cs[t]), float(f[t]), int(nr[t])


# ── driver ───────────────────────────────────────────────────────────────────
def analyse(J, p, meta, args, log=print):
    rng = np.random.default_rng(args.seed)
    n = J.shape[0]
    alive_idx = meta["alive_idx"]
    neg_edges = int((J.data < 0).sum() // 2)
    log(f"  {n:,} nodes, {J.nnz//2:,} edges, {neg_edges:,} negative")
    if neg_edges < 100:
        log("  WARNING: very few negative edges. At a large lambda the L1 penalty "
            "prunes the negative tail first; there may be nothing to select.")

    log("  coordinates on the real graph ...")
    P = all_pair_cosines(J, log=log)
    P["sim"] = P[args.sim]
    P["feat_i"], P["feat_j"] = alive_idx[P["i"]], alive_idx[P["j"]]
    if p is not None:
        P["rate_i"], P["rate_j"] = p[P["i"]], p[P["j"]]

    # A non-adjacent-pair reference line for the similarity summary only; it is
    # never used to select. *** IT IS DRAWN HERE, BEFORE THE PERMUTATIONS, ON
    # PURPOSE. *** All draws share one generator, so moving this line changes
    # every permutation that follows and with it the threshold. This is the
    # order the paper's numbers were produced in; keep it.
    A, B = rng.integers(0, n, args.n_null_pairs * 3), rng.integers(0, n, args.n_null_pairs * 3)
    keep = (A != B) & (np.asarray(J[A, B]).ravel() == 0)
    A, B = A[keep][:args.n_null_pairs], B[keep][:args.n_null_pairs]

    neg = P["J"] < 0
    if not neg.any():
        raise SystemExit("no negative couplings in this graph; nothing to select")
    ref = neg if args.ref == "neg" else np.ones(len(neg), bool)
    scorer = make_scorer(-P["J"][ref], P["sim"][ref])
    s_real = scorer(-P["J"][neg], P["sim"][neg])

    log(f"  {args.null} permutation null x{args.n_perm} ...")
    permute = value_permuted if args.null == "value" else sign_permuted
    s_null_parts, Pn, negn = [], None, None
    for k in range(args.n_perm):
        Pn = all_pair_cosines(permute(J, rng), log=lambda *a: None)
        Pn["sim"] = Pn[args.sim]
        negn = Pn["J"] < 0
        # scored with the REAL graph's calibration, so c is on one scale
        s_null_parts.append(scorer(-Pn["J"][negn], Pn["sim"][negn]))
        log(f"    perm {k+1}/{args.n_perm}: {int(negn.sum()):,} negative pairs")
    s_null = np.concatenate(s_null_parts)

    c, fdr_at_c, n_sel = fdr_threshold(s_real, s_null, args.fdr, n_perm=args.n_perm)
    sel_mask = s_real >= c
    log(f"  FDR {args.fdr}: threshold c={c:.4f}  achieved FDR={fdr_at_c:.4f}")
    log(f"  SELECTED {n_sel:,} ME pairs of {int(neg.sum()):,} negative pairs "
        f"({n_sel/max(int(neg.sum()),1):.2%})")

    # the old corner rule, on the same null, so the change is visible
    old_real = int((P["sim"][neg] > args.old_cos).sum())
    old_null = float(sum((pn > args.old_cos).sum() for pn in
                         [Pn["sim"][negn]]) ) if Pn is not None else 0.0
    log(f"  for reference, the old corner rule (cos > {args.old_cos}): "
        f"{old_real:,} real vs {old_null:,.0f} null (last perm) "
        f"-> FDR ~{old_null/max(old_real,1):.3f}")

    Jpos = J.copy(); Jpos.data = np.where(Jpos.data > 0, Jpos.data, 0.0); Jpos.eliminate_zeros()
    nrm = np.sqrt(np.asarray(Jpos.multiply(Jpos).sum(1)).ravel()); nrm[nrm == 0] = 1
    Jn = (sparse.diags(1 / nrm) @ Jpos).tocsr()
    unlinked = np.asarray(Jn[A].multiply(Jn[B]).sum(1)).ravel()

    # ── write ──
    score_all = np.full(len(P["J"]), np.nan); score_all[neg] = s_real
    sel_all = np.zeros(len(P["J"]), bool); sel_all[np.where(neg)[0][sel_mask]] = True
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, "pairs.npz"), **P,
                        score=score_all, selected=sel_all,
                        threshold=c, fdr=args.fdr, sim_kind=args.sim)
    # score_pooled is the array c was ACTUALLY computed from. The per-pair
    # columns are the LAST permutation only; without score_pooled on disk the
    # threshold cannot be reproduced, which is a real way to land ~1% off a
    # published count.
    np.savez_compressed(os.path.join(args.out, "null_pairs.npz"),
                        **{k: v[negn] for k, v in Pn.items()},
                        score=s_null_parts[-1], score_pooled=s_null,
                        n_perm=np.int64(args.n_perm))

    sel = {k: v[neg][sel_mask] for k, v in P.items()}
    pairs = [dict(feat_i=int(alive_idx[a]), feat_j=int(alive_idx[b]),
                  idx_i=int(a), idx_j=int(b), J=float(jv), sim=float(sv), score=float(sc))
             for a, b, jv, sv, sc in zip(sel["i"], sel["j"], sel["J"], sel["sim"],
                                         s_real[sel_mask])]
    pairs.sort(key=lambda r: -r["score"])
    summary = dict(
        meta=meta_json(meta), n_nodes=int(n), n_edges=int(J.nnz // 2),
        n_negative_pairs=int(neg.sum()),
        method=dict(sim=args.sim, score="rank_z_sum(strength, similarity)",
                    ref=args.ref, null=args.null, n_perm=args.n_perm,
                    fdr_target=args.fdr, seed=args.seed),
        threshold=c, fdr_achieved=fdr_at_c, n_selected=int(n_sel),
        frac_of_negative_selected=float(n_sel / max(int(neg.sum()), 1)),
        n_me_features=len(set(int(v) for v in np.concatenate([sel["feat_i"], sel["feat_j"]]))
                          ) if n_sel else 0,
        selected=dict(
            strength_median=float(-np.median(sel["J"])) if n_sel else None,
            sim_median=float(np.median(sel["sim"])) if n_sel else None,
            score_min=float(s_real[sel_mask].min()) if n_sel else None),
        unselected_negative=dict(
            strength_median=float(-np.median(P["J"][neg][~sel_mask])) if (~sel_mask).any() else None,
            sim_median=float(np.median(P["sim"][neg][~sel_mask])) if (~sel_mask).any() else None),
        nonadjacent_reference=dict(
            n=int(len(unlinked)), median=float(np.median(unlinked)) if len(unlinked) else None,
            p99=float(np.percentile(unlinked, 99)) if len(unlinked) else None),
        old_corner_rule=dict(cos_gt=args.old_cos, n_real=old_real),
        me_features=sorted(set(int(v) for v in np.concatenate([sel["feat_i"], sel["feat_j"]]))
                           ) if n_sel else [],
        selected_pairs=pairs)
    write_json(summary, os.path.join(args.out, "me_pairs.json"), log=log)
    if n_sel:
        log(f"  ME pairs touch {summary['n_me_features']:,} distinct features")
        log(f"  selected   median -J {summary['selected']['strength_median']:.4f}  "
            f"median sim {summary['selected']['sim_median']:.4f}")
        log(f"  rejected   median -J {summary['unselected_negative']['strength_median']:.4f}  "
            f"median sim {summary['unselected_negative']['sim_median']:.4f}")
    return summary


def planted_graph(n=800, deg=14, n_cliques=10, k=4, seed=0):
    """Background graph plus planted ME cliques: members share a neighbourhood
    (so cos_pos is high) and suppress each other (so J is negative)."""
    rng = np.random.default_rng(seed)
    rows, cols, vals = [], [], []
    for i in range(n):
        for j in rng.choice(n, deg, replace=False):
            if i < j:
                rows.append(i); cols.append(j); vals.append(abs(rng.normal(0, 0.1)))
    members = []
    for c in range(n_cliques):
        mem = list(range(c * k, c * k + k))
        members.append(mem)
        shared = rng.choice(np.arange(n_cliques * k, n), 25, replace=False)
        for a in mem:                       # a shared positive neighbourhood
            for sh in shared:
                rows.append(min(a, sh)); cols.append(max(a, sh)); vals.append(0.6)
        for ai in range(k):                 # pairwise suppression inside
            for bi in range(ai + 1, k):
                rows.append(mem[ai]); cols.append(mem[bi]); vals.append(-0.8)
    J = sparse.csr_matrix((np.array(vals), (np.array(rows), np.array(cols))), shape=(n, n))
    J = sparse.triu(J, k=1); J = (J + J.T).tocsr(); J.eliminate_zeros()
    J.setdiag(0); J.eliminate_zeros()
    return J, rng.random(n) * 0.01, dict(layer=0, lam=4e-4, alive_idx=np.arange(n)), members


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph_dir")
    ap.add_argument("--layer", type=int)
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--out", default=None, help="default: <graph_dir>/analysis/me_pairs")
    ap.add_argument("--fdr", type=float, default=0.05)
    ap.add_argument("--n_perm", type=int, default=3,
                    help="permutation draws pooled into the null (the paper "
                         "uses 3); more = a less granular threshold, linear cost")
    ap.add_argument("--sim", choices=["cos_pos", "cos_excl"], default="cos_pos")
    ap.add_argument("--ref", choices=["neg", "pairs"], default="neg")
    ap.add_argument("--null", choices=["value", "sign_strat"], default="value")
    ap.add_argument("--old_cos", type=float, default=0.40,
                    help="the old corner rule, reported for comparison only")
    ap.add_argument("--n_null_pairs", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    print("=" * 72)
    if args.selftest:
        print("SELFTEST: planted graph, 10 ME cliques of 4")
        J, p, meta, planted = planted_graph()
        args.out = args.out or os.path.join(
            os.environ.get("TMPDIR", "/tmp"), "coact_me_pairs_selftest")
        args.n_perm = min(args.n_perm, 3)
    else:
        if not args.graph_dir or args.layer is None:
            ap.error("--graph_dir and --layer are required (or use --selftest)")
        J, p, meta = load_J(find_J(args.graph_dir, args.layer, args.lam))
        args.out = args.out or os.path.join(args.graph_dir, "analysis", "me_pairs")
        print(f"layer {meta.get('layer')}  lam {meta.get('lam')}  "
              f"FDR {args.fdr}  sim {args.sim}  null {args.null} x{args.n_perm}")
    print("=" * 72)

    s = analyse(J, p, meta, args)
    print("=" * 72)
    if args.selftest:
        want = {tuple(sorted((a, b))) for m in planted
                for ia, a in enumerate(m) for b in m[ia + 1:]}
        got = {tuple(sorted((q["idx_i"], q["idx_j"]))) for q in s["selected_pairs"]}
        rec = len(want & got) / len(want)
        prec = len(want & got) / max(len(got), 1)
        print(f"planted pairs {len(want)}  selected {len(got)}  "
              f"recall {rec:.2%}  precision {prec:.2%}")
        assert rec >= 0.9, f"recall {rec:.2%}: planted ME pairs should be found"
        assert prec >= 0.8, f"precision {prec:.2%}: too many false positives"
        print("SELFTEST PASSED")
    else:
        print("NEXT: graph_analysis/me_cliques.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
