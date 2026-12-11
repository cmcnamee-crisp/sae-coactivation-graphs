# graph_analysis/ — reading the co-activation graph

Takes the fitted `J` and ends at one file: a **ledger of every feature in its
maximal mutually-exclusive cliques**.

```bash
bash graph_analysis/run_analysis.sh
```

CPU only, minutes per graph, and it runs wherever the graph is.

```
graph_stats.py   →   me_pairs.py        →   me_cliques.py
what kind of         which negative         maximal ME cliques
graph is this        pairs are ME,          + the feature ledger
                     at FDR ≤ 0.05          ← THE DELIVERABLE
```

## Two invariants, for anything you write on top

**Rows and columns of J are alive positions. `alive_idx[pos]` is the SAE feature
id.** Both are integers in a similar range, so confusing them yields a
plausible-looking answer about the wrong features. In every output here,
`members`, `feature`, `feat_i`, `feat_j` and `partners` are **SAE ids**; `idx`,
`idx_i`, `idx_j` are **alive positions**. `graph_io.load_J` is the only place
the mapping is read.

**The file index is not the λ.** `J_l14_lam0.npz` is the first λ of that run's
grid. `graph_io.find_J` opens every candidate and checks the stored `lam`.

---

## 1. `graph_stats.py` — what kind of graph is this?

Descriptive, not inferential. Nothing downstream depends on it; it exists so the
ME selection is read against a known background.

Every structural number comes with a **null**, because none of them mean
anything alone:

| measure | null |
|---|---|
| modularity (Louvain, best of 5) | Erdős–Rényi matched on (n, m), **and** a degree-preserving rewiring |
| transitivity, mean local clustering | the same rewiring |
| degree distribution | a power-law GOF test, not a straight-looking log-log plot |

Two choices worth knowing:

- **Louvain runs on the positive subgraph.** Modularity is defined for affinity.
  Handing a community detector negative edges asks it to read suppression as
  weak attraction. With a few percent negative edges this changes little — and
  it means something.
- **Two nulls, not one.** Degree heterogeneity alone inflates Q, and an ER null
  cannot separate that from real community structure. A graph that beats the
  *rewired* null is a much stronger statement, and it costs one extra Louvain run.

### On the power law

The fit is Clauset–Shalizi–Newman done properly: discrete MLE for α, `x_min` by
KS minimisation, a GOF p-value from synthetic resampling, and a likelihood-ratio
test against a lognormal on the same tail.

> **Read the p-value, not α.** Fitting a power law always returns an α. `p ≤ 0.1`
> means the power law is **rejected**. A lognormal winning the LR test means
> "heavy-tailed", not "scale-free". And when the GOF test rejects, the LR only
> says which of two bad fits is less bad.

Measured on gemma-2-2b L14 at λ=4e-4: α pegs high with `x_min` out at degree 242,
and the GOF test rejects. The degree distribution is concentrated near its mean
of 153, which is what a graph whose density was set by an L1 penalty should look
like. That is a finding, not a failure of the fit.

### The sign numbers the next stage rests on

`frac_negative` is not the interesting number. These are:

- **`frac_nodes_with_neg`** — the share of features carrying at least one
  negative edge. "3% of edges are negative" is a completely different claim if
  those edges sit on 75% of nodes than if they sit on 3%.
- **the distribution of negative degree**, and **`neg_mass_on_top_1pct_nodes`** —
  negative mass concentrated on a few hub features is a different object from
  mass spread thinly over many.

---

## 2. `me_pairs.py` — which negative pairs are mutually exclusive?

This is the selection the ICLR paper makes, run on your graph.

A pair is mutually exclusive if the two features **suppress each other** *and*
live in the **same co-activation neighbourhood**. Neither alone is enough:
suppression alone can join two unrelated parts of the model; similarity alone is
just co-occurrence. It is the conjunction that says *these two compete for the
same slot*.

**The two coordinates**

```
strength     −J_ij,  for J_ij < 0
similarity   cos_pos(i,j) — cosine of the two coupling rows over the OTHER
             features, on J⁺ = max(J,0), with the pair's own coupling removed
             from both norms
```

- **Why J⁺ and not J.** On the full J, two clique members share a third member
  `m` with `J_im < 0` and `J_jm < 0`, whose **product is positive** in the dot
  product — so cliques get handed extra similarity simply for being cliques, and
  the clique-vs-lone-pair difference partly measures that artifact. On J⁺ shared
  suppression targets cannot contribute.
- **Why pair-removed.** `i` and `j` are themselves coupled; leaving `J_ij` in the
  norms lets a strong pair inflate its own similarity.

**One score, not a corner.** The old rule was `J_ij < 0 AND cos > 0.4`, which
calls a pair at (−1.2, 0.39) nothing and (−0.05, 0.41) mutually exclusive. The
score trades the two:

```
z(x) = Φ⁻¹(F(x))         F = the empirical cdf over the negative pairs
score = z_strength + z_similarity
```

Stouffer's combination of two one-sided tests, rank-based and therefore
distribution-free — `z = 2` is the 97.7th percentile whatever the shape. That
matters because `|J|` is heavy-tailed while a cosine is bounded: a moment-based
z would be dominated by the very tail it is meant to measure, and one pair at
`J = −3` would move the sd everyone else is divided by.

**Where the threshold comes from.** Shuffle the signed values of J over its fixed
support — permute the upper triangle, mirror it back. Every edge is kept, every
degree is kept, the joint (sign, |J|) law is preserved exactly; what is destroyed
is the relation between an edge's value and where it sits. Then

```
FDR(c) = (#null pairs ≥ c) / n_perm / (#real pairs ≥ c)
```

and take the smallest `c` within budget — the largest selected set inside the
error rate. A selected pair has a (suppression, similarity) combination that a
graph with the same edges and the same values, randomly assigned, produces at a
rate ≤ `--fdr`. **That is the claim, and it is the only claim.**

> **One caveat worth knowing before quoting the number.** In the real graph,
> strong edges *of either sign* sit between similar nodes. The value permutation
> flattens that, so part of what strength buys against this null is a generic
> edge property rather than exclusivity as such. `--null sign_strat` is the
> stricter test: magnitudes stay on their edges and only signs shuffle, within
> `|J|` strata, so strength alone can never clear it. Expect noticeably fewer
> pairs. Worth running once to see how much of the selection survives.

```bash
python graph_analysis/me_pairs.py --graph_dir ... --layer 14 --lam 4e-4 \
    --fdr 0.05 --n_perm 3
python graph_analysis/me_pairs.py ... --null sign_strat     # the strict check
```

`null_pairs.npz` stores **`score_pooled`** — the array the threshold was actually
computed from. The per-pair columns are the last permutation only; without the
pooled array on disk the threshold cannot be reproduced later.

---

## 3. `me_cliques.py` — the deliverable

The selected ME pairs are the edges of the **ME graph**. Its **maximal cliques**
are sets of features that are pairwise mutually exclusive and that no further
feature can be added to.

**Lone pairs are included.** A maximal clique of size 2 is an ME pair whose two
features share no common ME partner — two features that compete with each other
and with nothing else. That is a real finding, and dropping it would silently
restrict the ledger to features that happen to sit in bigger groups. They appear
as `k=2`; `--min_k 3` filters them out if you want only the larger groups.

**A feature can appear in more than one clique.** Maximal cliques overlap, and a
feature can compete in more than one contest. `n_cliques` per feature is how you
see it; it is not double counting.

**`k ≥ 3` is the stronger object.** A 3-clique required three independent
pairwise selections to survive, which the FDR calibration has already priced.

### Outputs

| file | what it is |
|---|---|
| `LEDGER.md` | **the artifact to read** — every clique, largest first, members as SAE ids with firing rates and couplings |
| `me_cliques.tsv` | one row per maximal clique, machine-readable |
| `me_features.tsv` | one row per feature: its ME partners, its cliques, its largest |
| `me_cliques.json` | all of the above, structured |

---

## Knobs

| flag | default | what it changes |
|---|---|---|
| `--fdr` | `0.05` | the error rate the pair selection is held to |
| `--n_perm` | `3` | permutation draws pooled into the null (the paper's 3); more = a finer threshold, linear cost |
| `--null` | `value` | `sign_strat` is the stricter alternative |
| `--sim` | `cos_pos` | `cos_excl` uses the full J (see the J⁺ argument above) |
| `--min_k` | `2` | `3` drops lone pairs from the ledger |
| `--quick` | off | skips the structural nulls in `graph_stats.py` |

## Validated against the paper

Run on the paper's own fitted graphs (gemma-2-2b, λ=4e-4) with the defaults
(`--n_perm 3 --seed 0`), the selection reproduces the published one exactly:
the same threshold, the same pair set, and the same cliques.

| | L14 paper | L14 here | L19 paper | L19 here |
|---|---:|---:|---:|---:|
| threshold `c` | 4.0792 | 4.0792 | 3.9239 | 3.9239 |
| achieved FDR | 0.0477 | 0.0477 | 0.0498 | 0.0498 |
| ME pairs | 433 | 433 (identical set) | 328 | 328 (identical set) |
| maximal cliques | 323 | 323 | — | — |
| cliques k≥3 | 32 | 32 (identical members) | — | — |
| largest clique | 7 | 7 | — | — |

Exactness needs the same random stream: every draw comes from one generator
seeded with `--seed`, in a fixed order (reference pairs first, then the
permutations). Changing `--n_perm` or `--seed` changes the null and moves the
threshold slightly; that is expected, and the selection stays inside the FDR
budget either way.

## Selftests

Each script builds a planted graph with a known answer and checks it, so a
change that breaks the method fails here rather than in a result.

```bash
python graph_analysis/graph_stats.py --selftest    # planted blocks: Q must be found
python graph_analysis/me_pairs.py    --selftest    # planted ME cliques: recall ≥ 90%
python graph_analysis/me_cliques.py  --selftest    # must recover exactly 10 k=4 cliques
```
