# SAE co-activation graphs

Code to reproduce the feature co-activation graphs and the mutually exclusive
(ME) feature pairs and cliques from

> **To be or not to be: Mutually exclusive features in language models.**
> Cameron McNamee, Hadas Orgad, Gaia Grosso, Naomi Saphra, Demba Ba. ICLR 2027.

For one layer of a language model, the pipeline runs a corpus through the model
and a sparse autoencoder (SAE), records which SAE features fire on each token,
and fits an Ising model to those firing patterns. The result is a sparse
symmetric coupling matrix **J**: `J_ij < 0` means features *i* and *j* suppress
each other once every other feature is held fixed. Pairs that suppress each
other **and** share the same co-activation neighbourhood are the ME pairs.
Their maximal cliques are ME families such as digits, months, pronouns and
compass directions.

```
setup/                ising_train/              graph_analysis/
model + SAE + Pile    binarize, fit the         ME pairs at FDR 0.05,
→ sparse SAE codes    Ising model → J           maximal cliques, ledger
   (GPU)                 (CPU)                     (CPU)
```

Everything runs on a single machine. A SLURM cluster is optional: `slurm/` has
scripts that split the fit across array tasks.

## Install

Python ≥ 3.10. Install PyTorch first, with the build that matches your hardware
(see [pytorch.org](https://pytorch.org/get-started/locally/)). Then:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch                 # or the CUDA build for your driver
pip install -r requirements.txt
python setup/check_env.py         # preflight: packages, GPU, HF auth, disk
```

Gemma-2 and Llama-3.1 are gated on Hugging Face. Accept the licence on the model
page, then run `huggingface-cli login`. A 401 or 403 error means the licence was
not accepted; retrying won't fix it.

## Quick start: one layer of GPT-2 Small on a laptop

```bash
MODEL=gpt2-small LAYER=6 DEVICE=cpu N_TOKENS=200000 bash run_layer.sh
```

This takes minutes on a CPU (`DEVICE=mps` on Apple silicon). It runs the forward
pass, fits the graph, selects ME pairs and writes the clique ledger to
`results/graphs_gpt2-small_pile/l6/analysis/me_cliques/LEDGER.md`. At 200k
tokens it is a smaller graph than the paper's. The next section reproduces the
paper.

## Reproducing the paper

The paper's settings are the defaults in [`config.sh`](config.sh):

| choice | value |
|---|---|
| models | gpt2-small (12 layers), gemma-2-2b (26), gemma-2-9b (42), llama-3.1-8b (32) |
| SAEs | gpt2-small-res-jb (24,576), Gemma Scope 16k residual, Llama Scope 8x (32,768) |
| corpus | `monology/pile-uncopyrighted`, `train`, streamed in native order, whole Pile |
| tokens | 2,000,000; one sequence per document, ≤128 tokens, BOS dropped |
| fires | SAE code > 0 |
| graph nodes | features with firing rate in [3e-4, 0.99] |
| estimator | node-wise L1 logistic regression (pseudolikelihood), per-feature λ_i = λ·sd_i / median(sd), AND-symmetrised |
| λ | 4e-4 |
| ME selection | rank-z(−J) + rank-z(neighbourhood similarity on J⁺), threshold at FDR 0.05 against 3 value permutations, seed 0 |

**One layer:**

```bash
MODEL=gemma-2-2b LAYER=12 bash run_layer.sh
```

The last step compares your graph with the paper's numbers for that layer. Each
layer is checked on alive nodes, edges, mean degree, negative fraction, ME
pairs, threshold, cliques and largest clique:

```
gemma-2-2b  layer 14
  quantity                  paper        yours      diff
  n_alive                   15497        15497    +0.00%
  n_edges             1.18543e+06  1.18543e+06    +0.00%
  n_me_pairs                  433          433    +0.00%
  ...
```

The token count and the alive node set are deterministic and should match
exactly. The fit is solved to a tolerance, in parallel, so a few near-zero edges
can differ between runs. That shifts the ME threshold slightly, so pair and
clique counts can move by a few percent. `scripts/compare_to_paper.py` flags
only differences larger than that. The reference numbers for all 112 graphs are
in [`reference/paper_graphs_lam4e-4.tsv`](reference/paper_graphs_lam4e-4.tsv).

**Every graph in the paper:**

```bash
bash reproduce_paper.sh                                 # all four models
MODELS="gpt2-small gemma-2-2b" bash reproduce_paper.sh  # a subset
```

Per model this runs one forward pass for all layers, then fits and analyses each
layer in turn. Every stage is resumable. Read **Compute** first: on one machine
the full run takes days. The 112 fits are independent, so they parallelise
perfectly on a cluster (`slurm/`).

## Compute

| stage | needs | gemma-2-2b, one layer, 2M tokens |
|---|---|---|
| forward pass, all layers at once | GPU: ~9 GiB (2b), ~27 (9b), ~31 (llama-8b), ~1.5 (gpt2-small) | on the order of an hour on one A100 for all 26 layers |
| Ising fit | CPU; ~7 GB + ~5 GB per worker | ~15.7k nodes × a few s/node ÷ workers: a few hours on 64 cores, more for dense layers |
| analysis | CPU, 1 core, a few GB | ~1–5 min |

Disk for the 2M-token activation dumps (all layers): gpt2-small ~5 GB,
gemma-2-2b ~20 GB, gemma-2-9b ~33 GB, llama-3.1-8b ~14 GB. The graphs are a
few tens of MB per layer, and the dump can be deleted once a model's layers are
fitted.

The fit caps its own worker count to fit memory (`MEM_GB`, default 85% of RAM)
and checkpoints every chunk of nodes, so it can be stopped and resumed. Denser
graphs (smaller λ, early gemma-2-9b layers) cost more.

## Layout

```
config.sh                    every setting, with the reason for its default
run_layer.sh                 one (model, layer), end to end
reproduce_paper.sh           every graph in the paper
setup/                       model registry, forward pass, shard format    → setup/README.md
ising_train/                 binarize, L1 pseudolikelihood path, merge     → ising_train/README.md
graph_analysis/              graph statistics, ME pairs, cliques, ledger   → graph_analysis/README.md
scripts/compare_to_paper.py  your numbers vs. the paper's, per layer
reference/                   the paper's per-layer numbers (λ = 4e-4)
slurm/                       optional: dump job, array fit + gated merge
tests/                       selftests and a synthetic end-to-end test
```

Each stage directory has a README that explains its choices. Two things matter
when you build on the outputs:

- **Rows and columns of J are alive positions. `alive_idx[pos]` is the SAE
  feature id.** In every output, `members`, `feat_i` and `feat_j` are SAE ids,
  and `idx`, `idx_i` and `idx_j` are alive positions.
- **J is in spin units** (`convention=spin_pm1`), recovered from a `{0,1}`-coded
  fit. **The file index is not λ**: `J_l12_lam4.npz` is the fifth λ of that
  run's grid, so read the stored `lam`. `graph_io.find_J` does this for you.

## Tests

```bash
bash tests/run_tests.sh
```

This runs the selftests (planted graphs for the ME selection, the clique
ledger and the graph statistics), the shard-format smoke test, and
`tests/synthetic_e2e.py`. The synthetic test writes a fake activation dump with
planted ME cliques and runs the real fit on it twice, once in one process and
once split in two and merged. It checks that both give the same graph, that
every planted pair is negatively coupled, and that the planted cliques are
selected. It needs no GPU, model or network, and runs in a couple of minutes.

## Citation

```bibtex
@inproceedings{mcnamee2027mutually,
  title     = {To be or not to be: Mutually exclusive features in language models},
  author    = {McNamee, Cameron and Orgad, Hadas and Grosso, Gaia and Saphra, Naomi and Ba, Demba},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## License

MIT. See [`LICENSE`](LICENSE).
