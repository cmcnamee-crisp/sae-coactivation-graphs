#!/bin/bash
# config.sh — every choice this pipeline makes, in one place.
#
# The defaults reproduce the paper's co-activation graphs: the whole Pile
# (monology/pile-uncopyrighted, streamed in native order), 2M tokens, alive band
# 3e-4 < firing rate < 0.99, L1 strength lambda = 4e-4, ME selection at FDR 0.05
# against 3 value permutations.
#
# Override anything in the environment; nothing is hard-coded downstream:
#     MODEL=gpt2-small LAYER=6 bash run_layer.sh
#
# Every script sources this file and prints what it resolved, so a run's log
# always states the choices it was made under.

# ── the model and SAE ───────────────────────────────────────────────────────
# MODEL selects a row of setup/model_registry.py, which holds the HF model id,
# the SAE release, the SAE id template, the residual hook path, and whether the
# SAE needs activation centering. The four models in the paper:
#
#   MODEL          HF model                  SAEs                 width   layers
#   gpt2-small     gpt2                      gpt2-small-res-jb    24,576  12
#   gemma-2-2b     google/gemma-2-2b         Gemma Scope 16k      16,384  26
#   gemma-2-9b     google/gemma-2-9b         Gemma Scope 16k      16,384  42
#   llama-3.1-8b   meta-llama/Llama-3.1-8B   Llama Scope 8x       32,768  32
#
# Gemma and Llama are gated on Hugging Face: accept the licence on the model
# page and run `huggingface-cli login` first.
export MODEL="${MODEL:-gemma-2-2b}"
export SAE_WIDTH="${SAE_WIDTH:-}"        # empty = the registry default, which is
                                         # the paper's width for every model

# ── which layer(s) ──────────────────────────────────────────────────────────
# LAYER is the one layer run_layer.sh fits and analyses. DUMP_LAYERS is what the
# forward pass records; one pass yields every requested layer, so if you will
# fit several layers of a model, dump them together (DUMP_LAYERS=all) and pay
# for the corpus once. Defaults to just LAYER.
export LAYER="${LAYER:-12}"
export DUMP_LAYERS="${DUMP_LAYERS:-$LAYER}"

# ── the corpus ──────────────────────────────────────────────────────────────
# monology/pile-uncopyrighted, `train`, streamed in native order with no shuffle
# and no seed: row N is the same document on every run. One sequence per
# document, truncated to 128 tokens, BOS position dropped. The paper uses the
# whole Pile; PILE_SUBSET restricts to one component by meta.pile_set_name
# (e.g. FreeLaw, Github) -- NOT what the paper did.
export PILE_SUBSET="${PILE_SUBSET:-}"
export N_TOKENS="${N_TOKENS:-2000000}"
export SHARD_TOKENS="${SHARD_TOKENS:-20000}"

# ── binarization and the alive band ─────────────────────────────────────────
# A feature fires at a token iff its SAE code is > 0. Only features whose firing
# rate lies in [ALIVE_LO, ALIVE_HI] become nodes. At 2M tokens, 3e-4 is ~600
# firings. The band is part of the graph's identity: change it and you have a
# different graph, not a tuned one.
export ALIVE_LO="${ALIVE_LO:-3e-4}"
export ALIVE_HI="${ALIVE_HI:-0.99}"

# ── the Ising fit ───────────────────────────────────────────────────────────
# LAMBDA is the graph this pipeline hands to the analysis. Smaller = denser.
export LAMBDA="${LAMBDA:-4e-4}"

# LAM_GRID is the descending, warm-started path the solver walks to get there.
# Warm starts make each lambda converge from the previous solution, so the path
# costs little more than one lambda -- and the paper's graphs came from these
# paths, so walking the same one reproduces its solution at 4e-4 up to solver
# tolerance. The defaults are the paper's per-model grids, stopped at 4e-4.
# To also get the denser graphs of the paper's lambda-robustness appendix, add
# smaller values (gemma: 2.5e-4; gpt2-small/llama: 2.5e-4,1.6e-4). Each extra
# lambda costs more than the last, since denser graphs are slower to fit.
if [ -z "${LAM_GRID:-}" ]; then
    case "$MODEL" in
        gemma-2-2b|gemma-2-9b|2b|9b) LAM_GRID="2.5e-3,1.6e-3,1e-3,6.3e-4,4e-4" ;;
        *)                           LAM_GRID="1e-3,6.3e-4,4e-4" ;;
    esac
fi
export LAM_GRID
export ALPHA="${ALPHA:-1.0}"            # +1: per-feature lambda_i = lambda * sd_i / median sd

# ── ME pair selection ───────────────────────────────────────────────────────
export FDR="${FDR:-0.05}"
export N_PERM="${N_PERM:-3}"
export SEED="${SEED:-0}"

# ── compute ─────────────────────────────────────────────────────────────────
# DEVICE for the forward pass: auto (CUDA if visible), cuda, mps, or cpu.
# CPU/MPS are fine for gpt2-small; the gemma/llama dumps want a CUDA GPU
# (gemma-2-2b ~9 GiB, gemma-2-9b ~27 GiB, llama-3.1-8b ~31 GiB resident).
export DEVICE="${DEVICE:-auto}"

# N_JOBS worker processes for the fit. Each one holds per-node caches, so the
# fit caps the count to what fits in MEM_GB (default: 85% of physical RAM, or
# the SLURM allocation). See README "Compute" for measured sizes.
export N_JOBS="${N_JOBS:-$(python3 -c 'import os; print(os.cpu_count() or 1)')}"
export MEM_GB="${MEM_GB:-}"
export PYTHON="${PYTHON:-python3}"

# ── paths ───────────────────────────────────────────────────────────────────
export RESULTS="${RESULTS:-results}"
_CORPUS_TAG="${PILE_SUBSET:-pile}"
export ACTS_DIR="${ACTS_DIR:-${RESULTS}/acts_${MODEL}_${_CORPUS_TAG}}"
export GRAPH_DIR="${GRAPH_DIR:-${RESULTS}/graphs_${MODEL}_${_CORPUS_TAG}/l${LAYER}}"
export ANALYSIS_DIR="${ANALYSIS_DIR:-${GRAPH_DIR}/analysis}"

coact_banner() {
    echo "────────────────────────────────────────────────────────────────"
    echo " model        ${MODEL}   sae width ${SAE_WIDTH:-<registry default>}   layer ${LAYER}"
    echo " corpus       monology/pile-uncopyrighted  subset=${PILE_SUBSET:-<none: whole pile>}"
    echo " tokens       ${N_TOKENS}  (dump layers: ${DUMP_LAYERS})"
    echo " alive band   ${ALIVE_LO} < firing rate < ${ALIVE_HI}"
    echo " lambda       ${LAMBDA}   path ${LAM_GRID}   alpha ${ALPHA}"
    echo " ME selection FDR ${FDR}, ${N_PERM} permutations, seed ${SEED}"
    echo " acts  ->     ${ACTS_DIR}"
    echo " graph ->     ${GRAPH_DIR}"
    echo "────────────────────────────────────────────────────────────────"
}
