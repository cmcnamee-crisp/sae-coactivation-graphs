#!/bin/bash
# reproduce_paper.sh — every co-activation graph in the paper, one machine.
#
#   bash reproduce_paper.sh                         # all four models, every layer
#   MODELS="gpt2-small gemma-2-2b" bash reproduce_paper.sh
#   MODELS=gemma-2-9b LAYERS="0 10 20 30 41" bash reproduce_paper.sh
#
# Per model: ONE forward pass records every layer (DUMP_LAYERS=all), then each
# layer is fitted and analysed in turn, then the whole model is compared with
# reference/paper_graphs_lam4e-4.tsv.
#
# THIS IS A LOT OF COMPUTE. Read README "Compute" first. The 112 fits are
# independent, so on a cluster run them in parallel instead (slurm/README.md);
# on one machine this script runs them back to back and resumes if stopped.
#
# Disk for the activation dumps at 2M tokens (they can be deleted once a
# model's layers are fitted; the graphs are a few tens of MB per layer):
#   gpt2-small ~5 GB, gemma-2-2b ~20 GB, gemma-2-9b ~33 GB, llama-3.1-8b ~14 GB
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

MODELS="${MODELS:-gpt2-small gemma-2-2b gemma-2-9b llama-3.1-8b}"

for M in $MODELS; do
    NL=$(python3 -c "import sys; sys.path.insert(0,'setup'); import model_registry as R; print(R.get('$M').n_layers)")
    LAYERS_M="${LAYERS:-$(seq 0 $((NL - 1)))}"
    echo "################################################################"
    echo "# $M: layers $(echo $LAYERS_M | tr '\n' ' ')"
    echo "################################################################"

    # one forward pass for every layer this model needs
    DUMP_LIST=$(echo $LAYERS_M | tr ' ' ',')
    [ -z "${LAYERS:-}" ] && DUMP_LIST=all
    MODEL="$M" LAYER="$(echo $LAYERS_M | awk '{print $1}')" DUMP_LAYERS="$DUMP_LIST" \
        bash setup/run_dump.sh

    for L in $LAYERS_M; do
        echo "---------------------------------------------------- $M layer $L"
        MODEL="$M" LAYER="$L" bash ising_train/run_fit.sh
        MODEL="$M" LAYER="$L" bash graph_analysis/run_analysis.sh --quick
    done

    MODEL="$M" bash -c 'source config.sh; python3 scripts/compare_to_paper.py \
        --model "$MODEL" --all --graphs_root "${RESULTS}/graphs_${MODEL}_pile"' \
        | tee "results/compare_${M}.txt"
done
