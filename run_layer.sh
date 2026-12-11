#!/bin/bash
# run_layer.sh — one (model, layer), end to end, on this machine:
#   activations -> Ising fit -> ME pairs and cliques -> comparison with the paper.
#
#   bash run_layer.sh                                   # gemma-2-2b, layer 12
#   MODEL=gpt2-small LAYER=6 DEVICE=cpu bash run_layer.sh
#   MODEL=llama-3.1-8b LAYER=16 N_JOBS=32 bash run_layer.sh
#
# Every stage is resumable and skips work already on disk, so re-running after
# an interruption picks up where it stopped. See config.sh for every setting.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source config.sh

have_layer() { ls "$ACTS_DIR"/shard*_l"$(printf %02d "$LAYER")".npz >/dev/null 2>&1 && [ -f "$ACTS_DIR/manifest.json" ]; }

echo "== 1/4  activations =="
if have_layer && [ -z "${REDUMP:-}" ]; then
    echo "  found $ACTS_DIR with layer $LAYER — skipping (REDUMP=1 to re-run;"
    echo "  the dump resumes, so this only extends an unfinished one)"
else
    bash setup/run_dump.sh
fi

echo "== 2/4  Ising fit =="
bash ising_train/run_fit.sh

echo "== 3/4  ME pairs and cliques =="
bash graph_analysis/run_analysis.sh ${ANALYSIS_ARGS:-}

echo "== 4/4  against the paper =="
if [ "$LAMBDA" = "4e-4" ] && [ -z "$PILE_SUBSET" ] && [ "$N_TOKENS" = "2000000" ]; then
    $PYTHON scripts/compare_to_paper.py --model "$MODEL" --layer "$LAYER" \
        --graph_dir "$GRAPH_DIR" --analysis_dir "$ANALYSIS_DIR"
else
    echo "  (not the paper's configuration: lambda 4e-4, whole Pile, 2M tokens — skipping)"
fi
