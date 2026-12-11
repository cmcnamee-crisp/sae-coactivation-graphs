#!/bin/bash
# ising_train/run_fit.sh — fit ONE layer's co-activation graph on this machine.
#
#   bash ising_train/run_fit.sh
#   LAYER=20 N_JOBS=16 bash ising_train/run_fit.sh
#
# CPU only. Walks the warm-started lambda path $LAM_GRID for every alive node,
# AND-symmetrises, and writes one graph per lambda into $GRAPH_DIR. Checkpointed
# per chunk of nodes: re-running after an interruption resumes.
#
# To split one layer across machines or SLURM array tasks instead, see slurm/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source config.sh
coact_banner

if [ ! -f "$ACTS_DIR/manifest.json" ]; then
    echo "ERROR: no activation dump at $ACTS_DIR (manifest.json missing)."
    echo "       Run setup/run_dump.sh first, or set ACTS_DIR."
    exit 1
fi
if ! ls "$ACTS_DIR"/shard*_l"$(printf %02d "$LAYER")".npz >/dev/null 2>&1; then
    echo "ERROR: $ACTS_DIR has no shards for layer $LAYER."
    echo "       Re-dump with DUMP_LAYERS including $LAYER."
    exit 1
fi
mkdir -p "$GRAPH_DIR"

MEM_ARG=(); [ -n "$MEM_GB" ] && MEM_ARG=(--mem_budget_gb "$MEM_GB")

# Each joblib worker is a process; letting BLAS thread inside them
# oversubscribes the machine and is measurably slower.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

$PYTHON ising_train/lambda_sweep.py \
    --shard_dir "$ACTS_DIR" \
    --layer "$LAYER" \
    --out_dir "$GRAPH_DIR" \
    --lam_grid "$LAM_GRID" \
    --alpha "$ALPHA" \
    --alive_lo "$ALIVE_LO" --alive_hi "$ALIVE_HI" \
    --chunk "${CHUNK:-500}" \
    --n_jobs "$N_JOBS" "${MEM_ARG[@]}"

$PYTHON ising_train/inspect_graph.py --graph_dir "$GRAPH_DIR" --layer "$LAYER" --lam "$LAMBDA"
