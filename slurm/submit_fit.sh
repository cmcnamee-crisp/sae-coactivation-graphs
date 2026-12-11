#!/bin/bash
# slurm/submit_fit.sh — one layer's Ising fit as a SLURM array + a gated merge,
# optionally followed by the analysis.
#
#   SBATCH_CPU="--partition=cpu --account=mylab" \
#   MODEL=gemma-2-2b LAYER=12 bash slurm/submit_fit.sh
#
#   PARTS=8 CORES=8 ...      8 array tasks x 8 cores (the default)
#   ... --test-only          ask the scheduler, run nothing
#   ANALYSE=0 ...            stop after the merge
#
# The node set is split into PARTS STRIDES (i::PARTS), one array task each:
# cost per node scales with its active set and hub features cluster in id
# order, so strides finish together where contiguous blocks would not. The
# merge waits on afterok:<array>, so a failed part leaves it unrun, and
# merge_node_shards.py refuses anyway unless the parts cover every node once.
#
# Memory per task: see README "Compute". For gemma-2-2b at 2M tokens, 8 cores
# and 72G per task is comfortable; gemma-2-9b and llama dense layers need more.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source config.sh
coact_banner
: "${SBATCH_CPU:?set SBATCH_CPU to the flags your site needs, e.g. --partition=cpu --account=mylab}"
PARTS="${PARTS:-8}"; CORES="${CORES:-8}"
FIT_MEM="${FIT_MEM:-72G}"; FIT_TIME="${FIT_TIME:-24:00:00}"
mkdir -p slurm_logs "$GRAPH_DIR"
[ -f "$ACTS_DIR/manifest.json" ] || { echo "ERROR: no dump at $ACTS_DIR"; exit 1; }

PART_SCRIPT='set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=${SLURM_ARRAY_TASK_ID}
$PYTHON ising_train/lambda_sweep.py --shard_dir "$ACTS_DIR" --layer "$LAYER" \
    --out_dir "${GRAPH_DIR}_p${P}" --node_part "${P}/${PARTS}" \
    --lam_grid "$LAM_GRID" --alpha "$ALPHA" \
    --alive_lo "$ALIVE_LO" --alive_hi "$ALIVE_HI" --chunk "${CHUNK:-500}" \
    --n_jobs "${SLURM_CPUS_PER_TASK}" \
    --joblib_temp "${SLURM_TMPDIR:-${TMPDIR:-${GRAPH_DIR}_p${P}/.joblib}}"'

export PARTS
# shellcheck disable=SC2086
AID=$(sbatch --parsable "$@" $SBATCH_CPU \
    --array="0-$((PARTS - 1))" --job-name="fit_${MODEL}_l${LAYER}" \
    --nodes=1 --ntasks=1 --cpus-per-task="$CORES" --mem="$FIT_MEM" --time="$FIT_TIME" \
    --output="slurm_logs/fit_${MODEL}_l${LAYER}_%A_%a.out" \
    --export=ALL --wrap="$PART_SCRIPT")
case "$*" in *--test-only*) echo "$AID"; echo "(test-only: merge not queued)"; exit 0;; esac
echo "fit array: $AID"

SHARDS=""; for i in $(seq 0 $((PARTS - 1))); do SHARDS="$SHARDS ${GRAPH_DIR}_p${i}"; done
AFTER="set -euo pipefail
$PYTHON ising_train/merge_node_shards.py --layer $LAYER --out_dir $GRAPH_DIR --shards$SHARDS
$PYTHON ising_train/inspect_graph.py --graph_dir $GRAPH_DIR --layer $LAYER --lam $LAMBDA"
[ "${ANALYSE:-1}" = 1 ] && AFTER="$AFTER
bash graph_analysis/run_analysis.sh"

# shellcheck disable=SC2086
MID=$(sbatch --parsable $SBATCH_CPU --dependency="afterok:${AID}" \
    --job-name="merge_${MODEL}_l${LAYER}" --nodes=1 --ntasks=1 \
    --cpus-per-task=4 --mem=64G --time=04:00:00 \
    --output="slurm_logs/merge_${MODEL}_l${LAYER}_%j.out" \
    --export=ALL --wrap="$AFTER")
echo "merge$([ "${ANALYSE:-1}" = 1 ] && echo ' + analysis'): $MID  (afterok:$AID)"
echo "watch: squeue -u \$USER"
