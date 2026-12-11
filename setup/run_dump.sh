#!/bin/bash
# setup/run_dump.sh — the forward pass: sparse SAE codes for $DUMP_LAYERS.
#
#   bash setup/run_dump.sh                          # config.sh defaults
#   MODEL=gpt2-small DUMP_LAYERS=all DEVICE=cpu bash setup/run_dump.sh
#   MODEL=gemma-2-2b DUMP_LAYERS=all bash setup/run_dump.sh
#
# Resumable: an interrupted run continues from its last shard when re-run with
# the same settings. Raising N_TOKENS and re-running extends a finished dump.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source config.sh
coact_banner

WIDTH_ARG=(); [ -n "$SAE_WIDTH" ] && WIDTH_ARG=(--sae_width "$SAE_WIDTH")
SUBSET_ARG=(); [ -n "$PILE_SUBSET" ] && SUBSET_ARG=(--pile_subset "$PILE_SUBSET")
CPU_ARG=(); [ "$DEVICE" = "auto" ] || CPU_ARG=(--device "$DEVICE")

mkdir -p "$ACTS_DIR"

# The memory check first: loads model + SAEs, reports residency, exits. About a
# minute, and the only way to learn about an OOM before the corpus is read.
$PYTHON setup/dump_sparse_acts.py --check_saes --model "$MODEL" \
    "${WIDTH_ARG[@]}" --layers "$DUMP_LAYERS" "${CPU_ARG[@]}" --allow_cpu

$PYTHON setup/dump_sparse_acts.py \
    --model "$MODEL" "${WIDTH_ARG[@]}" \
    --layers "$DUMP_LAYERS" \
    --n_tokens "$N_TOKENS" \
    --shard_tokens "$SHARD_TOKENS" \
    "${SUBSET_ARG[@]}" "${CPU_ARG[@]}" --allow_cpu \
    --out_dir "$ACTS_DIR"

# Check what came out, for every dumped layer that is the one we will fit.
case ",$DUMP_LAYERS," in
    *",$LAYER,"*|",all,") INSPECT_LAYER="$LAYER" ;;
    *) INSPECT_LAYER="${DUMP_LAYERS%%,*}" ;;
esac
$PYTHON setup/inspect_acts.py --shard_dir "$ACTS_DIR" --layer "$INSPECT_LAYER" \
    --alive_lo "$ALIVE_LO" --alive_hi "$ALIVE_HI" --expect_tokens "$N_TOKENS"
