#!/bin/bash
# slurm/submit_dump.sh — the forward pass as one SLURM GPU job.
#
#   SBATCH_GPU="--partition=gpu --account=mylab --gres=gpu:1" \
#   MODEL=gemma-2-2b DUMP_LAYERS=all bash slurm/submit_dump.sh
#
#   ... --test-only        ask the scheduler whether it would accept the job
#
# SBATCH_GPU carries every site-specific flag (partition, account, GPU type,
# QOS). Nothing site-specific is baked in anywhere else. Memory the card needs:
# gemma-2-2b ~9 GiB, gemma-2-9b ~27 GiB, llama-3.1-8b ~31 GiB, gpt2-small ~1.5.
#
# Activate your environment BEFORE submitting: the job inherits this shell's
# environment (--export=ALL), PATH included.
#
# Compute nodes are often offline. Warm the Hugging Face cache first, on a node
# with network:   python setup/fetch_models.py --model $MODEL --layers all
# The corpus itself is streamed, so the GPU node does need to reach
# huggingface.co for monology/pile-uncopyrighted. If yours cannot, stream the
# dump from a node that can, or pre-download the dataset and point HF_HOME at it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source config.sh
coact_banner
: "${SBATCH_GPU:?set SBATCH_GPU to the flags your site needs, e.g. --partition=gpu --account=mylab --gres=gpu:1}"
mkdir -p slurm_logs

# Never put a comma-containing value inside --export=: sbatch splits that list
# on commas and silently drops the rest. Everything goes through ALL instead.
# shellcheck disable=SC2086
sbatch "$@" $SBATCH_GPU \
    --job-name="dump_${MODEL}" --nodes=1 --ntasks=1 \
    --cpus-per-task="${DUMP_CORES:-8}" --mem="${DUMP_MEM:-64G}" --time="${DUMP_TIME:-24:00:00}" \
    --output="slurm_logs/dump_${MODEL}_%j.out" \
    --export=ALL \
    --wrap="bash setup/run_dump.sh"
