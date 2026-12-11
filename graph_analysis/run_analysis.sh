#!/bin/bash
# graph_analysis/run_analysis.sh — the three analysis stages, in order.
#
#   bash graph_analysis/run_analysis.sh                 # all three
#   bash graph_analysis/run_analysis.sh --quick         # skip the structural nulls
#   LAYER=20 bash graph_analysis/run_analysis.sh
#
# CPU only, minutes per graph. Runs wherever the graph is.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source config.sh
coact_banner

if ! ls "${GRAPH_DIR}"/J_l"${LAYER}"_lam*.npz >/dev/null 2>&1; then
    echo "ERROR: no graph in ${GRAPH_DIR} for layer ${LAYER}."
    echo "       Run ising_train/run_fit.sh first, or set GRAPH_DIR."
    exit 1
fi
echo "analysis -> ${ANALYSIS_DIR}"

# 1. descriptive: degree, power law, modularity, clustering, sign structure
$PYTHON graph_analysis/graph_stats.py \
    --graph_dir "$GRAPH_DIR" --layer "$LAYER" --lam "$LAMBDA" \
    --out "$ANALYSIS_DIR" --seed "$SEED" "$@"

# 2. the selection: which negative pairs are mutually exclusive, at FDR
$PYTHON graph_analysis/me_pairs.py \
    --graph_dir "$GRAPH_DIR" --layer "$LAYER" --lam "$LAMBDA" \
    --out "${ANALYSIS_DIR}/me_pairs" --fdr "$FDR" --n_perm "$N_PERM" --seed "$SEED"

# 3. maximal ME cliques and the feature ledger
$PYTHON graph_analysis/me_cliques.py \
    --graph_dir "$GRAPH_DIR" --layer "$LAYER" --lam "$LAMBDA" \
    --pairs_json "${ANALYSIS_DIR}/me_pairs/me_pairs.json" \
    --out "${ANALYSIS_DIR}/me_cliques"

echo
echo "────────────────────────────────────────────────────────────────"
echo " LEDGER:   ${ANALYSIS_DIR}/me_cliques/LEDGER.md"
echo " pairs:    ${ANALYSIS_DIR}/me_pairs/me_pairs.json"
echo " stats:    ${ANALYSIS_DIR}/graph_stats.json"
echo "────────────────────────────────────────────────────────────────"
