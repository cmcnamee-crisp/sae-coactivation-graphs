#!/bin/bash
# tests/run_tests.sh — everything that runs without a GPU, a model or a network.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python3}"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT

echo "== shard format smoke test";  $PY setup/dump_sparse_acts.py --smoke --out_dir "$T/smoke" 2>&1 | tail -1
echo "== ME pair selection";        $PY graph_analysis/me_pairs.py --selftest --out "$T/me" | tail -2
echo "== ME cliques";               $PY graph_analysis/me_cliques.py --selftest | tail -2
echo "== graph statistics";         $PY graph_analysis/graph_stats.py --selftest | tail -2
echo "== synthetic end to end";     $PY tests/synthetic_e2e.py
echo; echo "ALL TESTS PASSED"
