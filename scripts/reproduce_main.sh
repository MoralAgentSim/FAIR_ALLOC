#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"
echo "Using python: $($PY --version 2>&1)"
run() { echo ""; echo "=== $1 ==="; shift; "$PY" "$@"; }
run "Learning trajectories and late profiles" analysis/main/fig_learning_trajectories_profiles.py
run "Negotiation transition heatmap" analysis/main/fig_negotiation_transition_heatmap.py
run "Complete-system contrasts and profile signatures" analysis/main/figS_v2.py
run "Two-stage revision pathways" analysis/main/figP_revision_pathways.py
run "Human ratings and acceptance-norm regression tables" analysis/main/figureV_tables.py
echo ""; echo "Done. Outputs under results/fairness_audit/05_figures/ and 06_tables/."
