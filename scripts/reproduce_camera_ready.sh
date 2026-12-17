#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"
echo "Using python: $($PY --version 2>&1)"
"$PY" analysis/camera_ready/plot_camera_ready_figures_3_4.py
"$PY" analysis/camera_ready/plot_camera_ready_figures_5_6_v2.py
"$PY" analysis/camera_ready/plot_camera_ready_figure5_compact_v3.py
echo ""; echo "Done. Camera-ready outputs under analysis/camera_ready/figures/."
