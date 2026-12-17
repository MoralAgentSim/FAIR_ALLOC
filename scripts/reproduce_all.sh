#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"
bash scripts/reproduce_main.sh
bash scripts/reproduce_appendix.sh
bash scripts/reproduce_camera_ready.sh
echo ""; echo "All figures and tables reproduced."
