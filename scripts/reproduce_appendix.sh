#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"
echo "Using python: $($PY --version 2>&1)"
for script in analysis/appendix/scripts/app_*.py; do
  base="$(basename "$script")"
  case "$base" in
    app_common.py|app_check_data.py) continue ;;
  esac
  echo ""; echo "=== $base ==="
  "$PY" "$script"
done
echo ""; echo "=== app_check_data.py ==="
"$PY" analysis/appendix/scripts/app_check_data.py
echo ""; echo "Done. Appendix outputs under appendix/figures/ and appendix/tables/."
