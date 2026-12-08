#!/usr/bin/env bash
# Daily snapshot. Called by ai-apocalypse.timer six times each weekday
# (10:07am-3:07pm Eastern). build_site.py exits quickly if today already has
# a complete run or if it is outside market hours, so repeat calls are cheap.
# Run by hand with:  FORCE_RUN=1 deploy/run_daily.sh   (add OVERWRITE=1 to
# replace today's data even if an earlier run today was cleaner).
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python build_site.py "$@"
