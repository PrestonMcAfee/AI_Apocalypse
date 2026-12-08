#!/usr/bin/env bash
# Recalibrate the historical series against the live option-based rows,
# then republish. Same steps as the old GitHub "Recalibrate" workflow.
set -euo pipefail
cd "$(dirname "$0")/.."
FORCE_RUN=1 .venv/bin/python build_site.py     # today's snapshot (kept only if not worse)
.venv/bin/python backfill_history.py           # rewrite history.csv / history52.csv
.venv/bin/python build_site.py --render-only   # rebuild and publish the page
