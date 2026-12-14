#!/usr/bin/env bash
# QUELL — regenerate the manuscript's tables and figures from the committed result files. CPU only, no data download.
# Usage: bash reproduce.sh        v5.0 (second revision): Tables III-X checked cell by cell, Figs. 4-6 redrawn
#        bash reproduce.sh v4     v4.0: derived numbers, Tables II-XI, Figs. 4-6 and the 103 checks of that version
set -euo pipefail
cd "$(dirname "$0")"
if [ "${1:-v5}" = "v4" ]; then
  python3 scripts/21_derived_stats.py   > results/v4/derived_stats.json          # seeds, CIs, Glass's Δ, summaries
  python3 scripts/20_jetson_summary.py  > results/v4/jetson/jetson_summary.json  # on-device measurements
  python3 figures/make_fig4.py                                                     # cost-accuracy trade-off
  python3 figures/make_fig5.py                                                     # unknown-attack generalization
  python3 figures/make_fig6.py                                                     # random-noise sensitivity
  python3 scripts/22_verify_numbers.py                                             # manuscript tables == result files
  python3 scripts/23_make_tables.py > /dev/null                                    # Tables II-XI -> results/v4/tables/*.csv
  git diff --stat -- results figures 2>/dev/null || true                           # empty = bit-identical regeneration
  exit 0
fi
python3 scripts/48_v5_tables.py --check   # Tables III-X + seed and paired statistics -> results/v5/tables, compared with cells.json
python3 scripts/54_v5_verify_text.py      # every number in the text and the method settings of Section III vs. results and code
python3 scripts/51_v5_fig4.py             # Fig. 4, cost-accuracy on the Jetson (results/v5/jetson)
python3 scripts/47_v5_figures.py          # Figs. 5 and 6 (unknown-attack generalization, random-noise sensitivity)
# Figs. 1 and 2 (schematics): python3 scripts/52_v5_schematics.py  (needs Playwright with Chromium for the PNG files)
git diff --stat -- results/v5 figures/v5 2>/dev/null || true   # tables: empty; figures may differ in size with the matplotlib/font version
