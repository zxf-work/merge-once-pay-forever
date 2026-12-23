#!/usr/bin/env bash
# Regenerate every paper figure from the included result JSONs and check every plotted value. Run from the package root:
#   bash repro/make_figures.sh [OUT=figures]          (PYTHON=... to pick the interpreter; default python3)
# Needs python3 with numpy and matplotlib (README, Quick start step 1). Each script prints every plotted value and writes
# OUT/<figure>.{pdf,png,values.json}; repro/check_figures.py (stdlib only) then re-reads the JSONs, recomputes every
# value in the .values.json sidecars and exits non-zero on any mismatch.
# Also rewrites results/derived/A_c5_breakeven_{0.9,0.95}.md (the break-even tables that Figure 6 reads); from the
# shipped results/A these come out byte-identical to the shipped copies. bench/tests/test_breakeven.py (stdlib)
# checks the break-even script itself.
set -euo pipefail
OUT="${1:-figures}"; mkdir -p "$OUT" results/derived
PY="${PYTHON:-python3}"
"$PY" plots/fig1_trajectories.py results/A "$OUT"     # Figure 1: H after each merge at 100M (lifecycle trajectories)
"$PY" plots/fig3_beam_coverage.py results/A "$OUT"    # Figure 2: (a) beam width, (b) knee by dataset, (c) coverage
"$PY" plots/fig2_cost_frontier.py results/A "$OUT" --dynamic=results/A/cpu/r1/dl   # Figure 3: (a) merge cost vs H at 100M, (b) HM lambda incl. the published rule
"$PY" plots/fig4_param_grid.py . "$OUT"               # Figure 4: build-parameter grid (reads results/A/*/sweep)
"$PY" bench/driver/c5_breakeven.py 0.9 results/A > results/derived/A_c5_breakeven_0.9.md    # break-even tables (stdlib)
"$PY" bench/driver/c5_breakeven.py 0.95 results/A > results/derived/A_c5_breakeven_0.95.md
"$PY" plots/fig5_breakeven.py results/derived/A_c5_breakeven_0.9.md "$OUT"   # Figure 6: break-even rho*
"$PY" plots/fig6_deletes.py results/A "$OUT"          # Figure 5: deletes
"$PY" repro/check_figures.py results/A "$OUT"         # every plotted value vs the result JSONs (exit 1 on mismatch)
