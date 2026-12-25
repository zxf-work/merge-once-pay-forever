# Figure scripts

The script numbers do not follow the paper's figure numbers. Map:

| Paper | Script | Size (in) | Run (from the package root) |
|---|---|---|---|
| Figure 1 (H after each merge at 100M, 1 x 6 panels) | `fig1_trajectories.py` | 7.0 x 1.62 | `python3 plots/fig1_trajectories.py results/A figures` |
| Figure 2 ((a) merge width on SIFT1M, (b) merge width by dataset and size, (c) coverage) | `fig3_beam_coverage.py` | 7.0 x 1.85 | `python3 plots/fig3_beam_coverage.py results/A figures` |
| Figure 3 (build-parameter grid) | `fig4_param_grid.py` | 7.0 x 1.45 | `python3 plots/fig4_param_grid.py . figures` (takes the package root) |
| Figure 4 (deletes: merged operators; unmerged with tombstones) | `fig6_deletes.py` | 7.0 x 1.62 | `python3 plots/fig6_deletes.py results/A figures` |
| Figure 5 (HM lambda and RNSM: D_R against cumulative merge CPU) | `fig2_cost_frontier.py` | 3.33 x 1.75 | `python3 plots/fig2_cost_frontier.py results/A figures [--dynamic=DIR]` |
| Figure 6 (break-even rho*, dot plot) | `fig5_breakeven.py` | 3.33 x 2.4 | `python3 plots/fig5_breakeven.py results/derived/A_c5_breakeven_0.9.md figures` |

`bash repro/make_figures.sh [OUT]` runs all six (and regenerates `results/derived/A_c5_breakeven_{0.9,0.95}.md`
first), then `repro/check_figures.py`.

`style.py` is the shared style module: operator -> display name, colour, marker and line style (defined once), the
rcParams (7 pt text, 0.5 pt axes, no top/right spines, TrueType fonts in the PDF), the print widths (column 3.33 in,
full 7.0 in), and the values sidecar. Figures are saved at their exact print size (no tight bounding box), so
`\includegraphics[width=\textwidth]` / `[width=\columnwidth]` prints them at 100%.

Each script prints every plotted value and writes `<OUT>/<name>.{pdf,png,values.json}`. The `.values.json` sidecar
lists every plotted value with a derivation spec (JSON path, or D_R over rounds, ratio, mean, median, seed min/max,
break-even table cell); `repro/check_figures.py` (stdlib only) re-reads the result JSONs, evaluates each spec with
its own code and exits non-zero on any mismatch.

Seeds: where three order seeds exist (seed 11 = the base file, seeds 12/13 = `*_s12` / `*_s13` in `r1/`, `e1/`,
`e1b/`), the marker or line is seed 11 and the bar or band is the min-max over the three; single runs are hollow
markers. Figure 5 accepts `--dynamic=DIR` to add the published dynamic-lambda HM runs (`make_figures.sh` passes it).
Figure 5 divides every point on a line by one rebuild CPU, the median of `fresh_build_cpu_s` over the runs drawn on
that line, because repeated rebuilds of the same index differ in CPU time; each run's ratio to its own rebuild stays
in its file (`rounds[-1].cum_cpu_over_ref_build_cpu`). RNSM is a square at seed 11 with bars over its three order
seeds and the identical reruns in `cpu/rnsm_rerun/`, tagged with the dataset's initial and the number of merges; its
D_R is the common-entry one (`H_r_flat`).
In Figure 1(f) each MS MARCO-100M run is divided by the mean of two rebuilds of the same live vectors: two shuffled
hnswlib rebuilds for Ins-hnsw and the unmerged segments (`ref_shuffled_msmarco100m_r{2,5}.json`), and the flat
rebuilds of the Ins-flat and Closure runs for those two; `results/A/cluster/rebase/rebased_refs.json` lists the same
values with their ranges.
In Figure 2(c) the x axis is the distance computations of the ten merges over those of one flat rebuild of the final
index.
`runs/RUN_MAP.md` lists the input files and launch scripts per figure.
