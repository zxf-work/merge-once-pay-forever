"""Paper Figure 3 (script number 4): D_R at recall 0.9 per operator across the build-parameter grid (SIFT1M 14, GIST1M 9,
BigANN-10M 4 (M, ef_c) points), read and validated through bench/driver/sweep_table.load (same checks as its
tables). Tick labels: ef_c, grouped under a shared M label. One run per point (seed 11), so no seed bars; markers are
filled because every point is a single run of the same kind (stated in the caption).
Usage: <repo_root> <out>."""
import contextlib
import glob
import io
import os
import sys
from style import FULL_W, NAME, REF, T, Values, plt, save, style

repo = sys.argv[1]; out = sys.argv[2]; os.makedirs(out, exist_ok=True)
sys.path.insert(0, repo)
from bench.driver import sweep_table as st  # noqa: E402

root = os.path.join(repo, 'results/A')
V = Values('fig4_param_grid', root)
files = sorted(glob.glob(os.path.join(root, '*/sweep/*.json')))
with contextlib.redirect_stdout(io.StringIO()) as log:
    cells, beams = st.load(files)
failed = {l.split()[1] for l in log.getvalue().splitlines() if l.startswith('FAIL')}
print([l for l in log.getvalue().splitlines() if 'files failing' in l or l.startswith('FAIL')])

# which file supplied each (ds, M, E, op): same order and override rule as sweep_table.load (later files win)
src = {}
for f in files:
    m = st.NAME.search(os.path.basename(f))
    if not m or m['seed'] or m['B'] or os.path.basename(f) in failed:
        continue
    d = st.json.load(open(f))
    if 'finished' not in d:
        continue
    k = (m['ds'], int(m['M']), int(m['E']))
    if m['kind'] == 'del':
        for op in d['operators']:
            src[k + (op,)] = ['DR', V.rel(f), ['operators', op, 'rounds'], 'H_r']
    else:
        src[k + (d['operator'],)] = ['DR', V.rel(f), ['rounds'], 'H_r']

dsets = [('sift1m', 'SIFT1M'), ('gist1m', 'GIST1M'), ('bigann10m', 'BigANN-10M')]
fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 1.45), gridspec_kw={'width_ratios': [14, 9, 4.8]}, sharey=True)
fig.subplots_adjust(left=0.058, right=0.995, bottom=0.25, top=0.83, wspace=0.06)
for ax, (ds, title) in zip(axes, dsets):
    keys = sorted(k for k in cells if k[0] == ds)
    xs = list(range(len(keys)))
    for op in st.OPS:
        ys = []
        for x, k in zip(xs, keys):
            y = cells[k].get(op, {}).get('D9')
            # GIST1M M8: flat reference (degree 16) strands 40% and reaches recall 0.83 -> flat H@0.9 undefined
            if y is None or (k[0] == 'gist1m' and k[1] == 8 and op in ('insert', 'closure')):
                ys.append(float('nan')); continue
            ys.append(V.rec(f'{title} M={k[1]} ef_c={k[2]} | {op} | D_R', float(y), src[k + (op,)]))
        for M in sorted({k[1] for k in keys}):   # one line per M group: no line across a change of M
            idx = [i for i, k in enumerate(keys) if k[1] == M]
            ax.plot([xs[i] for i in idx], [ys[i] for i in idx], **style(op, ms=3.0, lw=0.8))
    ax.set_xticks(xs); ax.set_xticklabels([str(k[2]) for k in keys], fontsize=5.8)
    ax.tick_params(axis='x', length=1.5, pad=1)
    Ms = sorted({k[1] for k in keys})
    for M in Ms:   # group label under the ef_c ticks; thin separators between M groups
        idx = [i for i, k in enumerate(keys) if k[1] == M]
        ax.text((idx[0] + idx[-1]) / 2, -0.2, f'M={M}', transform=ax.get_xaxis_transform(), ha='center', va='top',
                fontsize=6.3)
        if idx[0] > 0:
            ax.axvline(idx[0] - 0.5, color='#d0d0d0', lw=0.4, zorder=0)
    ax.axhline(0, **REF)
    ax.set_xlim(-0.6, len(keys) - 0.4)
    ax.set_title(f'{title} ({len(keys)} pts)', loc='left', fontsize=6.5, pad=2)
axes[0].set_ylabel(f'$D_R$ at recall {T}')
fig.text(0.005, 0.11, '$ef_c$', fontsize=6.3, ha='left', va='center')
from matplotlib.lines import Line2D  # noqa: E402
h = [Line2D([], [], **style(op, ms=3.0, lw=0.8)) for op in st.OPS]
fig.legend(h, [NAME[op] for op in st.OPS], loc='upper center', ncol=6, bbox_to_anchor=(0.5, 1.0), fontsize=6.5,
           columnspacing=1.6)
save(fig, out, 'fig4_param_grid', V)
