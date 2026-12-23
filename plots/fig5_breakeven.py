"""Paper Figure 6: an eroding cheap merge beats insertion only for write-heavy workloads.
Break-even queries per inserted vector rho* at recall 0.9, as a dot plot (log x) with grouped rows and the value printed
next to each dot. Values parsed from results/derived/A_c5_breakeven_0.9.md, which bench/driver/c5_breakeven.py writes
from the run JSONs (distance computations for CPU operators; GPU seconds for
CAGRA). Filled markers: recall 0.9; hollow: recall 0.95 (results/derived/A_c5_breakeven_0.95.md, same script), value in
parentheses; rows without a 0.95 break-even (one operator dominates) have no hollow marker. check_figures.py re-runs c5_breakeven.py on results/A and compares. Usage: <A_c5_breakeven_0.9.md> <out>."""
import os
import sys
from style import COL, COL_W, GREY, Values, plt, save

md_path = sys.argv[1]; out = sys.argv[2]; os.makedirs(out, exist_ok=True)
md = open(md_path).read()
V = Values('fig5_breakeven', os.path.dirname(md_path))


md95_path = md_path.replace('_0.9.md', '_0.95.md')   # written by c5_breakeven.py 0.95 (repro/make_figures.sh)
md95 = open(md95_path).read()


def section(title, md=md):
    s = md[md.index(title):]; s = s[:s.index('\n###', 5)] if '\n###' in s[5:] else s
    return {c[0].strip(): [x.strip() for x in c[1:]] for c in (l.strip('|').split('|') for l in s.splitlines()
                                                               if l.startswith('| ') and not l.startswith('| run'))}


TITLES = {'clo': '### closure vs insert', 'sep': '### hnsw_separate', 'gpu': '### CAGRA'}
tabs = {k: section(t) for k, t in TITLES.items()}
tabs95 = {k: section(t, md95) for k, t in TITLES.items()}
groups = [  # (heading, colour, marker, [(row label, table, key)])
    ('Closure vs Ins-flat (dist. comp.)', COL['closure'], 's', [
        ('SIFT1M seq. R=5', 'clo', 'sift1m_sequential_R5'), ('DEEP1M seq. R=5', 'clo', 'deep1m_sequential_R5'),
        ('GloVe-100 seq. R=5', 'clo', 'glove100_sequential_R5'), ('DEEP1M seq. R=20', 'clo', 'deep1m_sequential_R20'),
        ('BigANN-100M seq. R=5', 'clo', 'bigann100m_sequential_R5'),
        ('BigANN-100M seq. R=10', 'clo', 'bigann100m_sequential_R10'),
        ('BigANN-100M tiered R=5', 'clo', 'bigann100m_tiered_R5'), ('DEEP-100M seq. R=5', 'clo', 'deep100m_sequential_R5'),
        ('DEEP-100M tiered R=5', 'clo', 'deep100m_tiered_R5'),
        ('MS MARCO-100M seq. R=5', 'clo', 'msmarco100m_sequential_R5')]),
    ('unmerged vs Ins-hnsw (dist. comp.)', GREY, 'X', [
        ('SIFT1M seq. R=5', 'sep', 'sift1m_sequential_R5'), ('DEEP1M seq. R=40', 'sep', 'deep1m_sequential_R40'),
        ('BigANN-100M seq. R=5', 'sep', 'bigann100m_sequential_R5'),
        ('BigANN-100M seq. R=10', 'sep', 'bigann100m_sequential_R10'),
        ('DEEP-100M seq. R=5', 'sep', 'deep100m_sequential_R5'),
        ('MS MARCO-100M seq. R=5', 'sep', 'msmarco100m_sequential_R5')]),
    ('FASTENER vs GPU rebuild (GPU time)', COL['fastener'], 'h', [
        ('SIFT1M R=5', 'gpu', 'sift1m_n1000000_R5_deg64'), ('BigANN-5M R=5', 'gpu', 'bigann10m_n5000000_R5_deg64'),
        ('GIST1M R=5', 'gpu', 'gist1m_n1000000_R5_deg64'), ('SIFT1M R=10', 'gpu', 'sift1m_n1000000_R10_deg64'),
        ('GIST1M R=10', 'gpu', 'gist1m_n1000000_R10_deg64')]),
]
# round half up (86.5 -> 87, as in the paper text); two significant digits below 10
fmt = lambda v: f'{v:#.2g}' if v < 10 else str(int(v + 0.5))  # noqa: E731
nrows = sum(len(g[3]) + 1 for g in groups)
fig, ax = plt.subplots(figsize=(COL_W, 2.6))
fig.subplots_adjust(left=0.37, right=0.97, bottom=0.105, top=0.95)
y = nrows; ticks, tl = [], []
for gi, (head, col, m, rows) in enumerate(groups):
    ax.annotate(head, (0.01, y), xycoords=('figure fraction', 'data'), ha='left', va='center', fontsize=6.3,
                fontweight='bold')
    y -= 1
    for lab, t, key in rows:
        v = V.rec(f'{head} | {lab} | rho* @0.9', float(tabs[t][key][1]), ['c5', '0.9', TITLES[t], key, 1])
        c95 = tabs95[t].get(key, [None, '-'])[1]
        try:
            v95 = V.rec(f'{head} | {lab} | rho* @0.95', float(c95), ['c5', '0.95', TITLES[t], key, 1])
        except ValueError:   # no break-even at 0.95 (one operator dominates): no hollow marker
            v95 = None; print(f'fig5_breakeven | {head} | {lab} | rho* @0.95 = {c95} (not plotted)')
        right = max(v, v95 or 0)
        ax.plot([0.1, right], [y, y], color='#e2e2e2', lw=0.5, zorder=1)
        if v95 is not None:
            # recall 0.95: hollow circle, a little larger and drawn behind, so it shows as a ring when the two coincide
            ax.plot([v95], [y], marker='o', ms=4.4, mfc='white', mec=col, mew=0.8, ls='none', zorder=2)
        ax.plot([v], [y], marker=m, ms=3.8, color=col, mec=col, mew=0.4, ls='none', zorder=3)
        ax.annotate(fmt(v) + (f' ({fmt(v95)})' if v95 is not None else ''), (right, y), xytext=(5, 0),
                    textcoords='offset points', va='center', ha='left', fontsize=6)
        ticks.append(y); tl.append(lab); y -= 1
ax.set_yticks(ticks); ax.set_yticklabels(tl, fontsize=6); ax.tick_params(axis='y', length=0, pad=2)
ax.spines['left'].set_visible(False)
ax.set_xscale('log'); ax.set_xlim(0.1, 1000); ax.set_ylim(y + 0.4, nrows + 0.6)
ax.set_xticks([0.1, 1, 10, 100]); ax.set_xticklabels(['0.1', '1', '10', '100'])
fig.text(0.5, 0.01, 'break-even queries per inserted vector, $\\rho^*$', ha='center', va='bottom', fontsize=7)
from matplotlib.lines import Line2D  # noqa: E402
fig.legend([Line2D([], [], marker='o', color='#555555', ls='none', ms=3.6),
            Line2D([], [], marker='o', mfc='white', mec='#555555', mew=0.8, ls='none', ms=3.6)],
           ['recall 0.9', 'recall 0.95 (value in parentheses)'], loc='upper right', bbox_to_anchor=(0.99, 1.0),
           ncol=2, fontsize=6, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.1)
save(fig, out, 'fig5_breakeven', V)
