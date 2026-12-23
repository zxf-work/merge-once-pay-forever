"""Paper Figure 6: break-even queries per inserted vector between a cheap merge and a costlier, more robust one.
Dot plot (log x) with grouped rows and the value printed next to each dot. Filled markers: recall 0.9; hollow rings:
recall 0.95, value in parentheses. The values come from results/derived/A_c5_breakeven_{0.9,0.95}.md, which
bench/driver/c5_breakeven.py writes from the run JSONs (distance computations for the CPU groups, GPU seconds for
CAGRA). Sequential histories only: in a tiered history an intermediate output holds part of the arrived vectors, so
its rows in the derived tables are not workload thresholds. Rows are annotated when there is no single number:
  "Ins-flat cheaper at any volume"  the costlier operator dominates (its merges cost less over the history);
  "--"                             no value at recall 0.95: the target is not reached at every event (derived table:
                                   incomplete) or is excluded as unstable (MS MARCO, paper Section 3);
  dagger                           at least one cost in the history is taken at the smallest tested search width,
                                   where the graph already exceeds the target (derived table, notes column).
repro/check_figures.py recomputes the CPU rows from the run JSONs with its own code (spec 'rho') and re-runs
c5_breakeven.py for the GPU rows. Usage: <A_c5_breakeven_0.9.md> <out>."""
import os
import sys
from style import COL, COL_W, GREY, Values, plt, save

md_path = sys.argv[1]; out = sys.argv[2]; os.makedirs(out, exist_ok=True)
md = open(md_path).read()
V = Values('fig5_breakeven', os.path.dirname(md_path))
md95 = open(md_path.replace('_0.9.md', '_0.95.md')).read()   # written by c5_breakeven.py 0.95 (repro/make_figures.sh)


def section(title, md=md):
    s = md[md.index(title):]; s = s[:s.index('\n###', 5)] if '\n###' in s[5:] else s
    return {c[0].strip(): [x.strip() for x in c[1:]] for c in (l.strip('|').split('|') for l in s.splitlines()
                                                               if l.startswith('| ') and not l.startswith('| run'))}


def pair_files(key, t):
    """Result files (relative to the results root) of the two operators of a CPU row, and the cost field."""
    d = ('cpu/f2_' if key.startswith('sift1m') else 'cluster/msmarco100m/big_' if key.startswith('msmarco')
         else 'cluster/big/big_' if '100m' in key else 'cluster/f2_')
    a, b, ck = ('insert', 'closure', 'cost_medoid') if t == 'clo' else ('hnsw_insert', 'hnsw_separate', 'cost')
    return f'{d}{key}_{a}.json', f'{d}{key}_{b}.json', ck


TITLES = {'clo': '### closure vs insert', 'sep': '### hnsw_separate', 'gpu': '### CAGRA'}
tabs = {k: section(t) for k, t in TITLES.items()}
tabs95 = {k: section(t, md95) for k, t in TITLES.items()}
EXCLUDE95 = {'msmarco100m_sequential_R5'}   # recall 0.95 on MS MARCO: unstable target, not reported
groups = [  # (heading, colour, marker, name of the costlier operator, [(row label, table, key)])
    ('Closure vs Ins-flat (dist. comp.)', COL['closure'], 's', 'Ins-flat', [
        ('SIFT1M, 5 merges', 'clo', 'sift1m_sequential_R5'), ('DEEP1M, 5 merges', 'clo', 'deep1m_sequential_R5'),
        ('GloVe-100, 5 merges', 'clo', 'glove100_sequential_R5'), ('DEEP1M, 20 merges', 'clo', 'deep1m_sequential_R20'),
        ('DEEP1M, 40 merges', 'clo', 'deep1m_sequential_R40'),
        ('BigANN-100M, 5 merges', 'clo', 'bigann100m_sequential_R5'),
        ('BigANN-100M, 10 merges', 'clo', 'bigann100m_sequential_R10'),
        ('DEEP-100M, 5 merges', 'clo', 'deep100m_sequential_R5'),
        ('MS MARCO-100M, 5 merges', 'clo', 'msmarco100m_sequential_R5')]),
    ('unmerged vs Ins-hnsw (dist. comp.)', GREY, 'X', 'Ins-hnsw', [
        ('SIFT1M, 5 merges', 'sep', 'sift1m_sequential_R5'), ('DEEP1M, 40 merges', 'sep', 'deep1m_sequential_R40'),
        ('BigANN-100M, 5 merges', 'sep', 'bigann100m_sequential_R5'),
        ('BigANN-100M, 10 merges', 'sep', 'bigann100m_sequential_R10'),
        ('DEEP-100M, 5 merges', 'sep', 'deep100m_sequential_R5'),
        ('MS MARCO-100M, 5 merges', 'sep', 'msmarco100m_sequential_R5')]),
    ('FASTENER vs GPU rebuild (GPU time)', COL['fastener'], 'h', 'rebuild', [
        ('SIFT1M, 5 merges', 'gpu', 'sift1m_n1000000_R5_deg64'), ('BigANN-5M, 5 merges', 'gpu', 'bigann10m_n5000000_R5_deg64'),
        ('GIST1M, 5 merges', 'gpu', 'gist1m_n1000000_R5_deg64'), ('SIFT1M, 10 merges', 'gpu', 'sift1m_n1000000_R10_deg64'),
        ('GIST1M, 10 merges', 'gpu', 'gist1m_n1000000_R10_deg64')]),
]
# round half up; two significant digits below 10
fmt = lambda v: f'{v:#.2g}' if v < 10 else str(int(v + 0.5))  # noqa: E731
DAG = '$^{\\dagger}$'


def value(head, lab, t, key, target, cells):
    """(rho* or None, status text, at-floor flag) of one row at one target, recorded with its check spec."""
    if cells is None or (target == '0.95' and key in EXCLUDE95):
        return None, 'excluded', False
    floor = 'at floor' in cells[-1]
    try:
        v = float(cells[1])
    except ValueError:
        print(f'fig5_breakeven | {head} | {lab} | rho* @{target} = {cells[0]} (no marker)')
        return None, cells[0], floor
    if t == 'gpu':
        spec = ['c5', target, TITLES[t], key, 1]
    else:
        spec = ['rho', target, *pair_files(key, t)]
    return V.rec(f'{head} | {lab} | rho* @{target}', v, spec), 'ok', floor


nrows = sum(len(g[4]) + 1 for g in groups)
fig, ax = plt.subplots(figsize=(COL_W, 2.75))
fig.subplots_adjust(left=0.39, right=0.97, bottom=0.10, top=0.95)
y = nrows; ticks, tl = [], []
for gi, (head, col, m, costly, rows) in enumerate(groups):
    ax.annotate(head, (0.01, y), xycoords=('figure fraction', 'data'), ha='left', va='center', fontsize=6.3,
                fontweight='bold')
    y -= 1
    for lab, t, key in rows:
        v, st9, fl9 = value(head, lab, t, key, '0.9', tabs[t][key])
        v95, st95, fl95 = value(head, lab, t, key, '0.95', tabs95[t].get(key))
        ticks.append(y); tl.append(lab)
        if v is None:   # no break-even: the costlier operator's merges are cheaper over this history
            assert st9 == 'A-dominates' and st95 == 'A-dominates', (key, st9, st95)
            ax.annotate(f'{costly} cheaper at any volume', (0.13, y), va='center', ha='left', fontsize=6,
                        fontstyle='italic', color='#444444')
            y -= 1; continue
        right = max(v, v95 or 0)
        ax.plot([0.1, right], [y, y], color='#e2e2e2', lw=0.5, zorder=1)
        if v95 is not None:
            # recall 0.95: hollow circle, a little larger and drawn behind, so it shows as a ring when the two coincide
            ax.plot([v95], [y], marker='o', ms=4.4, mfc='white', mec=col, mew=0.8, ls='none', zorder=2)
        ax.plot([v], [y], marker=m, ms=3.8, color=col, mec=col, mew=0.4, ls='none', zorder=3)
        txt = fmt(v) + (DAG if fl9 else '')
        txt += f' ({fmt(v95)}' + (DAG if fl95 else '') + ')' if v95 is not None else ' (--)'
        ax.annotate(txt, (right, y), xytext=(5, 0), textcoords='offset points', va='center', ha='left', fontsize=6)
        y -= 1
ax.set_yticks(ticks); ax.set_yticklabels(tl, fontsize=6); ax.tick_params(axis='y', length=0, pad=2)
ax.spines['left'].set_visible(False)
ax.set_xscale('log'); ax.set_xlim(0.1, 1000); ax.set_ylim(y + 0.4, nrows + 0.6)
ax.set_xticks([0.1, 1, 10, 100]); ax.set_xticklabels(['0.1', '1', '10', '100'])
fig.text(0.5, 0.005, 'break-even queries per inserted vector, $\\rho^*$', ha='center', va='bottom', fontsize=7)
from matplotlib.lines import Line2D  # noqa: E402
fig.legend([Line2D([], [], marker='o', color='#555555', ls='none', ms=3.6),
            Line2D([], [], marker='o', mfc='white', mec='#555555', mew=0.8, ls='none', ms=3.6)],
           ['recall 0.9', 'recall 0.95 (value in parentheses)'], loc='upper right', bbox_to_anchor=(0.99, 1.0),
           ncol=2, fontsize=6, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.1)
save(fig, out, 'fig5_breakeven', V)
