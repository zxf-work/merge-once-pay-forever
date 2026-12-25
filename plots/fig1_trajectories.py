"""Paper Figure 1: H_r at recall 0.9 after each merge at 100M, six histories (1 row x 6 panels, shared log y).
Flat operators: shared-medoid entry (H_r_medoid); HNSW family: own hierarchy (H_r); JoinPath (lucene_rule, beam 48):
lifecycle_del format (operators.lucene_rule.rounds[].H_r). The 100M lifecycle runs evaluate rounds 2 and 5 only.
BigANN-100M sequential R=5 has three order seeds for every operator (seed 11 = base file, seeds 12/13 in cluster/r1/):
the line is seed 11 (the run every number in the text quotes) and the band is the min-max over the three seeds.
The other five panels are single runs (hollow markers). MS MARCO (panel f): each run is divided by the mean of two
rebuilds of the same live vectors, see series_msm. Input files: runs/RUN_MAP.md."""
import os
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
from style import FULL_W, NAME, COL, REF, T, Values, args, load, panel_label, plt, save, style

root, out = args()
V = Values('fig1_trajectories', root)
B = os.path.join(root, 'cluster')
BASE4 = ['insert', 'hnsw_insert', 'closure', 'hnsw_separate']


def key_of(op):
    return 'H_r' if op.startswith(('hnsw', 'hm_')) else 'H_r_medoid'


def series(path, op):
    """[(round, H, spec)] for one run; lifecycle format (rounds[].<key>) or lifecycle_del (operators.<op>.rounds[])."""
    d = load(path); rel = V.rel(path)
    if 'operators' in d:
        rs = d['operators'][op]['rounds']; pre = ['operators', op, 'rounds']; key = 'H_r'
    else:
        rs = d['rounds']; pre = ['rounds']; key = key_of(op)
    return [(r['round'], r[key][T], ['get', rel, pre + [i, key, T]])
            for i, r in enumerate(rs) if r.get(key) and r[key].get(T) is not None]


MSM = os.path.join(B, 'msmarco100m')


def series_msm(op):
    """[(round, H, spec)] on MS MARCO-100M: the run's cost over the mean cost of two rebuilds of the same live vectors.
    hnswlib operators: two shuffled hnswlib rebuilds (ref_shuffled_msmarco100m_r<round>.json; its cost is their mean).
    Flat operators: the flat rebuilds built by the Ins-flat and the Closure run (fresh_refs), common entry."""
    path = f'{MSM}/big_msmarco100m_sequential_R5_{op}.json'; d = load(path); res = []
    hnsw = op.startswith('hnsw'); key = 'cost' if hnsw else 'cost_medoid'
    for i, r in enumerate(d['rounds']):
        n = str(r['round'])
        if n not in d['fresh_refs']:
            continue
        if hnsw:
            ref = f'{MSM}/ref_shuffled_msmarco100m_r{n}.json'
            den = load(ref)['cost'][T]; dspec = ['get', V.rel(ref), ['cost', T]]
        else:
            fs = [f'{MSM}/big_msmarco100m_sequential_R5_{o}.json' for o in ('insert', 'closure')]
            vals = [load(f)['fresh_refs'][n][key][T] for f in fs]
            den = sum(vals) / len(vals)
            dspec = ['mean', [['get', V.rel(f), ['fresh_refs', n, key, T]] for f in fs]]
        res.append((r['round'], r[key][T] / den, ['ratio', ['get', V.rel(path), ['rounds', i, key, T]], dspec]))
    return res


def big5(op):
    """Seed files (11, 12, 13) for BigANN-100M sequential R=5."""
    if op in BASE4:
        return [f'{B}/big/big_bigann100m_sequential_R5_{op}.json'] + \
               [f'{B}/r1/big_bigann100m_sequential_R5_s{s}_{op}.json' for s in (12, 13)]
    if op in ('hm_merge', 'hm_es'):
        return [f'{B}/f2ext/f2ext_bigann100m_sequential_R5_{op}.json'] + \
               [f'{B}/r1/f2ext_bigann100m_sequential_R5_s{s}_{op}.json' for s in (12, 13)]
    return [f'{B}/big_bigann100m_sequential_R5_lucene_rule.json'] + \
           [f'{B}/r1/big_bigann100m_sequential_R5_lucene_rule_b48_s{s}.json' for s in (12, 13)]


panels = [
    ('(a) BigANN seq. R=5', 5, {op: big5(op) for op in
                                    ['insert', 'hnsw_insert', 'lucene_rule', 'closure', 'hm_es', 'hm_merge', 'hnsw_separate']}),
    ('(b) BigANN seq. R=10', 10, {op: [f'{B}/big/big_bigann100m_sequential_R10_{op}.json'] for op in BASE4}),
    ('(c) BigANN tiered R=5', 5, {op: [f'{B}/big/big_bigann100m_tiered_R5_{op}.json'] for op in BASE4}),
    ('(d) DEEP seq. R=5', 5, {op: [f'{B}/big/big_deep100m_sequential_R5_{op}.json'] for op in BASE4}),
    ('(e) DEEP tiered R=5', 5, {op: [f'{B}/big/big_deep100m_tiered_R5_{op}.json'] for op in BASE4}),
    ('(f) MS MARCO seq. R=5', 5, {op: [f'{B}/msmarco100m/big_msmarco100m_sequential_R5_{op}.json'] for op in BASE4}),
]
YLO, YHI = 0.85, 5.6
fig, axes = plt.subplots(1, 6, figsize=(FULL_W, 1.62), sharey=True,
                         gridspec_kw={'width_ratios': [1.15, 1.2, 1, 1, 1, 1.12]})
fig.subplots_adjust(left=0.058, right=0.995, bottom=0.20, top=0.80, wspace=0.12)
for ax, (title, R, ops) in zip(axes, panels):
    tag = title.split(') ')[1]
    first = min(series(fs[0], op)[0][0] for op, fs in ops.items())   # first plotted round of this panel
    for op, files in ops.items():
        runs = [series_msm(op)] if tag.startswith('MS MARCO') else [series(f, op) for f in files]
        seeded = len(runs) == 3
        xs = [x for x, _, _ in runs[0]]
        for run in runs[1:]:
            assert [x for x, _, _ in run] == xs, (op, files)
        ys = []
        for i, x in enumerate(xs):
            y, spec = runs[0][i][1], runs[0][i][2]
            ys.append(V.rec(f'{tag} | {op} | r{x} | H seed11' if seeded else f'{tag} | {op} | r{x} | H', y, spec))
            assert YLO < y < YHI
        if seeded:
            lo, hi = [], []
            for i, x in enumerate(xs):
                vals = [run[i][1] for run in runs]; specs = [run[i][2] for run in runs]
                lo.append(V.rec(f'{tag} | {op} | r{x} | H min of 3 seeds', min(vals), ['min', specs]))
                hi.append(V.rec(f'{tag} | {op} | r{x} | H max of 3 seeds', max(vals), ['max', specs]))
            ax.fill_between(xs, lo, hi, color=COL[op], alpha=0.18, lw=0)
        ax.plot(xs, ys, **style(op, filled=seeded, ms=3.2 if seeded else 3.0, lw=0.9))
    ax.axhline(1.0, **REF)
    ax.set_yscale('log'); ax.set_ylim(YLO, YHI)
    ax.set_yticks([1, 1.5, 2, 3, 5]); ax.set_yticklabels(['1', '1.5', '2', '3', '5'])
    ax.yaxis.set_minor_formatter(NullFormatter()); ax.tick_params(axis='y', which='minor', length=0)
    ax.set_xlim(first - 0.4, R + 0.4); ax.set_xticks(range(first, R + 1))
    ax.set_title(title, loc='left', fontsize=6.3, pad=2)
axes[0].set_ylabel(f'$H_r$ at recall {T}')
fig.text(0.53, 0.025, 'merges so far', ha='center', va='bottom', fontsize=7)
order = ['insert', 'hnsw_insert', 'lucene_rule', 'closure', 'hm_es', 'hm_merge', 'hnsw_separate']
h = [Line2D([], [], **style(op, ms=3.2, lw=0.9)) for op in order]
l = [NAME[op] + (' (width 48)' if op == 'lucene_rule' else '') for op in order]
# caption note (not in the legend): (a) line = order seed 11, band = min-max of 3 order seeds, filled markers;
# (b)-(f) one run each, hollow markers
fig.legend(h, l, loc='upper center', ncol=7, bbox_to_anchor=(0.5, 1.0), fontsize=6.5, columnspacing=1.4,
           handlelength=2.2, handletextpad=0.4)
save(fig, out, 'fig1_trajectories', V)
