"""Paper Figure 5 (internal script number 6): under deletes, merges that search every incoming vertex stay near a
rebuild, while keeping tombstones instead of merging costs up to two orders of magnitude more search.
H at recall 0.9 after five merges (round 5), R=5, per operator and delete workload (stored H_r, validated with
valdel/del_summary: 0 mismatches). Panels (a)-(c): merged operators on a linear axis; panel (d): the unmerged segments
with tombstones kept (hnsw_separate) on a log axis, all three datasets. Workloads with three order seeds (seed 11 =
base file, seeds 12/13 in cpu/e1b or gpu/e1b): filled marker = seed 11, bar = min-max; other workloads: one run, hollow.
Panel (e): delete-path cost on BigANN-10M uniform deletes, round-5 merge CPU / same-job hnswlib rebuild CPU, for
Ins-hnsw (hnswlib's delete path) and JoinPath; 20% has three seeds. Input files: runs/RUN_MAP.md."""
import os
from matplotlib.ticker import NullFormatter
from style import (COL, FULL_W, GREY, LS, MK, NAME, REF, T, Values, args, load, plt, save)

root, out = args()
V = Values('fig6_deletes', root)
P = [('SIFT1M', 'cpu/del/del_sift1m_R5_{w}.json', 'cpu/e1b/del_sift1m_R5_{w}_s{s}.json',
      ['p10_uniform', 'p20_uniform', 'p30_uniform', 'p10_clustered', 'p20_clustered', 'p30_clustered']),
     ('BigANN-10M', 'cpu/del10m/del_bigann10m_R5_{w}.json', 'cpu/e1b/del_bigann10m_R5_{w}_s{s}.json',
      ['p10_uniform', 'p20_uniform', 'p30_uniform', 'p20_clustered']),
     ('GIST1M', 'gpu/del/del_gist1m_R5_{w}.json', 'gpu/e1b/del_gist1m_R5_{w}_s{s}.json',
      ['p10_uniform', 'p20_uniform', 'p30_uniform', 'p20_clustered'])]
MERGED = ['insert', 'closure', 'hnsw_insert', 'lucene_rule']


def xlab(w):
    p, kind = w.split('_')
    return f"{p[1:]}%\n{'unif.' if kind == 'uniform' else 'clust.'}"


def point(ds, pat, spat, w, op):
    base = os.path.join(root, pat.format(w=w))
    sf = [os.path.join(root, spat.format(w=w, s=s)) for s in (12, 13)]
    files = [base] + sf if all(os.path.exists(f) for f in sf) else [base]
    vals = []
    for f in files:
        rs = load(f)['operators'][op]['rounds']; i = len(rs) - 1
        assert rs[i]['round'] == 5
        vals.append((rs[i]['H_r'][T], ['get', V.rel(f), ['operators', op, 'rounds', i, 'H_r', T]]))
    lab = f'{ds} {w} | {op} | H r5'
    y = V.rec(lab + (' seed11' if len(files) == 3 else ''), vals[0][0], vals[0][1])
    if len(files) == 3:
        lo = V.rec(lab + ' min of 3 seeds', min(v for v, _ in vals), ['min', [s for _, s in vals]])
        hi = V.rec(lab + ' max of 3 seeds', max(v for v, _ in vals), ['max', [s for _, s in vals]])
        return y, lo, hi, 3
    return y, y, y, 1


def mark(ax, x, p, color, marker, ms=3.4):
    y, lo, hi, n = p
    if n == 3:
        ax.errorbar([x], [y], yerr=[[y - lo], [hi - y]], color=color, lw=0.6, capsize=1.2, capthick=0.6, ls='none',
                    marker=marker, ms=ms, mfc=color, mec=color, zorder=3)
    else:
        ax.plot([x], [y], marker=marker, ms=ms, mfc='white', mec=color, mew=0.8, ls='none', zorder=3)


fig, axes = plt.subplots(1, 5, figsize=(FULL_W, 1.62), gridspec_kw={'width_ratios': [5.4, 3.7, 3.7, 4.9, 3.5]})
fig.subplots_adjust(left=0.05, right=0.995, bottom=0.2, top=0.83, wspace=0.2)
sep = {}
for ax, (ds, pat, spat, ws) in zip(axes[:3], P):
    for j, op in enumerate(MERGED):
        for i, w in enumerate(ws):
            mark(ax, i + (j - 1.5) * 0.17, point(ds, pat, spat, w, op), COL[op], MK[op])
    for w in ws:
        sep[(ds, w)] = point(ds, pat, spat, w, 'hnsw_separate')
    ax.set_xticks(range(len(ws))); ax.set_xticklabels([xlab(w) for w in ws], fontsize=6, linespacing=0.95)
    ax.tick_params(axis='x', length=0, pad=1.5)
    ax.axhline(1, **REF); ax.set_ylim(0.9, 1.85); ax.set_xlim(-0.55, len(ws) - 0.45)
    ax.set_title(f'({"abc"[P.index((ds, pat, spat, ws))]}) {ds}, merged', loc='left', fontsize=6.5, pad=2)
for ax in axes[1:3]:
    ax.set_yticklabels([])
axes[0].set_ylabel(f'$H$ at recall {T}, round 5')

# (d) unmerged segments, tombstones kept: log axis, the three datasets side by side per workload
d = axes[3]
order = ['p10_uniform', 'p20_uniform', 'p30_uniform', 'p10_clustered', 'p20_clustered', 'p30_clustered']
dsty = {'SIFT1M': ('o', '#3a3a3a', -0.2), 'BigANN-10M': ('s', GREY, 0.0), 'GIST1M': ('^', '#9a9a9a', 0.2)}
for ds, (m, c, dx) in dsty.items():
    for i, w in enumerate(order):
        if (ds, w) in sep:
            mark(d, i + dx, sep[(ds, w)], c, m)
d.set_yscale('log'); d.set_ylim(1.5, 120)
d.set_yticks([2, 5, 10, 20, 50, 100]); d.set_yticklabels(['2', '5', '10', '20', '50', '100'])
d.yaxis.set_minor_formatter(NullFormatter())
d.set_xticks(range(len(order))); d.set_xticklabels(['10%', '20%', '30%'] * 2, fontsize=6)
for x0, t in ((1, 'uniform'), (4, 'clustered')):   # group labels under the delete fractions
    d.text(x0, -0.13, t, transform=d.get_xaxis_transform(), ha='center', va='top', fontsize=6)
d.axvline(2.5, color='#d0d0d0', lw=0.4, zorder=0)
d.tick_params(axis='x', length=0, pad=1.5); d.set_xlim(-0.55, len(order) - 0.45)
d.set_title('(d) unmerged, tombstones', loc='left', fontsize=6.5, pad=2)
from matplotlib.lines import Line2D  # noqa: E402
hd = [Line2D([], [], marker=m, color=c, ls='none', ms=3.4) for _, (m, c, _) in dsty.items()]
d.legend(hd, list(dsty), loc='upper left', fontsize=6, handletextpad=0.1, borderaxespad=0.1)
h = [Line2D([], [], marker=MK[op], color=COL[op], ls='none', ms=3.6) for op in MERGED]
fig.legend(h, [NAME[op] for op in MERGED], loc='upper left', bbox_to_anchor=(0.05, 1.0), ncol=4, fontsize=6.5,
           columnspacing=1.6, handletextpad=0.2)

# (e) delete-path cost: merge CPU of round 5 / CPU of the same-job hnswlib rebuild of the round-5 live set
#     (rounds[4].merge_cpu_s / fresh.hnsw_r5.build_cpu_s, = stored merge_cpu_over_fresh), BigANN-10M uniform deletes
e = axes[4]
ew = ['p10_uniform', 'p20_uniform', 'p30_uniform']
pat, spat = P[1][1], P[1][2]
for op in ('hnsw_insert', 'lucene_rule'):
    pts = []
    for w in ew:
        base = os.path.join(root, pat.format(w=w))
        sf = [os.path.join(root, spat.format(w=w, s=s_)) for s_ in (12, 13)]
        files = [base] + sf if all(os.path.exists(f) for f in sf) else [base]
        vals = []
        for f in files:
            dd = load(f); i = 4; r = dd['operators'][op]['rounds'][i]
            assert r['round'] == 5
            v = r['merge_cpu_s'] / dd['fresh']['hnsw_r5']['build_cpu_s']
            assert abs(v - r['merge_cpu_over_fresh']) < 1e-9, f
            vals.append((v, ['ratio', ['get', V.rel(f), ['operators', op, 'rounds', i, 'merge_cpu_s']],
                             ['get', V.rel(f), ['fresh', 'hnsw_r5', 'build_cpu_s']]]))
        lab = f'(e) BigANN-10M {w} | {op} | r5 merge CPU / rebuild CPU'
        y = V.rec(lab + (' seed11' if len(files) == 3 else ''), vals[0][0], vals[0][1])
        if len(files) == 3:
            lo = V.rec(lab + ' min of 3 seeds', min(v for v, _ in vals), ['min', [q for _, q in vals]])
            hi = V.rec(lab + ' max of 3 seeds', max(v for v, _ in vals), ['max', [q for _, q in vals]])
            pts.append((y, lo, hi, 3))
        else:
            pts.append((y, y, y, 1))
    xs = [10, 20, 30]
    e.plot(xs, [p_[0] for p_ in pts], color=COL[op], ls=LS[op], lw=0.8, zorder=2)
    for x, p_ in zip(xs, pts):
        mark(e, x, p_, COL[op], MK[op])
e.axhline(1.0, **REF)
e.text(7.6, 1.03, 'rebuild', fontsize=6, va='bottom', ha='left', color='#333333')
e.set_xlim(7, 33); e.set_ylim(0, 2.0); e.set_xticks(xs); e.set_xticklabels([xlab(w) for w in ew], fontsize=6, linespacing=0.95)
e.tick_params(axis='x', length=0, pad=1.5)
e.text(0.98, 0.03, 'BigANN-10M', transform=e.transAxes, ha='right', va='bottom', fontsize=6)
e.set_title('(e) delete-path CPU', loc='left', fontsize=6.5, pad=2)
save(fig, out, 'fig6_deletes', V)
