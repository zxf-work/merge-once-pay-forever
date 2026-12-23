"""Paper Figure 3 (internal script number 2), one column, two stacked panels.
(a) A merge can be both cheap and stable: merge wall-clock of the round-5 merge (16.7M into 83.3M) / W vs H at recall
    0.9 after five merges, BigANN-100M sequential R=5. W = wall of the 64-thread hnswlib 100M rebuild in the main F2 job
    (fresh_refs['5'].wall_s of big_bigann100m_sequential_R5_hnsw_insert.json). Flat operators: shared medoid
    (H_r_medoid); HNSW family: own hierarchy. Parallel Closure (64 threads): cluster job28 (pc64_*). JoinPath at beam 48
    (job16) and 96 (job27). Marker = order seed 11 (the run whose wall-clock is plotted); vertical bar = min-max of H
    over three order seeds where they exist (cluster/r1/); hollow = one run.
(b) Raising HM's lambda buys back quality only at close to a rebuild's cost: D_R at recall 0.9 vs cumulative merge CPU
    over all R merges / CPU of one rebuild of the final index (cum_merge_cpu_s / fresh_build_cpu_s, the quantity the
    E3 runs store as rounds[-1].cum_cpu_over_ref_build_cpu), for lambda = 4 (released), 8, 20 and the size-scaled
    stand-in, on BigANN-100M R=5 (cluster/e3, lambda 4: cluster/f2ext + cluster/r1 seeds), SIFT1M and GIST1M R=5/R=10
    (cpu/r1/e3; lambda 4: cpu/f2ext seed 11 + cpu/r1/e1 seeds 12/13). lambda = 4 with three seeds: marker = seed 11,
    bars = min-max in x and y. GIST1M R=10 lambda = 4 has seeds 12 and 13 only: both drawn hollow, the line goes to
    seed 12. CPU seconds are used rather than distance computations because HM's merge counts and the rebuild's counts
    come from different code (the paper's cost axis, section 8.1).
    Published dynamic lambda (HM paper Sec. 7, cpu/r1/dl, three order seeds each on SIFT1M and GIST1M R=5/R=10):
    --dynamic=DIR (make_figures.sh passes results/A/cpu/r1/dl); every *.json in DIR with hm_lambda_schedule
    'published' on a (src, R) line is drawn as a star at seed 11 with bars = min-max over its three seeds.
Input files: runs/RUN_MAP.md."""
import glob
import os
import sys
from matplotlib.ticker import NullFormatter
from style import (COL, COL_W, GREY, HM_SHADES, MK, NAME, REF, T, Values, load, panel_label, plt, save)

DYN = None
for a_ in list(sys.argv[1:]):
    if a_.startswith('--dynamic='):
        DYN = a_.split('=', 1)[1]; sys.argv.remove(a_)
from style import args  # noqa: E402  (after removing --dynamic from argv)

root, out = args()
V = Values('fig2_cost_frontier', root)
B = os.path.join(root, 'cluster')
rel = V.rel

fig, (a, b) = plt.subplots(2, 1, figsize=(COL_W, 3.0), gridspec_kw={'height_ratios': [1, 1.08]})
fig.subplots_adjust(left=0.15, right=0.97, bottom=0.115, top=0.965, hspace=0.5)

# ---------------------------------------------------------------- (a) frontier
wf = f'{B}/big/big_bigann100m_sequential_R5_hnsw_insert.json'
W = load(wf)['fresh_refs']['5']['wall_s']; Wspec = ['get', rel(wf), ['fresh_refs', '5', 'wall_s']]
V.rec('(a) W = 64-thread 100M rebuild wall (s)', W, Wspec)


def life(path, op, i=4):
    d = load(path); r = d['rounds'][i]; key = 'H_r' if op.startswith(('hnsw', 'hm_')) else 'H_r_medoid'
    return (r['merge_wall_s'], ['get', rel(path), ['rounds', i, 'merge_wall_s']],
            r[key][T], ['get', rel(path), ['rounds', i, key, T]])


def deljs(path, i=4):
    d = load(path); r = d['operators']['lucene_rule']['rounds'][i]; pre = ['operators', 'lucene_rule', 'rounds', i]
    return r['merge_wall_s'], ['get', rel(path), pre + ['merge_wall_s']], r['H_r'][T], ['get', rel(path), pre + ['H_r', T]]


runs = {  # key: (operator, [seed-11 file, seed-12, seed-13], reader)
    'insert': ('insert', [f'{B}/big/big_bigann100m_sequential_R5_insert.json'] +
               [f'{B}/r1/big_bigann100m_sequential_R5_s{s}_insert.json' for s in (12, 13)], life),
    'hnsw_insert': ('hnsw_insert', [f'{B}/big/big_bigann100m_sequential_R5_hnsw_insert.json'] +
                    [f'{B}/r1/big_bigann100m_sequential_R5_s{s}_hnsw_insert.json' for s in (12, 13)], life),
    'closure': ('closure', [f'{B}/big/big_bigann100m_sequential_R5_closure.json'] +
                [f'{B}/r1/big_bigann100m_sequential_R5_s{s}_closure.json' for s in (12, 13)], life),
    'closure64': ('closure', [f'{B}/pc64_bigann100m_sequential_R5_closure.json'], life),
    'hm_merge': ('hm_merge', [f'{B}/f2ext/f2ext_bigann100m_sequential_R5_hm_merge.json'] +
                 [f'{B}/r1/f2ext_bigann100m_sequential_R5_s{s}_hm_merge.json' for s in (12, 13)], life),
    'hm_es': ('hm_es', [f'{B}/f2ext/f2ext_bigann100m_sequential_R5_hm_es.json'] +
              [f'{B}/r1/f2ext_bigann100m_sequential_R5_s{s}_hm_es.json' for s in (12, 13)], life),
    'join48': ('lucene_rule', [f'{B}/big_bigann100m_sequential_R5_lucene_rule.json'] +
               [f'{B}/r1/big_bigann100m_sequential_R5_lucene_rule_b48_s{s}.json' for s in (12, 13)], None),
    'join96': ('lucene_rule', [f'{B}/big_bigann100m_sequential_R5_lucene_rule_b96.json'] +
               [f'{B}/r1/big_bigann100m_sequential_R5_lucene_rule_b96_s{s}.json' for s in (12, 13)], None),
    'hnsw_separate': ('hnsw_separate', [f'{B}/big/big_bigann100m_sequential_R5_hnsw_separate.json'] +
                      [f'{B}/r1/big_bigann100m_sequential_R5_s{s}_hnsw_separate.json' for s in (12, 13)], life),
}
pc = load(runs['closure64'][1][0])['rounds'][4]
assert pc['closure_threads_used'] == 64 and pc['size'] == 100000000
assert load(runs['join48'][1][0])['operators']['lucene_rule']['rounds'][4]['lucene']['join_ef'] == 48
assert load(runs['join96'][1][0])['operators']['lucene_rule']['rounds'][4]['lucene']['join_ef'] == 96
# direct labels for the spread-out points; the four points near H = 1 (x 0.14-0.22) go in a small legend
labels = {'closure': ('Closure, 1 thread', (0, 7), 'right'), 'closure64': ('Closure, 64 threads', (2, -8), 'center'),
          'hm_merge': ('HM', (5, 0), 'left'), 'hm_es': ('HM-port, 1 thread', (0, -8), 'center')}
leg = {'join48': 'JoinPath b48', 'join96': 'JoinPath b96', 'insert': 'Ins-flat', 'hnsw_insert': 'Ins-hnsw'}
from matplotlib.lines import Line2D  # noqa: E402
handles = []
P = {}
for k, (op, files, rd) in runs.items():
    vals = [(rd(f, op) if rd else deljs(f)) for f in files]
    w, ws, h, hs = vals[0]
    x = V.rec(f'(a) {k} | round-5 merge wall / W' + (' seed11' if len(files) == 3 else ''), w / W, ['ratio', ws, Wspec])
    y = V.rec(f'(a) {k} | H after 5 merges' + (' seed11' if len(files) == 3 else ''), h, hs)
    lo = hi = y
    if len(files) == 3:
        lo = V.rec(f'(a) {k} | H min of 3 seeds', min(v[2] for v in vals), ['min', [v[3] for v in vals]])
        hi = V.rec(f'(a) {k} | H max of 3 seeds', max(v[2] for v in vals), ['max', [v[3] for v in vals]])
    P[k] = (x, y, lo, hi, len(files))
for k, (x, y, lo, hi, n) in P.items():
    op = runs[k][0]
    if k == 'hnsw_separate':
        # off scale (H = 2.6-2.7): not drawn; the values stay in the sidecar for the caption
        continue
    c = COL[op]; m = '*' if k == 'join96' else MK[op]; ms = 6 if k == 'join96' else 4
    if n == 3:
        a.errorbar([x], [y], yerr=[[y - lo], [hi - y]], color=c, lw=0.7, capsize=1.6, capthick=0.7, ls='none',
                   marker=m, ms=ms, mfc=c, mec=c, zorder=3)
    else:
        a.plot([x], [y], marker=m, ms=ms, mfc='white', mec=c, mew=0.9, ls='none', zorder=3)
    if k in labels:
        t, off, ha = labels[k]
        a.annotate(t, (x, y), xytext=off, textcoords='offset points', ha=ha, va='center', fontsize=6)
    else:
        handles.append((Line2D([], [], marker=m, ms=ms, color=c, ls='none'), leg[k]))
a.annotate('', xy=(P['closure64'][0], P['closure64'][1]), xytext=(P['closure'][0], P['closure'][1]),
           arrowprops=dict(arrowstyle='->', color=COL['closure'], lw=0.6, shrinkA=4, shrinkB=4))
a.plot([P['join48'][0], P['join96'][0]], [P['join48'][1], P['join96'][1]], '-', color=COL['lucene_rule'], lw=0.6,
       zorder=1)
a.axhline(1.0, **REF); a.axvline(1.0, **REF)
hl = sorted(handles, key=lambda t: list(leg.values()).index(t[1]))
a.legend([h for h, _ in hl], [t for _, t in hl], loc='lower left', bbox_to_anchor=(0.33, 0.1), fontsize=6, ncol=1, labelspacing=0.15, borderpad=0.3,
         handletextpad=0.2, columnspacing=0.8, borderaxespad=0.1, frameon=True, facecolor='white', edgecolor='none',
         framealpha=1.0)
a.set_xscale('log'); a.set_xlim(0.1, 3.3); a.set_ylim(0.9, 1.92)
a.set_xticks([0.1, 0.2, 0.5, 1, 2]); a.set_xticklabels(['0.1', '0.2', '0.5', '1', '2'])
a.xaxis.set_minor_formatter(NullFormatter())
a.set_xlabel('round-5 merge wall-clock / 64-thread rebuild')
a.set_ylabel(f'$H$ at recall {T}, round 5')
a.set_title('(a) BigANN-100M, seq. R=5', loc='left', fontsize=6.5, pad=2)

# ---------------------------------------------------------------- (b) HM lambda
CPU = os.path.join(root, 'cpu')


def lam_point(path):
    d = load(path); rs = d['rounds']; R = rel(path)
    H = [r['H_r'][T] for r in rs if r.get('H_r') and r['H_r'].get(T) is not None]
    dr = sum(h - 1 for h in H) / len(H)
    cx = d['cum_merge_cpu_s'] / d['fresh_build_cpu_s']
    assert abs(cx - rs[-1]['cum_cpu_over_ref_build_cpu']) < 1e-9, path
    return (cx, ['ratio', ['get', R, ['cum_merge_cpu_s']], ['get', R, ['fresh_build_cpu_s']]],
            dr, ['DR', R, ['rounds'], 'H_r'], d.get('hm_lambda'), d.get('hm_lambda_schedule'))


cfgs = [  # (label, lambda-4 files [seed 11, 12, 13] (or [12, 13]), {lambda: file}, size-scaled file, (src, R))
    ('BigANN-100M R=5',
     [f'{B}/f2ext/f2ext_bigann100m_sequential_R5_hm_merge.json'] +
     [f'{B}/r1/f2ext_bigann100m_sequential_R5_s{s}_hm_merge.json' for s in (12, 13)],
     {8: f'{B}/e3/f2ext/f2ext_bigann100m_sequential_R5_lam8_hm_merge.json',
      20: f'{B}/e3/f2ext/f2ext_bigann100m_sequential_R5_lam20_hm_merge.json'},
     f'{B}/e3/f2ext/f2ext_bigann100m_sequential_R5_lsize_hm_merge.json', ('bigann100m', 5)),
]
for ds, DS in (('sift1m', 'SIFT1M'), ('gist1m', 'GIST1M')):
    for R in (5, 10):
        base = f'{CPU}/f2ext/f2ext_{ds}_sequential_R{R}_hm_merge.json'
        sf = [f'{CPU}/r1/e1/f2ext_{ds}_sequential_R{R}_s{s}_hm_merge.json' for s in (12, 13)]
        cfgs.append((f'{DS} R={R}', ([base] if os.path.exists(base) else []) + sf,
                     {lam: f'{CPU}/r1/e3/e3_{ds}_sequential_R{R}_l{lam}_hm_merge.json' for lam in (8, 20)},
                     f'{CPU}/r1/e3/e3_{ds}_sequential_R{R}_size_hm_merge.json', (ds, R)))
# line style per dataset (second encoding next to the shade): BigANN, SIFT R5, SIFT R10, GIST R5, GIST R10
LSTY = ['-', '--', ':', '-.', (0, (5, 1.2, 1, 1.2, 1, 1.2))]
# where each dataset label sits: (index of the point it is attached to: 0 = lambda 4, 1 = 8, 2 = 20), offset, ha
# every label sits at the left end (lambda = 4 point) of its own line; a short leader in the line's shade joins them
lab_at = {'BigANN-100M R=5': ((7, 2), 'left'), 'SIFT1M R=5': ((0, 13), 'center'),
          'SIFT1M R=10': ((-7, 9), 'right'), 'GIST1M R=5': ((-3, 6), 'left'), 'GIST1M R=10': ((0, 22), 'center')}
for ci, (lab, f4, fl, fsize, key) in enumerate(cfgs):
    c = HM_SHADES[ci]; ls = LSTY[ci]
    p4 = [lam_point(f) for f in f4]
    for p, f in zip(p4, f4):
        assert p[4] == 4 and p[5] in (None, 'fixed'), f
    tag = 'seed11' if len(f4) == 3 else 'seed12'
    x4 = V.rec(f'(b) {lab} | lambda 4 | cum merge CPU / rebuild CPU {tag}', p4[0][0], p4[0][1])
    y4 = V.rec(f'(b) {lab} | lambda 4 | D_R {tag}', p4[0][2], p4[0][3])
    xs, ys = [x4], [y4]
    if len(f4) == 3:
        xlo = V.rec(f'(b) {lab} | lambda 4 | cum CPU min of 3 seeds', min(p[0] for p in p4), ['min', [p[1] for p in p4]])
        xhi = V.rec(f'(b) {lab} | lambda 4 | cum CPU max of 3 seeds', max(p[0] for p in p4), ['max', [p[1] for p in p4]])
        ylo = V.rec(f'(b) {lab} | lambda 4 | D_R min of 3 seeds', min(p[2] for p in p4), ['min', [p[3] for p in p4]])
        yhi = V.rec(f'(b) {lab} | lambda 4 | D_R max of 3 seeds', max(p[2] for p in p4), ['max', [p[3] for p in p4]])
        b.errorbar([x4], [y4], xerr=[[x4 - xlo], [xhi - x4]], yerr=[[y4 - ylo], [yhi - y4]], color=c, lw=0.6,
                   capsize=1.3, capthick=0.6, ls='none', marker=MK['hm_merge'], ms=3.4, mfc=c, mec=c, zorder=3)
    else:   # two seeds (12, 13): both hollow
        for j, p in enumerate(p4):
            if j:
                V.rec(f'(b) {lab} | lambda 4 | cum merge CPU / rebuild CPU seed13', p[0], p[1])
                V.rec(f'(b) {lab} | lambda 4 | D_R seed13', p[2], p[3])
            b.plot([p[0]], [p[2]], marker=MK['hm_merge'], ms=3.4, mfc='white', mec=c, mew=0.8, ls='none', zorder=3)
    for lam in (8, 20):
        x, xs_, y, ys_, l_, sch = lam_point(fl[lam]); assert l_ == lam and sch == 'fixed', fl[lam]
        xs.append(V.rec(f'(b) {lab} | lambda {lam} | cum merge CPU / rebuild CPU', x, xs_))
        ys.append(V.rec(f'(b) {lab} | lambda {lam} | D_R', y, ys_))
        b.plot([x], [y], marker=MK['hm_merge'], ms=3.4, mfc='white', mec=c, mew=0.8, ls='none', zorder=3)
    b.plot(xs, ys, color=c, ls=ls, lw=0.9, zorder=2)
    x, xs_, y, ys_, l_, sch = lam_point(fsize); assert sch == 'size', fsize
    V.rec(f'(b) {lab} | size-scaled lambda | cum merge CPU / rebuild CPU', x, xs_)
    V.rec(f'(b) {lab} | size-scaled lambda | D_R', y, ys_)
    b.plot([x], [y], marker='o', ms=3.0, mfc='white', mec=c, mew=0.8, ls='none', zorder=3)
    off_, ha_ = lab_at[lab]
    b.annotate(lab, (xs[0], ys[0]), xytext=off_, textcoords='offset points', ha=ha_, va='center', fontsize=5.8,
               arrowprops=dict(arrowstyle='-', color=c, lw=0.6, shrinkA=1, shrinkB=2.5))
    lam_off = {'BigANN-100M R=5': [(4, 3), (4, 3)], 'GIST1M R=10': [(4, -1), (4, 2)]}
    for (xx, yy, t), off in zip(zip(xs[1:], ys[1:], ['λ=8', 'λ=20']), lam_off.get(lab, [])):
        b.annotate(t, (xx, yy), xytext=off, textcoords='offset points', ha='left', va='bottom', fontsize=5.8)
    if DYN:   # published dynamic-lambda runs (validated 2026-12-23: 90/90 rounds recomputed from per-query data)
        P = {}
        for f in sorted(glob.glob(os.path.join(DYN, '*.json'))):
            d = load(f)
            if d.get('hm_lambda_schedule') != 'published' or (d['args']['src'], d['args']['R']) != key:
                continue
            P[d['order_seed']] = (f, lam_point(f))
        if P:
            assert sorted(P) == [11, 12, 13], (lab, sorted(P))
            ps = [P[s][1] for s in (11, 12, 13)]
            x = V.rec(f'(b) {lab} | published dynamic lambda | cum merge CPU / rebuild CPU seed11', ps[0][0], ps[0][1])
            y = V.rec(f'(b) {lab} | published dynamic lambda | D_R seed11', ps[0][2], ps[0][3])
            xlo = V.rec(f'(b) {lab} | published dynamic lambda | cum CPU min of 3 seeds', min(p[0] for p in ps), ['min', [p[1] for p in ps]])
            xhi = V.rec(f'(b) {lab} | published dynamic lambda | cum CPU max of 3 seeds', max(p[0] for p in ps), ['max', [p[1] for p in ps]])
            ylo = V.rec(f'(b) {lab} | published dynamic lambda | D_R min of 3 seeds', min(p[2] for p in ps), ['min', [p[3] for p in ps]])
            yhi = V.rec(f'(b) {lab} | published dynamic lambda | D_R max of 3 seeds', max(p[2] for p in ps), ['max', [p[3] for p in ps]])
            b.errorbar([x], [y], xerr=[[x - xlo], [xhi - x]], yerr=[[y - ylo], [yhi - y]], color=c, lw=0.6, capsize=1.3,
                       capthick=0.6, ls='none', marker='*', ms=5.5, mfc=c, mec=c, zorder=4)
b.axvline(1.0, **REF); b.axhline(0, **REF)
b.set_xscale('log'); b.set_xlim(0.1, 3.3); b.set_ylim(-0.07, 0.84)
b.set_xticks([0.1, 0.2, 0.5, 1, 2]); b.set_xticklabels(['0.1', '0.2', '0.5', '1', '2'])
b.xaxis.set_minor_formatter(NullFormatter())
b.set_xlabel('cumulative merge CPU / rebuild CPU')
b.set_ylabel(f'HM $D_R$ at recall {T}')
b.set_title('(b) HM: λ=4 (filled), 8, 20 (◇), stand-in (○), published (★)', loc='left', fontsize=6.3, pad=2)
save(fig, out, 'fig2_cost_frontier', V)
