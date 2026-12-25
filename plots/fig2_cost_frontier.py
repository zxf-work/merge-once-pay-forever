"""Paper Figure 5 (script number 2): raising HM's lambda buys back quality only at close to a rebuild's cost; RNSM
pays more for less overhead.
D_R at recall 0.9 against the CPU of all R merges of a history / the CPU of one rebuild of the final index, for
lambda = 4 (released), 8 and 20, on BigANN-100M R=5 (cluster/e3; lambda 4: cluster/f2ext and
cluster/r1), SIFT1M and GIST1M R=5/R=10 (cpu/r1/e3; lambda 4: cpu/f2ext seed 11 and cpu/r1/e1 seeds 12/13).
lambda = 4 with three order seeds: marker = seed 11, bars = min-max in x and y. GIST1M R=10 lambda = 4 has seeds 12
and 13 only: both drawn hollow, the line goes to seed 12. CPU seconds are used rather than distance computations
because HM's merge counts and the rebuild's counts come from different code.
Rebuild CPU: every run stores the CPU of its own rebuild (fresh_build_cpu_s), and repeated rebuilds of the same
index differ in CPU time (240-385 s on SIFT1M, 105-121 thousand s on BigANN-100M) for the same number of distance
computations. Every point on a line is therefore divided by one value, the median of fresh_build_cpu_s over the runs
drawn on that line (dataset and number of merges); a run's own ratio stays in its file as
rounds[-1].cum_cpu_over_ref_build_cpu. The published-rule runs count towards the median only with --dynamic.
RNSM (cpu/rnsm, method RGTM; SIFT1M and GIST1M, R=5/R=10): a square at input-order seed 11 with bars = min-max in x
and y over every run on the line, i.e. the three order seeds and, where they exist, the identical reruns in
cpu/rnsm_rerun (same graphs, CPU time only differs). Its D_R is the common-entry one (H_r_flat: RNSM writes a bottom
layer only, compared with the bottom layer of a shuffled hnswlib rebuild from the vertex nearest the centroid).
Published dynamic lambda (HM paper Sec. 7; cpu/r1/dl, three order seeds each on SIFT1M and GIST1M R=5/R=10):
--dynamic=DIR (make_figures.sh passes results/A/cpu/r1/dl); every *.json in DIR with hm_lambda_schedule 'published'
on a (src, R) line is drawn as a star at seed 11 with bars = min-max over its three seeds.
The per-operator cost of one merge at BigANN-100M is paper Table 8 (repro/tables/tab_cost.py).
Input files: runs/RUN_MAP.md."""
import glob
import os
import statistics
import sys
from matplotlib.ticker import NullFormatter
from style import COL_W, HM_SHADES, MK, REF, T, Values, load, plt, save

DYN = None
for a_ in list(sys.argv[1:]):
    if a_.startswith('--dynamic='):
        DYN = a_.split('=', 1)[1]; sys.argv.remove(a_)
from style import args  # noqa: E402  (after removing --dynamic from argv)

root, out = args()
V = Values('fig2_cost_frontier', root)
B = os.path.join(root, 'cluster')
rel = V.rel

fig, b = plt.subplots(1, 1, figsize=(COL_W, 1.75))
fig.subplots_adjust(left=0.15, right=0.97, bottom=0.2, top=0.93)

# ---------------------------------------------------------------- HM lambda
CPU = os.path.join(root, 'cpu')


def rebuild_cpu(lab, files):
    """One rebuild CPU per line: the median of fresh_build_cpu_s over the runs drawn on it (value, spec)."""
    spec = ['median', [['get', rel(f), ['fresh_build_cpu_s']] for f in files]]
    med = statistics.median(load(f)['fresh_build_cpu_s'] for f in files)
    return V.rec(f'{lab} | rebuild CPU, median of {len(files)} runs', med, spec), spec


def rnsm_files(ds, R):
    """RNSM runs on a line: order seeds 11, 12, 13, then the reruns of the same configurations."""
    fs = [f'{CPU}/rnsm/f2ext_{ds}_sequential_R{R}_rnsm.json'] + \
         [f'{CPU}/rnsm/f2ext_{ds}_sequential_R{R}_s{s}_rnsm.json' for s in (12, 13)]
    return fs + sorted(glob.glob(f'{CPU}/rnsm_rerun/f2ext_{ds}_sequential_R{R}_rnsm.json') +
                       glob.glob(f'{CPU}/rnsm_rerun/f2ext_{ds}_sequential_R{R}_s1[23]_rnsm.json'))


def rnsm_point(path, den):
    d = load(path); R = rel(path); assert d['operator'] == 'rnsm' and d['rnsm_params']['method'] == 'RGTM', path
    H = [r['H_r_flat'][T] for r in d['rounds'] if r.get('H_r_flat') and r['H_r_flat'].get(T) is not None]
    return (d['cum_merge_cpu_s'] / den[0], ['ratio', ['get', R, ['cum_merge_cpu_s']], den[1]],
            sum(h - 1 for h in H) / len(H), ['DR', R, ['rounds'], 'H_r_flat'])


def lam_point(path, den):
    d = load(path); rs = d['rounds']; R = rel(path)
    H = [r['H_r'][T] for r in rs if r.get('H_r') and r['H_r'].get(T) is not None]
    dr = sum(h - 1 for h in H) / len(H)
    return (d['cum_merge_cpu_s'] / den[0], ['ratio', ['get', R, ['cum_merge_cpu_s']], den[1]],
            dr, ['DR', R, ['rounds'], 'H_r'], d.get('hm_lambda'), d.get('hm_lambda_schedule'))


cfgs = [  # (label, lambda-4 files [seed 11, 12, 13] (or [12, 13]), {lambda: file}, unused size-schedule file, (src, R))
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
RNSM_TAG_UP = {'SIFT1M R=5': True, 'SIFT1M R=10': False, 'GIST1M R=5': False, 'GIST1M R=10': True}
lab_at = {'BigANN-100M R=5': ((7, 2), 'left'), 'SIFT1M R=5': ((0, 13), 'center'),
          'SIFT1M R=10': ((-7, 9), 'right'), 'GIST1M R=5': ((-17, -25), 'left'), 'GIST1M R=10': ((0, 22), 'center')}
for ci, (lab, f4, fl, fsize, key) in enumerate(cfgs):
    c = HM_SHADES[ci]; ls = LSTY[ci]
    P = {}   # published dynamic-lambda runs on this line: order seed -> file
    for f in sorted(glob.glob(os.path.join(DYN, '*.json'))) if DYN else []:
        d = load(f)
        if d.get('hm_lambda_schedule') == 'published' and (d['args']['src'], d['args']['R']) == key:
            P[d['order_seed']] = f
    rn = rnsm_files(*key) if key[0] != 'bigann100m' else []
    den = rebuild_cpu(lab, f4 + [fl[8], fl[20]] + [P[s] for s in sorted(P)] + rn)
    p4 = [lam_point(f, den) for f in f4]
    for p, f in zip(p4, f4):
        assert p[4] == 4 and p[5] in (None, 'fixed'), f
    tag = 'seed11' if len(f4) == 3 else 'seed12'
    x4 = V.rec(f'{lab} | lambda 4 | cum merge CPU / rebuild CPU {tag}', p4[0][0], p4[0][1])
    y4 = V.rec(f'{lab} | lambda 4 | D_R {tag}', p4[0][2], p4[0][3])
    xs, ys = [x4], [y4]
    if len(f4) == 3:
        xlo = V.rec(f'{lab} | lambda 4 | cum CPU min of 3 seeds', min(p[0] for p in p4), ['min', [p[1] for p in p4]])
        xhi = V.rec(f'{lab} | lambda 4 | cum CPU max of 3 seeds', max(p[0] for p in p4), ['max', [p[1] for p in p4]])
        ylo = V.rec(f'{lab} | lambda 4 | D_R min of 3 seeds', min(p[2] for p in p4), ['min', [p[3] for p in p4]])
        yhi = V.rec(f'{lab} | lambda 4 | D_R max of 3 seeds', max(p[2] for p in p4), ['max', [p[3] for p in p4]])
        b.errorbar([x4], [y4], xerr=[[x4 - xlo], [xhi - x4]], yerr=[[y4 - ylo], [yhi - y4]], color=c, lw=0.6,
                   capsize=1.3, capthick=0.6, ls='none', marker=MK['hm_merge'], ms=3.4, mfc=c, mec=c, zorder=3)
    else:   # two seeds (12, 13): both hollow
        for j, p in enumerate(p4):
            if j:
                V.rec(f'{lab} | lambda 4 | cum merge CPU / rebuild CPU seed13', p[0], p[1])
                V.rec(f'{lab} | lambda 4 | D_R seed13', p[2], p[3])
            b.plot([p[0]], [p[2]], marker=MK['hm_merge'], ms=3.4, mfc='white', mec=c, mew=0.8, ls='none', zorder=3)
    for lam in (8, 20):
        x, xs_, y, ys_, l_, sch = lam_point(fl[lam], den); assert l_ == lam and sch == 'fixed', fl[lam]
        xs.append(V.rec(f'{lab} | lambda {lam} | cum merge CPU / rebuild CPU', x, xs_))
        ys.append(V.rec(f'{lab} | lambda {lam} | D_R', y, ys_))
        b.plot([x], [y], marker=MK['hm_merge'], ms=3.4, mfc='white', mec=c, mew=0.8, ls='none', zorder=3)
    b.plot(xs, ys, color=c, ls=ls, lw=0.9, zorder=2)
    off_, ha_ = lab_at[lab]
    b.annotate(lab, (xs[0], ys[0]), xytext=off_, textcoords='offset points', ha=ha_, va='center', fontsize=5.8,
               arrowprops=dict(arrowstyle='-', color=c, lw=0.6, shrinkA=1, shrinkB=2.5))
    lam_off = {'BigANN-100M R=5': [(4, 3), (4, 3)]}   # lambda tags on one line only; the order is the same on all
    for (xx, yy, t), off in zip(zip(xs[1:], ys[1:], ['λ=8', 'λ=20']), lam_off.get(lab, [])):
        b.annotate(t, (xx, yy), xytext=off, textcoords='offset points', ha='left', va='bottom', fontsize=5.8)
    if P:   # published dynamic-lambda runs (validated 2026-12-23: 90/90 rounds recomputed from per-query data)
        assert sorted(P) == [11, 12, 13], (lab, sorted(P))
        ps = [lam_point(P[s], den) for s in (11, 12, 13)]
        x = V.rec(f'{lab} | published dynamic lambda | cum merge CPU / rebuild CPU seed11', ps[0][0], ps[0][1])
        y = V.rec(f'{lab} | published dynamic lambda | D_R seed11', ps[0][2], ps[0][3])
        xlo = V.rec(f'{lab} | published dynamic lambda | cum CPU min of 3 seeds', min(p[0] for p in ps), ['min', [p[1] for p in ps]])
        xhi = V.rec(f'{lab} | published dynamic lambda | cum CPU max of 3 seeds', max(p[0] for p in ps), ['max', [p[1] for p in ps]])
        ylo = V.rec(f'{lab} | published dynamic lambda | D_R min of 3 seeds', min(p[2] for p in ps), ['min', [p[3] for p in ps]])
        yhi = V.rec(f'{lab} | published dynamic lambda | D_R max of 3 seeds', max(p[2] for p in ps), ['max', [p[3] for p in ps]])
        b.errorbar([x], [y], xerr=[[x - xlo], [xhi - x]], yerr=[[y - ylo], [yhi - y]], color=c, lw=0.6, capsize=1.3,
                   capthick=0.6, ls='none', marker='*', ms=5.5, mfc=c, mec=c, zorder=4)
    if rn:   # RNSM: square at order seed 11, bars over all its runs on this line
        ps = [rnsm_point(f, den) for f in rn]; n = len(ps)
        x = V.rec(f'{lab} | RNSM | cum merge CPU / rebuild CPU seed11', ps[0][0], ps[0][1])
        y = V.rec(f'{lab} | RNSM | D_R common entry seed11', ps[0][2], ps[0][3])
        xlo = V.rec(f'{lab} | RNSM | cum CPU min of {n} runs', min(p[0] for p in ps), ['min', [p[1] for p in ps]])
        xhi = V.rec(f'{lab} | RNSM | cum CPU max of {n} runs', max(p[0] for p in ps), ['max', [p[1] for p in ps]])
        ylo = V.rec(f'{lab} | RNSM | D_R min of {n} runs', min(p[2] for p in ps), ['min', [p[3] for p in ps]])
        yhi = V.rec(f'{lab} | RNSM | D_R max of {n} runs', max(p[2] for p in ps), ['max', [p[3] for p in ps]])
        b.errorbar([x], [y], xerr=[[x - xlo], [xhi - x]], yerr=[[y - ylo], [yhi - y]], color=c, lw=0.6, capsize=1.3,
                   capthick=0.6, ls='none', marker='s', ms=3.0, mfc=c, mec=c, zorder=4)
        up = RNSM_TAG_UP[lab]   # tag: dataset initial and number of merges, above or below the square
        b.annotate(f'{lab[0]}{key[1]}', (x, y), xytext=(0, 5 if up else -5), textcoords='offset points', ha='center',
                   va='bottom' if up else 'top', fontsize=5.6, color=c)
b.text(0.985, 0.975, 'RNSM squares: S, G = SIFT1M, GIST1M;\n5, 10 = merges', transform=b.transAxes, ha='right', va='top',
       fontsize=5.6, linespacing=1.15)
b.axvline(1.0, **REF); b.axhline(0, **REF)
b.set_xscale('log'); b.set_xlim(0.1, 4.3); b.set_ylim(-0.07, 0.84)
b.set_xticks([0.1, 0.2, 0.5, 1, 2, 4]); b.set_xticklabels(['0.1', '0.2', '0.5', '1', '2', '4'])
b.xaxis.set_minor_formatter(NullFormatter())
b.set_xlabel('cumulative merge CPU / rebuild CPU')
b.set_ylabel(f'$D_R$ at recall {T}')
b.set_title('HM: λ=4 (filled), 8 and 20 (◇), published dynamic rule (★)', loc='left', fontsize=6.3, pad=2)
save(fig, out, 'fig2_cost_frontier', V)
