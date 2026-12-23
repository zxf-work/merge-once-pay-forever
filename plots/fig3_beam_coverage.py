"""Paper Figure 2 (script number 3): a wide enough search for every incoming vertex removes the overhead, and the
beam that meets the criterion D_R <= 0.05 depends on the data and the index size.
(a) SIFT1M, ef_c=100: D_R at recall 0.9 vs JoinPath's seeded-insertion beam, R=5 and R=10; HM-port at its default
    beam 10 and patched 48 (one run each). Beams 16-96 have three order seeds (seed 11 = gpu/del/, seeds 12/13 =
    gpu/r1/e1/): marker = seed 11, bar = min-max. Beams 5 and 10: one run (hollow).
(b) by dataset: GIST1M (M=16, ef_c=200; beams 24-96 three seeds: seed 11 = gpu/sweep/, 12/13 = gpu/e1b/; beams 8
    and 16 one run), BigANN-10M beam 48 (M=16, ef_c=100; seed 11 = gpu/sweep/bigann10m_M16_e100_del.json, 12/13 =
    gpu/e1b/), BigANN-100M beams 48 and 96 (seed 11 = cluster/big_*_lucene_rule{,_b96}.json, 12/13 = cluster/r1/).
(c) coverage and candidate source, SIFT1M R=10, 20% seeds (one run each): D_R vs the distance computations of the
    ten merges together / the distance computations of one flat rebuild of the final set.
D_R = mean over the evaluated rounds of (stored H_r at recall 0.9) - 1 (stored H_r = merged / fresh ev.cost, checked
by bench/driver/sweep_table.py and check_figures.py). Input files: runs/RUN_MAP.md."""
import os
from style import (CLOSURE_SHADES, COL, FULL_W, MK, REF, T, Values, args, load, panel_label, plt, save)

root, out = args()
V = Values('fig3_beam_coverage', root)
KNEE = 0.05


def DR(path, op=None):
    """(D_R, spec) of one run: lifecycle_del (operators.<op>.rounds) or lifecycle (rounds)."""
    d = load(path)
    if 'operators' in d:
        op = op or list(d['operators'])[0]; pre = ['operators', op, 'rounds']; rs = d['operators'][op]['rounds']
    else:
        pre = ['rounds']; rs = d['rounds']
    H = [r['H_r'][T] for r in rs if r.get('H_r') and r['H_r'].get(T) is not None]
    dr = sum(h - 1 for h in H) / len(H)
    if 'operators' in d and f'D_R_{T}' in d['operators'][op]:
        assert abs(dr - d['operators'][op][f'D_R_{T}']) < 1e-9, path
    return dr, ['DR', V.rel(path), pre, 'H_r']


def cum_dcs_flat(path):
    d = load(path); op = list(d['operators'])[0]; rs = d['operators'][op]['rounds']
    num = sum(r['merge_dcs'] for r in rs); last = max(r['round'] for r in rs)
    return num / d['fresh'][f'flat_r{last}']['build_dcs'], ['cumdcs_del_final', V.rel(path), op, 'flat']


def seeded(label, files, op=None):
    """Plot value = first file (seed 11); with three files also record min and max. Returns (y, lo, hi, n)."""
    vals = [DR(f, op) for f in files]
    y = V.rec(f'{label} | D_R' + (' seed11' if len(files) == 3 else ''), vals[0][0], vals[0][1])
    if len(files) == 3:
        specs = [s for _, s in vals]; ys = [v for v, _ in vals]
        lo = V.rec(f'{label} | D_R min of 3 seeds', min(ys), ['min', specs])
        hi = V.rec(f'{label} | D_R max of 3 seeds', max(ys), ['max', specs])
        return y, lo, hi, 3
    return y, y, y, 1


def draw(ax, xs, pts, color, marker, ls, ms=3.6, lw=0.9, label=None):
    """Line through the seed-11 values; min-max bars where three seeds exist; hollow markers for single runs."""
    ax.plot(xs, [p[0] for p in pts], color=color, ls=ls, lw=lw, zorder=2, label=label)
    for x, (y, lo, hi, n) in zip(xs, pts):
        if n == 3:
            ax.errorbar([x], [y], yerr=[[y - lo], [hi - y]], color=color, lw=0.7, capsize=1.6, capthick=0.7, zorder=3,
                        marker=marker, ms=ms, mfc=color, mec=color, ls='none')
        else:
            ax.plot([x], [y], marker=marker, ms=ms, mfc='white', mec=color, mew=0.8, ls='none', zorder=3)


fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL_W, 1.85), gridspec_kw={'width_ratios': [1.05, 1.0, 1.1]})
fig.subplots_adjust(left=0.055, right=0.99, bottom=0.2, top=0.88, wspace=0.28)

# (a) SIFT1M beam sweep
G = os.path.join(root, 'gpu')
beams = [5, 10, 16, 24, 32, 48, 96]
for R, ls in ((5, '-'), (10, '--')):
    pts = []
    for bm in beams:
        base = f'{G}/del/beam_sift1m_R{R}_b{bm}.json'
        sf = [f'{G}/r1/e1/beam_sift1m_R{R}_b{bm}_s{s}.json' for s in (12, 13)]
        files = [base] + sf if all(os.path.exists(f) for f in sf) else [base]
        pts.append(seeded(f'(a) SIFT1M JoinPath R={R} b{bm}', files))
    dx = 1.0 if R == 5 else 1.05   # small horizontal offset so the R=5 and R=10 seed bars do not overlap
    draw(a, [x * dx for x in beams], pts, COL['lucene_rule'], MK['lucene_rule'], ls, label=f'JoinPath R={R}')
    px, py = [], []
    for tag, bm in (('default', 10), ('48', 48)):
        y, _ = DR(os.path.join(root, f'cpu/beam/beam_sift1m_R{R}_b{tag}_hm_es.json'))
        px.append(bm); py.append(V.rec(f'(a) SIFT1M HM-port R={R} b{bm} | D_R', y, _))
    a.plot([x * dx for x in px], py, ls=ls, lw=0.7, color=COL['hm_es'], marker=MK['hm_es'], ms=3.6, mfc='white', mec=COL['hm_es'],
           mew=0.8, label=f'HM-port R={R}')
a.axhline(KNEE, **REF); a.axhline(0, color='#bbbbbb', lw=0.4)
a.text(100, KNEE + 0.012, 'criterion 0.05', fontsize=6, va='bottom', ha='right', color='#333333')
a.set_xscale('log'); a.set_xticks(beams); a.set_xticklabels([str(x) for x in beams]); a.minorticks_off()
a.set_xlabel('merge width $b$ (search width per incoming vertex)'); a.set_ylabel(f'$D_R$ at recall {T}')
a.legend(loc='upper right', fontsize=6, handlelength=2.4)
a.set_title('(a) SIFT1M', loc='left', fontsize=6.5, pad=2)

# (b) knee by dataset
JSH = {'GIST1M': ('#00560e', 'o', '-'), 'BigANN-10M': ('#3ea84f', 's', 'none'), 'BigANN-100M': ('#008a17', 'P', '--')}
gb = [8, 16, 24, 32, 48, 64, 96]; pts = []
for bm in gb:
    base = f'{G}/sweep/gist1m_M16_e200_lucene_b{bm}.json'
    sf = [f'{G}/e1b/gist1m_M16_e200_lucene_b{bm}_s{s}.json' for s in (12, 13)]
    files = [base] + sf if all(os.path.exists(f) for f in sf) else [base]
    pts.append(seeded(f'(b) GIST1M JoinPath b{bm}', files))
col, mk, ls = JSH['GIST1M']; draw(b, gb, pts, col, mk, ls)
b.annotate('GIST1M', (64, pts[5][0]), xytext=(3, 5), textcoords='offset points', ha='left', va='bottom', fontsize=6.3)
p10 = seeded('(b) BigANN-10M JoinPath b48', [f'{G}/sweep/bigann10m_M16_e100_del.json'] +
             [f'{G}/e1b/bigann10m_M16_e100_del_s{s}.json' for s in (12, 13)], op='lucene_rule')
col, mk, ls = JSH['BigANN-10M']; draw(b, [48 * 0.93], [p10], col, mk, ls)
b.annotate('BigANN-10M', (48 * 0.93, p10[2]), xytext=(0, 3), textcoords='offset points', ha='right', va='bottom',
           fontsize=6.3)
C = os.path.join(root, 'cluster'); p100 = []
for bm, suf in ((48, ''), (96, '_b96')):
    p100.append(seeded(f'(b) BigANN-100M JoinPath b{bm}', [f'{C}/big_bigann100m_sequential_R5_lucene_rule{suf}.json'] +
                       [f'{C}/r1/big_bigann100m_sequential_R5_lucene_rule_b{bm}_s{s}.json' for s in (12, 13)]))
col, mk, ls = JSH['BigANN-100M']; draw(b, [48 * 1.07, 96 * 1.07], p100, col, mk, ls)
b.annotate('BigANN-100M', (68, 0.0), xytext=(0, -3), textcoords='offset points', ha='right', va='top', fontsize=6.3)
b.set_ylim(-0.085, 0.49); b.axhline(KNEE, **REF); b.axhline(0, color='#bbbbbb', lw=0.4)
b.set_xscale('log'); b.set_xticks(gb); b.set_xticklabels([str(x) for x in gb]); b.minorticks_off()
b.set_xlabel('merge width $b$ (search width per incoming vertex)'); b.set_ylabel(f'$D_R$ at recall {T}')
b.set_title('(b) JoinPath by dataset, R=5', loc='left', fontsize=6.5, pad=2)

# (c) coverage and candidate source (Closure family)
L, M_, D, DD = CLOSURE_SHADES
cpts = [('closure, 20% seeds', 'cpu/del/beam_closure_sift1m_R10_sf0.20.json', M_, 's', 'Closure', (4, -1), 'left'),
        ('closure-search b4', 'cpu/del/cs_sift1m_R10_sf0.20_b4.json', L, 'v', 'search b4', (4, 0), 'left'),
        ('closure-search b8', 'cpu/del/cs_sift1m_R10_sf0.20_b8.json', L, '^', 'b8', (4, 0), 'left'),
        ('closure-search b16', 'cpu/del/cs_sift1m_R10_sf0.20_b16.json', L, '>', 'b16', (4, 0), 'left'),
        ('closure, every incoming vertex stepped', 'cpu/del/cov1_sift1m_R10_closure.json', D, 'o', 'covered', (0, 5), 'center'),
        ('closure-search b8, every incoming vertex', 'cpu/del/cov1_sift1m_R10_cs_b8.json', DD, 'D', 'covered + b8', (5, 0), 'left'),
        ('closure-search b32, every incoming vertex', 'cpu/del/cov1_sift1m_R10_cs_b32.json', DD, 'P', 'covered + b32', (-6, -4), 'right')]
for lab, rel, col, m, short, off, ha in cpts:
    p = os.path.join(root, rel)
    y, ys = DR(p); x, xs = cum_dcs_flat(p)
    V.rec(f'(c) {lab} | D_R', y, ys); V.rec(f'(c) {lab} | cum merge dcs / final rebuild', x, xs)
    c.plot(x, y, marker=m, ms=4, ls='none', mfc='white', mec=col, mew=1.0)
    c.annotate(short, (x, y), xytext=off, textcoords='offset points', fontsize=6.3, ha=ha, va='center')
c.axhline(0, **REF); c.set_ylim(-0.065, 0.4); c.set_xlim(0.52, 1.02); c.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
c.set_xlabel('dist. comp. of ten merges / one rebuild'); c.set_ylabel(f'$D_R$ at recall {T}')
c.set_title('(c) coverage, SIFT1M R=10, 20% seeds', loc='left', fontsize=6.5, pad=2)
save(fig, out, 'fig3_beam_coverage', V)
