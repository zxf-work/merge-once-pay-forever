"""Validate and tabulate the M x ef_c build-parameter sweep.

Inputs (any mix): lifecycle_del.py cell JSONs (<ds>_M<M>_e<E>_del.json: insert, closure, hnsw_insert, lucene_rule),
lifecycle_del.py beam JSONs (<ds>_M<M>_e<E>_lucene_b<B>.json), lifecycle_ext.py JSONs (<ds>_M<M>_e<E>_ext_hm_*.json).

Checks per file (any failure is printed as FAIL and the file is excluded from the tables):
  finished; M / ef_c / flat R=2M echoed in args and in the recorded index params; 5 merge rounds with live size
  n*(r+1)/6; H_r@0.9 and @0.95 recomputed from the raw merged and reference curves equals the logged H_r; logged D_R
  equals the recomputed mean(H-1); lifecycle_ext: per-round fresh_cost equals the stored reference curve's cost and
  HNSW max degree <= 2M; beam files: recorded join_ef equals the requested beam.

Per cell/operator the table gives, at round 5 (n = full dataset): H@0.9, H@0.95, D_R@0.9 (mean over the 5 rounds),
merge cost of the round-5 merge / the hnswlib rebuild at the same M, ef_c, machine and threads (dcs and wall), final
mean out-degree and the fresh reference's degree (flat ops: the flat reference; HNSW ops: hnswlib layer 0 average),
and for flat ops the degree-matched H@0.9 (topup to the reference degree; target not reached is marked).

Seeded runs (runs/sweep_*.sh with SEED=S: <ds>_M<M>_e<E>_s<S>_<kind>.json) are tabulated under <ds>_s<S>.

Usage: sweep_table.py [--md] files...
"""
import json
import os
import re
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.driver import metrics  # noqa: E402

NAME = re.compile(r'(?P<ds>[a-z0-9]+)_M(?P<M>\d+)_e(?P<E>\d+)(?:_s(?P<seed>\d+))?_(?P<kind>del|lucene_b(?P<B>\d+)|ext_(?P<op>hm_merge|hm_es))\.json$')
FLAT = ('insert', 'closure')
TS = ('0.9', '0.95')


def H(curve, ref_curve, t):
    a, b = metrics.interp_cost_at_recall(curve, float(t)), metrics.interp_cost_at_recall(ref_curve, float(t))
    return a / b


def same(a, b):
    return (np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-9 * max(1.0, abs(b))


def check_del(f, d, M, E, fails, beam=None):
    a = d['args']
    if a['hnsw_M'] != M or a['hnsw_efc'] != E or a['ef_c'] != E or a['deg'] != 2 * M:
        fails.append('param echo')
    if d['hnsw']['M'] != M or d['hnsw']['ef_construction'] != E or d['R_merges'] != 5:
        fails.append('hnsw params / R')
    n = d['n0']
    rows = {}
    for op, o in d['operators'].items():
        rr = o['rounds']
        if len(rr) != 5:
            fails.append(f'{op} rounds={len(rr)}')
            continue
        hs = {t: [] for t in TS}
        for rw in rr:
            r = rw['round']
            if abs(rw['live'] - n * (r + 1) / 6) > 3:
                fails.append(f'{op} r{r} live {rw["live"]}')
            kind = 'flat' if op in FLAT else 'hnsw'
            ref = d['fresh'][f'{kind}_r{r}']
            for t in TS:
                h = H(rw['ev']['curve'], ref['ev']['curve'], t)
                if not same(h, rw['H_r'][t]):
                    fails.append(f'{op} r{r} H@{t} {h} != {rw["H_r"][t]}')
                hs[t].append(h)
        dr = float(np.nanmean(np.array(hs['0.9']) - 1))
        if 'D_R_0.9' in o and not same(dr, o['D_R_0.9']):
            fails.append(f'{op} D_R {dr} != {o["D_R_0.9"]}')
        last = rr[-1]
        kind = 'flat' if op in FLAT else 'hnsw'
        ref5 = d['fresh'][f'{kind}_r5']
        hn5 = d['fresh']['hnsw_r5']
        if beam is not None and op == 'lucene_rule' and last['lucene'].get('join_ef') != beam:
            fails.append(f'join_ef {last["lucene"].get("join_ef")} != {beam}')
        row = dict(H9=hs['0.9'][-1], H95=hs['0.95'][-1], D9=dr, H9_r=hs['0.9'],
                   cdcs=last['merge_dcs'] / hn5['build_dcs'], cwall=last['merge_wall_s'] / hn5['build_wall_s'],
                   wall=last['merge_wall_s'], thr=d['threads'], deg=last['out_degree_mean'],
                   refdeg=ref5['out_degree_mean'], mach=d['machine'],
                   join_ef=last.get('lucene', {}).get('join_ef'))
        if op in FLAT and 'matched' in last:
            mb = last['matched']['base']
            row['Hm9'] = mb['H_r']['0.9']
            row['m_short'] = mb['achieved_deg'] < mb['target_deg'] - 1e-6
            row['m_ach'], row['m_tgt'] = mb['achieved_deg'], mb['target_deg']
            row['unreach'] = last['reach']['unreachable_frac']
            row['ref_unreach'] = ref5['reach']['unreachable_frac']
        rows[op] = row
    return rows


def check_ext(f, d, M, E, fails):
    if d['hnsw']['M'] != M or d['hnsw']['ef_construction'] != E or d['args']['R'] != 5:
        fails.append('param echo')
    rr = d['rounds']
    if len(rr) != 5:
        fails.append(f'rounds={len(rr)}')
        return {}
    n = d['n']
    hs = {t: [] for t in TS}
    for rw in rr:
        r = rw['round']
        ref = d['fresh_refs'][str(r)]
        if abs(rw['size'] - n * (r + 1) / 6) > 3:
            fails.append(f'r{r} size {rw["size"]}')
        if rw['max_degree'] > 2 * M:
            fails.append(f'r{r} max_degree {rw["max_degree"]} > {2 * M}')
        for t in TS:
            if not same(rw['fresh_cost'][t], ref['cost'][t]):
                fails.append(f'r{r} fresh_cost@{t}')
            h = H(rw['curve'], ref['curve'], t)
            if not same(h, rw['H_r'][t]):
                fails.append(f'r{r} H@{t} {h} != {rw["H_r"][t]}')
            hs[t].append(h)
    dr = float(np.nanmean(np.array(hs['0.9']) - 1))
    last, ref5 = rr[-1], d['fresh_refs']['5']
    return {d['operator']: dict(H9=hs['0.9'][-1], H95=hs['0.95'][-1], D9=dr, H9_r=hs['0.9'],
                                cdcs=last['merge_dcs'] / ref5['build_dcs'],
                                cwall=last['merge_wall_s'] / ref5['build_wall_s'], wall=last['merge_wall_s'],
                                thr=last['threads'], deg=last['avg_degree'], refdeg=ref5['avg_degree'],
                                mach=d['machine'])}


def load(files):
    cells, beams, bad = {}, {}, 0
    for f in sorted(files):
        m = NAME.search(os.path.basename(f))
        if not m:
            continue
        d = json.load(open(f))
        fails = []
        if 'finished' not in d:
            print(f'SKIP (not finished) {os.path.basename(f)}')
            continue
        ds, M, E = m['ds'], int(m['M']), int(m['E'])
        if m['seed']:   # seeded sweep (SEED=S in sweep_*.sh): tabulated as its own dataset label <ds>_s<S>
            ds = f"{ds}_s{m['seed']}"
        if m['kind'] == 'del':
            rows = check_del(f, d, M, E, fails)
        elif m['B']:
            rows = check_del(f, d, M, E, fails, beam=int(m['B']))
        else:
            rows = check_ext(f, d, M, E, fails)
        print(f"{'FAIL' if fails else 'ok  '} {os.path.basename(f)} {'; '.join(fails[:5])}")
        if fails:
            bad += 1
            continue
        if m['B']:
            beams[(ds, M, E, int(m['B']))] = rows['lucene_rule']
        else:
            cells.setdefault((ds, M, E), {}).update(rows)
    print(f'files failing validation: {bad}')
    return cells, beams


OPS = ('insert', 'closure', 'hnsw_insert', 'lucene_rule', 'hm_merge', 'hm_es')


def f2(x, p=2):
    return '—' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{p}f}'


def tables(cells, beams):
    for ds in sorted({k[0] for k in cells}):
        print(f'\n### {ds}: H@0.9 (r5) / D_R@0.9 / H@0.95 (r5)\n')
        print('| M | ef_c | ' + ' | '.join(OPS) + ' |')
        print('|---|---|' + '---|' * len(OPS))
        for (d_, M, E) in sorted(k for k in cells if k[0] == ds):
            c = cells[(d_, M, E)]
            print(f'| {M} | {E} | ' + ' | '.join(
                f"{f2(c[o]['H9'])} / {c[o]['D9']:+.2f} / {f2(c[o]['H95'])}" if o in c else 'missing' for o in OPS) + ' |')
        print(f'\n### {ds}: flat ops degree-matched to the fresh flat degree (truncate if above, topup if below), H@0.9 r5; '
              f'* = topup could not reach the target degree\n')
        print('| M | ef_c | fresh flat deg | insert deg | insert H / matched | closure deg | closure H / matched | closure unreachable (ref) |')
        print('|---|---|---|---|---|---|---|---|')
        for (d_, M, E) in sorted(k for k in cells if k[0] == ds):
            c = cells[(d_, M, E)]
            if 'insert' not in c:
                continue
            i, cl = c['insert'], c['closure']
            print(f"| {M} | {E} | {i['refdeg']:.1f} | {i['deg']:.1f} | {f2(i['H9'])} / {f2(i['Hm9'])}{'*' if i['m_short'] else ''} "
                  f"| {cl['deg']:.1f} | {f2(cl['H9'])} / {f2(cl['Hm9'])}{'*' if cl['m_short'] else ''} "
                  f"| {cl['unreach']:.3f} ({cl['ref_unreach']:.3f}) |")
        print(f'\n### {ds}: round-5 merge cost ÷ hnswlib rebuild at the same M/ef_c (dcs / wall); '
              f'final degree vs fresh (HNSW: layer 0 avg; flag = gap > 10%)\n')
        print('| M | ef_c | ' + ' | '.join(OPS) + ' |')
        print('|---|---|' + '---|' * len(OPS))
        for (d_, M, E) in sorted(k for k in cells if k[0] == ds):
            c = cells[(d_, M, E)]
            out = []
            for o in OPS:
                if o not in c:
                    out.append('missing')
                    continue
                x = c[o]
                gap = x['deg'] / x['refdeg'] - 1
                out.append(f"{x['cdcs']:.2f} / {x['cwall']:.2f} · deg {x['deg']:.1f} vs {x['refdeg']:.1f}"
                           + (' ⚑' if abs(gap) > 0.10 and o not in FLAT else ''))
            print(f'| {M} | {E} | ' + ' | '.join(out) + ' |')
        thr = {o: {(c[o]['mach'], c[o]['thr']) for c in cells.values() if o in c} for o in OPS}
        print('\nmachines/threads: ' + '; '.join(f'{o} {sorted(v)}' for o, v in thr.items() if v))
    if beams:
        print('\n### lucene_rule join beam: D_R@0.9 (H@0.9 r5) per beam\n')
        bs = sorted({k[3] for k in beams})
        print('| ds | M | ef_c | default beam | ' + ' | '.join(f'b{b}' for b in bs) + ' | knee (D_R ≤ 0.05) |')
        print('|---|---|---|---|' + '---|' * len(bs) + '---|')
        for (ds, M, E) in sorted({k[:3] for k in beams}):
            row, knee = [], None
            for b in bs:
                x = beams.get((ds, M, E, b))
                row.append('—' if x is None else f"{x['D9']:+.3f} ({x['H9']:.2f})")
                if x is not None and knee is None and x['D9'] <= 0.05:
                    knee = b
            print(f'| {ds} | {M} | {E} | {min(E // 2, 3 * M)} | ' + ' | '.join(row) + f' | {knee or "none yet"} |')


if __name__ == '__main__':
    c, b = load([a for a in sys.argv[1:] if not a.startswith('--')])
    tables(c, b)
