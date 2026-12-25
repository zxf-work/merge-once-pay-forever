"""Final-round H of merged graphs against fresh rebuilds with as many layer-0 edges, or as much build work.

H (the paper's measure) divides a merged graph's search cost at matched recall by that of a fresh rebuild of the same
live set with the run's own settings (hnswlib M16; ef_construction 100 for lifecycle.py / lifecycle_ext.py runs, the
run's --hnsw_efc for lifecycle_del.py runs). A merged graph that keeps more layer-0 edges than that rebuild can look
cheaper only because it is denser, and one that keeps fewer can look dearer. This script adds two secondary views of
the final checkpoint (the full live set):

  H_deg  merged cost / cost of a fresh M16 rebuild interpolated, linearly in layer-0 mean out-degree, to the merged
         graph's degree. The denser rebuilds are rebuilds with a larger ef_construction: an equal-edge (equal memory)
         comparison whose rebuild costs more to build.
  H_dcs  merged cost / cost of a fresh M16 rebuild interpolated, linearly in log build distance computations, to the
         merge's cumulative distance computations over the whole history (merge work against rebuild work).

Reference points are fresh hnswlib M16 rebuilds of the same final live set at several ef_construction values, kept in
two families by insertion order, because order changes search cost at equal degree:
  sorted    ascending ids, as lifecycle.py / lifecycle_ext.py build their references
            (results/A/cpu/sweep/<ds>_M16_e<efc>_ext_hm_merge.json fresh_refs; refcheck_build.py --orders sorted)
  shuffled  a permutation of the live set, as lifecycle_del.py builds its references
            (results/A/{gpu,cluster}/sweep/<ds>_M16_e<efc>_del.json fresh hnsw_r<R>; refcheck_build.py --orders shuffled)
A run is matched only within its own family. Values outside a family's points are not extrapolated; the row then
says below_range / above_range in deg_status / dcs_status and H_deg / H_dcs is NaN.

FlatGraph-family operators (Closure, Ins-flat) are compared with a FlatGraph reference; no FlatGraph degree sweep
exists, so for them only the merged and reference degrees (and their ratio) are reported.

  python repro/refcheck/matched_ref.py gist1m --cpu results/A/cpu --gpu results/A/gpu --rnsm results/A/cpu/rnsm \\
      --extra_refs refcheck/gist1m_efc_sweep.json refcheck/gist1m_efc_sweep_shuffled.json \\
      --out results/A/cpu/controls/matched_ref_gist1m.json
"""
import argparse
import glob
import json
import math
import os
import re

T = ('0.9', '0.95')
LABEL = {'rnsm': 'RNSM-RGTM', 'rnsm_ngm': 'RNSM-CM', 'hm_merge': 'HM', 'hm_es': 'HM-port', 'hnsw_insert': 'Ins-hnsw',
         'hnsw_separate': 'unmerged', 'closure': 'Closure', 'insert': 'Ins-flat', 'lucene_rule': 'JoinPath'}
FLAT_OPS = ('closure', 'insert')
LEGEND = {'in_range': 'interpolated between two rebuild points of the run\'s order family',
          'below_range': 'value below the family\'s lowest rebuild point; not extrapolated (NaN)',
          'above_range': 'value above the family\'s highest rebuild point; not extrapolated (NaN)',
          'no_points': 'no rebuild points in the run\'s order family',
          'not_applicable': 'no merge work (unmerged) or FlatGraph operator (no degree sweep)'}


def nan():
    return float('nan')


def load_refs(a):
    refs = []
    for f in sorted(glob.glob(os.path.join(a.cpu, 'sweep', f'{a.ds}_M16_e*_ext_hm_merge.json'))):
        d = json.load(open(f))
        r = d['rounds'][-1]
        fr = d['fresh_refs'][str(r['round'])]
        refs.append({'family': 'sorted', 'source': os.path.relpath(f, os.path.dirname(a.cpu)), 'efc': d['hnsw']['ef_construction'],
                     'n': r['size'], 'deg': fr['avg_degree'], 'build_dcs': fr['build_dcs'],
                     'cost': {t: fr['cost'][t] for t in T}})
    for base in [x for x in (a.gpu, a.cluster) if x]:
        for f in sorted(glob.glob(os.path.join(base, 'sweep', f'{a.ds}_M16_e*_del.json'))):
            d = json.load(open(f))
            k = f"hnsw_r{d['R_merges']}"
            fr = d['fresh'][k]
            refs.append({'family': 'shuffled', 'source': os.path.relpath(f, os.path.dirname(a.cpu)), 'efc': d['args']['hnsw_efc'],
                         'n': d['n_ext'], 'deg': fr['out_degree_mean'], 'build_dcs': fr['build_dcs'],
                         'cost': {t: fr['ev']['cost'][t] for t in T}})
    for f in a.extra_refs or []:
        if not os.path.exists(f):
            print('missing extra refs (skipped):', f)
            continue
        d = json.load(open(f))
        for k, v in d.items():
            if k.startswith('_') or v.get('n') != a.n or v.get('order') not in ('sorted', 'shuffled'):
                continue
            refs.append({'family': v['order'], 'source': f'{os.path.basename(f)}:{k}', 'efc': v.get('ef_construction', 100),
                         'n': v['n'], 'deg': v['avg_degree'], 'build_dcs': v.get('build_dcs', nan()),
                         'cost': {t: v['cost'][t] for t in T}})
    return sorted(refs, key=lambda x: (x['family'], x['efc'], x['source']))


def interp(refs, family, key, val, t, logx=False):
    """Reference cost at val, linear in key (or log key) between bracketing points of one family; points with the same
    ef_construction (repeat builds from different files) are averaged."""
    by = {}
    for x in refs:
        if x['family'] == family and x[key] == x[key] and x['cost'][t] == x['cost'][t]:
            by.setdefault(x['efc'], []).append((x[key], x['cost'][t]))
    pts = sorted((sum(p[0] for p in v) / len(v), sum(p[1] for p in v) / len(v)) for v in by.values())
    if val != val:
        return nan(), 'not_applicable'
    if not pts:
        return nan(), 'no_points'
    if val < pts[0][0]:
        return nan(), 'below_range'
    if val > pts[-1][0]:
        return nan(), 'above_range'
    f = math.log if logx else (lambda z: z)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= val <= x1:
            w = (f(val) - f(x0)) / (f(x1) - f(x0)) if x1 != x0 else 0.0
            return y0 + w * (y1 - y0), 'in_range'
    return pts[-1][1], 'in_range'


def deg_of(x, n=None):
    if x is None:
        return nan()
    for k in ('avg_degree', 'out_degree_mean'):
        if x.get(k) is not None:
            return x[k]
    if x.get('edges') is not None:
        return x['edges'] / (x.get('size') or n)
    return nan()


def rows_from(f):
    """One row per (file, operator) at the final checkpoint, in a common layout."""
    d = json.load(open(f))
    out = []
    if 'operators' in d and isinstance(d['operators'], dict):            # lifecycle_del.py
        R = d['R_merges']
        for op, od in d['operators'].items():
            r = od['rounds'][-1]
            kind = 'flat' if op in FLAT_OPS else 'hnsw'
            fr = d['fresh'].get(f'{kind}_r{R}')
            out.append({'op': op, 'R': R, 'seed': d.get('args', {}).get('seed_rng'), 'n': r.get('live'),
                        'deg': deg_of(r), 'ref_deg': deg_of(fr), 'ref_kind': kind, 'family': 'shuffled',
                        'ref_efc': d['args'].get('hnsw_efc') if kind == 'hnsw' else None,
                        'mdcs': float(sum(x.get('merge_dcs') or 0 for x in od['rounds'])),
                        'cost': {t: r['ev']['cost'][t] for t in T}, 'H_own': {t: r['H_r'][t] for t in T},
                        'finished': bool(d.get('finished'))})
        return out
    r = d['rounds'][-1]                                                  # lifecycle.py / lifecycle_ext.py
    op = d['operator']
    fr = (d.get('fresh_refs') or {}).get(str(r['round']))
    dcs = [x.get('merge_dcs') for x in d['rounds']]
    flat = op in FLAT_OPS
    out.append({'op': op, 'R': d.get('n_merges'), 'seed': d.get('order_seed'), 'n': r['size'], 'deg': deg_of(r, r['size']),
                'ref_deg': deg_of(fr, r['size']), 'ref_kind': 'flat' if flat else 'hnsw', 'family': 'sorted',
                'ref_efc': None if flat else (d.get('hnsw') or {}).get('ef_construction'),
                'mdcs': float(sum(x for x in dcs if x)) if op != 'hnsw_separate' and any(dcs) else nan(),
                'cost': {t: r['cost'][t] for t in T}, 'H_own': {t: (r.get('H_r') or {}).get(t, nan()) for t in T},
                'finished': bool(d.get('finished', True))})
    return out


def runs_for(a):
    ds = a.ds
    std = re.compile(rf'f2ext_{ds}_sequential_R\d+(_s\d+)?_(rnsm|rnsm_ngm|hm_merge|hm_es|hnsw_insert)\.json$')
    cand = glob.glob(os.path.join(a.cpu, 'f2ext', f'f2ext_{ds}_*.json'))
    if a.rnsm:
        cand += glob.glob(os.path.join(a.rnsm, f'f2ext_{ds}_*.json'))
    fs = sorted(f for f in cand if std.match(os.path.basename(f)))       # default M16/efc100 settings only
    fs += sorted(glob.glob(os.path.join(a.cpu, 'e4', f'e4g_{ds}_R*_s1?_hnsw_separate.json')))
    for g in a.lifecycle or []:
        fs += sorted(glob.glob(g))
    return fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ds')
    ap.add_argument('--n', type=int, default=1000000)
    ap.add_argument('--cpu', required=True, help='results/A/cpu')
    ap.add_argument('--gpu', default=None, help='results/A/gpu (shuffled-order reference points)')
    ap.add_argument('--cluster', default=None, help='results/A/cluster (further shuffled-order reference points)')
    ap.add_argument('--rnsm', default=None, help='directory of the RNSM run JSONs')
    ap.add_argument('--extra_refs', nargs='*', default=None, help='refcheck_build.py outputs with extra M16 builds')
    ap.add_argument('--lifecycle', nargs='*', default=None, help='globs of further run JSONs (lifecycle.py, lifecycle_del.py)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    refs = load_refs(a)
    print(f'{a.ds}: reference rebuilds (M16, final live set)')
    for x in refs:
        print(f"  {x['family']:8s} efc {x['efc']:5d} deg {x['deg']:6.2f} build_dcs {x['build_dcs']:.3g} "
              f"cost@.9 {x['cost']['0.9']:8.1f} @.95 {x['cost']['0.95']:8.1f}  {x['source']}")
    rows = []
    for f in runs_for(a):
        for row in rows_from(f):
            if row['n'] != a.n:
                print('skip (final checkpoint not the full live set):', os.path.basename(f), row['op'], row['n'])
                continue
            row.update({'file': os.path.basename(f), 'label': LABEL.get(row['op'], row['op']),
                        'deg_ratio': row['deg'] / row['ref_deg'] if row['ref_deg'] == row['ref_deg'] else nan(),
                        'H_deg': {}, 'H_dcs': {}, 'deg_status': {}, 'dcs_status': {}})
            for t in T:
                if row['op'] in FLAT_OPS:
                    row['H_deg'][t] = row['H_dcs'][t] = nan()
                    row['deg_status'][t] = row['dcs_status'][t] = 'not_applicable'
                    continue
                cd, sd = interp(refs, row['family'], 'deg', row['deg'], t)
                cb, sb = interp(refs, row['family'], 'build_dcs', row['mdcs'], t, logx=True)
                row['H_deg'][t] = row['cost'][t] / cd if cd == cd else nan()
                row['H_dcs'][t] = row['cost'][t] / cb if cb == cb else nan()
                row['deg_status'][t], row['dcs_status'][t] = sd, sb
            rows.append(row)
    print(f"\n{'file':46s} {'op':10s} {'fam':8s} {'R':>3s} {'deg':>6s} {'ratio':>5s} {'mdcs':>8s} | H_own .9/.95 | "
          f"H_deg .9/.95 | H_dcs .9/.95 | status deg/dcs @.9")
    for x in rows:
        h = lambda k: f"{x[k]['0.9']:.3f} {x[k]['0.95']:.3f}"
        print(f"{x['file'][:46]:46s} {x['label']:10s} {x['family']:8s} {x['R']!s:>3s} {x['deg']:6.2f} {x['deg_ratio']:5.2f} "
              f"{x['mdcs']:8.3g} | {h('H_own')} | {h('H_deg')} | {h('H_dcs')} | {x['deg_status']['0.9']}/{x['dcs_status']['0.9']}"
              f"{'' if x['finished'] else '  [unfinished]'}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({'dataset': a.ds, 'n': a.n, 'targets': list(T),
               'method': 'H_deg: reference cost linear in layer-0 mean out-degree; H_dcs: linear in log build distance '
                         'computations; bracketing M16 rebuild points of the run\'s insertion-order family only, no '
                         'extrapolation; one build per point',
               'status_legend': LEGEND, 'references': refs, 'rows': rows}, open(a.out, 'w'), indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
