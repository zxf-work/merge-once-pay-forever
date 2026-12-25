"""Validate an RNSM BigANN-100M run JSON against its per-query npz files and the pooled dataset-order references.
Usage: python val100.py RUN_JSON PQ_DIR POOLS_JSON OUT_JSON"""
import json, sys, os, math, glob
import numpy as np

run, pqd, poolf, outf = sys.argv[1:5]
d = json.load(open(run)); P = json.load(open(poolf))
T = ('0.9', '0.95', '0.99')


def interp(curve, target):  # identical to metrics.interp_cost_at_recall (cost index 2)
    pts = sorted(curve, key=lambda t: t[2])
    if pts and pts[0][1] >= target: return pts[0][2]
    for p0, p1 in zip(pts, pts[1:]):
        if p0[1] < target <= p1[1]: return p0[2] + (p1[2] - p0[2]) * (target - p0[1]) / (p1[1] - p0[1])
    if pts and pts[-1][1] >= target: return pts[-1][2]
    return float('nan')


def pq_cost(path):
    z = np.load(path, allow_pickle=True); k = int(z['k']); pol = [str(p) for p in z['policies']]
    assert len(pol) == 1, pol
    p = pol[0]; ef = z[f'{p}_ef']; dcs = z[f'{p}_dcs']; hits = z[f'{p}_hits']
    curve = [(int(e), float(hits[i].sum()) / (k * hits.shape[1]), float(dcs[i].mean())) for i, e in enumerate(ef)]
    return {t: interp(curve, float(t)) for t in T}, int(hits.shape[1]), curve


def close(a, b, tol=1e-6):
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol * max(1.0, abs(b))


op = d['operator']; R = d['n_merges']; rs = d['rounds']
stem = os.path.basename(run).replace(f'_{op}.json', '')
pre = f'{pqd}/{stem}_s{d["order_seed"]}' if d.get('order_seed') is not None else f'{pqd}/{stem}'
out = {'file': os.path.basename(run), 'operator': op, 'rounds': [], 'checks': {}}
ok_all = True
assert [r['round'] for r in rs] == list(range(1, R + 1)), 'round list'
ref = d['fresh_refs'][str(R)]
# reference traces: the file the run recorded (old runs: ..._ref_r5_..., newer: ..._ref-<ops>_r5_...)
last = rs[-1]
refc, nq, _ = pq_cost(os.path.join(pqd, os.path.basename(last['fresh_per_query_npz'])))
reff, _, _ = pq_cost(os.path.join(pqd, os.path.basename(last['fresh_per_query_npz_flat'])))
ok_ref = all(close(refc[t], ref['cost'][t]) and close(reff[t], ref['flat']['cost'][t]) for t in T)
out['checks']['ref_r5_pq_matches_json'] = ok_ref; out['checks']['nq'] = nq
if ok_ref:
    out['checks']['ref_source'] = 'per-query traces'
else:
    # the traces on disk belong to another run's reference (see README); fall back to the curve kept in the JSON
    refc = {t: ref['cost'][t] for t in T}; reff = {t: ref['flat']['cost'][t] for t in T}
    out['checks']['ref_source'] = 'JSON (reference traces on disk are from another run)'
pool = P['all']['summary']; m2 = P['m2']['summary']
for r in rs:
    rr = r['round']
    c, _, _ = pq_cost(f'{pre}_{op}_r{rr}_merged.npz'); cf, _, _ = pq_cost(f'{pre}_{op}_r{rr}_merged_flat.npz')
    okc = all(close(c[t], r['cost'][t]) and close(cf[t], r['flat']['cost'][t]) for t in T)
    ok_all &= okc
    row = {'round': rr, 'size': r['size'], 'pq_matches_json': okc, 'avg_degree': r['avg_degree'],
           'merge_dcs': r['merge_dcs'], 'merge_wall_s': r['merge_wall_s'], 'merge_cpu_s': r['merge_cpu_s'],
           'peak_rss_mb': r.get('peak_rss_mb'), 'cost': c, 'cost_flat': cf,
           'entry_factor': {t: cf[t] / c[t] for t in T}}   # same merged graph: from the centroid vertex / from its own entry
    if rr == R:
        row['H_own'] = {t: c[t] / refc[t] for t in T}; row['H_flat_own'] = {t: cf[t] / reff[t] for t in T}
        okh = all(close(row['H_own'][t], r['H_r'][t]) and close(row['H_flat_own'][t], r['H_r_flat'][t]) for t in T)
        ok_all &= okh; row['H_matches_json'] = okh
        row['ref_entry_factor'] = {t: refc[t] / reff[t] for t in T}
    if rr == R:
        row['H_pool'] = {t: {'mean': c[t] / pool[t]['mean'], 'lo': c[t] / pool[t]['max'], 'hi': c[t] / pool[t]['min'],
                             'n': pool[t]['n']} for t in ('0.9', '0.95')}
    if rr == 2:
        row['H_pool'] = {t: {'mean': c[t] / m2[t]['mean'], 'lo': c[t] / m2[t]['max'], 'hi': c[t] / m2[t]['min'],
                             'n': m2[t]['n']} for t in ('0.9', '0.95')}
    out['rounds'].append(row)
cum_dcs = rs[-1]['cum_dcs']; cum_cpu = rs[-1]['cum_cpu_s']
out['summary'] = {
    'ref_r5': {'cost': refc, 'cost_flat': reff, 'build_dcs': ref['build_dcs'], 'build_wall_s': ref['build_wall_s'],
               'build_cpu_s': ref.get('build_cpu_s'), 'avg_degree': ref['avg_degree'],
               'vs_pool_mean': {t: refc[t] / pool[t]['mean'] for t in ('0.9', '0.95')}},
    'pool_all_vectors': pool, 'pool_merge2': m2,
    'cum_merge_dcs_over_ref_build_dcs': cum_dcs / ref['build_dcs'],
    'cum_merge_cpu_over_ref_build_cpu': (cum_cpu / ref['build_cpu_s']) if ref.get('build_cpu_s') else None,
    'per_merge_dcs_over_ref_build_dcs': [r['merge_dcs'] / ref['build_dcs'] for r in rs],
    'D_R_json': d['D_R'], 'D_R_flat_json': d.get('D_R_flat'),
    'pivot_share': [r['tool_meta']['n_pivots'] / max(1, r['tool_meta']['n_pivots'] + r['tool_meta']['n_followers'])
                    for r in rs if 'n_pivots' in r.get('tool_meta', {})],
    'leaf_builds': {k: {kk: v.get(kk) for kk in ('size', 'build_wall_s', 'build_cpu_s', 'build_dcs')}
                    for k, v in d['segment_builds'].items() if k.isdigit()},
    'wall_s': d['wall_s'],
}
out['checks']['all_ok'] = bool(ok_all)
json.dump(out, open(outf, 'w'), indent=1, default=float)
print(json.dumps(out['checks']))
for row in out['rounds']:
    print(row['round'], row['size'], 'deg %.2f' % row['avg_degree'], 'mdcs %.3g' % row['merge_dcs'],
          'cost@0.9 %.1f flat %.1f a=%.3f' % (row['cost']['0.9'], row['cost_flat']['0.9'], row['entry_factor']['0.9']),
          'Hown', {t: round(v, 3) for t, v in row.get('H_own', {}).items()},
          'Hflat', {t: round(v, 3) for t, v in row.get('H_flat_own', {}).items()},
          'Hpool', {t: '%.3f [%.3f,%.3f] n=%d' % (v['mean'], v['lo'], v['hi'], v['n']) for t, v in row.get('H_pool', {}).items()})
s = out['summary']
print('ref r5 cost', {t: round(v, 1) for t, v in s['ref_r5']['cost'].items()}, 'deg', s['ref_r5']['avg_degree'],
      'vs pool', {t: round(v, 3) for t, v in s['ref_r5']['vs_pool_mean'].items()})
print('cum merge dcs / rebuild %.3f  cpu %.3f' % (s['cum_merge_dcs_over_ref_build_dcs'], s['cum_merge_cpu_over_ref_build_cpu'] or -1))
print('per-merge', [round(x, 3) for x in s['per_merge_dcs_over_ref_build_dcs']], 'pivots', [round(x, 3) for x in s['pivot_share']])
print('D_R', s['D_R_json'], 'D_R_flat', s['D_R_flat_json'])
