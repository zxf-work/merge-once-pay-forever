"""Release layout of the reference insertion-order check (raw output of refcheck_build.py).

Writes {"meta", "builds": [...], "summary": {...}}: every build (round, order, shuffle seed, repeat, cost at recall
0.9/0.95/0.99, recall_max, ef_at_recall_max and, for hnswlib builds, layer-0 recall at ef 100 from the centroid-nearest
vertex) and per (round, target) the mean and range of each order plus the ratios of the means against the shuffled order.
With --merged (an fgim_mgraph result JSON of the same history) the summary also holds H_r = merged cost / reference cost
per round and order, and D_R = mean over rounds of (H_r - 1), for each reference order (rounds with both costs only).

  python repro/refcheck/refcheck_export.py raw.json results/A/cpu/controls/refcheck_sift1m.json
  python repro/refcheck/refcheck_export.py raw_fgim.json results/A/cpu/controls/refcheck_fgim_gist1m.json \\
      --merged results/A/cpu/f2ext/f2ext_gist1m_sequential_R5_fgim_mgraph.json
"""
import argparse
import json
import math

TARGETS = ('0.9', '0.95', '0.99')
ORDER_NAME = {'arrival': 'leafblocked'}   # earlier raw files call the leaf-blocked order 'arrival'


def ok(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('raw')
    ap.add_argument('out')
    ap.add_argument('--merged', default=None)
    ap.add_argument('--meta', default=None, help='JSON object merged into meta (for raw files written without _meta)')
    a = ap.parse_args()
    raw = json.load(open(a.raw))
    meta = {**raw.get('_meta', {}), **(json.loads(a.meta) if a.meta else {})}
    seed = meta.get('shuffle_seed', 12345)
    builds = []
    for k, v in raw.items():
        if k.startswith('_'):
            continue
        order = ORDER_NAME.get(v['order'], v['order'])
        b = {'round': v['round'], 'n': v['n'], 'order': order, 'shuffle_seed': seed if order == 'shuffled' else None,
             'rep': v.get('rep'), 'cost': {t: v['cost'].get(t) for t in TARGETS}, 'recall_max': v['recall_max'],
             'ef_at_recall_max': v.get('ef_at_recall_max')}
        if 'l0_medoid_recall_ef100' in v:
            b['l0_medoid_recall_ef100'] = v['l0_medoid_recall_ef100']
        if 'build_wall_s' in v:
            b['build_wall_s'] = v['build_wall_s']
        builds.append(b)
    builds.sort(key=lambda b: (b['round'], b['order'], b['rep'] or 0))
    summary = {}
    for r in sorted({b['round'] for b in builds}):
        cell = {}
        for t in TARGETS:
            per = {}
            for o in sorted({b['order'] for b in builds if b['round'] == r}):
                xs = [b['cost'][t] for b in builds if b['round'] == r and b['order'] == o and ok(b['cost'][t])]
                per[o] = {'mean': sum(xs) / len(xs), 'min': min(xs), 'max': max(xs), 'n_builds': len(xs)} if xs else None
            if per.get('shuffled'):
                per['ratio_to_shuffled'] = {o: per[o]['mean'] / per['shuffled']['mean'] for o in per
                                            if o not in ('shuffled', 'ratio_to_shuffled') and per[o]}
            cell[t] = per
        rm = {o: [b['recall_max'] for b in builds if b['round'] == r and b['order'] == o]
              for o in sorted({b['order'] for b in builds if b['round'] == r})}
        cell['recall_max'] = rm
        l0 = {o: [b['l0_medoid_recall_ef100'] for b in builds if b['round'] == r and b['order'] == o
                  and 'l0_medoid_recall_ef100' in b] for o in rm}
        if any(l0.values()):
            cell['l0_medoid_recall_ef100'] = l0
        summary[f'round{r}'] = cell
    if a.merged:
        m = json.load(open(a.merged))
        mc = {x['round']: x['cost'] for x in m['rounds']}
        hr, dr = {}, {}
        for o in sorted({b['order'] for b in builds}):
            ref = {b['round']: b['cost'] for b in builds if b['order'] == o}
            hr[o] = {str(r): {t: (mc[r][t] / ref[r][t] if r in mc and ok(mc[r].get(t)) and ok(ref[r].get(t)) else None)
                              for t in TARGETS} for r in sorted(ref)}
            dr[o] = {}
            for t in TARGETS:
                xs = [hr[o][str(r)][t] for r in sorted(ref) if ok(hr[o][str(r)][t])]
                dr[o][t] = {'D_R': sum(x - 1 for x in xs) / len(xs) if xs else None, 'rounds': len(xs)}
        summary['merged'] = {'operator': m.get('operator'), 'src': m.get('src'), 'n': m.get('n'),
                             'merged_cost': {str(r): mc[r] for r in sorted(mc)}, 'H_r': hr, 'D_R': dr,
                             'D_R_published_own_reference': (m.get('D_R') or {}).get('D_r')}
    json.dump({'meta': meta, 'builds': builds, 'summary': summary}, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
