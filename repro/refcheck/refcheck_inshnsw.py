"""Ins-hnsw against references of different insertion order (MS MARCO-style raw fp16 sources).

Reads a lifecycle.py result JSON of operator hnsw_insert (R sequential merges, its own fresh hnswlib reference built
over histories.ids_of, i.e. ascending ids) and rebuilds hnswlib references over the same live sets with the same
settings (mergebench HnswIndex M/ef_c of the run, seed 100, external storage as the run, add_items at --threads), in
two orders: sorted (ascending ids, as the driver) and shuffled (fixed-seed permutation, --shuffle_seed). Every build is
evaluated as lifecycle.py's 'own' policy (hierarchical search, the run's ef sweep with adaptive extension, exact GT over
the live set). Writes the release layout: every build, per round the mean / range per order, the sorted/shuffled cost
ratio, and H_r = Ins-hnsw cost / reference cost per round (driver's own reference; rebuilt sorted mean; shuffled mean)
with D_R = mean over rounds of (H_r - 1).

  python repro/refcheck/refcheck_inshnsw.py --run $OUT/x_hnsw_insert.json --base s00.f16bin --queries s00_q10k.fbin \\
      --gt gt.npy --threads 8 --raw $OUT/inshnsw_raw.json --out results/A/cpu/controls/refcheck_msmarco_inshnsw.json
"""
import argparse
import json
import os
import resource
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (ROOT, os.path.join(ROOT, 'bench', 'python')):
    if p not in sys.path:
        sys.path.insert(0, p)
import mergebench as mb  # noqa: E402
from bench.driver import datasets, histories, metrics  # noqa: E402

TARGETS = ('0.9', '0.95', '0.99')


def ok(v):
    return v is not None and v == v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, help='lifecycle.py hnsw_insert result JSON')
    ap.add_argument('--base', required=True)
    ap.add_argument('--queries', required=True)
    ap.add_argument('--gt', default=None, help='unused (GT is recomputed per live set); accepted for symmetry')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--shuffle_seed', type=int, default=12345)
    ap.add_argument('--sorted_reps', default='5:1', help='round:extra sorted builds, e.g. 5:1 (the driver built one)')
    ap.add_argument('--shuffled_reps', default='1:1,2:1,3:1,4:1,5:2')
    ap.add_argument('--rounds', default=None, help='only these rounds, e.g. 2,5 (default: every round with builds)')
    ap.add_argument('--check_medoid', action='store_true', help='recompute each built round\'s medoid and require it to equal the run JSON\'s')
    ap.add_argument('--raw', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    run = json.load(open(a.run))
    ra = run['args']
    n, R = run['n'], len(run['rounds'])
    efs = tuple(int(x) for x in ra.get('efs', '10,20,30,50,75,100,150,200,300,400').split(','))
    raw = json.load(open(a.raw)) if os.path.exists(a.raw) else {}
    X = datasets.read_bin_prefix(a.base, n, np.float16, keep_dtype=(ra.get('dtype') == 'float16'))
    Q = np.ascontiguousarray(datasets.read_bin_prefix(a.queries, run['nq'], np.float32)[:run['nq']], dtype=np.float32)
    hist = histories.build_history(n, ra['order'], ra['schedule'], X, n_merges=ra['R'],
                                   order_seed=ra.get('order_seed'), kmeans_seed=histories.derive_seed(7, ra.get('seed_all')))
    segs, events = hist['segments'], hist['events']
    sp = mb.Space(X)
    ext = bool(ra.get('hnsw_external'))
    M, efc = ra['hnsw_M'], ra['hnsw_efc']
    seed = histories.derive_seed(100, ra.get('seed_all'))
    reps = {'sorted': {int(k): int(v) for k, v in (x.split(':') for x in a.sorted_reps.split(',') if x)},
            'shuffled': {int(k): int(v) for k, v in (x.split(':') for x in a.shuffled_reps.split(',') if x)}}
    meta = {'run_operator': run.get('operator'), 'n': n, 'nq': len(Q), 'R': R, 'M': M, 'ef_construction': efc,
            'seed': seed, 'hnsw_external': ext, 'dtype': str(X.dtype), 'threads': a.threads,
            'shuffle_seed': a.shuffle_seed, 'efs': list(efs), 'recall_ceiling': ra.get('recall_ceiling', 0.995),
            'ef_max': ra.get('ef_max', 3000), 'policy': "own (hierarchical search, lifecycle.py)"}
    raw['_meta'] = meta
    only = {int(x) for x in a.rounds.split(',')} if a.rounds else None
    size_of = {x['round']: x['size'] for x in run['rounds']}
    med_of = {x['round']: x.get('medoid') for x in run['rounds']}
    for e in events:
        r = e['round']
        if only is not None and r not in only:
            continue
        srt = histories.ids_of(segs, e['output_leaves'])
        if len(srt) != size_of[r]:
            sys.exit(f'round {r}: live set has {len(srt)} ids, the run JSON says {size_of[r]}')
        if a.check_medoid and med_of.get(r) is not None and f'_medoid_r{r}' not in raw:
            from bench.driver.lifecycle import blocked_medoid
            m = blocked_medoid(X, srt)
            raw[f'_medoid_r{r}'] = {'recomputed': m, 'run_json': med_of[r], 'match': m == med_of[r]}
            print(f'round {r} medoid recomputed {m} run JSON {med_of[r]} match {m == med_of[r]}', flush=True)
            json.dump(raw, open(a.raw, 'w'), indent=1)
            if m != med_of[r]:
                sys.exit(f'round {r}: medoid mismatch, live set or data differ from the original run')
        order_ids = {'sorted': srt, 'shuffled': srt[np.random.default_rng(a.shuffle_seed).permutation(len(srt))]}
        G = None
        for order in ('sorted', 'shuffled'):
            for rep in range(1, reps[order].get(r, 0) + 1):
                key = f'r{r}_{order}_rep{rep}'
                if key in raw:
                    continue
                if G is None:
                    G = datasets.knn_blocked(X, Q, 10, ids=srt)[0]
                ids = order_ids[order]
                t0 = time.time()
                u0 = resource.getrusage(resource.RUSAGE_SELF)
                g = mb.HnswIndex(sp, M, efc, len(ids), seed, ra.get('hnsw_kernel', 'hnswlib'), ext)
                mb.set_num_threads(a.threads)
                bd = int(g.add_items(ids.astype(np.int32), a.threads))
                bw = time.time() - t0
                u1 = resource.getrusage(resource.RUSAGE_SELF)
                bc = (u1.ru_utime - u0.ru_utime) + (u1.ru_stime - u0.ru_stime)
                curve = metrics.eval_curve(g, Q, G, 10, efs, entries=None, repeats=1,
                                           recall_ceiling=meta['recall_ceiling'], ef_max=meta['ef_max'])
                cost, _ = metrics.costs_at(curve, metrics.TARGETS)
                best = max(curve, key=lambda x: x[1])
                raw[key] = {'round': r, 'n': len(ids), 'order': order, 'rep': rep, 'build_wall_s': bw, 'build_cpu_s': bc, 'build_dcs': bd, 'cost': cost,
                            'recall_max': best[1], 'ef_at_recall_max': best[0], 'avg_degree': g.n_edges() / len(ids),
                            'curve': curve}
                del g
                print(key, f'build {bw:.0f}s', {k: round(v, 1) for k, v in cost.items()}, 'recall_max', best[1], flush=True)
                json.dump(raw, open(a.raw, 'w'), indent=1)
    # release layout
    builds = [{'round': x['round'], 'n': x['n'], 'order': x['order'], 'rep': x['rep'],
               'shuffle_seed': a.shuffle_seed if x['order'] == 'shuffled' else None,
               'cost': {t: x['cost'].get(t) for t in TARGETS}, 'recall_max': x['recall_max'],
               'ef_at_recall_max': x['ef_at_recall_max'], 'build_dcs': x.get('build_dcs'), 'build_cpu_s': x.get('build_cpu_s'),
               'avg_degree': x.get('avg_degree'), 'source': 'rebuilt'}
              for k, x in raw.items() if not k.startswith('_')]
    for x in run['rounds']:   # the driver's own (sorted) reference, at the rounds it was built
        if 'fresh_cost' in x and x['fresh_cost']:
            builds.append({'round': x['round'], 'n': x['size'], 'order': 'sorted', 'rep': 0, 'shuffle_seed': None,
                           'cost': {t: x['fresh_cost'].get(t) for t in TARGETS}, 'recall_max': None,
                           'ef_at_recall_max': None, 'source': 'driver reference (lifecycle.py fresh hnswlib)'})
    builds.sort(key=lambda b: (b['round'], b['order'], b['rep']))
    ins = {x['round']: x['cost'] for x in run['rounds']}
    summary, H, D = {}, {'driver_sorted': {}, 'sorted_mean': {}, 'shuffled_mean': {}}, {}
    for r in sorted({b['round'] for b in builds}):
        cell = {}
        for t in TARGETS:
            per = {}
            for o in ('sorted', 'shuffled'):
                xs = [b['cost'][t] for b in builds if b['round'] == r and b['order'] == o and ok(b['cost'][t])]
                per[o] = {'mean': sum(xs) / len(xs), 'min': min(xs), 'max': max(xs), 'n_builds': len(xs)} if xs else None
            if per['sorted'] and per['shuffled']:
                per['sorted_over_shuffled'] = per['sorted']['mean'] / per['shuffled']['mean']
            cell[t] = per
        summary[f'round{r}'] = cell
        drv = next((b['cost'] for b in builds if b['round'] == r and b['rep'] == 0), None)
        for name, ref in (('driver_sorted', drv), ('sorted_mean', {t: (cell[t]['sorted'] or {}).get('mean') for t in TARGETS}),
                          ('shuffled_mean', {t: (cell[t]['shuffled'] or {}).get('mean') for t in TARGETS})):
            if ref and r in ins:
                H[name][str(r)] = {t: (ins[r][t] / ref[t] if ok(ins[r].get(t)) and ok(ref.get(t)) else None) for t in TARGETS}
    for name, hr in H.items():
        D[name] = {t: (lambda xs: {'D_R': sum(v - 1 for v in xs) / len(xs), 'rounds': len(xs)} if xs else None)(
            [hr[r][t] for r in sorted(hr) if ok(hr[r][t])]) for t in TARGETS}
    fb = run.get('fresh_build_dcs')   # last reference's build dcs (int) or per-round dict
    last = run['rounds'][-1]
    bds = {o: [b['build_dcs'] for b in builds if b['round'] == R and b['order'] == o and b.get('build_dcs')]
           for o in ('sorted', 'shuffled')}
    summary['merge_dcs_over_rebuild_dcs'] = {
        'ins_hnsw_cum_dcs': last.get('cum_dcs'),
        'driver_sorted': (last.get('cum_dcs') / (fb[str(R)] if isinstance(fb, dict) else fb))
        if (fb.get(str(R)) if isinstance(fb, dict) else fb) else None,
        **{f'{o}_mean': (last.get('cum_dcs') / (sum(v) / len(v)) if v and last.get('cum_dcs') else None) for o, v in bds.items()}}
    summary['ins_hnsw'] = {'cost': {str(r): ins[r] for r in sorted(ins)}, 'H_r': H, 'D_R': D,
                           'H_r_driver_json': {str(x['round']): x.get('H_r') for x in run['rounds'] if x.get('H_r')}}
    json.dump({'meta': meta, 'builds': builds, 'summary': summary}, open(a.out, 'w'), indent=1)
    print(json.dumps({'H_r': H, 'D_R': D}, indent=None)[:3000], flush=True)


if __name__ == '__main__':
    main()
