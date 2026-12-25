"""Builder control: one unmerged segment built by a published merge code's own HNSW builder against a stock hnswlib
0.8.0 build (mergebench HnswIndex, seed 100) of the same vectors with the same M / ef_construction, both searched by the
harness as in lifecycle_ext.py (hierarchy from the graph's own entry point, same queries, the configured ef sweep plus
the adaptive extension up to --recall_ceiling / --ef_max). H = dcs (and µs) at matched recall, builder / stock.

Builders (the ones lifecycle_ext.py uses for its leaves):
  hm     HNSW-Merger `builds` (their hnswlib fork; leaves of hm_merge and hm_es), exported with hm_export
  fgim   FGIM's hnsw::HNSW (`fgim_chain rebuild` over the segment; leaves of fgim_mgraph and its own reference)
  rnsm   RNSM code's hnswlib HierarchicalNSW (`rnsm_merge build`; leaves of rnsm and rnsm_ngm)
The segment is leaf --leaf of the sequential history with --R merges (histories.build_history, --order, --order_seed),
i.e. the same rows the operators merge. It is handled as a dataset of its own (ids 0..size-1, exact GT over the segment).
For fgim the builder graph is also FGIM's own-family reference (lifecycle_ext.py builds that reference with the same
`fgim_chain rebuild`), so the comparison against its own family is 1 by construction; the JSON records this.

usage: python bench/third_party_merge/tools/leaf_control.py --builder hm --src sift1m --n 1000000 --R 5 \
         --data_root DATA --work WORKDIR --out leafctl_sift1m_hm.json [--bin PATH] [--hm_export PATH]
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
for p in (ROOT, os.path.join(ROOT, 'bench', 'python')):
    if p not in sys.path:
        sys.path.insert(0, p)
import mergebench as mb  # noqa: E402
from bench.driver import datasets, histories, metrics  # noqa: E402
from bench.driver import lifecycle_ext as le  # noqa: E402

COMMITS = {'hm': ('HNSW-Merger (Kimchuls/HNSWMerger) build_index.cpp `builds`', '88f6b7179f651cf5f284bd4e52249a4b1323b5af'),
           'fgim': ("FGIM (Mingle-2012/pg-fast-merging) hnsw::HNSW via fgim_chain rebuild", 'ac608609c77055c7cf258674a7cefac23ba464ff'),
           'rnsm': ('RNSM code (JingLiuchang/hnsw-merge) hnswlib HierarchicalNSW via rnsm_merge build',
                    '854e68eb8065b2fc70dbade3384030fcf5808476')}
DEFAULT_BIN = {'hm': f'{le.EXT}/hm/builds_faithful', 'fgim': f'{le.EXT}/fgim/fgim_chain', 'rnsm': f'{le.EXT}/rnsm/rnsm_merge'}


def nan_none(x):
    return None if x is None or x != x else x


def build_with(a, Xs, work):
    """Build the segment with the chosen builder; returns (path of a stock-layout .hnswlib with labels 0..size-1, meta)."""
    n, d = Xs.shape
    fv = os.path.join(work, 'segment.fvecs')
    mp = os.path.join(work, 'identity.i64')
    if not os.path.exists(fv):
        le.write_rows(fv, Xs, np.arange(n), 'fvecs')
    np.arange(n, dtype=np.int64).tofile(mp)
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), OMP_DYNAMIC='false')
    t0 = time.time()
    if a.builder == 'hm':
        idx = os.path.join(work, 'hm_leaf.hnsw')
        cfg = os.path.join(work, 'hm_build.cfg')
        open(cfg, 'w').write(f'dim = {d}\nmax_elements = {n}\nnb = {n}\nM = {a.M}\nef_construction = {a.efc}\n'
                             f'lrange = 0\nrrange = {n}\nbase_filepath = {fv}\nindex_path = {idx}\n')
        p1 = subprocess.run([a.bin, cfg], env=env, capture_output=True, text=True, check=True)
        p2 = subprocess.run([a.hm_export, idx, str(d), os.path.join(work, 'hm_leaf')], capture_output=True, text=True, check=True)
        out, log = os.path.join(work, 'hm_leaf.hnswlib'), p1.stdout[-2000:] + p2.stdout[-1000:]
    elif a.builder == 'fgim':
        pre = os.path.join(work, 'fgim_leaf')
        p1 = subprocess.run([a.bin, 'rebuild', str(a.M), str(a.efc), str(a.threads), pre, mp, fv], env=env,
                            capture_output=True, text=True, check=True)
        out, log = pre + '.hnswlib', p1.stdout[-2000:]
    else:
        out = os.path.join(work, 'rnsm_leaf.hnswlib')
        p1 = subprocess.run([a.bin, 'build', fv, '0', str(n), str(a.M), str(a.efc), str(a.threads), mp, out], env=env,
                            capture_output=True, text=True, check=True)
        log = p1.stdout[-2000:]
    return out, {'build_wall_s': time.time() - t0, 'log_tail': log}


def evaluate(a, g, Q, gt, efs):
    curve = metrics.eval_curve(g, Q, gt, a.k, efs, recall_ceiling=a.recall_ceiling, ef_max=a.ef_max)
    cost, cost_us = metrics.costs_at(curve)
    best = max(curve, key=lambda c: c[1])
    return {'curve': curve, 'cost': {t: nan_none(v) for t, v in cost.items()}, 'cost_us': {t: nan_none(v) for t, v in cost_us.items()},
            'recall_max': best[1], 'ef_at_recall_max': best[0], 'last_ef': curve[-1][0], 'recall_at_last_ef': curve[-1][1],
            'avg_degree': g.n_edges() / g.n_nodes() if g.n_nodes() else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--builder', required=True, choices=('hm', 'fgim', 'rnsm'))
    ap.add_argument('--src', default='sift1m')
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--R', type=int, default=5)
    ap.add_argument('--leaf', type=int, default=0)
    ap.add_argument('--nq', type=int, default=1000)
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--data_root', default='data')
    ap.add_argument('--order', default='random', choices=histories.ORDERS)
    ap.add_argument('--order_seed', type=int, default=histories.DEFAULT_ORDER_SEED)
    ap.add_argument('--M', type=int, default=16)
    ap.add_argument('--efc', type=int, default=100)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--efs', default='10,20,30,50,75,100,150,200,300,400')
    ap.add_argument('--recall_ceiling', type=float, default=0.995)
    ap.add_argument('--ef_max', type=int, default=3000)
    ap.add_argument('--bin', default=None, help='builder binary (default: $MVI_EXT_BUILD/{hm/builds_faithful, fgim/fgim_chain, rnsm/rnsm_merge})')
    ap.add_argument('--hm_export', default=f'{le.EXT}/hm/hm_export')
    ap.add_argument('--work', required=True, help='scratch directory for the segment file and the builder graph')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    a.bin = a.bin or DEFAULT_BIN[a.builder]
    a.time_curve = a.per_query = a.qps_threads = None
    os.makedirs(a.work, exist_ok=True)
    mb.set_num_threads(a.threads)
    X, Q, _, _ = le.load_data(a)
    Q = Q[:a.nq]
    hist = histories.build_history(len(X), a.order, 'sequential', X, n_merges=a.R, order_seed=a.order_seed, kmeans_seed=7)
    rows = np.asarray(hist['segments'][a.leaf], dtype=np.int64)
    Xs = np.ascontiguousarray(X[rows])
    del X
    n = len(rows)
    sp = mb.Space(Xs)
    gt = datasets.knn_blocked(Xs, Q, a.k)[0]
    efs = tuple(int(x) for x in a.efs.split(','))
    path, bmeta = build_with(a, Xs, a.work)
    tool, commit = COMMITS[a.builder]
    res = {'builder': {'tool': tool, 'commit': commit, 'binary': a.bin, **bmeta}, 'src': a.src, 'n': n, 'n_source': a.n, 'R': a.R,
           'leaf': a.leaf, 'order': a.order, 'order_seed': a.order_seed, 'hnsw': {'M': a.M, 'ef_construction': a.efc},
           'nq': len(Q), 'k': a.k, 'efs': list(efs), 'recall_ceiling': a.recall_ceiling, 'ef_max': a.ef_max, 'threads': a.threads,
           'search': 'harness hnswlib search through the hierarchy from the graph entry point (as lifecycle_ext.py)',
           'reference': 'stock_graph = mergebench HnswIndex (hnswlib 0.8.0), seed 100, add_items over the same vectors',
           'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    g = mb.HnswIndex.load(sp, path, 'hnswlib')
    res['builder_graph'] = evaluate(a, g, Q, gt, efs)
    del g
    t0 = time.time()
    g = mb.HnswIndex(sp, a.M, a.efc, n, 100, 'hnswlib', False)
    dcs = int(g.add_items(np.arange(n, dtype=np.int64), a.threads))
    res['stock_graph'] = {'build_dcs': dcs, 'build_wall_s': time.time() - t0, **evaluate(a, g, Q, gt, efs)}
    del g
    b, s = res['builder_graph'], res['stock_graph']
    res['H'] = {t: (b['cost'][t] / s['cost'][t] if b['cost'][t] is not None and s['cost'][t] is not None else None) for t in b['cost']}
    res['H_us'] = {t: (b['cost_us'][t] / s['cost_us'][t] if b['cost_us'][t] is not None and s['cost_us'][t] is not None else None)
                   for t in b['cost_us']}
    if a.builder == 'fgim':
        res['H_vs_own_family'] = {t: (1.0 if b['cost'][t] is not None else None) for t in b['cost']}
        res['own_family_note'] = ("FGIM's own-family reference in lifecycle_ext.py is `fgim_chain rebuild` over the live set, "
                                  'the same builder as builder_graph, so H against it is 1 by construction; H above is vs stock hnswlib')
    res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    json.dump(res, open(a.out, 'w'), indent=1)
    print(f'{a.builder} {a.src} leaf {a.leaf} n={n}: H={res["H"]} recall_max builder={b["recall_max"]:.4f}@ef{b["ef_at_recall_max"]} '
          f'stock={s["recall_max"]:.4f}@ef{s["ef_at_recall_max"]} avgdeg builder={b["avg_degree"]:.2f} stock={s["avg_degree"]:.2f} -> {a.out}',
          flush=True)


if __name__ == '__main__':
    main()
