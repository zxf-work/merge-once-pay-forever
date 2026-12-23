"""Calibration: cost per distance computation of the hnswlib wrapper vs plain hnswlib vs FlatGraph.

One measurement per process (so MB_HNSW_NOCOUNT is read cleanly at index construction):
  --what hnsw      HnswIndex add_items, 1 thread (--kernel hnswlib|mb; env MB_HNSW_NOCOUNT=1 disables counting)
  --what pip       plain hnswlib.Index from the pip package (same M / ef_construction / seed, 1 thread)
  --what flat      FlatGraph.build (R=32, alpha=1.2, ef_c=100, seed 0)
Every run also times a search sweep at ef=100 (nq queries, k=10) and appends a JSON line to --log.
Usage: python bench/tests/calib_hnsw.py --what hnsw --kernel mb --n 100000 --src sift1m --data_root $DATA_ROOT
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'bench', 'python'))

from bench.driver import datasets, metrics  # noqa: E402
from bench.driver.version import harness_version, machine_name  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--what', required=True, choices=['hnsw', 'pip', 'flat'])
    ap.add_argument('--kernel', default='hnswlib')
    ap.add_argument('--n', type=int, default=100000)
    ap.add_argument('--nq', type=int, default=500)
    ap.add_argument('--src', default='sift1m')
    ap.add_argument('--data_root', default='data')
    ap.add_argument('--M', type=int, default=16)
    ap.add_argument('--efc', type=int, default=100)
    ap.add_argument('--ef', type=int, default=100)
    ap.add_argument('--seed', type=int, default=100)
    ap.add_argument('--log', default=None)
    a = ap.parse_args(argv)
    import mergebench as mb
    X, Q, gt, _ = datasets.load(a.src, a.n, a.nq, data_root=a.data_root)
    Q = np.ascontiguousarray(Q[:a.nq])
    gt = gt[:len(Q)]
    ids = np.arange(a.n)
    rec = {'what': a.what, 'kernel': a.kernel if a.what == 'hnsw' else None, 'n': a.n, 'nq': len(Q),
           'nocount': os.environ.get('MB_HNSW_NOCOUNT', '0') == '1', 'machine': machine_name(),
           'harness': harness_version(), 'openmp': bool(mb.has_openmp), 'M': a.M, 'efc': a.efc, 'ef': a.ef}
    mb.set_num_threads(1)
    sp = mb.Space(X)
    if a.what == 'hnsw':
        h = mb.HnswIndex(sp, a.M, a.efc, a.n, a.seed, a.kernel)
        t0 = time.perf_counter()
        d = int(h.add_items(ids, 1))
        rec['build_s'] = time.perf_counter() - t0
        rec['build_dcs'] = d
        rec['edges'] = h.n_edges()
        t0 = time.perf_counter()
        r, _, dcs, ns = h.search_batch(Q, a.ef, 10)
        rec['search_s'] = time.perf_counter() - t0
        rec['search_dcs_per_q'] = float(dcs.mean())
        rec['search_us_per_q'] = float(ns.mean() / 1e3)
        rec['recall'] = metrics.recall_at_k(r, gt, 10)
        rec['first_result'] = r[0].tolist()
    elif a.what == 'pip':
        import hnswlib
        rec['pip_version'] = getattr(hnswlib, '__version__', '?')
        h = hnswlib.Index(space='l2', dim=X.shape[1])
        h.init_index(max_elements=a.n, ef_construction=a.efc, M=a.M, random_seed=a.seed)
        h.set_num_threads(1)
        t0 = time.perf_counter()
        h.add_items(X, ids, num_threads=1)
        rec['build_s'] = time.perf_counter() - t0
        rec['build_dcs'] = None   # not instrumented: use the HnswIndex count (same algorithm, seed and order)
        h.set_ef(a.ef)
        t0 = time.perf_counter()
        r, _ = h.knn_query(Q, k=10, num_threads=1)
        rec['search_s'] = time.perf_counter() - t0
        rec['search_us_per_q'] = rec['search_s'] / len(Q) * 1e6
        rec['recall'] = metrics.recall_at_k(r.astype(np.int64), gt, 10)
        rec['first_result'] = r[0].astype(int).tolist()
    else:
        c0 = sp.dcs()
        t0 = time.perf_counter()
        g = mb.FlatGraph.build(sp, ids, 32, 1.2, a.efc, 0)
        rec['build_s'] = time.perf_counter() - t0
        rec['build_dcs'] = int(sp.dcs() - c0)
        rec['edges'] = g.n_edges()
        t0 = time.perf_counter()
        r, _, dcs, ns = g.search_batch(Q, a.ef, 10)
        rec['search_s'] = time.perf_counter() - t0
        rec['search_dcs_per_q'] = float(dcs.mean())
        rec['search_us_per_q'] = float(ns.mean() / 1e3)
        rec['recall'] = metrics.recall_at_k(r, gt, 10)
    if rec.get('build_dcs'):
        rec['build_ns_per_dcs'] = rec['build_s'] * 1e9 / rec['build_dcs']
    if rec.get('search_dcs_per_q'):
        rec['search_ns_per_dcs'] = rec['search_us_per_q'] * 1e3 / rec['search_dcs_per_q']
    print(json.dumps(rec), flush=True)
    if a.log:
        with open(a.log, 'a') as f:
            f.write(json.dumps(rec) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
