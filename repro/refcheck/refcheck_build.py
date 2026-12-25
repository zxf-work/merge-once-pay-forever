"""Reference insertion-order check: how much a fresh reference's hierarchical search cost depends on the order in which
the live ids are inserted.

The live sets are those of the R=5 sequential history (order random, order seed 11; histories.build_history), as used
by lifecycle_ext.py. Orders:
  sorted       ascending ids (histories.ids_of; the order of lifecycle.py / lifecycle_ext.py hnswlib references)
  shuffled     a fixed-seed permutation of the live set (--shuffle_seed)
  leafblocked  the leaves concatenated in arrival order, each leaf sorted (histories.make_segments; X_perm order)
Modes:
  hnsw  mergebench HnswIndex (hnswlib 0.8.0) M16 efc100 seed 100, add_items at --threads (as get_ref('hnsw')),
        rounds --rounds, --reps build repeats per cell (with threads > 1 every build differs)
  fgim  FGIM's own builder (fgim_chain rebuild, as lifecycle_ext.py builds ref 'fgim'), one build per round and order
Every build is evaluated like lifecycle_ext.evaluate(): searchKnn through the hierarchy, nq queries, k=10, the default
ef sweep with adaptive extension to recall 0.995 / ef 3000, exact GT over the live set. Mode hnsw also records layer-0
recall at ef 100 from the centroid-nearest vertex. Output: one raw JSON (keys r<round>_<order>[_rep<k>]), resumable.
Sources: sift1m, gist1m (datasets.py), msmarco_s00 (first --n rows of shard s00.f16bin, queries s00_q10k.fbin).

  python repro/refcheck/refcheck_build.py hnsw --src sift1m --orders sorted,shuffled,leafblocked --reps 4 \\
      --data_root $DATA_ROOT --out $OUT/a1_sift1m.json
  python repro/refcheck/refcheck_build.py fgim --src gist1m --fgim_chain $MVI_EXT_BUILD/fgim/fgim_chain \\
      --data_root $DATA_ROOT --out $OUT/fgim_ref_gist1m.json
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (ROOT, os.path.join(ROOT, 'bench', 'python')):
    if p not in sys.path:
        sys.path.insert(0, p)
import mergebench as mb  # noqa: E402
from bench.driver import datasets, histories, metrics  # noqa: E402
from bench.driver.lifecycle import blocked_medoid  # noqa: E402

EFS = (10, 20, 30, 50, 75, 100, 150, 200, 300, 400)


def load(src, n, nq, root):
    if src == 'sift1m':
        X, Q, _, _ = datasets.load(src, n, nq, data_root=root)
    elif src == 'msmarco_s00':
        p = os.path.join(root, 'msmarco21_cohere1024', 'f16')
        d = int(np.fromfile(os.path.join(p, 's00.f16bin'), np.int32, 2)[1])
        X = np.memmap(os.path.join(p, 's00.f16bin'), np.float16, 'r', offset=8)[:n * d].reshape(n, d).astype(np.float32)
        hq = np.fromfile(os.path.join(p, 's00_q10k.fbin'), np.int32, 2)
        Q = np.fromfile(os.path.join(p, 's00_q10k.fbin'), np.float32, offset=8).reshape(int(hq[0]), int(hq[1]))[:nq]
    else:
        X, Q, _, _ = datasets.load_dataset(src, n, nq, root, k=10, gt_threads=8, dtype='float32')
    return np.ascontiguousarray(X, np.float32), np.ascontiguousarray(Q[:nq], np.float32)


def evaluate(g, Q, G):
    curve = metrics.eval_curve(g, Q, G, 10, EFS, entries=None, repeats=1, recall_ceiling=0.995, ef_max=3000)
    cost, _ = metrics.costs_at(curve, metrics.TARGETS)
    best = max(curve, key=lambda x: x[1])
    return {'cost': cost, 'recall_max': best[1], 'ef_at_recall_max': best[0], 'curve': curve}


def write_fvecs(path, X, ids):
    d = X.shape[1]
    with open(path, 'wb') as f:
        for s in range(0, len(ids), 100000):
            b = X[ids[s:s + 100000]]
            np.hstack([np.full((len(b), 1), d, np.int32).view(np.float32), b]).tofile(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['hnsw', 'fgim'])
    ap.add_argument('--src', required=True)
    ap.add_argument('--n', type=int, default=1000000)
    ap.add_argument('--nq', type=int, default=1000)
    ap.add_argument('--R', type=int, default=5)
    ap.add_argument('--rounds', default=None, help='default: hnsw R-1,R; fgim all')
    ap.add_argument('--orders', default=None, help='default: hnsw sorted,shuffled; fgim leafblocked,shuffled')
    ap.add_argument('--reps', type=int, default=2)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--shuffle_seed', type=int, default=12345)
    ap.add_argument('--M', type=int, default=16, help='hnsw mode: M (default 16)')
    ap.add_argument('--efc', default='100', help='hnsw mode: comma-separated ef_construction values (default 100)')
    ap.add_argument('--fgim_chain', default=None)
    ap.add_argument('--data_root', default='data')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    orders = (a.orders or ('sorted,shuffled' if a.mode == 'hnsw' else 'leafblocked,shuffled')).split(',')
    rounds = ({int(x) for x in a.rounds.split(',')} if a.rounds else
              ({a.R - 1, a.R} if a.mode == 'hnsw' else set(range(1, a.R + 1))))
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    X, Q = load(a.src, a.n, a.nq, a.data_root)
    hist = histories.build_history(len(X), 'random', 'sequential', X, n_merges=a.R, order_seed=histories.DEFAULT_ORDER_SEED,
                                   kmeans_seed=histories.derive_seed(7, None))
    segs, events = hist['segments'], hist['events']
    res['_meta'] = {'mode': a.mode, 'src': a.src, 'n': len(X), 'nq': len(Q), 'R': a.R, 'order_seed': histories.DEFAULT_ORDER_SEED,
                    'M': a.M, 'ef_construction': a.efc, 'seed': 100, 'threads': a.threads, 'shuffle_seed': a.shuffle_seed,
                    'efs': list(EFS), 'recall_ceiling': 0.995, 'ef_max': 3000, 'k': 10}
    sp = mb.Space(X)
    import faiss
    for e in events:
        r = e['round']
        if r not in rounds:
            continue
        srt = histories.ids_of(segs, e['output_leaves'])
        ids_of = {'sorted': srt, 'shuffled': srt[np.random.default_rng(a.shuffle_seed).permutation(len(srt))],
                  'leafblocked': np.concatenate([segs[i] for i in e['output_leaves']]).astype(np.int64)}
        G = srt[faiss.knn(Q, X[srt], 10)[1]]
        c = int(blocked_medoid(X, srt)) if a.mode == 'hnsw' else None
        for order in orders:
            ids = ids_of[order]
            for efc, rep in [(e_, r_) for e_ in ([int(x) for x in a.efc.split(',')] if a.mode == 'hnsw' else (100,))
                             for r_ in (range(1, a.reps + 1) if a.mode == 'hnsw' else (None,))]:
                key = f'r{r}_{order}' + (f'_M{a.M}efc{efc}' if (a.M, efc) != (16, 100) else '') + (f'_rep{rep}' if rep else '')
                if key in res:
                    continue
                t0 = time.time()
                if a.mode == 'hnsw':
                    g = mb.HnswIndex(sp, a.M, efc, len(ids), 100, 'hnswlib', False)
                    mb.set_num_threads(a.threads)
                    bdcs = int(g.add_items(ids.astype(np.int32), a.threads))
                    extra = {'M': a.M, 'ef_construction': efc, 'build_dcs': bdcs, 'medoid': c, 'l0_medoid_recall_ef100': float(metrics.recall_at_k(
                        np.asarray(g.search_batch(Q, 100, 10, entries=[c], threads=a.threads)[0]), G, 10))}
                else:
                    tmp = a.out + '.tmp'
                    os.makedirs(tmp, exist_ok=True)
                    fv, mp, pre = os.path.join(tmp, 'rows.fvecs'), os.path.join(tmp, 'map.i64'), os.path.join(tmp, 'ref')
                    write_fvecs(fv, X, ids)
                    ids.astype(np.int64).tofile(mp)
                    out = subprocess.run([a.fgim_chain, 'rebuild', '16', '100', str(a.threads), pre, mp, fv],
                                         capture_output=True, text=True, check=True,
                                         env={**os.environ, 'OMP_NUM_THREADS': str(a.threads), 'OMP_DYNAMIC': 'false'}).stdout
                    extra = {'tool_meta': [json.loads(x) for x in out.splitlines() if x.startswith('{')][-1]}
                    g = mb.HnswIndex.load(sp, pre + '.hnswlib', 'hnswlib')
                bw = time.time() - t0
                res[key] = {'round': r, 'n': len(ids), 'order': order, 'rep': rep, 'build_wall_s': bw, **extra,
                            'avg_degree': g.n_edges() / len(ids), **evaluate(g, Q, G)}
                del g
                if a.mode == 'fgim':
                    for f_ in os.listdir(tmp):
                        os.remove(os.path.join(tmp, f_))
                print(a.src, key, f'build {bw:.0f}s', {k: round(v, 1) for k, v in res[key]['cost'].items()},
                      'recall_max', res[key]['recall_max'], flush=True)
                json.dump(res, open(a.out, 'w'), indent=1)
    print('done', a.mode, a.src, flush=True)


if __name__ == '__main__':
    main()
