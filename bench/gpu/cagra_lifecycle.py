"""cuVS CAGRA under repeated compaction: FASTENER vs REBUILD merge vs a fresh CAGRA build of the same
live set, sequential history, R merges.

Steps: load the dataset; draw the same random sequential history as lifecycle.py (histories.build_history); write the
base in history order to <work>/X_hist.fbin; run bench/gpu/cagra_chain for each mode (fastener, rebuild, fresh); then
evaluate every round's graph two ways:
  cpu  the exported CAGRA graph searched by the harness beam search (mergebench FlatGraph.from_csr, R = graph degree)
       from the exact medoid of the live set — the paper's same-entry rule; cost = distance computations (dcs) at
       matched recall; H_r = dcs / dcs(fresh CAGRA graph). gpu's CPU is shared, so no CPU times are reported.
  gpu  cuVS CAGRA search on the same graph (cagra.from_graph), batch of all queries, itopk_size sweep; cost = GPU wall
       seconds per batch at matched recall (median of 3); CAGRA's own random seeding (same rand_xor_mask for every
       graph). H_r_gpu = time / time(fresh).
Merge cost: GPU wall seconds of the merge call (cagra_chain), vs the fresh build of the same live set.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'bench', 'python'))
import mergebench as mb  # noqa: E402
from bench.driver import datasets, histories, metrics  # noqa: E402
from bench.driver.lifecycle import blocked_medoid  # noqa: E402

T = metrics.TARGETS


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default='sift1m')
    ap.add_argument('--n', type=int, default=1000000)
    ap.add_argument('--nq', type=int, default=10000, help='queries (GPU batch); CPU evaluation uses the first --nq_cpu')
    ap.add_argument('--nq_cpu', type=int, default=1000)
    ap.add_argument('--data_root', default='data')
    ap.add_argument('--R', type=int, default=5)
    ap.add_argument('--modes', default='fastener,rebuild,fresh')
    ap.add_argument('--graph_degree', type=int, default=64)
    ap.add_argument('--inter_degree', type=int, default=128)
    ap.add_argument('--build_algo', default='auto')
    ap.add_argument('--efs', default='10,20,30,50,75,100,150,200,300,400')
    ap.add_argument('--itopk', default='16,32,48,64,96,128,192,256,384,512')
    ap.add_argument('--recall_ceiling', type=float, default=0.995)
    ap.add_argument('--ef_max', type=int, default=3000)
    ap.add_argument('--work', default=None, help='directory for X_hist.fbin and graphs (default results dir/work_<tag>)')
    ap.add_argument('--keep_graphs', action='store_true')
    ap.add_argument('--out', default=None)
    return ap.parse_args()


def read_graph(path):
    with open(path, 'rb') as f:
        n, deg = np.fromfile(f, dtype=np.int64, count=2)
        g = np.fromfile(f, dtype=np.uint32, count=int(n) * int(deg)).reshape(int(n), int(deg))
    return g


def main():
    a = parse_args()
    efs = tuple(int(x) for x in a.efs.split(','))
    itopks = [int(x) for x in a.itopk.split(',')]
    modes = [m for m in a.modes.split(',') if m]
    tag = f'{a.src}_n{a.n}_R{a.R}_deg{a.graph_degree}'
    out = a.out or os.path.join(ROOT, 'results', 'A', 'gpu', 'cagra', f'cagra_{tag}.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    work = a.work or os.path.join(os.path.dirname(out), f'work_{tag}')
    os.makedirs(work, exist_ok=True)

    X, Q, _, _ = datasets.load(a.src, a.n, a.nq, data_root=a.data_root, with_gt=False)
    X = np.ascontiguousarray(X, dtype=np.float32)
    Q = np.ascontiguousarray(Q[:a.nq], dtype=np.float32)
    n = len(X)
    hist = histories.build_history(n, 'random', 'sequential', X, n_merges=a.R)
    segs = hist['segments']
    perm = np.concatenate(segs).astype(np.int64)   # history row i -> global id perm[i]
    leaves = [len(s) for s in segs]
    cum = np.cumsum(leaves)
    fbin = os.path.join(work, 'X_hist.fbin')
    if not os.path.exists(fbin):
        with open(fbin, 'wb') as f:
            np.array([n, X.shape[1]], dtype=np.int32).tofile(f)
            X[perm].tofile(f)
    print(f'{a.src} n={n} d={X.shape[1]} R={a.R} leaves={leaves} nq={len(Q)}', flush=True)

    res = {'tag': tag, 'src': a.src, 'n': n, 'd': int(X.shape[1]), 'R_merges': a.R, 'leaves': leaves,
           'graph_degree': a.graph_degree, 'intermediate_graph_degree': a.inter_degree, 'build_algo': a.build_algo,
           'cuvs': None, 'nq_gpu': len(Q), 'nq_cpu': a.nq_cpu, 'efs': list(efs), 'itopk': itopks,
           'targets': [str(t) for t in T], 'machine': 'gpu', 'command': ' '.join(sys.argv),
           'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'chains': {}, 'eval': {}}
    try:
        import cuvs
        res['cuvs'] = cuvs.__version__
    except Exception:
        pass

    def dump():
        json.dump(res, open(out, 'w'), indent=1)

    exe = os.path.join(ROOT, 'bench', 'gpu', 'cagra_chain')
    for m in modes:
        t0 = time.time()
        p = subprocess.run([exe, fbin, ','.join(map(str, leaves)), m, work, str(a.graph_degree), str(a.inter_degree),
                            a.build_algo], capture_output=True, text=True)
        if p.returncode != 0:
            print(p.stdout, p.stderr, flush=True)
            raise SystemExit(f'cagra_chain {m} failed ({p.returncode})')
        lines = [json.loads(x) for x in p.stdout.splitlines() if x.startswith('{')]
        res['chains'][m] = {'lines': lines, 'wall_s': time.time() - t0, 'stderr_tail': p.stderr[-2000:]}
        print(f'chain {m}: {time.time()-t0:.1f}s ' + ' '.join(
            f"r{x['round']}:{x.get('merge_s', x.get('build_s', 0)):.2f}s" for x in lines if 'round' in x), flush=True)
        dump()

    # ---- evaluation ----
    from cuvs.neighbors import cagra
    from pylibraft.common import device_ndarray
    sp = mb.Space(X)
    Qc = Q[:a.nq_cpu]
    dX_cache = {}

    def gpu_curve(graph, rows, gt_rows):
        """itopk sweep on the GPU: [(itopk, recall@10, median batch seconds)]"""
        dds = device_ndarray(np.ascontiguousarray(X[perm[:rows]]))
        dg = device_ndarray(np.ascontiguousarray(graph))
        idx = cagra.from_graph(dg, dds, metric='sqeuclidean')
        dq = device_ndarray(Q)
        curve = []
        for it in itopks:
            sp_ = cagra.SearchParams(itopk_size=it)
            ts = []
            for rep in range(4):
                t0 = time.perf_counter()
                _, nb = cagra.search(sp_, idx, dq, 10)
                nbh = nb.copy_to_host()
                ts.append(time.perf_counter() - t0)
            rec = metrics.recall_at_k(perm[nbh.astype(np.int64)], gt_rows, 10)
            curve.append((it, float(rec), float(np.median(ts[1:]))))
        return curve

    def gpu_cost(curve, t):
        pts = sorted(curve, key=lambda x: x[2])
        for p0, p1 in zip(pts, pts[1:]):
            if p0[1] < t <= p1[1]:
                return p0[2] + (p1[2] - p0[2]) * (t - p0[1]) / (p1[1] - p0[1])
        if pts and pts[0][1] >= t:
            return pts[0][2]
        return float('nan')

    for r in range(1, a.R + 1):
        rows = int(cum[r])
        live = perm[:rows]
        gt = datasets.knn_blocked(X, Q, 10, ids=np.sort(live))[0]
        med = blocked_medoid(X, live)
        ev_r = {'live': rows, 'medoid': int(med)}
        for m in modes:
            gpath = os.path.join(work, f'{m}_r{r}.graph')
            G = read_graph(gpath)
            deg = G.shape[1]
            # CPU: CSR over global ids
            nbr = perm[G.astype(np.int64)]
            indptr = np.zeros(n + 1, dtype=np.int64)
            cnt = np.zeros(n, dtype=np.int64)
            cnt[live] = deg
            indptr[1:] = np.cumsum(cnt)
            order = np.argsort(live, kind='stable')
            indices = nbr[order].reshape(-1).astype(np.int32)
            present = np.zeros(n, dtype=np.uint8)
            present[live] = 1
            g = mb.FlatGraph.from_csr(sp, indptr, indices, present, np.array([med], dtype=np.int64), deg, 1.2, False)
            curve = metrics.eval_curve(g, Qc, gt[:len(Qc)], 10, efs, entries=np.array([med], dtype=np.int64),
                                       recall_ceiling=a.recall_ceiling, ef_max=a.ef_max)
            cost, _ = metrics.costs_at(curve, T)
            dup = float(np.mean([len(set(x)) < deg for x in G[:2000]]))
            g = None
            gc = gpu_curve(G, rows, gt)
            ev_r[m] = {'cpu_curve': curve, 'cpu_dcs': cost, 'gpu_curve': gc,
                       'gpu_s': {str(t): gpu_cost(gc, t) for t in T}, 'dup_rows_frac_sample': dup}
        for m in modes:
            if m == 'fresh':
                continue
            f = ev_r['fresh']
            ev_r[m]['H_r'] = {k: ev_r[m]['cpu_dcs'][k] / f['cpu_dcs'][k] if f['cpu_dcs'][k] == f['cpu_dcs'][k] and f['cpu_dcs'][k] else float('nan')
                              for k in f['cpu_dcs']}
            ev_r[m]['H_r_gpu'] = {k: ev_r[m]['gpu_s'][k] / f['gpu_s'][k] if f['gpu_s'][k] == f['gpu_s'][k] and f['gpu_s'][k] else float('nan')
                                  for k in f['gpu_s']}
        res['eval'][str(r)] = ev_r
        print(f'r{r} live={rows} ' + ' | '.join(
            f"{m}: H@0.9={ev_r[m]['H_r']['0.9']:.3f} H@0.95={ev_r[m]['H_r']['0.95']:.3f} Hgpu@0.95={ev_r[m]['H_r_gpu']['0.95']:.3f}"
            for m in modes if m != 'fresh'), flush=True)
        dump()
    res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    dump()
    if not a.keep_graphs:
        for fn in os.listdir(work):
            if fn.endswith('.graph') or fn.endswith('.fbin'):
                os.remove(os.path.join(work, fn))
    print('wrote', out, flush=True)


if __name__ == '__main__':
    main()
