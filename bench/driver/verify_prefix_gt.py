"""Integrity gate for a downloaded base-vector prefix: the official ground truth for the
prefix must be reproduced exactly by brute force, and (optionally) the first rows must match a second
independent copy (e.g. the ann-benchmarks HDF5 subset, after L2 normalisation).
Usage: verify_prefix_gt.py --base base.100M.fbin --n 100000000 --d 96 --queries query.public.10K.fbin
       --gt GT_100M_deep-100M [--hdf5 deep-image-96-angular.hdf5 --hdf5_rows 1000] [--threads 32] [--out json]
Formats: fbin = int32 n, int32 d, float32 rows (n in the header is ignored; --n rows are read);
         big-ann GT = int32 nq, int32 k, uint32 ids[nq*k], float32 dists[nq*k]."""
import argparse, json, time, sys
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True); ap.add_argument('--n', type=int, required=True); ap.add_argument('--d', type=int, required=True)
ap.add_argument('--queries', required=True); ap.add_argument('--gt', required=True)
ap.add_argument('--hdf5', default=None); ap.add_argument('--hdf5_rows', type=int, default=1000)
ap.add_argument('--threads', type=int, default=32); ap.add_argument('--block', type=int, default=2_000_000)
ap.add_argument('--nq', type=int, default=None); ap.add_argument('--out', default=None)
a = ap.parse_args()
import faiss
faiss.omp_set_num_threads(a.threads)
hdr = np.fromfile(a.base, dtype=np.int32, count=2); print('base header', hdr.tolist(), '(n ignored, reading', a.n, 'rows)')
X = np.memmap(a.base, dtype=np.float32, mode='r', offset=8, shape=(a.n, a.d))
qh = np.fromfile(a.queries, dtype=np.int32, count=2); Q = np.fromfile(a.queries, dtype=np.float32, offset=8).reshape(qh[0], qh[1])
gh = np.fromfile(a.gt, dtype=np.int32, count=2); nq, k = int(gh[0]), int(gh[1])
G = np.fromfile(a.gt, dtype=np.uint32, offset=8, count=nq * k).reshape(nq, k).astype(np.int64)
GD = np.fromfile(a.gt, dtype=np.float32, offset=8 + 4 * nq * k, count=nq * k).reshape(nq, k)
if a.nq: Q, G, GD, nq = Q[:a.nq], G[:a.nq], GD[:a.nq], a.nq
print('queries', Q.shape, 'gt', G.shape, 'k', k, flush=True)
# blockwise exact top-k over the prefix (squared L2), merging partial results
t0 = time.time(); best_d = np.full((nq, k), np.inf, dtype=np.float32); best_i = np.full((nq, k), -1, dtype=np.int64)
for s in range(0, a.n, a.block):
    xb = np.ascontiguousarray(X[s:s + a.block], dtype=np.float32)
    D, I = faiss.knn(Q, xb, k)
    I = I.astype(np.int64) + s
    cd = np.concatenate([best_d, D], 1); ci = np.concatenate([best_i, I], 1)
    o = np.argsort(cd, axis=1, kind='stable')[:, :k]
    best_d = np.take_along_axis(cd, o, 1); best_i = np.take_along_axis(ci, o, 1)
    print(f'  {s + len(xb):,}/{a.n:,} rows  {time.time() - t0:.0f}s', flush=True)
exact = np.mean([len(set(best_i[i].tolist()) & set(G[i].tolist())) / k for i in range(nq)])
top10 = np.mean([len(set(best_i[i, :10].tolist()) & set(G[i, :10].tolist())) / 10 for i in range(nq)])
# distances: relative difference where the GT distance is clearly non-zero, absolute difference where it is
# (near-)zero (duplicate base vectors give GT distance 0 and float noise would explode a relative measure)
eu_b = np.sqrt(np.maximum(best_d, 0)); eu_g = np.sqrt(np.maximum(GD, 0)); nz = eu_g > 1e-3
dist_rel = float(np.max(np.abs(eu_b[nz] - eu_g[nz]) / eu_g[nz])) if nz.any() else 0.0
dist_abs_zero = float(np.max(np.abs(eu_b[~nz] - eu_g[~nz]))) if (~nz).any() else 0.0
res = {'n': a.n, 'd': a.d, 'nq': nq, 'k': k, 'gt_id_overlap_top_k': float(exact), 'gt_id_overlap_top_10': float(top10), 'max_rel_dist_diff': dist_rel, 'max_abs_dist_diff_at_zero_gt': dist_abs_zero, 'n_zero_gt': int((~nz).sum()), 'brute_force_s': time.time() - t0}
print('GT id overlap: top-k %.6f  top-10 %.6f  max rel dist diff %.2e' % (exact, top10, dist_rel))
if a.hdf5:
    import h5py
    with h5py.File(a.hdf5, 'r') as f:
        T = np.asarray(f['train'][:a.hdf5_rows], dtype=np.float32)
    P = np.asarray(X[:a.hdf5_rows], dtype=np.float32); Pn = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
    Tn = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    md = float(np.max(np.abs(Pn - Tn))); res['hdf5_rows_compared'] = a.hdf5_rows; res['hdf5_max_abs_diff_normalised'] = md
    print(f'first {a.hdf5_rows} rows vs HDF5 train (normalised): max abs diff {md:.2e}')
res['verdict'] = 'PASS' if exact > 0.999 and dist_rel < 1e-2 and dist_abs_zero < 1e-2 and res.get('hdf5_max_abs_diff_normalised', 0.0) < 1e-4 else 'FAIL'
print('VERDICT', res['verdict'])
if a.out: json.dump(res, open(a.out, 'w'), indent=1)
