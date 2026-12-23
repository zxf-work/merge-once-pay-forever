#!/usr/bin/env python3
"""Exact top-k ground truth (squared L2) of the first --nq float32 queries over a big-ann base file,
computed blockwise with faiss so the base is never held in memory as float32.

  python bench/driver/text_gt.py --base base.f16bin --queries query.fbin --nq 1000 --k 100 \
      --threads 64 --out gt.q1000.k100.ibin [--n N] [--block 2000000] [--margin 16]

Base formats by extension: .f16bin (float16), .fbin (float32), .u8bin (uint8); header int32 n, int32 d.
--n uses only the first n base rows (default: all rows in the file). Each block of --block rows is read
from a memory map, converted to float32 (fp16 -> fp32 is exact) by --threads threads, and searched with
faiss.knn (BLAS, fp32 accumulate); a running top-(k+margin) is kept. Finally the k+margin candidates of
every query are re-scored exactly (float64 differences on the gathered rows) and the top k kept, so ties and
BLAS rounding (||x||^2 + ||q||^2 - 2 q.x) cannot misorder the GT. Memory: one fp16 + one fp32 block
(~12 GB at 2M x 1024) plus nq x 2(k+margin) tables.
Output: big-ann GT format: int32 nq, int32 k, uint32 ids [nq*k], float32 squared distances [nq*k].
Prints a JSON summary line (timings, n, d) and writes <out>.json.
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

DT = {'.f16bin': np.float16, '.fbin': np.float32, '.u8bin': np.uint8}


def open_base(path, n=None):
    ext = os.path.splitext(path)[1]
    if ext not in DT:
        raise SystemExit(f'unknown base extension {ext}; expected one of {sorted(DT)}')
    dt = np.dtype(DT[ext])
    nh, d = (int(v) for v in np.fromfile(path, dtype=np.int32, count=2))
    avail = (os.path.getsize(path) - 8) // (d * dt.itemsize)
    if avail != nh:
        print(f'WARNING {path}: header n={nh}, file holds {avail} rows', flush=True)
    m = avail if n is None else int(n)
    if m > avail:
        raise SystemExit(f'{path}: only {avail} rows, --n {m} requested')
    return np.memmap(path, dtype=dt, mode='r', offset=8, shape=(m, d))


def read_queries(path, nq):
    nh, d = (int(v) for v in np.fromfile(path, dtype=np.int32, count=2))
    if nq > nh:
        raise SystemExit(f'{path}: only {nh} queries, --nq {nq} requested')
    return np.fromfile(path, dtype=np.float32, count=nq * d, offset=8).reshape(nq, d)


def to_f32(src, dst, pool, parts):
    """Parallel cast of src rows into the preallocated float32 dst (numpy releases the GIL in copyto)."""
    m = len(src)
    cuts = np.linspace(0, m, parts + 1).astype(int)
    list(pool.map(lambda i: np.copyto(dst[cuts[i]:cuts[i + 1]], src[cuts[i]:cuts[i + 1]], casting='unsafe'), range(parts)))
    return dst[:m]


def exact_gt(X, Q, k, block=2_000_000, threads=8, margin=16, verbose=True):
    """Returns (ids int64 [nq,k], squared dists float32 [nq,k]) of Q in X (any dtype, row-major)."""
    import faiss
    faiss.omp_set_num_threads(threads)
    Q = np.ascontiguousarray(Q, dtype=np.float32)
    n, d = X.shape
    nq, kk = len(Q), min(k + margin, X.shape[0])
    best_d = np.full((nq, kk), np.inf, dtype=np.float32)
    best_i = np.full((nq, kk), -1, dtype=np.int64)
    buf = np.empty((min(block, n), d), dtype=np.float32)
    t_conv = t_knn = 0.0
    t0 = time.time()
    with ThreadPoolExecutor(threads) as pool:
        for s in range(0, n, block):
            e = min(n, s + block)
            t = time.time()
            xb = to_f32(X[s:e], buf, pool, threads)
            t_conv += time.time() - t
            t = time.time()
            D, I = faiss.knn(Q, xb, min(kk, e - s))
            t_knn += time.time() - t
            dd = np.concatenate([best_d, D.astype(np.float32)], 1)
            gg = np.concatenate([best_i, I.astype(np.int64) + s], 1)
            o = np.argsort(dd, axis=1, kind='stable')[:, :kk]
            best_d = np.take_along_axis(dd, o, 1)
            best_i = np.take_along_axis(gg, o, 1)
            if verbose:
                el = time.time() - t0
                print(f'  {e:,}/{n:,} rows  {el:.0f}s (convert {t_conv:.0f}s, knn {t_knn:.0f}s)  '
                      f'eta {el / e * (n - e):.0f}s', flush=True)
    # exact re-score of the k+margin candidates in float64 (sorted gather keeps memmap reads sequential)
    t = time.time()
    ids = best_i.ravel()
    uniq, inv = np.unique(ids, return_inverse=True)
    V = np.asarray(X[uniq], dtype=np.float64)
    ex = np.empty(nq * kk, dtype=np.float64)
    for qi in range(nq):
        r = inv[qi * kk:(qi + 1) * kk]
        diff = V[r] - Q[qi].astype(np.float64)
        ex[qi * kk:(qi + 1) * kk] = np.einsum('ij,ij->i', diff, diff)
    ex = ex.reshape(nq, kk)
    o = np.argsort(ex, axis=1, kind='stable')[:, :k]   # ties keep the faiss order
    gid = np.take_along_axis(best_i, o, 1)
    gd = np.take_along_axis(ex, o, 1).astype(np.float32)
    # how often the exact re-score changed the order inside the top k (diagnostic)
    reord = int((gid != best_i[:, :k]).any(1).sum())
    t_ref = time.time() - t
    stats = {'convert_s': round(t_conv, 1), 'knn_s': round(t_knn, 1), 'rescore_s': round(t_ref, 1),
             'total_s': round(time.time() - t0, 1), 'queries_reordered_by_rescore': reord}
    return gid, gd, stats


def write_gt(path, ids, dists):
    nq, k = ids.shape
    with open(path, 'wb') as f:
        np.array([nq, k], dtype=np.int32).tofile(f)
        np.ascontiguousarray(ids, dtype=np.uint32).tofile(f)
        np.ascontiguousarray(dists, dtype=np.float32).tofile(f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', required=True)
    ap.add_argument('--queries', required=True, help='float32 .fbin (int32 nq, int32 d)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--nq', type=int, default=1000)
    ap.add_argument('--k', type=int, default=100)
    ap.add_argument('--n', type=int, default=None, help='use the first n base rows (default: all)')
    ap.add_argument('--block', type=int, default=2_000_000)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--margin', type=int, default=16, help='extra candidates per query re-scored exactly')
    a = ap.parse_args(argv)
    X = open_base(a.base, a.n)
    Q = read_queries(a.queries, a.nq)
    if Q.shape[1] != X.shape[1]:
        raise SystemExit(f'dim mismatch: base {X.shape[1]} vs queries {Q.shape[1]}')
    if X.shape[0] >= 2 ** 32:
        raise SystemExit('uint32 ids cannot address this base')
    print(f'text_gt: base {a.base} n={X.shape[0]:,} d={X.shape[1]} {X.dtype}; queries {a.nq}; k={a.k}; '
          f'block={a.block:,}; threads={a.threads}', flush=True)
    ids, dists, st = exact_gt(X, Q, a.k, a.block, a.threads, a.margin)
    write_gt(a.out, ids, dists)
    st.update({'base': a.base, 'queries': a.queries, 'n': int(X.shape[0]), 'd': int(X.shape[1]), 'dtype': str(X.dtype),
               'nq': a.nq, 'k': a.k, 'block': a.block, 'threads': a.threads, 'margin': a.margin, 'out': a.out,
               'format': 'int32 nq, int32 k, uint32 ids, float32 squared L2'})
    json.dump(st, open(a.out + '.json', 'w'), indent=1)
    print('GT_DONE ' + json.dumps(st), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
