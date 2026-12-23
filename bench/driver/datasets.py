"""Dataset loaders and exact ground truth.
fvecs/ivecs readers, brute-force kNN and load() with a configurable data root."""
import os
import numpy as np


def read_fvecs(path, limit=None):
    a = np.fromfile(path, dtype=np.int32)
    d = int(a[0])
    a = a.reshape(-1, d + 1)
    if limit is not None:
        a = a[:limit]
    return np.ascontiguousarray(a[:, 1:].view(np.float32))


def read_ivecs(path, limit=None):
    a = np.fromfile(path, dtype=np.int32)
    d = int(a[0])
    a = a.reshape(-1, d + 1)
    if limit is not None:
        a = a[:limit]
    return np.ascontiguousarray(a[:, 1:])


def brute_force_knn_numpy(base, queries, k, block=2048):
    """Exact kNN by blocks (squared L2). Returns (ids, dists)."""
    bn = (base * base).sum(1)
    out_i = np.empty((len(queries), k), dtype=np.int64)
    out_d = np.empty((len(queries), k), dtype=np.float32)
    for s in range(0, len(queries), block):
        q = queries[s:s + block]
        d = bn[None, :] - 2.0 * q @ base.T + (q * q).sum(1)[:, None]
        idx = np.argpartition(d, k, axis=1)[:, :k]
        dd = np.take_along_axis(d, idx, 1)
        o = np.argsort(dd, axis=1)
        out_i[s:s + block] = np.take_along_axis(idx, o, 1)
        out_d[s:s + block] = np.take_along_axis(dd, o, 1)
    return out_i, out_d


def brute_force_knn(base, queries, k, block=2048):
    """Exact kNN (squared L2) via faiss brute force when available (memory-light at 1M+),
    numpy fallback otherwise. Returns (ids int64, dists float32). A non-float32 base (uint8 /
    int8 codes) is converted block by block (knn_blocked), never as a whole."""
    try:
        import faiss
    except ImportError:
        return brute_force_knn_numpy(np.asarray(base, dtype=np.float32), queries, k, block)
    if base.dtype != np.float32:
        return knn_blocked(base, queries, k)
    base = np.ascontiguousarray(base, dtype=np.float32)
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    D, I = faiss.knn(queries, base, k)
    return I.astype(np.int64), D.astype(np.float32)


def knn_blocked(X, Q, k, ids=None, block=1 << 20, scale=None, offset=None):
    """Exact kNN of Q (float32) in X[ids] (or all of X) in blocks of `block` rows: each block is
    gathered / converted to float32 (uint8 as is, int8 codes dequantised with scale/offset) and
    searched with faiss.knn, keeping a running top-k. Memory: one block of float32 (+ the running
    (nq, 2k) tables), so the base is never copied as a whole. Returns (global ids int64 [nq,k],
    dists float32). This is the memory-lean path for uint8/int8 bases and for live-set subsets."""
    import faiss
    Q = np.ascontiguousarray(Q, dtype=np.float32)
    nq = len(Q)
    m = len(X) if ids is None else len(ids)
    best_d = np.full((nq, k), np.inf, dtype=np.float32)
    best_i = np.full((nq, k), -1, dtype=np.int64)
    for s in range(0, m, block):
        sel = slice(s, min(m, s + block)) if ids is None else ids[s:s + block]
        xb = np.ascontiguousarray(X[sel], dtype=np.float32)
        if X.dtype == np.int8:
            xb = xb * scale + offset
        D, I = faiss.knn(Q, xb, min(k, len(xb)))
        gid = (I + s) if ids is None else np.asarray(ids[s:s + block])[I]
        d = np.concatenate([best_d, D.astype(np.float32)], 1)
        g = np.concatenate([best_i, gid.astype(np.int64)], 1)
        o = np.argsort(d, axis=1, kind='stable')[:, :k]
        best_d = np.take_along_axis(d, o, 1)
        best_i = np.take_along_axis(g, o, 1)
    return best_i, best_d


def dataset_paths(src, data_root='data'):
    if src == 'siftsmall':
        d = os.path.join(data_root, 'siftsmall', 'siftsmall')
        return (os.path.join(d, 'siftsmall_base.fvecs'), os.path.join(d, 'siftsmall_query.fvecs'),
                os.path.join(d, 'siftsmall_learn.fvecs'))
    if src in ('sift1m', 'sift'):
        d = os.path.join(data_root, 'sift1m', 'sift')
        return (os.path.join(d, 'sift_base.fvecs'), os.path.join(d, 'sift_query.fvecs'),
                os.path.join(d, 'sift_learn.fvecs'))
    raise ValueError(f'unknown dataset {src}')


def load(src, n, nq=None, data_root='data', with_gt=True, with_learn=False, dtype='float32'):
    """X = first n base vectors, Q = first nq queries
    (siftsmall: all 100; sift1m default 500), gt = exact 10-NN of Q in X.
    Returns (X, Q, gt, L); gt/L are None when not requested. dtype: 'float32' (default) or
    'uint8' = keep/convert the base to uint8 (BigANN is uint8 on disk; SIFT fvecs hold integers
    0..255, so the conversion is exact); queries stay float32. GT over a uint8 base is computed
    block-wise (knn_blocked), never from a full float32 copy."""
    if src not in ('siftsmall', 'sift1m', 'sift'):
        X, Q, gt, _metric = load_dataset(src, n, nq, data_root, with_gt=with_gt, dtype=dtype)
        return X, Q, gt, None
    bp, qp, lp = dataset_paths(src, data_root)
    X = read_fvecs(bp, n)
    if dtype == 'uint8':
        X = np.ascontiguousarray(X, dtype=np.uint8)
    if src == 'siftsmall':
        Q = read_fvecs(qp, nq)
        L = read_fvecs(lp) if with_learn else None
    else:
        Q = read_fvecs(qp, nq or 500)
        L = read_fvecs(lp, 25000) if with_learn else None
    gt = brute_force_knn(X, Q, 10)[0] if with_gt else None
    return X, Q, gt, L


def split(n, seed=1):
    """Random halves A/B and side vector."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    A, B = np.sort(perm[: n // 2]), np.sort(perm[n // 2:])
    side = np.zeros(n, dtype=np.int8)
    side[B] = 1
    return A, B, side


# ---------------------------------------------------------------------------------------------
# Extended datasets. load() above is unchanged for sift1m/siftsmall.
# load_dataset(src, n, nq, data_root) -> (X, Q, gt, metric); all float32 C-contiguous.
#   metric 'l2'     : squared L2 ranking.
#   metric 'cosine' : vectors are L2-normalised on load, so squared L2 ranks exactly like cosine
#                     (and like inner product); the harness can therefore always use L2.
# Ground truth: the published GT is used only when loaded n equals the GT's base size and the
# queries are the published ones; otherwise exact GT is computed with faiss and cached (.npy).
# ---------------------------------------------------------------------------------------------
import hashlib
import re

DATASETS = {  # name -> (default metric, dim or None)
    'gist1m': ('l2', 960), 'deep1m': ('l2', 96), 'deep10m': ('l2', 96),
    'bigann10m': ('l2', 128), 'bigann100m': ('l2', 128), 'glove100': ('cosine', 100),
    'openai1m': ('cosine', 1536),
}


def l2_normalize(x, eps=1e-12):
    x = np.ascontiguousarray(x, dtype=np.float32)
    nrm = np.linalg.norm(x, axis=1, keepdims=True)
    x /= np.maximum(nrm, eps)
    return x


def read_bin_prefix(path, n=None, dtype=np.float32, nq=None, keep_dtype=False):
    """big-ann 'bin' format: int32 n, int32 d, then rows. Reads only the first n rows via
    offset/count and NEVER trusts the header count (bigann_base.100M.u8bin says 1B). Returns
    a float32 C-contiguous array, or the on-disk dtype (uint8 for BigANN) with keep_dtype."""
    with open(path, 'rb') as f:
        hdr = np.fromfile(f, dtype=np.int32, count=2)
    nh, d = int(hdr[0]), int(hdr[1])
    item = np.dtype(dtype).itemsize
    avail = (os.path.getsize(path) - 8) // (d * item)
    want = avail if n is None else min(int(n), avail)
    if n is not None and want < n:
        raise ValueError(f'{path}: only {want} rows present, {n} requested (header says {nh})')
    a = np.fromfile(path, dtype=dtype, count=want * d, offset=8).reshape(want, d)
    _drop_page_cache(path)
    return a if keep_dtype else np.ascontiguousarray(a, dtype=np.float32)


def _drop_page_cache(path, min_bytes=1 << 30):
    """After a large file has been copied into process memory, ask the kernel to drop its clean page-cache pages
    (posix_fadvise DONTNEED), so a 100M-scale base is not held twice (anon copy + cache). Best effort; Linux only."""
    try:
        if os.path.getsize(path) < min_bytes or not hasattr(os, 'posix_fadvise'):
            return
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def read_gt_bin(path, nq=None, k=None):
    """big-ann ground truth: int32 n, int32 k, int32 ids n*k, float32 dists n*k.
    Returns (ids int64 [nq, k'], dists float32 or None)."""
    hdr = np.fromfile(path, dtype=np.int32, count=2)
    n, kk = int(hdr[0]), int(hdr[1])
    m = n if nq is None else min(nq, n)
    ids = np.fromfile(path, dtype=np.int32, count=m * kk, offset=8).reshape(m, kk)
    dists = None
    if os.path.getsize(path) >= 8 + 8 * n * kk:
        dists = np.fromfile(path, dtype=np.float32, count=m * kk, offset=8 + 4 * n * kk).reshape(m, kk)
    if k is not None:
        ids = ids[:, :k]
        dists = dists[:, :k] if dists is not None else None
    return ids.astype(np.int64), dists


def _gt_key(X, Q, k):
    h = hashlib.md5()
    h.update(f'{X.shape}{Q.shape}{k}'.encode())
    h.update(np.ascontiguousarray(X[:: max(1, len(X) // 64)]).tobytes())
    h.update(np.ascontiguousarray(Q[:: max(1, len(Q) // 64)]).tobytes())
    return h.hexdigest()[:10]


def ground_truth(base, queries, k=10, cache_path=None, block=1000, threads=None):
    """Exact kNN ids (int64 [nq,k], squared-L2) of queries in base, via faiss.knn in query blocks
    (float32 base) or base blocks (uint8 base, knn_blocked: no full float32 copy).
    Cached to cache_path (.npy; a sidecar key guards against a stale cache for another base)."""
    key = _gt_key(base, queries, k)
    if cache_path:
        kp = cache_path + '.key'
        if os.path.exists(cache_path) and os.path.exists(kp) and open(kp).read().strip() == key:
            g = np.load(cache_path)
            if g.shape == (len(queries), k):
                return g
    import faiss
    if threads:
        faiss.omp_set_num_threads(int(threads))
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    if base.dtype != np.float32:
        out = knn_blocked(base, queries, k)[0]
    else:
        base = np.ascontiguousarray(base, dtype=np.float32)
        out = np.empty((len(queries), k), dtype=np.int64)
        for s in range(0, len(queries), block):
            _, I = faiss.knn(queries[s:s + block], base, k)
            out[s:s + block] = I
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        np.save(cache_path, out)
        open(cache_path + '.key', 'w').write(key)
    return out


def synthetic(spec, nq=1000):
    """Gaussian-mixture generator. spec: 'key=val,key=val' (or a dict). Keys (defaults):
      n=100000 points, d=64 ambient dim, clusters=16, intrinsic=8 (dimension of the random linear
      subspace each cluster lives on), noise=0.05 (isotropic ambient noise sigma), spread=1.0
      (cluster-centre sigma in ambient space), seed=0.
    Each point = centre_c + U_c @ z * 1.0 + noise*eps, with U_c a random orthonormal d x intrinsic
    basis per cluster, z ~ N(0, I_intrinsic). Queries come from the same mixture (different draws,
    seed+1). Metric l2. Example: synthetic:n=5000,d=32,clusters=8,intrinsic=4,seed=1"""
    p = dict(n=100000, d=64, clusters=16, intrinsic=8, noise=0.05, spread=1.0, seed=0)
    if isinstance(spec, str):
        for kv in filter(None, spec.split(',')):
            k_, v = kv.split('=')
            p[k_.strip()] = type(p[k_.strip()])(float(v)) if isinstance(p[k_.strip()], (int, float)) else v
    else:
        p.update(spec)
    n, d, C, r = int(p['n']), int(p['d']), int(p['clusters']), min(int(p['intrinsic']), int(p['d']))
    rng = np.random.default_rng(int(p['seed']))
    centres = rng.normal(size=(C, d)) * float(p['spread']) * 3.0
    bases = [np.linalg.qr(rng.normal(size=(d, r)))[0] for _ in range(C)]
    weights = rng.dirichlet(np.ones(C) * 5.0)

    def draw(m, rg):
        lab = rg.choice(C, size=m, p=weights)
        out = np.empty((m, d), dtype=np.float32)
        for c in range(C):
            ix = np.where(lab == c)[0]
            if len(ix):
                z = rg.normal(size=(len(ix), r))
                out[ix] = centres[c] + z @ bases[c].T + float(p['noise']) * rg.normal(size=(len(ix), d))
        return out

    X = draw(n, rng)
    Q = draw(nq, np.random.default_rng(int(p['seed']) + 1))
    return np.ascontiguousarray(X), np.ascontiguousarray(Q)


def _bin_paths(src, data_root):
    if src in ('deep1m', 'deep10m'):
        d = os.path.join(data_root, 'deep1b')
        return (os.path.join(d, 'base.10M.fbin'), os.path.join(d, 'query.public.10K.fbin'), None)
    if src in ('bigann10m', 'bigann100m'):
        d = os.path.join(data_root, 'bigann')
        gt = 'GT_10M_bigann-10M' if src == 'bigann10m' else 'GT_100M_bigann-100M'
        return (os.path.join(d, 'bigann_base.100M.u8bin'), os.path.join(d, 'query.public.10K.u8bin'),
                os.path.join(d, gt))
    raise ValueError(src)


def _openai_cache(data_root, n_hold=10000):
    d = os.path.join(data_root, 'openai1m')
    npy = os.path.join(d, 'openai1m_all.npy')
    if not os.path.exists(npy):
        import glob
        import pyarrow.parquet as pq
        files = sorted(glob.glob(os.path.join(d, '**', '*.parquet'), recursive=True))
        if not files:
            raise FileNotFoundError(f'no parquet shards under {d}')
        parts = []
        for fp in files:  # shards in name order = row order
            sch = pq.read_schema(fp)
            name = 'openai' if 'openai' in sch.names else next(
                f.name for f in sch if 'list' in str(f.type))  # the 1536-d embedding column
            col = pq.read_table(fp, columns=[name]).column(0).combine_chunks()
            parts.append(np.asarray(col.values.to_numpy(zero_copy_only=False), dtype=np.float32).reshape(len(col), -1))
        np.save(npy + '.tmp.npy', np.concatenate(parts))
        os.replace(npy + '.tmp.npy', npy)
    return np.load(npy, mmap_mode='r')


def load_annb_hdf5(path, n=None, nq=None, metric='cosine', k=10):
    """ann-benchmarks HDF5 layout: 'train', 'test', 'neighbors', 'distances'.
    Returns (X, Q, gt_pub, full): X = first n train rows (all when n is None or >= len(train)),
    Q = first nq test rows. metric 'cosine'/'angular' -> X and Q L2-normalised (squared L2 then ranks
    like cosine; the published neighbours are angular so they stay valid). gt_pub is the published
    'neighbors' (cut to k, int64) ONLY when the full train set is used, else None; full says which."""
    import h5py
    with h5py.File(path, 'r') as f:
        ntr = f['train'].shape[0]
        full = n is None or n >= ntr
        X = np.ascontiguousarray(f['train'][:None if full else n], dtype=np.float32)
        Q = np.ascontiguousarray(f['test'][:nq] if nq else f['test'][:], dtype=np.float32)
        gt_pub = np.asarray(f['neighbors'][:len(Q), :k], dtype=np.int64) if full and 'neighbors' in f else None
    if metric in ('cosine', 'angular', 'ip'):
        X, Q = l2_normalize(X), l2_normalize(Q)
    return X, Q, gt_pub, full


def load_dataset(src, n=None, nq=None, data_root='data', with_gt=True, k=10, gt_threads=None, dtype='float32'):
    """Returns (X, Q, gt, metric). n = prefix length of base (None = all available),
    nq = number of queries (None = all). gt = exact k-NN ids (int64) of Q in X, or None.
    dtype='uint8' keeps a uint8 base as uint8 (bigann*: no float32 copy, 1 B/dim); queries are
    always float32."""
    gt_pub = None
    if src.startswith('synthetic'):
        spec = src.split(':', 1)[1] if ':' in src else ''
        X, Q = synthetic(spec, nq or 1000)
        if n is not None and n < len(X):
            X = np.ascontiguousarray(X[:n])
        metric = 'l2'
        cache_dir = os.path.join(data_root, 'synthetic')
        tag = re.sub(r'[^A-Za-z0-9=,._-]', '_', spec)
    else:
        if src not in DATASETS:
            raise ValueError(f'unknown dataset {src}')
        metric = DATASETS[src][0]
        cache_dir = os.path.join(data_root, 'gt_cache')
        tag = src
        if src == 'gist1m':
            d = os.path.join(data_root, 'gist1m', 'gist')
            X = read_fvecs(os.path.join(d, 'gist_base.fvecs'), n)
            Q = read_fvecs(os.path.join(d, 'gist_query.fvecs'), nq)
            if with_gt and (n is None or n >= 1000000) and os.path.exists(os.path.join(d, 'gist_groundtruth.ivecs')):
                gt_pub = read_ivecs(os.path.join(d, 'gist_groundtruth.ivecs'), nq)[:, :k].astype(np.int64)
        elif src in ('deep1m', 'deep10m') and os.path.exists(
                os.path.join(data_root, 'deep1b', 'deep-image-96-angular.hdf5')):
            # Primary DEEP source: ann-benchmarks deep-image-96-angular.hdf5 (9.99M train, 10K test,
            # angular -> L2-normalised on load, metric 'cosine'). NOTE: this differs from the Yandex fbin
            # (L2 on raw vectors); do not mix the two across experiments. n=None: 1M (deep1m) / full 9.99M.
            metric = 'cosine'
            nn_ = 1000000 if (src == 'deep1m' and n is None) else n
            X, Q, gt_pub, _ = load_annb_hdf5(
                os.path.join(data_root, 'deep1b', 'deep-image-96-angular.hdf5'), nn_, nq, 'cosine', k)
        elif src in ('deep1m', 'deep10m', 'bigann10m', 'bigann100m'):
            default_n = {'deep1m': 1000000, 'deep10m': 10000000, 'bigann10m': 10000000,
                         'bigann100m': 100000000}[src]
            n = default_n if n is None else n
            bp, qp, gp = _bin_paths(src, data_root)
            dt = np.float32 if src.startswith('deep') else np.uint8
            X = read_bin_prefix(bp, n, dt, keep_dtype=(dtype == 'uint8' and dt == np.uint8))
            Q = read_bin_prefix(qp, nq, dt)
            # DEEP public GT is for the 1B base: never usable for a prefix. BigANN GT only for exact n.
            if with_gt and gp and os.path.exists(gp) and n == default_n:
                ids, _ = read_gt_bin(gp, len(Q), k)
                gt_pub = ids
        elif src == 'glove100':
            X, Q, gt_pub, _ = load_annb_hdf5(os.path.join(data_root, 'glove100', 'glove-100-angular.hdf5'),
                                             n, nq, 'cosine', k)
        elif src == 'openai1m':
            allv = _openai_cache(data_root)
            nhold = 10000
            nbase = len(allv) - nhold
            X = np.ascontiguousarray(allv[:min(n or nbase, nbase)], dtype=np.float32)
            Q = np.ascontiguousarray(allv[nbase:][:nq or nhold], dtype=np.float32)
            X, Q = l2_normalize(X), l2_normalize(Q)  # queries = held-out last 10K rows
    if with_gt:
        if gt_pub is not None and len(gt_pub) == len(Q):
            gt = gt_pub
        else:
            cp = os.path.join(cache_dir, f'gt_{tag}_n{len(X)}_q{len(Q)}_k{k}.npy')
            gt = ground_truth(X, Q, k, cp, threads=gt_threads)
    else:
        gt = None
    return X, Q, gt, metric
