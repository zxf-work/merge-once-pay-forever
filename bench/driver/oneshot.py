"""F1 one-shot merge driver: two segments -> one merge -> H_1, for the published codes and our operators.

For a dataset prefix of n points and a size ratio r (1 | 10 | 100 = base : incoming):
  (a) the ingestion order is histories.make_order('random', X, n) (the lifecycle driver's order) and the
      two leaves are the first n - n//(r+1) and the last n//(r+1) points of it, each sorted ascending
      (for r = 1 this is exactly histories.make_segments(order, 2), i.e. the R=1 lifecycle split);
      the single merge event is histories.make_history([|A|,|B|], 'sequential')[0] (base = A, incoming = B);
  (b) the segments are written under --run_dir for the external tools: X_perm.fvecs (rows = A ids then
      B ids, so each segment is a contiguous id range for HNSW-Merger's `builds`), A.fvecs, B.fvecs,
      query.fvecs, gt_perm.ivecs (exact 100-NN in that row space) and labelmap.i64 (row -> global id);
  (c) external merges run as child processes at --threads (OMP_NUM_THREADS): HNSW-Merger
      (hm_two_merge: lambda, their defaults), their ES port and NGM/IGTM/CGTM ports (bench/third_party_merge/
      tools/hm_merge.cpp: merge-only wall, process CPU via getrusage, distance calls via their counter,
      peak RSS) and FGIM MGraph / flat FGIM (tools/fgim_bench.cpp); segment indexes for HNSW-Merger are
      built once per run dir with their `builds` (hnswlib 0.8.0 addPoint), FGIM builds its own HNSW inputs;
  (d) every merged graph is exported with global-id labels (<op>.hnswlib stock hnswlib file + <op>.l0csr)
      and evaluated in the harness exactly as bench/driver/lifecycle.py: nq queries, the configured ef
      sweep + adaptive extension, both entry policies (own = hnswlib hierarchy for HNSW-family outputs,
      medoid = layer-0 search from the exact medoid of the prefix), cost = dcs/µs at recall 0.9/0.95/0.99,
      H_1 = cost / cost of a fresh reference over the union: hnswlib (M, ef_c of --hnsw_M/--hnsw_efc, the
      base-graph parameters of HNSW-Merger and of FGIM's HNSW inputs) for HNSW-family outputs, a fresh
      FlatGraph (--deg/--alpha/--ef_c) for flat outputs (FGIM flat, our flat operators);
  (e) our own operators on the same two segments, in-process, with the lifecycle code paths: insert
      (FlatGraph insert_merge), closure (seed_frac, refine), stitch_<p> for p in --stitch_ps, hnsw_insert,
      hnsw_separate (leaf seeds 100+i, fresh seed 0 / 100, closure rng --seed_rng, as lifecycle.py).
One JSON per (src, n, ratio): --out or results/A/<machine>/f1_<src>_n<n>_r<ratio>.json, with
`operators[op] = {merge_dcs, merge_cpu_s, merge_wall_s, peak_rss_mb, H_1 {0.9,0.95,0.99}, label, threads, ...}`
and `references` (the fresh builds). Timings carry the 1-minute load average measured around each run
(`load_avg`); --redo op1,op2 re-runs listed operators into an existing JSON (for low-load timing repeats).

Binaries: bench/third_party_merge/tools/build_third_party.sh -> third_party/build (or $MVI_EXT_BUILD).
Run on cpu:  python bench/driver/oneshot.py --src sift1m --n 100000 \
    --ratio 1 --threads 8 --data_root $DATA_ROOT --run_dir $WORK/f1/sift1m_n100000_r1 --out ... .json

Paper-scale runs (cluster job template runs/big_cluster.sbatch):
  --src bigann10m | bigann100m | deep100m | raw (--base/--queries/--gt); --n defaults to the dataset size. The harness Space
  is float32 for every source (uint8 BigANN is widened once in memory); HNSW-Merger gets X_perm.bvecs for uint8 sources
  (their reader converts to float32), FGIM float32 .fvecs; all segment files are streamed in blocks into --run_dir
  (node-local $WORK), child logs are copied to <out stem>_logs/. --paper_setting [hnsw_merger|fgim] applies the paper
  parameters (section 5: M=32, ef_c=64, lambda=4, contiguous even split, recall@100, efs 100..1000, single-threaded merges |
  M=32, ef_c=200, recall@10); explicit flags win, e.g. --merge_threads 64. --merge_threads = threads of the timed merges
  (inputs and references use --threads). --estimate_only prints the peak-memory model per operator.
"""
import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time

import numpy as np

ROOT = os.environ.get('MB_ROOT') or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (ROOT, os.path.join(ROOT, 'bench', 'python')):
    if p not in sys.path:
        sys.path.insert(0, p)

import mergebench as mb  # noqa: E402
from bench.driver import datasets, histories, metrics  # noqa: E402
from bench.driver.version import harness_version, machine_name  # noqa: E402

T = metrics.TARGETS
HM_OPS = ('hm_two_merge', 'hm_es', 'hm_ngm', 'hm_igtm', 'hm_cgtm')
FGIM_OPS = ('fgim_mgraph', 'fgim_flat')
OUR_OPS = ('insert', 'closure', 'stitch', 'hnsw_insert', 'hnsw_separate')
LABELS = {'hm_two_merge': 'faithful', 'hm_es': 'reimplementation', 'hm_ngm': 'reimplementation',
          'hm_igtm': 'reimplementation', 'hm_cgtm': 'reimplementation', 'fgim_mgraph': 'faithful', 'fgim_flat': 'faithful',
          'insert': 'reimplementation', 'closure': 'proxy', 'stitch': 'proxy', 'hnsw_insert': 'faithful', 'hnsw_separate': 'faithful'}
LABEL_NOTE = {'hm_es': "Lucene/Elasticsearch merge re-implemented on hnswlib by the HNSW-Merger authors (baseline.h)",
              'hm_ngm': 'NGM (Ponomarenko) ported to C++ by the HNSW-Merger authors (baseline2.h, search_ef=40)',
              'hm_igtm': 'IGTM port by the HNSW-Merger authors (jump_ef=40, local_ef=10, next_step_k=6, next_step_ef=6, search_M=40)',
              'hm_cgtm': 'CGTM port by the HNSW-Merger authors (jump_ef=40, local_ef=10, next_step_k=6, search_M=40)',
              'fgim_flat': "FGIM's flat merged graph (no hierarchy; the authors search it from L random entries); evaluated here from the medoid"}
DESC = {'hm_two_merge': 'HNSW-Merger two-index merge (extension.h::HNSWMerger, lambda forward search + lazy backward direct-connect)',
        'hm_es': 'Elasticsearch/Lucene-style merge port shipped with HNSW-Merger', 'hm_ngm': 'Naive Graph Merge port', 'hm_igtm': 'Intra Graph Traversal Merge port',
        'hm_cgtm': 'Cross Graph Traversal Merge port', 'fgim_mgraph': 'FGIM MGraph: cross-query + NN-descent refinement + prune + reverse edges + rebuilt HNSW upper layers',
        'fgim_flat': 'FGIM flat: cross-query + refinement + prune + reverse edges (no hierarchy)',
        'insert': 'FlatGraph insert_merge (insert smaller segment into larger graph)', 'closure': 'union + closure_merge_batched (seed-and-propagate, proxy)',
        'stitch': 'union + stitch_by_search of a fraction p of each side (proxy)', 'hnsw_insert': 'hnswlib 0.8.0 add_items into the larger index',
        'hnsw_separate': 'hnswlib 0.8.0 per-leaf indexes searched separately, top-k merged (no merge)'}
HOME = os.path.expanduser('~')
# HM / FGIM binaries from bench/third_party_merge/tools/build_third_party.sh (default output <package>/third_party/build)
EXT = os.environ.get('MVI_EXT_BUILD') or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                                      'third_party', 'build')


PAPER = {  # the build settings of the published evaluations
    'hnsw_merger': dict(hnsw_M=32, hnsw_efc=64, hm_lambda=4, ratio=1, split='contiguous', k=100, merge_threads=1,
                        efs='100,150,200,300,400,500,600,800,1000', paper_efs='100,200,300,400,500,600,800,1000'),
    'fgim': dict(hnsw_M=32, hnsw_efc=200, ratio=1, split='contiguous', k=10, efs='10,20,30,50,75,100,150,200,300,400',
                 paper_efs='10,20,50,100,200,400'),
}
BIG_N = {'bigann10m': 10_000_000, 'bigann100m': 100_000_000, 'deep10m': 10_000_000, 'deep100m': 100_000_000}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default='sift1m', help="sift1m | siftsmall | a bench/driver/datasets.py name (bigann10m, bigann100m, gist1m, "
                    "...) | deep100m (staged $DATA_ROOT/deep100m/{base.fbin,query.public.10K.fbin,GT_100M_deep-100M}) | raw (--base/--queries/--gt)")
    ap.add_argument('--base', default=None, help='raw: base .fbin (float32) or .u8bin (uint8)')
    ap.add_argument('--queries', default=None, help='raw: queries .fbin / .u8bin / .fvecs')
    ap.add_argument('--gt', default=None, help='raw: ground truth (.npy int [nq,>=k] or big-ann bin) for exactly this base prefix; else exact GT is computed')
    ap.add_argument('--n', type=int, default=None, help='base prefix (default 100000 for sift1m/siftsmall/raw, the dataset size for big sources)')
    ap.add_argument('--nq', type=int, default=1000)
    ap.add_argument('--data_root', default='data')
    ap.add_argument('--ratio', type=int, default=1, help='size ratio base:incoming (1, 10, 100)')
    ap.add_argument('--split', default='random', choices=['random', 'contiguous'],
                    help="random = histories.make_order('random') (the F1/lifecycle protocol); contiguous = id ranges [0,cut), [cut,n) "
                    "(the papers' own split: HNSW-Merger lrange/rrange, FGIM Matrix::split)")
    ap.add_argument('--threads', type=int, default=8, help='threads for input builds, references and (by default) merges')
    ap.add_argument('--merge_threads', type=int, default=None, help='threads of the timed merge (externals and ours); default --threads')
    ap.add_argument('--k', type=int, default=10, help='recall@k of the evaluation curves (H_1 targets are recall@k)')
    ap.add_argument('--paper_efs', default='', help='efs at which recall@k is also reported as recall_at_paper_ef (must be in --efs)')
    ap.add_argument('--paper_setting', nargs='?', const='hnsw_merger', default=None, choices=sorted(PAPER),
                    help='hnsw_merger (flag alone): M=32, ef_c=64, lambda=4, even two-way split, recall@100, efs 100..1000, single-threaded '
                    'merges; fgim: M=32, ef_c=200, recall@10. Explicit flags override these values.')
    ap.add_argument('--estimate_only', action='store_true', help='print the peak-memory estimate per operator and exit (no data loaded)')
    ap.add_argument('--d', type=int, default=None, help='--estimate_only: dimension (default from --src)')
    ap.add_argument('--ops', '--operators', dest='ops',
                    default='hm_two_merge,hm_es,hm_ngm,hm_igtm,hm_cgtm,fgim_mgraph,fgim_flat,insert,closure,stitch,hnsw_insert,hnsw_separate')
    ap.add_argument('--redo', default='', help='comma list of operators to re-run into an existing --out JSON (others kept)')
    ap.add_argument('--run_dir', required=True, help='directory for segment files, external indexes, exports and child logs')
    ap.add_argument('--out', default=None)
    ap.add_argument('--keep_exports', action='store_true', help='keep <op>.hnswlib and their-format index files (large at 1M)')
    ap.add_argument('--export_graphs', action='store_true', help='write layer-0 CSR (.l0csr, global ids, same layout as the external '
                    'exports) of the fresh references and of our operators into <run_dir>/graph_output/ (ref_hnsw_fresh, ref_flat_fresh, '
                    'insert, closure, stitch_<p>, hnsw_insert); references are rebuilt if their export is missing')
    # harness parameters (lifecycle defaults)
    ap.add_argument('--deg', type=int, default=32)
    ap.add_argument('--alpha', type=float, default=1.2)
    ap.add_argument('--ef_c', type=int, default=100)
    ap.add_argument('--hnsw_M', type=int, default=16)
    ap.add_argument('--hnsw_efc', type=int, default=100)
    ap.add_argument('--hnsw_kernel', default='hnswlib')
    ap.add_argument('--seed_frac', type=float, default=0.05)
    ap.add_argument('--refine', type=int, default=0)
    ap.add_argument('--stitch_ps', default='0.1,0.25')
    ap.add_argument('--seed_rng', type=int, default=5)
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--efs', default='10,20,30,50,75,100,150,200,300,400')
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--recall_ceiling', type=float, default=0.995)
    ap.add_argument('--ef_max', type=int, default=3000)
    ap.add_argument('--eval_entries', default='both', choices=['own', 'medoid', 'both'])
    # external tools
    ap.add_argument('--hm_lambda', type=int, default=4)
    ap.add_argument('--hm_builds', default=next((p for p in (f'{EXT}/hm/builds_faithful', f'{EXT}/hm/builds')
                                                 if os.path.exists(p)), f'{EXT}/hm/builds_faithful'),
                    help='their build_index.cpp binary (cpu: builds_faithful = their Makefile flags; cluster: builds = -O3 -march=native)')
    ap.add_argument('--hm_merge', default=f'{EXT}/hm/hm_merge')
    ap.add_argument('--fgim_bench', default=f'{EXT}/fgim/fgim_bench')
    ap.add_argument('--time_bin', default='/usr/bin/time')
    ap.add_argument('--machine', default=None)
    ap.add_argument('--log_dir', default=None, help='copy child logs/configs here (default <out stem>_logs/ when --run_dir is node-local)')
    a = ap.parse_args(argv)
    toks = sys.argv[1:] if argv is None else list(argv)
    given = {t.split('=')[0].lstrip('-') for t in toks if t.startswith('--')}
    if 'operators' in given:
        given.add('ops')
    if a.paper_setting:
        for k, v in PAPER[a.paper_setting].items():
            if k not in given:
                setattr(a, k, v)
    if a.merge_threads is None:
        a.merge_threads = a.threads
    if a.n is None:
        a.n = BIG_N.get(a.src, 100000)
    return a


def cpu_s():
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == 'darwin' else r / 2**10


def loadavg():
    try:
        return list(os.getloadavg())
    except OSError:
        return None


def write_vecs(path, X, dtype):
    X = np.ascontiguousarray(X, dtype=dtype)
    hdr = np.full((len(X), 1), X.shape[1], dtype=np.int32)
    np.hstack([hdr, X.view(np.int32)]).tofile(path)


def write_rows(path, X, rows, fmt, block=1 << 20):
    """Stream X[rows] to an .fvecs (float32) or .bvecs (uint8: int32 d then d bytes per row) file in blocks
    (never a full copy of X[rows]; the 1M path above writes the same bytes for .fvecs)."""
    d = X.shape[1]
    with open(path + '.part', 'wb') as f:
        for s in range(0, len(rows), block):
            xb = X[np.asarray(rows[s:s + block])]
            if fmt == 'bvecs':
                rec = np.empty((len(xb), 4 + d), dtype=np.uint8)
                rec[:, :4] = np.frombuffer(np.int32(d).tobytes(), dtype=np.uint8)
                rec[:, 4:] = xb
            else:
                rec = np.empty((len(xb), 1 + d), dtype=np.float32)
                rec[:, 0] = np.int32(d).view(np.float32)
                rec[:, 1:] = xb
            rec.tofile(f)
    os.replace(path + '.part', path)


def medoid_of(X, block=1 << 20):
    """argmin ||x - mean||^2, block-wise in float64/float32 (same result as the 1M one-shot expression)."""
    if len(X) <= block:
        mean = X.astype(np.float64).mean(0).astype(np.float32)
        return int(np.argmin(((X - mean) ** 2).sum(1)))
    acc = np.zeros(X.shape[1], dtype=np.float64)
    for s in range(0, len(X), block):
        acc += X[s:s + block].astype(np.float64).sum(0)
    mean = (acc / len(X)).astype(np.float32)
    best, arg = np.inf, -1
    for s in range(0, len(X), block):
        dd = ((X[s:s + block].astype(np.float32) - mean) ** 2).sum(1)
        j = int(np.argmin(dd))
        if dd[j] < best:
            best, arg = float(dd[j]), s + j
    return arg


def load_input(a, gt_k):
    """(X float32, Q float32, gt int64 [nq, >=k] or None, source dtype) for every --src. The harness Space is float32 for all
    sources: the published tools compute in float32 (HNSW-Merger converts .bvecs to float on read, FGIM reads float only),
    and their merged files hold float32 vectors, so every graph of a run is searched with the same kernel."""
    src, n, nq = a.src, a.n, a.nq
    if src in ('sift1m', 'sift', 'siftsmall'):
        X, Q, gt, _ = datasets.load(src, n, nq, data_root=a.data_root)       # gt = exact 10-NN (the 1M behaviour)
        return X, Q, gt, 'float32'
    if src == 'deep100m' or src == 'raw':
        if src == 'deep100m':
            dd = os.path.join(a.data_root, 'deep100m')
            base, qp = os.path.join(dd, 'base.fbin'), os.path.join(dd, 'query.public.10K.fbin')
            gtp = os.path.join(dd, 'GT_100M_deep-100M') if n == 100_000_000 else None   # published GT only for the full 100M prefix
        else:
            if not a.base or not a.queries:
                raise SystemExit('--src raw needs --base and --queries')
            base, qp, gtp = a.base, a.queries, a.gt
        u8 = base.endswith('.u8bin')
        X = datasets.read_bin_prefix(base, n, np.uint8 if u8 else np.float32, keep_dtype=u8)
        if qp.endswith('.fvecs'):
            Q = datasets.read_fvecs(qp, nq)
        else:
            Q = datasets.read_bin_prefix(qp, nq, np.uint8 if qp.endswith('.u8bin') else np.float32)
        gt = None
        if gtp:
            gt = np.load(gtp)[:len(Q)].astype(np.int64) if gtp.endswith('.npy') else datasets.read_gt_bin(gtp, len(Q))[0]
            if gt.shape[1] < gt_k:
                gt = None
        if gt is None:
            gt = datasets.ground_truth(X, Q, gt_k, None, threads=a.threads)
        dt = 'uint8' if u8 else 'float32'
    else:
        dt = 'uint8' if src.startswith('bigann') else 'float32'
        X, Q, gt, _metric = datasets.load_dataset(src, n, nq, a.data_root, k=gt_k, gt_threads=a.threads, dtype=dt)
    if X.dtype != np.float32:   # widen block-wise into one float32 array (exact for uint8)
        Xf = np.empty(X.shape, dtype=np.float32)
        for s in range(0, len(X), 1 << 22):
            Xf[s:s + (1 << 22)] = X[s:s + (1 << 22)]
        X = Xf
    return np.ascontiguousarray(X), np.ascontiguousarray(Q, dtype=np.float32), gt, dt


def estimate_memory(n, d, M, threads, merge_threads, src_dtype='uint8'):
    """Peak-RSS model (GB) per operator: the harness process (float32 X always resident) plus the child process at its
    peak. Per-element sizes: stock hnswlib level 0 = 4+8M (links) + 4d (vector) + 8 (label), ~100 B overhead (lock, label
    map, level, pointer), upper layers ~ (4+4M)/(M-1); HNSW-Merger's fork adds 8M B of stored edge distances (level 0) and
    the same for upper layers; visited lists 2 B x n per thread. FGIM: 3 float32 copies of the vectors (full base, the two
    inputs, the aggregated merged dataset) + per-node std::vector/mutex graphs, calibrated on the SIFT1M M=16 run
    (4269 MB = 1.54 GB vectors + 2.73 KB/node), scaled linearly in M."""
    G = 1e9
    vec = 4 * d
    up = (4 + 4 * M) / max(M - 1, 1)
    stock = 4 + 8 * M + vec + 8 + 100 + up
    fork = stock + 8 * M + up
    X = n * vec / G
    # their `builds` reads the whole base file: .bvecs -> uint8 image + float32 copy; .fvecs -> float32 image
    read = n * ((d + 4) + vec if src_dtype == 'uint8' else vec + 4) / G
    rows = {}
    rows['harness (X float32 resident)'] = (X, 0.0)
    rows['hm build (one half, their builds)'] = (X, read + n / 2 * fork / G + threads * 2 * n / 2 / G)
    rows['hm_two_merge child'] = (X, 2 * n * fork / G + merge_threads * 2 * n / G + n * 104 / G)
    rows['hm_es/ngm/igtm/cgtm child (1 thread)'] = (X, 2 * n * fork / G + 2 * n / G + n * 104 / G)
    rows['eval of an hnswlib export'] = (X, n * stock / G)   # in-process
    rows['hnsw_insert (ours, in-process)'] = (X, 1.5 * n * stock / G + n / 2 * (4 + 8 * M + vec + 8) / G + merge_threads * 2 * n / G)
    rows['reference hnswlib rebuild'] = (X, n * stock / G + threads * 2 * n / G)
    rows['fgim_mgraph child'] = (X, 3 * n * vec / G + n * 2730 * (M / 16) / G)
    return {k: {'harness_gb': round(h, 1), 'other_gb': round(c, 1), 'total_gb': round(h + c, 1)} for k, (h, c) in rows.items()}


def read_l0csr(path):
    with open(path, 'rb') as f:
        n = int(np.fromfile(f, np.int64, 1)[0])
        indptr = np.fromfile(f, np.int64, n + 1)
        indices = np.fromfile(f, np.int32, int(indptr[-1]))
        entry = int(np.fromfile(f, np.int64, 1)[0])
        levels = np.fromfile(f, np.int32, n)
    return n, indptr, indices, entry, levels


class SeparateIndex:
    """'Search separately' baseline (copied from lifecycle.py): hnswlib leaf indexes over disjoint id sets."""
    supports_entries = False

    def __init__(self, indexes, n):
        self.indexes, self.n = list(indexes), n

    def search_batch(self, Q, ef, k, entries=None, threads=1):
        return mb.search_separate(Q, ef, k, self.indexes, threads)

    def n_edges(self):
        return sum(h.n_edges() for h in self.indexes)


def run_child(cmd, log_path, env=None, time_bin='/usr/bin/time'):
    """Run a command, capture stdout+stderr to log_path, return (wall, cpu, peak rss MB, stdout text)."""
    tf = log_path + '.time'
    use_time = bool(time_bin) and os.access(time_bin, os.X_OK)
    full = ([time_bin, '-f', '%e %U %S %M', '-o', tf] if use_time else []) + cmd
    e = dict(os.environ)
    e.update(env or {})
    t0 = time.time()
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    with open(log_path, 'w') as lf:
        lf.write('$ ' + ' '.join(cmd) + '\n')
        lf.flush()
        p = subprocess.run(full, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=e, text=True)
        lf.write(p.stdout)
    wall = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f'child failed rc={p.returncode}: {" ".join(cmd)} (log {log_path}; tail: {p.stdout[-800:]})')
    if use_time:
        parts = open(tf).read().split()[-4:]
        return {'child_wall_s': float(parts[0]), 'child_cpu_s': float(parts[1]) + float(parts[2]),
                'child_peak_rss_mb': float(parts[3]) / 1024.0, 'wall_incl_startup_s': wall}, p.stdout
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)   # fallback without /usr/bin/time: maxrss = largest child so far
    return {'child_wall_s': wall, 'child_cpu_s': (r1.ru_utime + r1.ru_stime) - (r0.ru_utime + r0.ru_stime),
            'child_peak_rss_mb': r1.ru_maxrss / 1024.0, 'wall_incl_startup_s': wall, 'time_bin': 'getrusage fallback'}, p.stdout


def main(argv=None):
    a = parse_args(argv)
    machine = a.machine or machine_name()
    ops = [o.strip() for o in a.ops.split(',') if o.strip()]
    redo = {o.strip() for o in a.redo.split(',') if o.strip()}
    stitch_ps = [float(x) for x in a.stitch_ps.split(',') if x.strip()]
    efs = tuple(int(x) for x in a.efs.split(','))
    paper_efs = [int(x) for x in a.paper_efs.split(',') if x.strip()]
    n, r = a.n, a.ratio
    mt = a.merge_threads
    if a.estimate_only:
        d = a.d or {'bigann10m': 128, 'bigann100m': 128, 'deep10m': 96, 'deep100m': 96, 'sift1m': 128, 'gist1m': 960}.get(a.src, 128)
        est = estimate_memory(n, d, a.hnsw_M, a.threads, mt, 'uint8' if a.src.startswith('bigann') else 'float32')
        print(f'peak-RSS estimate (GB) src={a.src} n={n:,} d={d} M={a.hnsw_M} threads={a.threads} merge_threads={mt}')
        for k_, v in est.items():
            print(f'  {k_:40s} harness {v["harness_gb"]:7.1f} + other {v["other_gb"]:7.1f} = {v["total_gb"]:7.1f}')
        return 0
    mb.set_num_threads(a.threads)
    os.makedirs(a.run_dir, exist_ok=True)
    out = a.out or os.path.join(ROOT, 'results', 'A', machine, f'f1_{a.src}_n{n}_r{r}.json')
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    log_dir = a.log_dir or (os.path.splitext(out)[0] + '_logs' if os.path.abspath(a.run_dir) != os.path.dirname(os.path.abspath(out)) else None)
    gt_k = max(100, a.k)

    t_load = time.time()
    X, Q, gt_full, src_dtype = load_input(a, gt_k)
    Q = np.ascontiguousarray(Q[:a.nq], dtype=np.float32)
    gt_full = np.asarray(gt_full[:len(Q)])
    d = X.shape[1]
    big = n > 2_000_000 or src_dtype != 'float32' or a.src not in ('sift1m', 'sift', 'siftsmall')
    order = histories.make_order('random', X, n) if a.split == 'random' else np.arange(n)
    cut = n - n // (r + 1)
    A_ids, B_ids = np.sort(order[:cut]).astype(np.int64), np.sort(order[cut:]).astype(np.int64)
    if r == 1 and a.split == 'random':
        s2 = histories.make_segments(order, 2)
        assert np.array_equal(s2[0], A_ids) and np.array_equal(s2[1], B_ids)
    event = histories.make_history([len(A_ids), len(B_ids)], 'sequential')[0]
    ids_all = np.arange(n, dtype=np.int64)
    sp = mb.Space(X)
    policies = ['own', 'medoid'] if a.eval_entries == 'both' else [a.eval_entries]
    medoid = medoid_of(X)
    print(f'loaded {a.src} n={n} d={d} (source {src_dtype}, harness float32) nq={len(Q)} k={a.k} in {time.time()-t_load:.1f}s; '
          f'ratio 1:{r} -> |A|={len(A_ids)} |B|={len(B_ids)}; machine={machine} threads={a.threads} merge_threads={mt} '
          f'paper_setting={a.paper_setting} load={loadavg()} harness={harness_version()} medoid={medoid}', flush=True)

    # ---- (b) files for the external tools (cached in run_dir) ----
    # HNSW-Merger's `builds` reads .fvecs or .bvecs (uint8, converted to float32 on read; its hnswlib fork is float-only);
    # FGIM reads float32 .fvecs/.fbin only. uint8 sources therefore go to HNSW-Merger as X_perm.bvecs (exact, 4x smaller)
    # and to FGIM as float32 .fvecs; FGIM's files are written only when an FGIM operator is requested.
    perm = np.concatenate([A_ids, B_ids])            # row i of X_perm = global id perm[i]
    hm_fmt = 'bvecs' if src_dtype == 'uint8' else 'fvecs'
    files = {k: os.path.join(a.run_dir, v) for k, v in dict(X='X_perm.fvecs', A='A.fvecs', B='B.fvecs', Q='query.fvecs',
                                                          GT='gt_perm.ivecs', MAP='labelmap.i64', HX=f'X_perm.{hm_fmt}').items()}
    need = ['Q', 'GT', 'MAP']
    if any(o in HM_OPS for o in ops):
        need.append('HX')
    if any(o in FGIM_OPS for o in ops) or not big:
        need += ['X', 'A', 'B']
    if not big and not all(os.path.exists(files[k]) for k in ('X', 'A', 'B', 'Q', 'GT', 'MAP')):
        t0 = time.time()                             # the 1M path, unchanged
        write_vecs(files['X'], X[perm], np.float32)
        write_vecs(files['A'], X[A_ids], np.float32)
        write_vecs(files['B'], X[B_ids], np.float32)
        write_vecs(files['Q'], Q, np.float32)
        inv = np.empty(n, dtype=np.int64)
        inv[perm] = np.arange(n)
        g100, _ = datasets.brute_force_knn(X, Q, 100)
        write_vecs(files['GT'], inv[g100].astype(np.int32), np.int32)
        perm.astype(np.int64).tofile(files['MAP'])
        print(f'segment files written to {a.run_dir} in {time.time()-t0:.1f}s', flush=True)
    elif big:
        t0 = time.time()
        if gt_full.shape[1] < gt_k:
            gt_full = datasets.ground_truth(X, Q, gt_k, None, threads=a.threads)
        for k_ in need:
            if os.path.exists(files[k_]):
                continue
            if k_ == 'HX':
                write_rows(files['HX'], X, perm, hm_fmt)
            elif k_ in ('X', 'A', 'B'):
                write_rows(files[k_], X, {'X': perm, 'A': A_ids, 'B': B_ids}[k_], 'fvecs')
            elif k_ == 'Q':
                write_vecs(files['Q'], Q, np.float32)
            elif k_ == 'GT':
                inv = np.empty(n, dtype=np.int64)
                inv[perm] = np.arange(n)
                write_vecs(files['GT'], inv[gt_full[:, :100]].astype(np.int32), np.int32)
                del inv
            elif k_ == 'MAP':
                perm.astype(np.int64).tofile(files['MAP'])
        print(f'segment files {need} in {a.run_dir} ready in {time.time()-t0:.1f}s', flush=True)
    if gt_full.shape[1] < a.k:   # e.g. --k 100 on sift1m: exact GT at k
        gt_full = datasets.brute_force_knn(X, Q, a.k)[0]

    # ---- result container ----
    res = {}
    if os.path.exists(out) and redo:
        res = json.load(open(out))
        print(f'redo {sorted(redo)} into existing {out}', flush=True)
    res.update({'src': a.src, 'n': n, 'ratio': r, 'nq': len(Q), 'd': d, 'sizes': [len(A_ids), len(B_ids)], 'event': event,
                'order': a.split, 'medoid': medoid, 'R': a.deg, 'alpha': a.alpha, 'ef_c': a.ef_c,
                'hnsw': {'version': '0.8.0', 'M': a.hnsw_M, 'ef_construction': a.hnsw_efc, 'kernel': a.hnsw_kernel},
                'seed_frac': a.seed_frac, 'refine': a.refine, 'stitch_ps': stitch_ps, 'hm_lambda': a.hm_lambda,
                'efs': list(efs), 'recall_ceiling': a.recall_ceiling, 'ef_max': a.ef_max, 'targets': [str(t) for t in T],
                'eval_entries': a.eval_entries, 'threads': a.threads, 'merge_threads': mt, 'k': a.k, 'paper_setting': a.paper_setting,
                'paper_efs': paper_efs, 'source_dtype': src_dtype, 'space_dtype': 'float32', 'run_dir': a.run_dir, 'machine': machine, 'platform': platform.platform(),
                'harness_version': harness_version(), 'openmp': bool(mb.has_openmp), 'load_avg_start': loadavg(),
                'args': vars(a), 'command': ' '.join(sys.argv), 'started': time.strftime('%Y-%m-%d %H:%M:%S')})
    res.setdefault('operators', {})
    res.setdefault('references', {})
    res.setdefault('segment_builds', {})

    def dump():
        res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
        json.dump(res, open(out, 'w'), indent=1)

    def save_logs():
        """Copy the child logs/configs out of a node-local run_dir (it is removed with $WORK)."""
        if not log_dir:
            return
        import shutil
        os.makedirs(log_dir, exist_ok=True)
        for f in os.listdir(a.run_dir):
            if f.endswith(('.log', '.cfg', '.time')):
                shutil.copy2(os.path.join(a.run_dir, f), os.path.join(log_dir, f))

    # ---- evaluation (lifecycle protocol) ----
    KEYS = {'own': ('curve', 'cost', 'cost_us', 'efs_used'), 'medoid': ('curve_medoid', 'cost_medoid', 'cost_us_medoid', 'efs_used_medoid')}
    HKEYS = {'own': ('H_1', 'H_1_us', 'fresh_cost'), 'medoid': ('H_1_medoid', 'H_1_us_medoid', 'fresh_cost_medoid')}

    def evaluate(g, own_entry=None):
        """own_entry: None = the graph's native search (hnswlib hierarchy / FlatGraph entries); an int = that node."""
        ev = {}
        for pol in policies:
            if pol == 'medoid' and not getattr(g, 'supports_entries', True):
                continue
            if pol == 'own':
                entries = None if own_entry is None else np.array([own_entry], dtype=np.int64)
            else:
                entries = np.array([medoid], dtype=np.int64)
            curve = metrics.eval_curve(g, Q, gt_full, a.k, efs, entries=entries, repeats=a.repeats,
                                       recall_ceiling=a.recall_ceiling, ef_max=a.ef_max)
            cost, cost_us = metrics.costs_at(curve, T)
            ev[pol] = (curve, cost, cost_us)
        return ev

    def fields(ev):
        o = {}
        for pol, (curve, cost, cost_us) in ev.items():
            kc, kcost, kus, ke = KEYS[pol]
            o[kc], o[kcost], o[kus], o[ke] = curve, cost, cost_us, [c[0] for c in curve]
            # reachability diagnostic: the best recall of the sweep and the recall at the largest ef evaluated
            best = max(curve, key=lambda c: c[1])
            sfx = '' if pol == 'own' else '_medoid'
            o['recall_max' + sfx], o['ef_at_recall_max' + sfx] = best[1], best[0]
            o['recall_at_last_ef' + sfx], o['last_ef' + sfx] = curve[-1][1], curve[-1][0]
            if paper_efs:   # recall@k at the paper's search efs (single-threaded hierarchy search, own policy)
                o['recall_at_paper_ef' + sfx] = {str(c[0]): c[1] for c in curve if c[0] in paper_efs}
        return o

    def h_ratio(cost, ref):
        return {k: (cost[k] / ref[k] if ref.get(k) and ref[k] == ref[k] else float('nan')) for k in cost}

    def h_fields(ev, ref):
        o = {}
        for pol, (curve, cost, cost_us) in ev.items():
            kcost = KEYS[pol][1]
            if kcost not in ref:
                continue
            kh, khus, kfc = HKEYS[pol]
            o[kh], o[khus], o[kfc] = h_ratio(cost, ref[kcost]), h_ratio(cost_us, ref[KEYS[pol][2]]), ref[kcost]
        return o

    def fmt(row):
        c = row.get('cost') or row.get('cost_medoid')
        s = ' '.join(f'dcs@{t}={c[str(t)]:6.0f}' for t in T)
        if 'H_1' in row:
            s += ' | H_1 ' + ' '.join(f'@{t}={row["H_1"][str(t)]:.3f}' for t in T)
        if 'H_1_medoid' in row:
            s += ' | H_med ' + ' '.join(f'@{t}={row["H_1_medoid"][str(t)]:.3f}' for t in T)
        return s

    # ---- graph exports (same .l0csr layout and global ids as the external exports) ----
    gdir = os.path.join(a.run_dir, 'graph_output')

    def export_graph(name, g, kind):
        if not a.export_graphs or not hasattr(g, 'to_csr'):
            return
        os.makedirs(gdir, exist_ok=True)
        ip, ix = g.to_csr()
        ip, ix = np.asarray(ip, dtype=np.int64), np.asarray(ix, dtype=np.int32)
        if kind == 'hnsw':
            lv = np.asarray(g.levels(), dtype=np.int32)
            entry = int(g.entry_point())
        else:
            lv = np.where(np.asarray(g.present()) > 0, 0, -1).astype(np.int32)
            ent = np.asarray(g.entries)
            entry = int(ent[0]) if len(ent) else -1
        nn = np.int64(len(ip) - 1)
        with open(os.path.join(gdir, name + '.l0csr'), 'wb') as f:
            nn.tofile(f); ip.tofile(f); ix.tofile(f); np.int64(entry).tofile(f); lv.tofile(f)
        print(f'  exported {name}.l0csr (n={nn} nnz={ip[-1]:,} entry={entry})', flush=True)

    # ---- fresh references over the union ----
    def reference(kind):
        key = 'hnsw_fresh' if kind == 'hnsw' else 'flat_fresh'
        have_export = (not a.export_graphs) or os.path.exists(os.path.join(gdir, f'ref_{key}.l0csr'))
        if key in res['references'] and 'cost' in res['references'][key] and have_export:
            return res['references'][key]
        # run_dir sidecar: a second invocation on the same run_dir (e.g. a single-threaded merge after a 64-thread one,
        # different --out) reuses the reference if every parameter that defines it is identical
        side = os.path.join(a.run_dir, f'ref_{key}.json')
        skey = {'src': a.src, 'n': n, 'nq': len(Q), 'k': a.k, 'efs': list(efs), 'recall_ceiling': a.recall_ceiling, 'ef_max': a.ef_max,
                'policies': policies, 'M': a.hnsw_M, 'efc': a.hnsw_efc, 'R': a.deg, 'alpha': a.alpha, 'ef_c': a.ef_c, 'threads': a.threads,
                'kernel': a.hnsw_kernel}
        if have_export and os.path.exists(side):
            j = json.load(open(side))
            if j.get('key') == skey:
                res['references'][key] = {**j['ref'], 'reused_from': side}
                print(f'  reference[{key}] reused from {side}', flush=True)
                dump()
                return res['references'][key]
        la = loadavg()
        c0, t0, u0 = sp.dcs(), time.time(), cpu_s()
        if kind == 'hnsw':
            g = mb.HnswIndex(sp, a.hnsw_M, a.hnsw_efc, n, 100, a.hnsw_kernel, False)
            dcs = int(g.add_items(ids_all, a.threads))
        else:
            mb.set_change_epoch(0)
            g = mb.FlatGraph.build(sp, ids_all, a.deg, a.alpha, a.ef_c, 0, threads=a.threads, batch=a.batch)
            dcs = int(sp.dcs() - c0)
        wall, cpu = time.time() - t0, cpu_s() - u0
        ev = evaluate(g)
        ref = {'kind': kind, 'label': 'faithful' if kind == 'hnsw' else 'reimplementation', 'threads': a.threads, 'merge_dcs': dcs,
               'merge_wall_s': wall, 'merge_cpu_s': cpu, 'peak_rss_mb': peak_rss_mb(), 'load_avg': la, 'edges': g.n_edges(),
               'avg_degree': g.n_edges() / n, 'size': n, **fields(ev)}
        res['references'][key] = ref
        print(f'  reference[{key}]: build_dcs={dcs:,} wall={wall:.1f}s cpu={cpu:.1f}s edges={g.n_edges():,} {fmt(ref)}', flush=True)
        export_graph(f'ref_{key}', g, kind)
        json.dump({'key': skey, 'ref': ref}, open(side, 'w'))
        dump()
        return ref

    # ---- external inputs ----
    hm_idx = {k: os.path.join(a.run_dir, f'hm_{k}.hnsw') for k in ('A', 'B')}

    def hm_inputs():
        if all(os.path.exists(p) for p in hm_idx.values()) and 'hm' in res['segment_builds']:
            return
        side = os.path.join(a.run_dir, 'hm_inputs.json')
        skey = {'src': a.src, 'n': n, 'ratio': r, 'split': a.split, 'M': a.hnsw_M, 'efc': a.hnsw_efc, 'format': hm_fmt}
        if all(os.path.exists(p) for p in hm_idx.values()) and os.path.exists(side):
            j = json.load(open(side))
            if j.get('key') == skey:
                res['segment_builds']['hm'] = {**j['rows'], 'reused_from': side}
                print(f'  hm inputs reused from {side}', flush=True)
                dump()
                return
        rows = {}
        for k, lo, hi in (('A', 0, len(A_ids)), ('B', len(A_ids), n)):
            cfg = os.path.join(a.run_dir, f'hm_build_{k}.cfg')
            open(cfg, 'w').write(f'dim = {d}\nmax_elements = {hi - lo}\nnb = {n}\nM = {a.hnsw_M}\nef_construction = {a.hnsw_efc}\n'
                                 f'lrange = {lo}\nrrange = {hi}\nbase_filepath = {files["HX"]}\nindex_path = {hm_idx[k]}\n')
            la = loadavg()
            m, txt = run_child([a.hm_builds, cfg], os.path.join(a.run_dir, f'hm_build_{k}.log'),
                               {'OMP_NUM_THREADS': str(a.threads), 'OMP_DYNAMIC': 'false'}, a.time_bin)
            build_s = next((float(l.split('s]')[0].strip('[')) for l in txt.splitlines() if 'build index' in l), None)
            dcs = next((int(l.split('=')[1]) for l in txt.splitlines() if l.startswith('distance calls')), None)
            rows[k] = {'size': hi - lo, 'build_wall_s': build_s, 'build_dcs': dcs, 'threads': a.threads, 'load_avg': la, 'format': hm_fmt, **m}
            print(f'  hm build {k}: size={hi-lo} wall={build_s}s dcs={dcs:,} rss={m["child_peak_rss_mb"]:.0f}MB', flush=True)
        res['segment_builds']['hm'] = {'tool': 'HNSW-Merger builds (hnswlib 0.8.0 addPoint, their binary)', **rows}
        json.dump({'key': skey, 'rows': res['segment_builds']['hm']}, open(side, 'w'))
        save_logs()
        dump()

    def finish_external(op, prefix, meta, kind, own_entry=None):
        """Load an export, evaluate, compute H_1 against the matching fresh reference, record the row."""
        la = loadavg()
        if kind == 'hnsw':
            g = mb.HnswIndex.load(sp, prefix + '.hnswlib', a.hnsw_kernel)
            ev = evaluate(g)
            nn, ip, ix, entry, lv = read_l0csr(prefix + '.l0csr')
            edges, maxlevel = int(ip[-1]), int(lv.max())
        else:
            nn, ip, ix, entry, lv = read_l0csr(prefix + '.l0csr')
            present = (lv >= 0).astype(np.uint8)
            ent = medoid if entry < 0 else entry
            g = mb.FlatGraph.from_csr(sp, ip, ix, present, np.array([ent], np.int64), R=max(a.deg, int(np.diff(ip).max())), alpha=a.alpha)
            ev = evaluate(g, own_entry=ent)
            edges, maxlevel = int(ip[-1]), 0
        ref = reference(kind)
        row = {'operator': op, 'label': LABELS[op], 'label_note': LABEL_NOTE.get(op), 'description': DESC[op], 'kind': kind,
               'external': True, 'threads': meta.get('threads', mt), 'build_threads': a.threads, 'merge_dcs': meta.get('merge_dcs'), 'merge_cpu_s': meta.get('merge_cpu_s'),
               'merge_wall_s': meta.get('merge_wall_s'), 'peak_rss_mb': meta.get('peak_rss_mb'), 'load_avg': meta.get('load_avg', la),
               'edges': edges, 'avg_degree': edges / n, 'maxlevel': maxlevel, 'entry': int(entry), 'reference': ref['kind'],
               'tool_meta': meta, **fields(ev), **h_fields(ev, ref)}
        if kind == 'flat' and entry < 0:
            row['own_entry_policy'] = 'medoid (export has no entry point)'
        res['operators'][op] = row
        print(f'  {op}: merge_dcs={row["merge_dcs"]} wall={row["merge_wall_s"]}s cpu={row["merge_cpu_s"]}s rss={row["peak_rss_mb"]}MB '
              f'avgdeg={row["avg_degree"]:.1f} {fmt(row)}', flush=True)
        if not a.keep_exports:
            for suf in ('.hnswlib', '.theirs.hnsw'):
                if os.path.exists(prefix + suf):
                    os.remove(prefix + suf)
        dump()

    def run_hm(op):
        hm_inputs()
        method = op[3:]
        prefix = os.path.join(a.run_dir, op)
        la = loadavg()
        cmd = [a.hm_merge, method, hm_idx['A'], hm_idx['B'], str(d), prefix, '--lambda', str(a.hm_lambda), '--labelmap', files['MAP']]
        m, txt = run_child(cmd, prefix + '.log', {'OMP_NUM_THREADS': str(mt), 'OMP_DYNAMIC': 'false'}, a.time_bin)
        meta = json.loads(next(l for l in txt.splitlines() if l.startswith('{')))
        meta.update(m)
        meta['load_avg'] = la
        if method != 'two_merge':
            meta['threads'] = 1   # ES/NGM/IGTM/CGTM are single-threaded by construction
        save_logs()
        finish_external(op, prefix, meta, 'hnsw')

    def run_fgim(op):
        mode = 'mgraph' if op == 'fgim_mgraph' else 'fgim'
        prefix = os.path.join(a.run_dir, op)
        la = loadavg()
        cmd = [a.fgim_bench, mode, files['X'], files['Q'], files['GT'], files['A'], files['B'], str(a.hnsw_M), str(a.hnsw_efc),
               str(a.threads), str(mt), prefix, 'none', files['MAP']]
        m, txt = run_child(cmd, prefix + '.log', {'OMP_NUM_THREADS': str(mt), 'OMP_DYNAMIC': 'false'}, a.time_bin)
        meta = json.loads(next(l for l in txt.splitlines() if l.startswith('{')))
        meta.update(m)
        meta['load_avg'] = la
        builds = [float(l.split(':')[1].split('s')[0]) for l in txt.splitlines() if l.startswith('build ')]
        meta['input_build_wall_s'] = builds
        stages = {k: float(l.split(':')[1].strip().rstrip('s')) for l in txt.splitlines() for k in
                  ('Cross query time', 'Iterative update time', 'Pruning time', 'Adding reverse edge time', 'Reconstruct time') if k in l}
        meta['stages_s'] = stages
        meta['threads'] = mt
        save_logs()
        res['segment_builds'].setdefault('fgim', {})[op] = {'tool': "FGIM's own hnsw::HNSW (M, efc as --hnsw_M/--hnsw_efc)", 'build_wall_s': builds,
                                                            'threads': a.threads}
        finish_external(op, prefix, meta, 'hnsw' if mode == 'mgraph' else 'flat')

    # ---- our operators (lifecycle code paths) ----
    flat_leaves = {}

    def build_flat(ids, seed, epoch):
        mb.set_change_epoch(epoch)
        c0, t0, u0 = sp.dcs(), time.time(), cpu_s()
        g = mb.FlatGraph.build(sp, ids, a.deg, a.alpha, a.ef_c, seed, threads=a.threads, batch=a.batch)
        return g, int(sp.dcs() - c0), time.time() - t0, cpu_s() - u0

    def build_hnsw(ids, seed):
        t0, u0 = time.time(), cpu_s()
        h = mb.HnswIndex(sp, a.hnsw_M, a.hnsw_efc, len(ids), seed, a.hnsw_kernel, False)
        dcs = int(h.add_items(ids, a.threads))
        return h, dcs, time.time() - t0, cpu_s() - u0

    def flat_leaf_graphs():
        if not flat_leaves:
            each = []
            for i, s in enumerate((A_ids, B_ids)):
                g, dcs, w, u = build_flat(s, 100 + i, 0)
                flat_leaves[i] = g
                each.append({'size': len(s), 'build_dcs': dcs, 'build_wall_s': w, 'build_cpu_s': u})
            res['segment_builds']['flat'] = {'tool': 'FlatGraph.build (R, alpha, ef_c)', 'A': each[0], 'B': each[1], 'threads': a.threads}
            print(f'  flat leaves: dcs={each[0]["build_dcs"]+each[1]["build_dcs"]:,} wall={each[0]["build_wall_s"]+each[1]["build_wall_s"]:.1f}s', flush=True)
        return flat_leaves

    def hnsw_leaf_graphs():
        leaves, each = {}, []
        for i, s in enumerate((A_ids, B_ids)):
            h, dcs, w, u = build_hnsw(s, 100 + i)
            leaves[i] = h
            each.append({'size': len(s), 'build_dcs': dcs, 'build_wall_s': w, 'build_cpu_s': u})
        res['segment_builds']['hnsw'] = {'tool': 'mergebench.HnswIndex (hnswlib 0.8.0 add_items)', 'A': each[0], 'B': each[1], 'threads': a.threads}
        print(f'  hnsw leaves: dcs={each[0]["build_dcs"]+each[1]["build_dcs"]:,} wall={each[0]["build_wall_s"]+each[1]["build_wall_s"]:.1f}s', flush=True)
        return leaves

    def run_ours(op):
        base_op = 'stitch' if op.startswith('stitch') else op
        kind = 'hnsw' if op.startswith('hnsw') else 'flat'
        rng = np.random.default_rng(a.seed_rng)
        extra = {}
        la = loadavg()
        if kind == 'flat':
            leaves = flat_leaf_graphs()
        else:
            leaves = hnsw_leaf_graphs()
        mb.set_change_epoch(1)
        mb.set_num_threads(mt)
        c0, t0, u0 = sp.dcs(), time.time(), cpu_s()
        if op == 'insert':
            g = mb.insert_merge(leaves[0], B_ids, a.ef_c, 0, mt, a.batch)
            dcs = int(sp.dcs() - c0)
        elif op == 'closure':
            g = mb.union_graphs(leaves[0], leaves[1])
            side = np.zeros(n, dtype=np.int8)
            side[B_ids] = 1
            new_seeds = rng.choice(B_ids, max(1, int(a.seed_frac * len(B_ids))), replace=False)
            seeds = np.concatenate([rng.choice(A_ids, max(1, int(a.seed_frac * len(A_ids))), replace=False), new_seeds])
            st = mb.closure_merge_batched_stats(g, side, seeds, leaves[0], leaves[1], a.ef_c, a.refine)
            dcs = int(st['dcs'])
            extra = {'n_seeds': int(st['n_seeds']), 'closure_rounds': int(st['n_rounds']), 'fallback_searches': int(st['n_fallback'])}
        elif base_op == 'stitch':
            p = float(op.split('_', 1)[1])
            g = mb.union_graphs(leaves[0], leaves[1])
            SA = rng.choice(A_ids, max(1, int(p * len(A_ids))), replace=False)
            SB = rng.choice(B_ids, max(1, int(p * len(B_ids))), replace=False)
            mb.stitch_by_search(g, SA, leaves[1], a.ef_c)
            mb.stitch_by_search(g, SB, leaves[0], a.ef_c)
            dcs = int(sp.dcs() - c0)
            extra = {'stitch_p': p, 'n_stitched': int(len(SA) + len(SB))}
        elif op == 'hnsw_insert':
            g = leaves[0]
            dcs = int(g.add_items(B_ids, mt))
        elif op == 'hnsw_separate':
            g = SeparateIndex([leaves[0], leaves[1]], n)
            dcs = 0
        else:
            raise SystemExit(f'unknown operator {op}')
        wall, cpu = time.time() - t0, cpu_s() - u0
        mb.set_num_threads(a.threads)
        ev = evaluate(g)
        ref = reference(kind)
        row = {'operator': op, 'label': LABELS[base_op], 'description': DESC[base_op], 'kind': kind, 'external': False, 'threads': mt,
               'merge_dcs': dcs, 'merge_cpu_s': cpu, 'merge_wall_s': wall, 'peak_rss_mb': peak_rss_mb(), 'load_avg': la,
               'edges': g.n_edges(), 'avg_degree': g.n_edges() / n, 'reference': ref['kind'], **extra, **fields(ev), **h_fields(ev, ref)}
        res['operators'][op] = row
        print(f'  {op}: merge_dcs={dcs:,} wall={wall:.1f}s cpu={cpu:.1f}s rss={row["peak_rss_mb"]:.0f}MB avgdeg={row["avg_degree"]:.1f} {fmt(row)}', flush=True)
        if op != 'hnsw_separate':
            export_graph(op, g, kind)
        dump()
        if kind == 'hnsw':
            leaves.clear()

    expanded = []
    for op in ops:
        expanded += [f'stitch_{p:g}' for p in stitch_ps] if op == 'stitch' else [op]
    for op in expanded:
        if redo and op not in redo and op in res['operators']:
            continue
        t0 = time.time()
        try:
            if op in HM_OPS:
                run_hm(op)
            elif op in FGIM_OPS:
                run_fgim(op)
            else:
                run_ours(op)
        except Exception as ex:   # record the failure, keep going (memory / tool limits are findings)
            res['operators'][op] = {'operator': op, 'label': LABELS.get(op.split('_')[0] if op.startswith('stitch') else op),
                                    'failed': True, 'error': str(ex)[:2000], 'threads': mt, 'load_avg': loadavg()}
            save_logs()
            print(f'  {op} FAILED: {str(ex)[:300]}', flush=True)
            dump()
        print(f'  [{op} total {time.time()-t0:.0f}s, rss={peak_rss_mb():.0f}MB, load={loadavg()}]', flush=True)
    res['load_avg_end'] = loadavg()
    dump()
    print(f'done -> {out}', flush=True)
    for op, row in res['operators'].items():
        if row.get('failed'):
            print(f'  {op:14s} FAILED {row["error"][:120]}')
        else:
            h = row.get('H_1', {})
            hs = ' '.join('%.3f' % h.get(str(t), float('nan')) for t in T)
            print(f'  {op:14s} {row["label"]:16s} cpu={row["merge_cpu_s"]:8.1f}s wall={row["merge_wall_s"]:7.1f}s dcs={row["merge_dcs"]} H_1={hs}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
