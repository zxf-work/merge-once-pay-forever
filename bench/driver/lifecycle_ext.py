"""F2-ext: the published graph-merging codes as repeated-compaction operators (sequential schedule).

The lifecycle protocol of bench/driver/lifecycle.py (same histories, same evaluation, same JSON keys) with the merge done
by the authors' own tools on their own index files:
  hm_merge     HNSW-Merger two-way merge (Kimchuls/HNSWMerger @ 88f6b71, extension.h::HNSWMerger, --hm_lambda, alpha 1.05)
  hm_es        their Lucene/Elasticsearch-style graph-reuse merge port (baseline.h::HNSWMerger_ES; single-threaded)
  fgim_mgraph  FGIM MGraph (Mingle-2012/pg-fast-merging @ ac60860: cross-query + NN-descent refinement + prune + reverse
               edges + rebuilt upper layers)
  hnsw_insert  ours, for comparison: stock hnswlib 0.8.0 add_items of the incoming leaf into the accumulated index
               (identical to lifecycle.py's hnsw_insert)
Leaves: histories.build_history(n, --order, 'sequential', n_merges=R) -> L = R+1 seeded leaf segments (lifecycle.py's
split). The leaves are written as contiguous row ranges of X_perm (rows = leaf 0 ids, leaf 1 ids, ...; labelmap.i64 =
row -> global id) and built by each method's own builder: HNSW-Merger's `builds` (their hnswlib 0.8.0 fork, M/ef_c,
max_elements = leaf size; one set of leaves shared by hm_merge and hm_es), FGIM's hnsw::HNSW (inside fgim_chain), mergebench
HnswIndex (seed 100+i) for hnsw_insert. Round r merges the accumulated index with leaf r:
  hm_*   child `hm_merge <method> acc leaf_r ... --save_theirs` (their file format carries the merged index to round r+1);
  fgim   one child `fgim_chain chain` runs all R rounds (their MGraph.Combine on {acc HNSW, leaf HNSW}; the merged
         hierarchical graph is wrapped as their hnsw::HNSW for the next round) and exports every round;
and every merged graph is exported (stock hnswlib file + layer-0 CSR, global-id labels) and evaluated in the harness
through its hierarchy (hnswlib searchKnn from the exported entry point; the policy for HNSW-family outputs),
nq queries, exact GT on the live set, the configured ef sweep + adaptive extension to --recall_ceiling / --ef_max.
H_r = dcs (and µs) at recall 0.9/0.95/0.99 / the same for a fresh reference built on exactly the live set L_r:
  ref 'hnsw'  mergebench HnswIndex (hnswlib 0.8.0, M/ef_c as the leaves, seed 100, add_items at --threads) - the
              primary reference of hm_merge, hm_es, hnsw_insert and the comparison reference of fgim_mgraph;
  ref 'fgim'  FGIM's own hnsw::HNSW build over the aggregated leaves 0..r (fgim_chain rebuild) - the primary reference
              of fgim_mgraph (H_r), FGIM's HNSW implementation differs from hnswlib.
References are built at --fresh_every rounds (auto: all for n <= 2M, proto = {R//2, R} above), shared by all operators of
the process and cached in <run_dir>/refs_<kind>_M<M>_efc<efc>.json (reused when every defining parameter matches).
One JSON per operator (<out stem>_<op>.json): lifecycle.py's keys (rounds[], H_r, D_R, fresh_refs, configs, history, ...)
plus per round merge_cpu_s / merge_wall_s / peak_rss_mb (child process of the merge), avg_degree (layer 0), recall at the
largest ef evaluated (recall_at_last_ef / last_ef), load_avg; fgim rows also H_r_hnswlib (vs the hnswlib reference);
H_slope = least-squares slope of H_r per round over the checked rounds (all and last half).

Timing-only mode (--timing_only; off by default, the default behaviour above is unchanged): the same chains, but no
per-round search evaluation and no references inside the chains; only the final round gets one quick recall check at
--check_ef (default 100; sanity check that the chain reproduces the earlier graphs). Two extra operators are accepted
only in this mode: rebuild_hnsw (mergebench HnswIndex over the final live set, seed 100, --ref_threads) and rebuild_fgim
(fgim_chain rebuild over the final live set, --ref_threads), each timed (CPU = getrusage delta, wall, peak RSS) with the
same quick recall check. Run each operator in its own process so the in-process peak RSS (hnsw_insert, rebuild_hnsw)
is not shared. --ref_threads (default --threads) sets the reference build threads in both modes.

Seeds and E1/E2 outputs (off by default, default runs unchanged): --order_seed S (random order
default_rng(S), default 11; echoed as order_seed in the JSON and, when S != 11, in the file/cache keys fkey (input files,
HNSW-Merger leaves) and rkey (reference cache)); --seed_all S derives the Python-side seeds (hnsw_insert leaves 100+i,
hnswlib reference 100) via histories.derive_seed. HNSW-Merger `builds`/`hm_merge` and FGIM `fgim_chain` draw their HNSW
levels from seeds fixed inside their C++ (not settable from here). --per_query DIR: per-query npz per evaluated graph and
round (<DIR>/<out stem>_s<S>_<op|ref>_r<r>_<merged|fresh_hnsw|fresh_fgim>.npz; row keys per_query_npz /
fresh_per_query_npz); --time_curve: curve_time / cost_time and H_r_time; --qps_threads T: qps_at_recall. These three are
added to rkey when set, so cached references always carry them.

Binaries: bench/third_party_merge/tools/build_third_party.sh -> third_party/build (or $MVI_EXT_BUILD).
cpu:   python bench/driver/lifecycle_ext.py --src sift1m --n 1000000 --R 5 --threads 8 \
            --data_root $DATA_ROOT --run_dir $WORK/f2ext/sift1m_R5 --out $OUT/f2ext_sift1m_sequential_R5
cluster: inside runs/big_cluster.sbatch, --src bigann10m --data_root $WORK/data --run_dir $WORK/f2run
"""
import argparse
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = os.environ.get('MB_ROOT') or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (ROOT, os.path.join(ROOT, 'bench', 'python')):
    if p not in sys.path:
        sys.path.insert(0, p)
if os.environ.get('MB_PYDIR'):
    sys.path.insert(0, os.path.abspath(os.environ['MB_PYDIR']))

import mergebench as mb  # noqa: E402
from bench.driver import capped, datasets, histories, metrics  # noqa: E402
from bench.driver.version import harness_version, machine_name  # noqa: E402

T = metrics.TARGETS
OPERATORS = ('hm_merge', 'hm_es', 'fgim_mgraph', 'hnsw_insert')
TIMING_OPERATORS = ('rebuild_hnsw', 'rebuild_fgim')   # --timing_only only
LABELS = {'hm_merge': 'faithful', 'hm_es': 'reimplementation', 'fgim_mgraph': 'faithful', 'hnsw_insert': 'faithful'}
DESC = {'hm_merge': 'HNSW-Merger two-index merge (their tool on their index files; lambda forward search + lazy backward direct-connect)',
        'hm_es': 'Lucene/Elasticsearch-style graph-reuse merge as ported by the HNSW-Merger authors (baseline.h, single-threaded)',
        'fgim_mgraph': 'FGIM MGraph (their tool): cross-query + NN-descent refinement + prune + reverse edges + rebuilt upper layers',
        'hnsw_insert': 'hnswlib 0.8.0 add_items of the incoming leaf into the accumulated index (lifecycle.py hnsw_insert)'}
HOME = os.path.expanduser('~')
# HM / FGIM binaries from bench/third_party_merge/tools/build_third_party.sh (default output <package>/third_party/build)
EXT = os.environ.get('MVI_EXT_BUILD') or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                                      'third_party', 'build')


def published_lambdas(input_sizes, M, lam0=4):
    """HNSW-Merger's adaptive lambda for repeated merges (Jin et al., PACMMOD 4(1) art. 31, Sec. 7 'Case 2', pp. 31:15-16).

    input_sizes: [(|Ii|, |Ij|), ...] for merges 1, 2, ... in order. Rule as published:
      - the first merge uses lambda0 (default 4); N0 = max(|I1|, |I2|);
      - a later merge of Ii, Ij uses lambda linear in log N, N = max(|Ii|, |Ij|), through the two points
        (lambda0, N0) and (lambda_max, N_max), lambda_max = M (the HNSW build parameter), N_max = lambda_max * N0:
            lambda = lambda0 + (lambda_max - lambda0) * ln(N / N0) / ln(N_max / N0)
        (base of the log cancels); if N >= N_max, lambda = M;
      - after a merge that used lambda = M, the next merge uses lambda0 again and N0 is reset (we take the reset merge as a
        new initial merge: N0 = max of its two inputs).
    The paper gives no rounding; HNSW-Merger's lambda is an int (candidate-list size, extension.h HNSWMerger(..., int lambda)),
    so the real value is rounded to the nearest integer (half up) and clipped to [lambda0, M].
    Returns one dict per merge: lambda (int), lambda_real, N, N0, N_max, reset."""
    out, N0, restart = [], None, True
    for a_, b_ in input_sizes:
        N = max(a_, b_)
        if restart:
            N0, lam_real, reset = N, float(lam0), N0 is not None
        else:
            reset = False
            Nmax = M * N0
            lam_real = float(M) if N >= Nmax else lam0 + (M - lam0) * math.log(N / N0) / math.log(Nmax / N0)
        lam = int(min(M, max(lam0, math.floor(lam_real + 0.5))))
        out.append({'lambda': lam, 'lambda_real': lam_real, 'N': N, 'N0': N0, 'N_max': M * N0, 'reset': reset})
        restart = lam >= M
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default='sift1m', help='sift1m | gist1m | bigann10m | any bench/driver/datasets.py name')
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--nq', type=int, default=1000)
    ap.add_argument('--data_root', default='data')
    ap.add_argument('--order', default='random', choices=histories.ORDERS)
    ap.add_argument('--R', type=int, default=None, help='merge events (leaves = R+1), sequential schedule (required there)')
    ap.add_argument('--operators', default='hm_merge,hm_es,fgim_mgraph,hnsw_insert')
    ap.add_argument('--hnsw_M', type=int, default=16)
    ap.add_argument('--hnsw_efc', type=int, default=100)
    ap.add_argument('--hnsw_kernel', default='hnswlib')
    ap.add_argument('--hm_lambda', type=int, default=4)
    ap.add_argument('--hm_lambda_schedule', default='fixed', choices=('fixed', 'size', 'published'),
                    help="hm_merge only. fixed: --hm_lambda at every merge (released behaviour). size: our size-based "
                         "schedule lambda_r = max(4, round(4*log2(n_max/n0))), n_max = larger input, n0 = leaf size; NOT the "
                         "authors' released code (their experiment.cpp:364 has a commented-out formula that is <= 0 below 693K). "
                         "published: the adaptive lambda of the HM paper (PACMMOD 4(1) art. 31, Sec. 7, pp. 31:15-16), see "
                         "published_lambdas(); lambda0 = --hm_lambda, lambda_max = --hnsw_M")
    ap.add_argument('--threads', type=int, default=8, help='leaf builds and references')
    ap.add_argument('--merge_threads', type=int, default=None, help='timed merges (default --threads; hm_es is single-threaded)')
    ap.add_argument('--fresh_every', default='auto', help='all | proto | comma list (auto: all for n <= 2M else proto = {R//2, R})')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--efs', default='10,20,30,50,75,100,150,200,300,400')
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--recall_ceiling', type=float, default=0.995)
    ap.add_argument('--ef_max', type=int, default=3000)
    ap.add_argument('--run_dir', required=True)
    ap.add_argument('--out', required=True, help='output stem -> <stem>_<operator>.json')
    ap.add_argument('--log_dir', default=None, help='copy child logs here (default <out stem>_logs)')
    ap.add_argument('--keep_exports', action='store_true', help='keep the per-round .hnswlib exports (the .l0csr are always kept)')
    ap.add_argument('--machine', default=None)
    ap.add_argument('--hm_builds', default=next((p for p in (f'{EXT}/hm/builds_faithful', f'{EXT}/hm/builds')
                                                 if os.path.exists(p)), f'{EXT}/hm/builds'),
                    help='their build_index.cpp binary (default $MVI_EXT_BUILD/hm/builds_faithful if present, else .../builds)')
    ap.add_argument('--hm_merge', default=f'{EXT}/hm/hm_merge', help='tools/hm_merge.cpp binary (beam sweep: $MVI_EXT_BUILD/hm_beam/hm_merge)')
    ap.add_argument('--fgim_chain', default=f'{EXT}/fgim/fgim_chain')
    ap.add_argument('--time_bin', default='/usr/bin/time')
    ap.add_argument('--perfwrap', default=None, help='bench/tools/perfwrap binary: every child (merge, chain, rebuild) runs under '
                    'hardware counters (whole child process, inherit=1); the counts go into tool_meta / chain_child as perf_child. '
                    'The wrappers hm_merge/fgim_chain also report their phases (their own timers) as row["phases"].')
    ap.add_argument('--ref_threads', type=int, default=None, help='reference builds (default --threads)')
    ap.add_argument('--timing_only', action='store_true',
                    help='no per-round evaluation and no in-chain references; one recall check at --check_ef at round R; '
                         'enables operators rebuild_hnsw / rebuild_fgim')
    ap.add_argument('--check_ef', type=int, default=100)
    capped.add_args(ap, history_args=True)   # E8 --schedule tiered_capped (hm_merge / hm_es; bench/E8_capped_tiered.md)
    histories.add_seed_args(ap)
    metrics.add_eval_args(ap)
    a = ap.parse_args(argv)
    if a.R is None and not capped.is_capped(a):
        ap.error('the following arguments are required: --R')
    histories.resolve_seed_args(a)
    if a.merge_threads is None:
        a.merge_threads = a.threads
    if a.ref_threads is None:
        a.ref_threads = a.threads
    return a


# ---- helpers (copied from oneshot.py so the driver does not depend on which oneshot.py is deployed) ----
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


def write_rows(path, X, rows, fmt, block=1 << 20):
    """Stream X[rows] to .fvecs (float32) or .bvecs (int32 d + d uint8 per row; exact for uint8-valued X)."""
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


def read_l0csr(path):
    with open(path, 'rb') as f:
        n = int(np.fromfile(f, np.int64, 1)[0])
        indptr = np.fromfile(f, np.int64, n + 1)
        indices = np.fromfile(f, np.int32, int(indptr[-1]))
        entry = int(np.fromfile(f, np.int64, 1)[0])
        levels = np.fromfile(f, np.int32, n)
    return n, indptr, indices, entry, levels


PERFWRAP = None   # set from --perfwrap


def run_child(cmd, log_path, env=None, time_bin='/usr/bin/time'):
    """Run a command, stdout+stderr to log_path; returns (timing dict, stdout text). With PERFWRAP the child runs under
    bench/tools/perfwrap (counters of the whole child) and the dict gains perf_child."""
    tf = log_path + '.time'
    pf = log_path + '.perf.json'
    use_time = bool(time_bin) and os.access(time_bin, os.X_OK)
    pw = [PERFWRAP, '-o', pf, '--'] if PERFWRAP and os.access(PERFWRAP, os.X_OK) else []
    full = ([time_bin, '-f', '%e %U %S %M', '-o', tf] if use_time else []) + pw + cmd
    e = dict(os.environ)
    e.update(env or {})
    t0 = time.time()
    with open(log_path, 'w') as lf:
        lf.write('$ ' + ' '.join(cmd) + '\n')
        lf.flush()
        p = subprocess.run(full, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=e, text=True)
        lf.write(p.stdout)
    wall = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f'child failed rc={p.returncode}: {" ".join(cmd)} (log {log_path}; tail: {p.stdout[-800:]})')
    m = {'child_wall_s': wall}
    if use_time:
        parts = open(tf).read().split()[-4:]
        m = {'child_wall_s': float(parts[0]), 'child_cpu_s': float(parts[1]) + float(parts[2]),
             'child_peak_rss_mb': float(parts[3]) / 1024.0}
    if pw and os.path.exists(pf):
        try:
            m['perf_child'] = json.load(open(pf))
        except ValueError:
            pass
    return m, p.stdout


def json_lines(txt):
    out = []
    for l in txt.splitlines():
        if l.startswith('{'):
            try:
                out.append(json.loads(l))
            except ValueError:
                pass
    return out


def load_data(a):
    """(X float32, Q float32, gt int64 [nq,>=k], source dtype). The harness Space is float32 for every source (uint8 BigANN
    widened once, as oneshot.py), so every graph of a run is searched with the same kernel."""
    if a.src in ('sift1m', 'sift', 'siftsmall'):
        X, Q, gt, _ = datasets.load(a.src, a.n, a.nq, data_root=a.data_root)
        return np.ascontiguousarray(X, dtype=np.float32), np.ascontiguousarray(Q, dtype=np.float32), gt, 'float32'
    dt = 'uint8' if a.src.startswith('bigann') else 'float32'
    X, Q, gt, _metric = datasets.load_dataset(a.src, a.n, a.nq, a.data_root, k=a.k, gt_threads=a.threads, dtype=dt)
    if X.dtype != np.float32:
        Xf = np.empty(X.shape, dtype=np.float32)
        for s in range(0, len(X), 1 << 22):
            Xf[s:s + (1 << 22)] = X[s:s + (1 << 22)]
        X = Xf
    return np.ascontiguousarray(X), np.ascontiguousarray(Q, dtype=np.float32), gt, dt


def slope(rounds, hs):
    pts = [(r, h) for r, h in zip(rounds, hs) if h == h]
    if len(pts) < 2:
        return float('nan')
    x, y = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)
    return float(np.polyfit(x, y, 1)[0])


def main(argv=None):
    a = parse_args(argv)
    metrics.numa_setup(a)   # before any data is loaded
    global PERFWRAP
    PERFWRAP = a.perfwrap
    machine = a.machine or machine_name()
    ops = [o.strip() for o in a.operators.split(',') if o.strip()]
    for o in ops:
        if o not in OPERATORS + (TIMING_OPERATORS if a.timing_only else ()):
            raise SystemExit(f'unknown operator {o}; choose from {OPERATORS}' + (f' + {TIMING_OPERATORS}' if a.timing_only else ''))
    efs = tuple(int(x) for x in a.efs.split(','))
    n, R, M, efc, mt = a.n, a.R, a.hnsw_M, a.hnsw_efc, a.merge_threads
    CAPPED = capped.is_capped(a)
    capped.check(a, ops, ('hm_merge', 'hm_es'))
    if CAPPED and a.timing_only:
        raise SystemExit('--schedule tiered_capped: no --timing_only')

    def sd(base):   # Python-side seed: today's value unless --seed_all
        return histories.derive_seed(base, a.seed_all)
    seed_info = {'order': a.order_seed, 'hnsw_insert_leaves': f'{sd(100)}+i', 'ref_hnsw': sd(100),
             'order_kmeans': sd(7), 'hm_builds_hm_merge_fgim': 'fixed inside their C++ (not settable)'}
    seed_key = {} if a.order_seed == histories.DEFAULT_ORDER_SEED else {'order_seed': a.order_seed}
    if a.seed_all is not None:
        seed_key['seed_all'] = a.seed_all
    stem = os.path.basename(a.out.rstrip('/'))

    def pq_path(who, r, kind):
        return os.path.join(a.per_query, f'{stem}_s{a.order_seed}_{who}_r{r}_{kind}.npz') if a.per_query else None
    mb.set_num_threads(a.threads)
    os.makedirs(a.run_dir, exist_ok=True)
    logs = os.path.join(a.run_dir, 'logs')
    os.makedirs(logs, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    log_dir = a.log_dir or (a.out.rstrip('/') + '_logs')

    def save_logs():
        os.makedirs(log_dir, exist_ok=True)
        for f in os.listdir(logs):
            shutil.copy2(os.path.join(logs, f), os.path.join(log_dir, f))

    t_load = time.time()
    X, Q, gt_full, src_dtype = load_data(a)
    Q = Q[:a.nq]
    gt_full = np.asarray(gt_full[:len(Q)])
    n = len(X)
    d = X.shape[1]
    if CAPPED:   # E8: size-capped tiered history; R = the merges done
        hist = histories.build_history(n, a.order, a.schedule, X, n_segments=a.n_segments, fanout=a.fanout,
                                       order_seed=a.order_seed, kmeans_seed=sd(7), max_segment=a.max_segment)
        R = hist['R']
    else:
        hist = histories.build_history(n, a.order, 'sequential', X, n_merges=R, order_seed=a.order_seed, kmeans_seed=sd(7))
    segs, events, L = hist['segments'], hist['events'], hist['L']
    out_ids = {e['output_id']: histories.ids_of(segs, e['output_leaves']) for e in events}
    if CAPPED:
        cap_info = capped.info(a, hist)
        if any(f['round'] == 0 for f in hist['final']):
            raise SystemExit('tiered_capped with hm_*: a final segment is a never-merged leaf (their leaf format has no '
                             'export); choose n_segments / max_segment so that every leaf is merged')
        out_ids[-1] = histories.ids_of(segs, list(range(L)))   # gid -1 = the whole live set
        final_of_round = {f['round']: f for f in hist['final']}
    perm = np.concatenate(segs).astype(np.int64)            # X_perm row -> global id
    offs = np.concatenate([[0], np.cumsum([len(s) for s in segs])]).astype(np.int64)
    sp = mb.Space(X)
    if a.fresh_every == 'auto':
        a.fresh_every = 'all' if n <= 2_000_000 else 'proto'
    if a.fresh_every == 'all':
        fresh_rounds = set(range(1, R + 1))
    elif a.fresh_every == 'proto':
        fresh_rounds = {max(1, R // 2), R}
    else:
        fresh_rounds = {int(x) for x in a.fresh_every.split(',')} | {R}
    if a.timing_only:
        fresh_rounds = set()   # references are the separate rebuild_* operators
    if CAPPED:   # final rounds get their reference in the final stage (kept for the k-segment search)
        fresh_rounds -= set(cap_info['final_rounds'])
        print(f'capped: max_segment={a.max_segment} L={L} R={R} final k={cap_info["k_final"]} rounds='
              f'{cap_info["final_rounds"]}', flush=True)
    print(f'loaded {a.src} n={n} d={d} (source {src_dtype}, harness float32) nq={len(Q)} in {time.time()-t_load:.1f}s; '
          f'sequential R={R} L={L} order_seed={a.order_seed} seed_all={a.seed_all} M={M} efc={efc} lambda={a.hm_lambda} threads={a.threads} merge_threads={mt} '
          f'fresh_rounds={sorted(fresh_rounds)} machine={machine} load={loadavg()} harness={harness_version()}', flush=True)
    print('history:', histories.describe(events), flush=True)

    # ---- input files for the external tools (cached; keyed by the split) ----
    fkey = {'src': a.src, 'n': n, 'R': R, 'order': a.order, 'perm_head': perm[:8].tolist(), 'sizes': [len(s) for s in segs],
            **seed_key}
    fside = os.path.join(a.run_dir, 'files.json')
    if not (os.path.exists(fside) and json.load(open(fside)).get('key') == fkey):
        for f in os.listdir(a.run_dir):
            if f.endswith(('.fvecs', '.bvecs', '.i64')):
                os.remove(os.path.join(a.run_dir, f))
        json.dump({'key': fkey, 'state': 'writing'}, open(fside, 'w'))
    MAP = os.path.join(a.run_dir, 'labelmap.i64')
    hm_fmt = 'bvecs' if src_dtype == 'uint8' else 'fvecs'
    HX = os.path.join(a.run_dir, f'X_perm.{hm_fmt}')
    leaf_f = [os.path.join(a.run_dir, f'leaf_{i}.fvecs') for i in range(L)]
    t0 = time.time()
    if not os.path.exists(MAP):
        perm.tofile(MAP)
    if any(o.startswith('hm_') for o in ops) and not os.path.exists(HX):
        write_rows(HX, X, perm, hm_fmt)
    if 'fgim_mgraph' in ops or 'rebuild_fgim' in ops:
        for i in range(L):
            if not os.path.exists(leaf_f[i]):
                write_rows(leaf_f[i], X, segs[i], 'fvecs')
    json.dump({'key': fkey, 'state': 'ok'}, open(fside, 'w'))
    print(f'input files ready in {a.run_dir} ({time.time()-t0:.1f}s)', flush=True)

    # ---- evaluation (lifecycle protocol, hierarchy = 'own' policy) ----
    gt_cache = {}

    def gt_for(gid):
        if gid not in gt_cache:
            ids = out_ids[gid]
            gt_cache[gid] = gt_full[:, :a.k] if len(ids) == n else datasets.knn_blocked(X, Q, a.k, ids=ids)[0]
        return gt_cache[gid]

    def evaluate(g, gid, quick=False, npz=None):
        pq = None
        if quick:   # timing-only sanity check: one ef, no adaptive extension
            curve = metrics.eval_curve(g, Q, gt_for(gid), a.k, (a.check_ef,), entries=None, repeats=1)
        else:
            pq = {} if (a.per_query and npz) else None
            curve = metrics.eval_curve(g, Q, gt_for(gid), a.k, efs, entries=None, repeats=a.repeats,
                                       recall_ceiling=a.recall_ceiling, ef_max=a.ef_max, pq=pq)
        cost, cost_us = metrics.costs_at(curve, T)
        best = max(curve, key=lambda c: c[1])
        out = {'curve': curve, 'cost': cost, 'cost_us': cost_us, 'efs_used': [c[0] for c in curve],
               'recall_max': best[1], 'ef_at_recall_max': best[0], 'recall_at_last_ef': curve[-1][1], 'last_ef': curve[-1][0]}
        if not quick:   # --time_curve / --qps_threads / --per_query (no-ops without the flags)
            out.update(metrics.extended_eval(g, Q, gt_for(gid), curve, a, a.k, None, pq, T))
            if pq is not None:
                metrics.save_per_query(npz, {'own': pq}, {'gid': int(gid), 'size': int(len(out_ids[gid])),
                                                          'order_seed': a.order_seed, 'efs': list(efs)})
                out['per_query_npz'] = npz
        return out

    def h_ratio(cost, ref):
        return {k: (cost[k] / ref[k] if ref.get(k) and ref[k] == ref[k] else float('nan')) for k in cost}

    def fmt_cost(ev):
        return ' '.join(f'dcs@{t}={ev["cost"][str(t)]:6.0f}' for t in T) + f' R@{ev["last_ef"]}={ev["recall_at_last_ef"]:.4f}'

    def eval_export(prefix, gid, mode='full', npz=None, keep=False):
        """mode: 'full' (default protocol), 'quick' (one ef), 'none' (graph statistics only, export deleted).
        keep: keep the .hnswlib export (E8 final segments, loaded again by the final stage)."""
        if mode == 'none':
            ev = {}
        else:
            g = mb.HnswIndex.load(sp, prefix + '.hnswlib', a.hnsw_kernel)
            ev = evaluate(g, gid, quick=(mode == 'quick'), npz=npz)
            del g
        nn, ip, ix, entry, lv = read_l0csr(prefix + '.l0csr')
        present = int((lv >= 0).sum())
        ev.update({'edges': int(ip[-1]), 'avg_degree': int(ip[-1]) / max(present, 1), 'n_present': present,
                   'maxlevel': int(lv.max()), 'entry': int(entry), 'max_degree': int(np.diff(ip).max())})
        if not (a.keep_exports or keep) and os.path.exists(prefix + '.hnswlib'):
            os.remove(prefix + '.hnswlib')
        return ev

    def eval_mode(r):
        return 'full' if not a.timing_only else ('quick' if r == R else 'none')

    # ---- references (built lazily at the checked rounds, cached on disk) ----
    rkey = {'src': a.src, 'n': n, 'R': R, 'order': a.order, 'nq': len(Q), 'k': a.k, 'efs': list(efs), 'recall_ceiling': a.recall_ceiling,
            'ef_max': a.ef_max, 'M': M, 'efc': efc, 'threads': a.ref_threads, 'kernel': a.hnsw_kernel, **seed_key}
    for kk in ('per_query', 'time_curve', 'qps_threads'):   # E1/E2 flags: only when set, so default keys are unchanged
        if getattr(a, kk):
            rkey[kk] = getattr(a, kk)
    if a.time_curve or a.qps_threads:
        rkey['time_reps'] = a.time_reps
    if a.time_curve and metrics.NUMA_INFO['policy'] != 'none':   # cached reference timings only under the same placement
        rkey['numa'] = metrics.NUMA_INFO['policy']
    if CAPPED:   # E8: round numbers mean other output sets
        rkey.update({'schedule': a.schedule, 'max_segment': a.max_segment, 'L': L, 'fanout': a.fanout})
    refs = {}

    def ref_path(kind):
        return os.path.join(a.run_dir, f'refs_{kind}_M{M}_efc{efc}.json')

    for kind in ('hnsw', 'fgim'):
        refs[kind] = {}
        if os.path.exists(ref_path(kind)):
            j = json.load(open(ref_path(kind)))
            if j.get('key') == rkey:
                refs[kind] = {int(r): v for r, v in j['refs'].items()}
                print(f'reference[{kind}] rounds {sorted(refs[kind])} reused from {ref_path(kind)}', flush=True)

    def get_ref(kind, e):
        r, gid = e['round'], e['output_id']
        if r in refs[kind]:
            return refs[kind][r]
        ids = out_ids[gid]
        la = loadavg()
        if kind == 'hnsw':
            t0, u0 = time.time(), cpu_s()
            g = mb.HnswIndex(sp, M, efc, len(ids), sd(100), a.hnsw_kernel, False)
            mb.set_num_threads(a.ref_threads)
            dcs = int(g.add_items(ids, a.ref_threads))
            wall, cpu = time.time() - t0, cpu_s() - u0
            mb.set_num_threads(a.threads)
            ev = evaluate(g, gid, npz=pq_path('ref', r, 'fresh_hnsw'))
            ref = {'kind': 'hnsw', 'tool': f'mergebench HnswIndex (hnswlib 0.8.0), seed {sd(100)}, add_items', 'build_dcs': dcs, 'build_wall_s': wall,
                   'build_cpu_s': cpu, 'threads': a.ref_threads, 'edges': int(g.n_edges()), 'avg_degree': g.n_edges() / len(ids), **ev}
            del g
        else:
            prefix = os.path.join(a.run_dir, f'ref_fgim_r{r}_M{M}_efc{efc}')
            m, txt = run_child([a.fgim_chain, 'rebuild', str(M), str(efc), str(a.ref_threads), prefix, MAP] + leaf_f[:r + 1],
                               os.path.join(logs, f'ref_fgim_r{r}_M{M}_efc{efc}.log'),
                               {'OMP_NUM_THREADS': str(a.ref_threads), 'OMP_DYNAMIC': 'false'}, a.time_bin)
            meta = json_lines(txt)[-1]
            ev = eval_export(prefix, gid, npz=pq_path('ref', r, 'fresh_fgim'))
            ref = {'kind': 'fgim', 'tool': "FGIM's hnsw::HNSW build over the aggregated leaves (fgim_chain rebuild)",
                   'build_wall_s': meta['build_wall_s'], 'build_cpu_s': meta['build_cpu_s'], 'threads': a.ref_threads,
                   'peak_rss_mb': meta['peak_rss_mb'], 'tool_meta': {**meta, **m}, **ev}
            save_logs()
        ref.update({'round': r, 'size': len(ids), 'load_avg': la, 'load_avg_end': loadavg()})
        refs[kind][r] = ref
        json.dump({'key': rkey, 'refs': {str(k): v for k, v in refs[kind].items()}}, open(ref_path(kind), 'w'))
        print(f'  ref[{kind}]@round{r}: size={len(ids)} build wall={ref["build_wall_s"]:.1f}s cpu={ref["build_cpu_s"]:.1f}s '
              f'avgdeg={ref["avg_degree"]:.1f} {fmt_cost(ref)} load={la}', flush=True)
        return ref

    # ---- HNSW-Merger leaves (their `builds`; shared by hm_merge and hm_es) ----
    hm_dir = os.path.join(a.run_dir, f'hm_M{M}_efc{efc}'
                          + (f'_lam{a.hm_lambda}' if a.hm_lambda != 4 else '')
                          + ('_lsize' if a.hm_lambda_schedule == 'size' else '')
                          + ('_lpub' if a.hm_lambda_schedule == 'published' else ''))   # lambda variants never share merged files
    hm_leaf = [os.path.join(hm_dir, f'leaf_{i}.hnsw') for i in range(L)]
    hm_builds = {}

    def hm_leaves():
        os.makedirs(hm_dir, exist_ok=True)
        side = os.path.join(hm_dir, 'leaves.json')
        skey = {**fkey, 'M': M, 'efc': efc, 'format': hm_fmt, 'builds': a.hm_builds}
        if os.path.exists(side) and json.load(open(side)).get('key') == skey and all(os.path.exists(p) for p in hm_leaf):
            hm_builds.update(json.load(open(side))['rows'])
            return
        rows = {}
        for i in range(L):
            lo, hi = int(offs[i]), int(offs[i + 1])
            cfg = os.path.join(logs, f'hm_build_leaf{i}_M{M}_efc{efc}.cfg')
            open(cfg, 'w').write(f'dim = {d}\nmax_elements = {hi - lo}\nnb = {n}\nM = {M}\nef_construction = {efc}\n'
                                 f'lrange = {lo}\nrrange = {hi}\nbase_filepath = {HX}\nindex_path = {hm_leaf[i]}\n')
            la = loadavg()
            m, txt = run_child([a.hm_builds, cfg], os.path.join(logs, f'hm_build_leaf{i}_M{M}_efc{efc}.log'),
                               {'OMP_NUM_THREADS': str(a.threads), 'OMP_DYNAMIC': 'false'}, a.time_bin)
            bw = next((float(l.split('s]')[0].strip('[')) for l in txt.splitlines() if 'build index' in l), None)
            dcs = next((int(l.split('=')[1]) for l in txt.splitlines() if l.startswith('distance calls')), None)
            rows[str(i)] = {'size': hi - lo, 'build_wall_s': bw, 'build_dcs': dcs, 'threads': a.threads, 'load_avg': la, **m}
            print(f'  hm leaf {i}: size={hi-lo} wall={bw}s cpu={m.get("child_cpu_s")}s', flush=True)
        json.dump({'key': skey, 'rows': rows}, open(side, 'w'))
        hm_builds.update(rows)
        save_logs()

    # ---- timing-only reference operators: one rebuild over the final live set ----
    def run_rebuild(op):
        out = a.out.rstrip('/') + f'_{op}.json'
        e = events[-1]
        r, gid = e['round'], e['output_id']
        ids = out_ids[gid]
        res = {'n': n, 'n_merges': R, 'src': a.src, 'nq': len(Q), 'k': a.k, 'order': a.order, 'order_seed': a.order_seed,
               'seed_all': a.seed_all, 'seeds': seed_info, 'schedule': 'sequential',
               'operator': op, 'timing_only': True, 'check_ef': a.check_ef, 'round': r, 'size': len(ids),
               'hnsw': {'version': '0.8.0', 'M': M, 'ef_construction': efc, 'kernel': a.hnsw_kernel},
               'machine': machine, 'threads': a.ref_threads, 'harness_version': harness_version(), 'platform': platform.platform(),
               'args': vars(a), 'command': ' '.join(sys.argv), 'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'load_avg_start': loadavg()}
        if op == 'rebuild_hnsw':
            rss0 = peak_rss_mb()
            mb.set_num_threads(a.ref_threads)
            t0, u0 = time.time(), cpu_s()
            g = mb.HnswIndex(sp, M, efc, len(ids), sd(100), a.hnsw_kernel, False)
            dcs = int(g.add_items(ids, a.ref_threads))
            wall, cpu = time.time() - t0, cpu_s() - u0
            mb.set_num_threads(a.threads)
            res.update({'tool': 'mergebench HnswIndex (hnswlib 0.8.0), seed 100, add_items', 'build_dcs': dcs, 'build_wall_s': wall,
                        'build_cpu_s': cpu, 'cpu_source': 'getrusage(RUSAGE_SELF) delta of the driver process around add_items',
                        'peak_rss_mb': peak_rss_mb(), 'peak_rss_before_mb': rss0,
                        'peak_rss_note': 'process-wide peak (harness X/Q/GT + index)', 'load_avg_end_build': loadavg()})
            ev = evaluate(g, gid, quick=True)
            ev.update({'edges': int(g.n_edges()), 'avg_degree': g.n_edges() / len(ids)})
            del g
        else:
            prefix = os.path.join(a.run_dir, f'rebuild_fgim_M{M}_efc{efc}_t{a.ref_threads}')
            m, txt = run_child([a.fgim_chain, 'rebuild', str(M), str(efc), str(a.ref_threads), prefix, MAP] + leaf_f[:r + 1],
                               os.path.join(logs, f'rebuild_fgim_M{M}_efc{efc}_t{a.ref_threads}.log'),
                               {'OMP_NUM_THREADS': str(a.ref_threads), 'OMP_DYNAMIC': 'false'}, a.time_bin)
            save_logs()
            meta = json_lines(txt)[-1]
            res.update({'tool': "FGIM's hnsw::HNSW build over the aggregated leaves (fgim_chain rebuild)",
                        'build_wall_s': meta['build_wall_s'], 'build_cpu_s': meta['build_cpu_s'],
                        'cpu_source': 'getrusage(RUSAGE_SELF) delta inside the child around build()',
                        'peak_rss_mb': meta['peak_rss_mb'], 'tool_meta': {**meta, **m}, 'load_avg_end_build': loadavg()})
            ev = eval_export(prefix, gid, 'quick')
        res.update({'recall_check': ev['curve'][0][1], 'check_dcs': ev['curve'][0][2], **ev,
                    'load_avg_end': loadavg(), 'finished': time.strftime('%Y-%m-%d %H:%M:%S')})
        json.dump(res, open(out, 'w'), indent=1)
        print(f'{op}: size={len(ids)} threads={a.ref_threads} build cpu={res["build_cpu_s"]:.1f}s wall={res["build_wall_s"]:.1f}s '
              f'rss={res["peak_rss_mb"]:.0f}MB recall@{a.check_ef}={res["recall_check"]:.4f} -> {out}', flush=True)

    # ---- one operator ----
    def run_operator(op):
        if op in TIMING_OPERATORS:
            return run_rebuild(op)
        out = a.out.rstrip('/') + f'_{op}.json'
        res = {'n': n, 'S': L, 'n_segments': L, 'n_merges': R, 'src': a.src, 'nq': len(Q), 'k': a.k, 'efs': list(efs),
               'recall_ceiling': a.recall_ceiling, 'ef_max': a.ef_max, 'targets': [str(t) for t in T], 'order': a.order,
               'order_seed': a.order_seed, 'seed_all': a.seed_all, 'seeds': seed_info, 'per_query_dir': a.per_query,
               'time_curve': bool(a.time_curve), 'qps_threads': a.qps_threads, 'numa': dict(metrics.NUMA_INFO),
               'schedule': a.schedule, 'operator': op, 'label': LABELS[op], 'operator_description': DESC[op],
               'hnsw': {'version': '0.8.0', 'M': M, 'ef_construction': efc, 'kernel': a.hnsw_kernel},
               'hm_lambda': a.hm_lambda if op == 'hm_merge' else None,
               'hm_lambda_schedule': a.hm_lambda_schedule if op == 'hm_merge' else None, 'source_dtype': src_dtype, 'space_dtype': 'float32',
               'history': events, 'segment_sizes': [len(s) for s in segs], 'rounds': [], 'configs': {}, 'fresh_refs': {},
               'fresh_refs_fgim': {}, 'wall_s': {}, 'eval_entries': 'own',
               'eval_policy': 'hnswlib hierarchy search from the exported entry point (HNSW-family outputs)',
               'reference': 'fgim' if op == 'fgim_mgraph' else 'hnsw', 'fresh_rounds': sorted(fresh_rounds),
               'machine': machine, 'threads': a.threads, 'merge_threads': 1 if op == 'hm_es' else mt,
               'harness_version': harness_version(), 'openmp': bool(mb.has_openmp), 'platform': platform.platform(),
               'tools': {'hm_builds': a.hm_builds, 'hm_merge': a.hm_merge, 'fgim_chain': a.fgim_chain}, 'run_dir': a.run_dir,
               'args': vars(a), 'command': ' '.join(sys.argv), 'started': time.strftime('%Y-%m-%d %H:%M:%S'),
               'load_avg_start': loadavg()}
        if a.timing_only:
            res.update({'timing_only': True, 'check_ef': a.check_ef})

        def dump():
            res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
            json.dump(res, open(out, 'w'), indent=1)

        t_op = time.time()
        merged = {}   # round -> dict(meta, prefix)  (externals)
        if op.startswith('hm_'):
            hm_leaves()
            res['segment_builds'] = {'tool': 'HNSW-Merger builds (their hnswlib 0.8.0 fork addPoint)', **hm_builds}
        elif op == 'fgim_mgraph':
            fdir = os.path.join(a.run_dir, f'fgim_M{M}_efc{efc}')
            os.makedirs(fdir, exist_ok=True)
            la = loadavg()
            m, txt = run_child([a.fgim_chain, 'chain', str(M), str(efc), str(a.threads), str(mt), fdir, MAP] + leaf_f,
                               os.path.join(logs, f'fgim_chain_M{M}_efc{efc}.log'),
                               {'OMP_NUM_THREADS': str(mt), 'OMP_DYNAMIC': 'false'}, a.time_bin)
            save_logs()
            js = json_lines(txt)
            res['segment_builds'] = {'tool': "FGIM's hnsw::HNSW (inside fgim_chain)", 'leaves': [j for j in js if 'leaf' in j]}
            res['chain_child'] = {**m, 'load_avg_start': la, 'load_avg_end': loadavg()}
            for j in js:
                if 'round' in j:
                    merged[j['round']] = j
        hleaves = {}
        acc = None
        cum = {'cpu': 0.0, 'wall': 0.0, 'dcs': 0}
        pub = None
        if op == 'hm_merge' and a.hm_lambda_schedule == 'published':
            pub = {ev['round']: x for ev, x in zip(events, published_lambdas([ev['input_sizes'] for ev in events], M, a.hm_lambda))}
            res['hm_lambda_rule'] = ('HM paper Sec. 7 (PACMMOD 4(1) 31:15-16): merge 1 lambda0; later lambda = lambda0 + '
                                     '(M - lambda0) * ln(N/N0) / ln(M), N = max input size, N0 = max(|I1|,|I2|), lambda = M '
                                     'if N >= M*N0, then reset to lambda0 and N0; rounded half up, clipped [lambda0, M]')
            res['hm_lambda_per_round'] = [pub[ev['round']]['lambda'] for ev in events]
        for e in events:
            r, (base, inc), gid = e['round'], e['inputs'], e['output_id']
            ids = out_ids[gid]
            B_ids = segs[inc] if inc < L else out_ids[inc]   # E8: the incoming graph may be an earlier output
            row = {'round': r, 'size': len(ids), 'inputs': [base, inc], 'output_id': gid, 'input_sizes': e['input_sizes']}
            la = loadavg()
            if op.startswith('hm_'):
                method = 'two_merge' if op == 'hm_merge' else 'es'
                prefix = os.path.join(hm_dir, f'{op}_r{r}')
                A = hm_leaf[0] if r == 1 else os.path.join(hm_dir, f'{op}_r{r-1}.theirs.hnsw')
                Bf = hm_leaf[inc] if inc < L else None
                if CAPPED:   # E8: either input may be a leaf or an earlier output (their format, saved by its round)
                    A, Bf = (hm_leaf[g_] if g_ < L else os.path.join(hm_dir, f'{op}_r{g_ - L + 1}.theirs.hnsw')
                             for g_ in (base, inc))
                lam = a.hm_lambda
                if op == 'hm_merge' and a.hm_lambda_schedule == 'size':
                    lam = max(4, int(round(4 * math.log2(max(e['input_sizes']) / len(segs[0])))))
                if pub is not None:
                    lam = pub[r]['lambda']
                    row['hm_lambda_rule'] = pub[r]
                row['hm_lambda'] = lam if op == 'hm_merge' else None
                cmd = [a.hm_merge, method, A, Bf, str(d), prefix, '--lambda', str(lam), '--labelmap', MAP]
                if (r not in final_of_round) if CAPPED else (r < R):
                    cmd += ['--save_theirs', prefix + '.theirs.hnsw']
                m, txt = run_child(cmd, os.path.join(logs, f'{op}_M{M}_efc{efc}_r{r}.log'),
                                   {'OMP_NUM_THREADS': str(mt), 'OMP_DYNAMIC': 'false'}, a.time_bin)
                save_logs()
                meta = json_lines(txt)[-1]
                if CAPPED:
                    for g_, f_ in ((base, A), (inc, Bf)):
                        if g_ >= L and os.path.exists(f_):
                            os.remove(f_)
                elif r > 1 and os.path.exists(A):
                    os.remove(A)
                row.update({'merge_dcs': meta['merge_dcs'], 'merge_cpu_s': meta['merge_cpu_s'], 'merge_wall_s': meta['merge_wall_s'],
                            'peak_rss_mb': meta['peak_rss_mb'], 'child_peak_rss_mb': m.get('child_peak_rss_mb'),
                            'threads': 1 if method == 'es' else meta['threads'], 'tool_meta': {**meta, **m}})
                if 'phases' in meta:   # their own timers captured by the wrapper (+ wrapper load/merge/save/export)
                    row['phases'] = meta['phases']
                ev = eval_export(prefix, gid, eval_mode(r), npz=pq_path(op, r, 'merged'),
                                 keep=CAPPED and r in final_of_round)
            elif op == 'fgim_mgraph':
                meta = merged.get(r)
                if meta is None:
                    raise RuntimeError(f'fgim_chain produced no round {r} (log {logs})')
                row.update({'merge_dcs': None, 'merge_cpu_s': meta['merge_cpu_s'], 'merge_wall_s': meta['merge_wall_s'],
                            'peak_rss_mb': meta['peak_rss_mb'], 'rss_after_merge_mb': meta['rss_after_merge_mb'],
                            'threads': meta['merge_threads'], 'tool_meta': meta})
                if 'phases' in meta:
                    row['phases'] = meta['phases']
                la = res['chain_child']['load_avg_start']   # the chain ran before the evaluations
                ev = eval_export(meta['prefix'], gid, eval_mode(r), npz=pq_path(op, r, 'merged'))
            else:   # hnsw_insert, lifecycle.py semantics (leaf seeds 100+i)
                def leaf(i):
                    h = mb.HnswIndex(sp, M, efc, len(segs[i]), sd(100 + i), a.hnsw_kernel, False)
                    dd = int(h.add_items(segs[i], a.threads))
                    hleaves[i] = dd
                    return h
                if acc is None:
                    acc = leaf(0)   # later leaves are inserted as raw ids (lifecycle.py builds them but never reads them)
                    if a.timing_only:
                        res['peak_rss_before_chain_mb'] = peak_rss_mb()
                mb.set_num_threads(mt)
                t0, u0 = time.time(), cpu_s()
                dcs = int(acc.add_items(B_ids, mt))
                wall, cpu = time.time() - t0, cpu_s() - u0
                mb.set_num_threads(a.threads)
                row.update({'merge_dcs': dcs, 'merge_cpu_s': cpu, 'merge_wall_s': wall, 'peak_rss_mb': peak_rss_mb(),
                            'peak_rss_note': 'process-wide peak (harness + references)', 'threads': mt})
                ev = {} if eval_mode(r) == 'none' else evaluate(acc, gid, quick=(eval_mode(r) == 'quick'),
                                                                npz=pq_path(op, r, 'merged'))
                ev.update({'edges': int(acc.n_edges()), 'avg_degree': acc.n_edges() / len(ids)})
            row['load_avg'] = la
            row['load_avg_after_eval'] = loadavg()
            cum['cpu'] += row['merge_cpu_s'] or 0.0
            cum['wall'] += row['merge_wall_s'] or 0.0
            cum['dcs'] += row['merge_dcs'] or 0
            row.update({'cum_cpu_s': cum['cpu'], 'cum_wall_s': cum['wall'], 'cum_dcs': cum['dcs'] if op != 'fgim_mgraph' else None})
            row.update(ev)
            if a.timing_only and 'curve' in ev:
                row['recall_check'] = ev['curve'][0][1]
                res['recall_check'] = {'ef': a.check_ef, 'round': r, 'recall': ev['curve'][0][1], 'dcs': ev['curve'][0][2]}
            if r in fresh_rounds:
                kinds = ['fgim', 'hnsw'] if op == 'fgim_mgraph' else ['hnsw']
                for kind in kinds:
                    ref = get_ref(kind, e)
                    hk = 'H_r' if kind == kinds[0] else 'H_r_hnswlib'
                    row[hk] = h_ratio(ev['cost'], ref['cost'])
                    row[hk.replace('H_r', 'H_r_us')] = h_ratio(ev['cost_us'], ref['cost_us'])
                    if 'cost_time' in ev and 'cost_time' in ref:   # --time_curve
                        row[hk.replace('H_r', 'H_r_time')] = h_ratio(ev['cost_time'], ref['cost_time'])
                    if 'per_query_npz' in ref:
                        row['fresh_per_query_npz' if kind == kinds[0] else 'fresh_per_query_npz_hnswlib'] = ref['per_query_npz']
                    row['fresh_cost' if kind == kinds[0] else 'fresh_cost_hnswlib'] = ref['cost']
                    row['fresh_build_cpu_s' if kind == kinds[0] else 'fresh_build_cpu_s_hnswlib'] = ref['build_cpu_s']
                    keep = {k: v for k, v in ref.items() if k != 'curve'}
                    keep['curve'] = ref['curve']
                    (res['fresh_refs'] if kind == 'hnsw' else res['fresh_refs_fgim'])[str(r)] = keep
                ref0 = refs[kinds[0]][r]
                row['cum_cpu_over_ref_build_cpu'] = cum['cpu'] / ref0['build_cpu_s'] if ref0['build_cpu_s'] else None
            for kh, kd in (('H_r', 'D_r'), ('H_r_hnswlib', 'D_r_hnswlib')):
                hs = [x[kh] for x in res['rounds'] + [row] if kh in x]
                if hs:
                    row[kd] = {str(t): float(np.mean([h[str(t)] - 1 for h in hs])) for t in T}
            res['rounds'].append(row)
            hs = (' | H ' + ' '.join(f'@{t}={row["H_r"][str(t)]:.3f}' for t in T)) if 'H_r' in row else ''
            if 'H_r_hnswlib' in row:
                hs += ' | H_hnswlib ' + ' '.join(f'@{t}={row["H_r_hnswlib"][str(t)]:.3f}' for t in T)
            print(f'  {op} round {r}: {base}+{inc}->{gid} size={len(ids)} merge cpu={row["merge_cpu_s"]:.1f}s wall={row["merge_wall_s"]:.1f}s '
                  f'rss={row["peak_rss_mb"]:.0f}MB avgdeg={row["avg_degree"]:.2f} {fmt_cost(ev) if "cost" in ev else ""}{hs} load={la}', flush=True)
            dump()
        if op == 'hnsw_insert':
            res['segment_builds'] = {'tool': 'mergebench HnswIndex (hnswlib 0.8.0 add_items), seeds 100+i', 'build_dcs_each': hleaves}
            del acc
        if CAPPED:   # E8 final stage: the whole live set over the k final segments (capped.run_final)
            rows_by_r = {x['round']: x for x in res['rounds']}
            loaded = {}

            def merged_of(f):
                loaded[f['gid']] = mb.HnswIndex.load(sp, os.path.join(hm_dir, f'{op}_r{f["round"]}.hnswlib'), a.hnsw_kernel)
                return loaded[f['gid']]

            def release():
                loaded.clear()
                for f in hist['final']:
                    p_ = os.path.join(hm_dir, f'{op}_r{f["round"]}.hnswlib')
                    if not a.keep_exports and os.path.exists(p_):
                        os.remove(p_)

            def build_fresh(f):   # get_ref's hnsw reference (seed 100, --ref_threads), graph returned
                gid_ = -1 if f is None else f['gid']
                ids_, r_ = out_ids[gid_], ('final_all' if f is None else f['round'])
                t0_, u0_ = time.time(), cpu_s()
                g_ = mb.HnswIndex(sp, M, efc, len(ids_), sd(100), a.hnsw_kernel, False)
                mb.set_num_threads(a.ref_threads)
                dcs_ = int(g_.add_items(ids_, a.ref_threads))
                wall_, cpu_ = time.time() - t0_, cpu_s() - u0_
                mb.set_num_threads(a.threads)
                ev_ = evaluate(g_, gid_, npz=pq_path('ref', r_, 'fresh_hnsw'))
                inf_ = {'kind': 'hnsw', 'tool': f'mergebench HnswIndex (hnswlib 0.8.0), seed {sd(100)}, add_items',
                        'build_dcs': dcs_, 'build_wall_s': wall_, 'build_cpu_s': cpu_, 'threads': a.ref_threads,
                        'edges': int(g_.n_edges()), 'avg_degree': g_.n_edges() / len(ids_), 'round': r_, 'size': len(ids_)}
                print(f'  ref[hnsw]@{r_}: size={len(ids_)} build wall={wall_:.1f}s {fmt_cost({**ev_, **inf_})}', flush=True)
                return g_, inf_, ev_

            fe, per_seg = capped.run_final(
                a, hist['final'], evaluate=lambda g_, f, kind: evaluate(g_, -1 if f is None else f['gid'],
                                                                         npz=pq_path(op, 'final', kind)),
                merged_of=merged_of, release_merged=release, build_fresh=build_fresh,
                row_cost=lambda f: rows_by_r.get(f['round']))
            for f, mev, fev, inf in per_seg:   # H of the rounds that produced a final segment
                x = rows_by_r[f['round']]
                x.update({'H_r': h_ratio(x['cost'], fev['cost']), 'H_r_us': h_ratio(x['cost_us'], fev['cost_us']),
                          'fresh_cost': fev['cost'], 'fresh_build_cpu_s': inf['build_cpu_s']})
                if 'cost_time' in x and 'cost_time' in fev:
                    x['H_r_time'] = h_ratio(x['cost_time'], fev['cost_time'])
                if 'per_query_npz' in fev:
                    x['fresh_per_query_npz'] = fev['per_query_npz']
                res['fresh_refs'][str(f['round'])] = {**inf, **fev}
            capped.d_r(res['rounds'], 'H_r')
            res['capped'] = cap_info
            res['final_live_set'] = fe
        # summary: H trajectories, slopes, D_R, final configs
        last = res['rounds'][-1]
        for kh in ('H_r', 'H_r_hnswlib'):
            pts = [x for x in res['rounds'] if kh in x]
            if not pts:
                continue
            res[kh] = [{'round': x['round'], **x[kh]} for x in pts]
            rr = [x['round'] for x in pts]
            half = [x for x in pts if x['round'] >= (R + 1) // 2] if len(pts) > 2 else pts
            res[kh.replace('H_r', 'H_slope')] = {str(t): {'all': slope(rr, [x[kh][str(t)] for x in pts]),
                                                          'last_half': slope([x['round'] for x in half], [x[kh][str(t)] for x in half])}
                                                 for t in T}
        res['D_R'] = {k: last[k] for k in ('D_r', 'D_r_hnswlib') if k in last}
        rk = 'fgim' if op == 'fgim_mgraph' else 'hnsw'
        fref = refs[rk].get(R)
        if fref:
            res['configs']['fresh_full'] = {'merge_wall_s': fref['build_wall_s'], 'merge_cpu_s': fref['build_cpu_s'], 'curve': fref['curve'],
                                            'cost_at_recall': fref['cost'], 'cost_at_recall_us': fref['cost_us'], 'avg_degree': fref['avg_degree'],
                                            'size': n, 'reference': rk}
            res['fresh_build_cpu_s'] = fref['build_cpu_s']
        res['configs'][f'{op}_final'] = {'merge_cpu_s': cum['cpu'], 'merge_wall_s': cum['wall'], 'merge_dcs': cum['dcs'] if op != 'fgim_mgraph' else None,
                                         'curve': last.get('curve'), 'cost_at_recall': last.get('cost'), 'cost_at_recall_us': last.get('cost_us'),
                                         'avg_degree': last['avg_degree'], 'size': n}
        if CAPPED:   # final configs = the whole live set: one fresh graph, the k merged segments searched separately
            ff, ms = fe['fresh_full'], fe['merged']['separate']
            res['configs']['fresh_full'] = {'merge_wall_s': ff['build']['build_wall_s'], 'merge_cpu_s': ff['build']['build_cpu_s'],
                                            'curve': ff['ev']['curve'], 'cost_at_recall': ff['ev']['cost'],
                                            'cost_at_recall_us': ff['ev']['cost_us'], 'avg_degree': ff['build']['avg_degree'],
                                            'size': n, 'reference': 'hnsw'}
            res['fresh_build_cpu_s'] = ff['build']['build_cpu_s']
            res['configs'][f'{op}_final'].update({'curve': ms['curve'], 'cost_at_recall': ms['cost'],
                                                  'cost_at_recall_us': ms['cost_us'], 'avg_degree': fe['merged']['edges'] / n,
                                                  'k_segments': fe['k'], 'search': 'separate across the k final segments'})
        res['cum_merge_cpu_s'] = cum['cpu']
        if a.timing_only:
            res['cum_merge_wall_s'] = cum['wall']
            res['max_peak_rss_mb'] = max(x['peak_rss_mb'] for x in res['rounds'])
        res['wall_s']['operator_total'] = time.time() - t_op
        res['load_avg_end'] = loadavg()
        dump()
        print(f'{op} done -> {out} cum_merge_cpu={cum["cpu"]:.1f}s D_R={res["D_R"]} slope={res.get("H_slope")}', flush=True)

    for op in ops:
        t0 = time.time()
        try:
            run_operator(op)
        except Exception as ex:   # record and continue (tool limits are findings)
            import traceback
            traceback.print_exc()
            out = a.out.rstrip('/') + f'_{op}.json'
            prev = json.load(open(out)) if os.path.exists(out) else {'operator': op}
            prev.update({'failed': True, 'error': str(ex)[:2000], 'load_avg': loadavg()})
            json.dump(prev, open(out, 'w'), indent=1)
            print(f'  {op} FAILED: {str(ex)[:300]}', flush=True)
        print(f'  [{op} total {time.time()-t0:.0f}s, rss={peak_rss_mb():.0f}MB, load={loadavg()}]', flush=True)
    save_logs()
    return 0


if __name__ == '__main__':
    sys.exit(main())
