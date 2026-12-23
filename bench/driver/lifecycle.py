"""Lifecycle driver: operator × merge history × dataset -> per-round H_r, JSON + traces.

A dataset prefix of n points is ingested in an order (random | local20 | shift4, bench/driver/
histories.py) and cut into L = R+1 leaf segments; a schedule (sequential | tiered | leveled)
gives R merge events over the same leaves (the final live set is the whole prefix for every
schedule). Each merge event r joins two graphs [base, incoming] into an output graph G_r over
the id set L_r (= the output's leaves); G_r is evaluated against exact ground truth on L_r and
against a fresh reference built on exactly L_r (same parameters; FlatGraph for the flat
operators, hnswlib for the hnsw_* operators): H_r = cost(G_r) / cost(G_fresh,r) at matched
recall (dcs and µs), D_R = mean_r (H_r - 1).

Operators (`--operators a,b,...`, one JSON per operator, references shared within the process):
  fresh          rebuild: G_r = fresh FlatGraph over L_r (H_r = 1 by construction)   [reimplementation]
  insert         mergebench.insert_merge(base, incoming ids): insert smaller into larger [reimplementation]
  closure        union + closure_merge_batched (seed_frac of each side, refine passes)  [proxy]
  stitch         union + stitch_by_search of a fraction p of each side (exp1 semantics)  [proxy]
  hnsw_fresh     hnswlib built fresh over L_r each round (H_r = 1)                      [faithful]
  hnsw_insert    hnswlib add_items of the incoming ids into the base index (Lucene /
                 hnswlib insert-into-larger semantics)                                  [faithful]
  hnsw_separate  no merge: every leaf keeps its own hnswlib index; a query searches all
                 indexes of L_r and merges the top-k (dcs summed)                       [faithful]
  hnsw_separate_shared  no merge, the same leaf indexes as hnsw_separate, searched with one shared top-K bound
                 across segments (Lucene >= 9.10 MultiLeafKnnCollector-style; E4, bench/E4_shared_bound.md):
                 segments in --shared_order, K = --shared_k (0 = ef), --shared_greediness (<0 plain bound,
                 0..1 Lucene's formula), --shared_sync (live | lucene: Lucene 9.10-10.2 periodic sync, E4b).
                 Non-default settings get a suffix in the operator key / file name.
  hnsw_separate_optimistic  no merge, the same leaf indexes, Lucene >= 10.3 optimistic search (per-segment
                 k_i = (int) max(1, ef p_i + --opt_lambda sqrt(ef p_i (1-p_i))), seeded re-entry of segments whose
                 k_i-th result is within the merged ef-th; E4b, bench/E4_shared_bound.md)  [reimplementation]
                                                                                        [reimplementation]

Entry policy (`--eval_entries own|medoid|both`, as exp/eab_e5_lifecycle.py): 'own' = the
graph's native entries (FlatGraph: segment medoids after a union / the build medoid; hnswlib:
its hierarchy from the top-level entry point, which is near-optimal because the upper layers
do the long-range navigation). 'medoid' = one common entry = the exact medoid of L_r (the same
node for every graph over L_r, incl. the fresh reference); for hnswlib this is a layer-0-only
search from that node (keys *_medoid, flagged `hnsw_medoid_policy`): hnswlib's layer 0 alone is
far less navigable from a fixed node than the flat graph (siftsmall 10K, ef=100: recall 0.68 vs
0.998 through the hierarchy), so H_r_medoid compares layer-0 graphs, and H_r (own) is the
production number for HNSW. hnsw_separate has no common entry: 'own' only.

Scale. `--threads t` applies to FlatGraph builds / insert_merge too (batched parallel insertion
with per-node locks; t = 1 is the deterministic sequential build, t > 1 changes the graph slightly, like
hnswlib). `--dtype uint8` keeps a uint8 base (BigANN) as 1 B/dim; `--dtype int8` affine-quantises the
float32 base (table fitted on a 1M-row sample) or, with `--src raw --base X.i8bin` (bench/driver/
quantize.py output), loads pre-quantised codes without ever holding float32 vectors. `--hnsw_external`
makes hnswlib keep links only and read vectors from the shared Space. Ground truth of live-set subsets
and the medoid are computed block-wise (no X[ids] copies). `--snapshot none` and `--node_stats_sample N`
(automatic above 2M nodes) keep the traces free of the CSR. `--estimate` prints the expected peak RSS
for the given sizes without loading data.

Output JSON = the keys of exp/eab_e5_lifecycle.py (n, S, seed_frac, refine, rounds[], configs
{fresh_full, <operator>_final}, segment_build_dcs, fresh_build_dcs, H_r, H_r_medoid, fresh_refs,
wall_s, medoid_by_round, machine, threads, harness_version, args) plus history (the events),
operator, label (faithful | reimplementation | proxy), order, schedule, n_merges, n_segments,
D_R, and per round: inputs, output_id, input_sizes, merge_cpu_s, peak_rss_mb.
Traces (`--trace DIR`): bench/driver/traces.py (trace_version 2) under DIR/<operator>/round_<r>/.

Seeds and E1/E2 outputs (all off by default, so default runs are unchanged):
  --order_seed S   random ingestion order default_rng(S) (default 11); echoed as order_seed (JSON, trace manifest) and in
                   the default output name (_os<S>, only when S != 11).
  --seed_all S     every Python-side seed derived from S (histories.derive_seed; S = 11 = today's values): leaf builds
                   100+i (flat and hnswlib), fresh flat 0, insert_merge 0, fresh hnswlib 100, --seed_rng 5 (closure seeds /
                   stitch samples), int8 quantisation sample 3, local20/shift4 k-means 7, trace node_stats sample 3.
                   The derived values are recorded under `seeds`. Not derived: the trace region_of k-means (seed 3, a
                   measurement partition shared across runs). Explicit --seed_rng / --order_seed win.
  --per_query DIR  per evaluated graph and round, <DIR>/<stem>_s<S>_<op|ref>_r<r>_<merged|fresh_flat|fresh_hnsw|...>.npz
                   (metrics.save_per_query; all policies in one file); row key per_query_npz (fresh_per_query_npz for the
                   reference); asserts per-query means == curve.
  --time_curve     per policy curve_time / cost_time / wall_us_per_query and H_r_time (time-based H at the same targets).
  --qps_threads T  qps_at_recall: T-thread QPS at the ef matched to each target recall.

Small smoke run (siftsmall, a few seconds):
  python -m bench.driver.lifecycle --src siftsmall --n 10000 --R 3 --schedule tiered \
      --operators insert,closure,hnsw_insert --nq 100 --data_root data --trace /tmp/lc_trace --out /tmp/lc
"""
import argparse
import json
import os
import platform
import resource
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.join(ROOT, 'bench', 'python') not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, 'bench', 'python'))
if os.environ.get('MB_PYDIR'):   # alternative build of the module, e.g. bench/python_phases (-DMB_PHASES=ON)
    sys.path.insert(0, os.path.abspath(os.environ['MB_PYDIR']))

import mergebench as mb  # noqa: E402
from bench.driver import capped, datasets, histories, metrics  # noqa: E402
from bench.driver.traces import TraceWriter  # noqa: E402
from bench.driver.version import harness_version, machine_name  # noqa: E402

T = metrics.TARGETS
OPERATORS = ('fresh', 'insert', 'closure', 'stitch', 'hnsw_fresh', 'hnsw_insert', 'hnsw_separate', 'hnsw_separate_shared',
             'hnsw_separate_optimistic')
SEP_OPS = ('hnsw_separate', 'hnsw_separate_shared', 'hnsw_separate_optimistic')   # no-merge operators: per-leaf hnswlib indexes, nothing merged
LABELS = {'fresh': 'reimplementation', 'insert': 'reimplementation', 'closure': 'proxy', 'stitch': 'proxy',
          'hnsw_fresh': 'faithful', 'hnsw_insert': 'faithful', 'hnsw_separate': 'faithful',
          'hnsw_separate_shared': 'reimplementation', 'hnsw_separate_optimistic': 'reimplementation'}
OP_DESC = {'fresh': 'fresh FlatGraph rebuild over the live set (reference)',
           'insert': 'FlatGraph insert_merge (insert smaller segment into larger graph)',
           'closure': 'union + closure_merge_batched (seed-and-propagate, proxy)',
           'stitch': 'union + stitch_by_search of a fraction p of each side (proxy)',
           'hnsw_fresh': 'hnswlib 0.8.0 fresh build over the live set (reference)',
           'hnsw_insert': 'hnswlib 0.8.0 add_items into the existing larger index (Lucene/hnswlib semantics)',
           'hnsw_separate': 'hnswlib 0.8.0 per-leaf indexes searched separately, top-k merged (no merge)',
           'hnsw_separate_shared': 'hnswlib 0.8.0 per-leaf indexes searched sequentially with one shared global top-K '
                                   'bound (Lucene >= 9.10 MultiLeafKnnCollector-style; no merge)',
           'hnsw_separate_optimistic': 'hnswlib 0.8.0 per-leaf indexes, Lucene >= 10.3 optimistic per-leaf k + seeded '
                                       're-entry (AbstractKnnVectorQuery; no merge)'}


def add_shared_args(ap):
    """E4 options of the hnsw_separate_shared operator (also used by lifecycle_del.py)."""
    ap.add_argument('--shared_k', type=int, default=0,
                    help='hnsw_separate_shared: size K of the global heap whose K-th distance bounds every segment search '
                    '(0 = ef, Lucene\'s collector size; e.g. 10 = the final top-k)')
    ap.add_argument('--shared_greediness', type=float, default=-1.0,
                    help='hnsw_separate_shared: <0 = plain shared bound from the first node; 0..1 = Lucene '
                    'MultiLeafKnnCollector formula (bound only after k local results, local floor of the best '
                    'max(1, round((1-g)k)); Lucene default g=0.9, from memory)')
    ap.add_argument('--shared_order', default='size_desc', choices=['size_desc', 'given'],
                    help='hnsw_separate_shared: segment search order (largest live count first, or the leaf order)')
    ap.add_argument('--shared_sync', default='live', choices=['live', 'lucene'],
                    help='hnsw_separate_shared: live = bound read from the global heap after every node (E4); lucene = '
                    'Lucene 9.10-10.2 MultiLeafKnnCollector sync (pending top-K pushed and a per-segment snapshot '
                    'refreshed at the first k and every 256 visits, never flushed at segment end); needs '
                    '--shared_greediness in [0, 1]. "Lucene 9.12-10.2" = --shared_sync lucene --shared_greediness 0.9 '
                    '--shared_order given')
    ap.add_argument('--opt_lambda', type=float, default=16.0,
                    help='hnsw_separate_optimistic: LAMBDA of the per-segment k (Lucene main AbstractKnnVectorQuery: 16)')


def optimistic_info(a):
    """JSON record of the optimistic-search settings (hnsw_separate_optimistic only)."""
    return {'lambda': a.opt_lambda, 'K': 'ef (Lucene query k)',
            'per_segment_k': '(int) max(1, ef p + lambda sqrt(ef p (1-p))), p = segment elements (incl. deleted) / all',
            'reentry': 'one seeded pass (beam ef, seeds = phase-1 results) for every segment whose worst phase-1 '
                       'result is <= the ef-th merged distance',
            'source': 'apache/lucene main f2b061406c AbstractKnnVectorQuery.java [4b982fffe2] L57, L106-152, L272-347, '
                      'L433-475', 'semantics': 'bench/cpp/hnsw_wrap.cpp search_separate_optimistic; bench/E4_shared_bound.md'}


def shared_info(a):
    """JSON record of the shared-bound settings (hnsw_separate_shared only)."""
    return {'shared_k': a.shared_k, 'heap_size': 'ef' if a.shared_k <= 0 else f'max({a.shared_k}, k)',
            'greediness': a.shared_greediness,
            'mode': 'plain shared bound' if a.shared_greediness < 0 else 'Lucene MultiLeafKnnCollector formula',
            'order': a.shared_order, 'order_rule': ('largest live element count first, ties in leaf order'
                                                    if a.shared_order == 'size_desc' else 'leaf order'),
            'global_update': ('after every collected node' if a.shared_sync == 'live' else
                              'Lucene 9.10-10.2 sync: first k and every 256 visits, per-segment snapshot, no flush'),
            'sync': a.shared_sync, 'segments': 'sequential',
            'semantics': 'bench/cpp/hnsw_wrap.cpp search_separate_shared; bench/E4_shared_bound.md'}


def shared_suffix(a):
    """'' for the default settings, else e.g. '_k10_g0.9_given' (operator key / file name)."""
    s = ''
    if a.shared_k > 0:
        s += f'_k{a.shared_k}'
    if a.shared_greediness >= 0:
        s += f'_g{a.shared_greediness:g}'
    if a.shared_order != 'size_desc':
        s += f'_{a.shared_order}'
    if a.shared_sync != 'live':
        s += f'_sync{a.shared_sync}'
    return s


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default='sift1m', help="dataset name (bench/driver/datasets.py) or 'raw' with --base/--queries/--gt")
    ap.add_argument('--base', default=None, help='raw mode: base vectors .fbin (float32) / .u8bin (uint8) / .i8bin (int8 codes + .tab.npz)')
    ap.add_argument('--queries', default=None, help='raw mode: queries .fbin / .u8bin / .fvecs')
    ap.add_argument('--gt', default=None, help='raw mode: ground truth .npy (int64 [nq,>=10]) or big-ann gt bin; else computed block-wise')
    ap.add_argument('--dtype', default='auto', choices=['auto', 'float32', 'float16', 'uint8', 'int8'],
                    help='vector storage: auto = uint8 for bigann*, int8/float16 for .i8bin/.f16bin bases, else float32')
    ap.add_argument('--free_leaves', dest='free_leaves', action='store_true', default=True,
                    help='(default) drop leaf graphs once consumed by a merge (rebuilt per operator); in-place insert_merge '
                    'when the base is not needed again')
    ap.add_argument('--no_free_leaves', dest='free_leaves', action='store_false', help='keep every leaf for the whole process (the earlier behaviour)')
    ap.add_argument('--d', type=int, default=None, help='--estimate only: dimension (default from the dataset name)')
    ap.add_argument('--estimate', action='store_true', help='print the expected peak RSS for these settings and exit (no data loaded)')
    ap.add_argument('--n', type=int, default=20000)
    ap.add_argument('--nq', type=int, default=500)
    ap.add_argument('--data_root', default='data')
    ap.add_argument('--order', default='random', choices=histories.ORDERS)
    ap.add_argument('--schedule', default='sequential', choices=histories.ALL_SCHEDULES,
                    help='tiered_capped (E8, bench/E8_capped_tiered.md): give --n_segments and --max_segment; hnsw_insert only')
    ap.add_argument('--R', type=int, default=None, help='number of merge events (leaves = R+1)')
    ap.add_argument('--n_segments', type=int, default=None)
    ap.add_argument('--segment_size', type=int, default=None)
    ap.add_argument('--fanout', type=int, default=2, help='tiered fanout')
    capped.add_args(ap)   # E8: --max_segment, --final_shared
    ap.add_argument('--ratio', type=int, default=10, help='leveled size ratio')
    ap.add_argument('--operators', default='insert', help='comma list of ' + ','.join(OPERATORS))
    ap.add_argument('--seed_frac', type=float, default=0.05, help='closure: seed fraction per side')
    ap.add_argument('--refine', type=int, default=0, help='closure: refine passes')
    ap.add_argument('--stitch_p', type=float, default=0.1, help='stitch: fraction of each side re-pruned by search')
    ap.add_argument('--fresh_every', default='auto', help='all | proto | none | comma-separated rounds (auto: all for n<=100K else proto = {R//2, R})')
    ap.add_argument('--eval_entries', default='both', choices=['own', 'medoid', 'both'])
    ap.add_argument('--deg', type=int, default=32, help='FlatGraph R (max degree); JSON key R as in E5')
    ap.add_argument('--alpha', type=float, default=1.2)
    ap.add_argument('--ef_c', type=int, default=100)
    ap.add_argument('--efs', default='10,20,30,50,75,100,150,200,300,400')
    ap.add_argument('--repeats', type=int, default=1, help='timing repeats per ef (median of means)')
    ap.add_argument('--recall_ceiling', type=float, default=0.995,
                    help='extend every ef sweep by ef=ceil(1.5*ef) while recall@10 at the largest ef is below this')
    ap.add_argument('--ef_max', type=int, default=3000, help='upper bound of the adaptive ef extension')
    ap.add_argument('--threads', type=int, default=1, help='threads for builds/merges (hnswlib add_items, FlatGraph build / insert_merge in '
                    'batches of --batch points; 1 = deterministic sequential); search is always 1')
    ap.add_argument('--batch', type=int, default=1024, help='FlatGraph parallel insertion batch (points per barrier)')
    ap.add_argument('--closure_threads', default=None,
                    help='closure: comma list of thread counts (default: --threads). The first value produces the graph that '
                    'continues the history; every further value re-runs the same merge on its own union of the same inputs '
                    '(timed, phase table, per-vertex list comparison with the kept graph) under closure_threads in the round '
                    'row. Needs a .so with has_closure_threads (older builds: closure runs serially, flag ignored)')
    ap.add_argument('--hnsw_external', action='store_true', help='hnswlib external storage: links only, vectors read from the Space')
    ap.add_argument('--node_stats_sample', type=int, default=None,
                    help='trace node_stats for a fixed random sample of N nodes (default: all nodes up to 2M, 100K above)')
    ap.add_argument('--visit', default='bitset', choices=['bitset', 'tags'], help='per-thread search visit set (bitset n/8 B, tags 4n B)')
    ap.add_argument('--hnsw_M', type=int, default=16, help='hnswlib M (layer-0 max degree 2M)')
    ap.add_argument('--hnsw_efc', type=int, default=100)
    ap.add_argument('--hnsw_kernel', default='hnswlib', choices=['hnswlib', 'mb'])
    add_shared_args(ap)
    ap.add_argument('--seed_rng', type=int, default=None, help='numpy rng for closure seeds / stitch samples (default 5, '
                    'or derived from --seed_all)')
    histories.add_seed_args(ap)
    metrics.add_eval_args(ap)
    ap.add_argument('--trace', default=None, help='trace directory (bench/driver/traces.py)')
    ap.add_argument('--region_of', default=None, help='reuse an existing region_of.npy (same n and order; its sibling '
                    'manifest.json supplies the region_of info) instead of recomputing the k-means labels')
    ap.add_argument('--step_log', action='store_true', help='log wall, RSS, major/minor faults and user/sys CPU around '
                    'GT, medoid, each evaluation policy, perf search, fresh builds and trace writes')
    ap.add_argument('--thp_disable', action='store_true', help='prctl(PR_SET_THP_DISABLE, 1) at start: no transparent '
                    'huge pages for this process (and its children), against direct-compaction stalls near full memory')
    ap.add_argument('--trace_ef', type=int, default=100)
    ap.add_argument('--snapshot', default='auto', help='graph.npz snapshots: every | final | none (auto: every for n<=100K else final)')
    ap.add_argument('--out', default=None, help='output .json (single operator) or stem -> <stem>_<operator>.json; '
                    'default results/A/<machine>/lc_<src>_n<n>_<order>_<schedule>_R<R>_<operator>.json')
    ap.add_argument('--machine', default=None)
    # ---- diagnosis family D; every flag is a no-op with an older .so (hasattr guards) ----
    ap.add_argument('--phases', action='store_true', help='per-round phase tables (needs a .so built with -DMB_PHASES=ON)')
    ap.add_argument('--perf', action='store_true', help='hardware counters around every merge / fresh build and a search batch '
                    'per evaluated graph (perf_event_open; no-op where unavailable)')
    ap.add_argument('--perf_ef', type=int, default=100, help='ef of the per-round counter search batch (single thread, medoid entry)')
    ap.add_argument('--provenance', action='store_true', help='per-slot edge provenance in every FlatGraph; per-round class '
                    'composition in the JSON (and in graph.npz snapshots)')
    ap.add_argument('--save_graph', default=None, help='directory: write <op>_r<R>.npz (CSR + provenance + node_segment/round + '
                    'medoid) of the final merged graph and fresh_flat_r<R>.npz of the final fresh reference (for bench.driver.diag)')
    ap.add_argument('--save_rounds', default=None, help="with --save_graph: 'all' or comma list of rounds whose merged graph "
                    "(and fresh flat reference, where one is built) are saved (default: the final round only)")
    a = ap.parse_args(argv)
    histories.resolve_seed_args(a)
    if a.seed_rng is None:
        a.seed_rng = histories.derive_seed(5, a.seed_all)
    return a


def cpu_s():
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime


class StepLog:
    """Context manager: one log line per step with wall, current/peak RSS, major/minor page faults and user/sys CPU."""
    on = False

    def __init__(self, name):
        self.name = name

    @staticmethod
    def _rss_mb():
        try:
            with open('/proc/self/statm') as f:
                return int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 2**20
        except OSError:
            return float('nan')

    def __enter__(self):
        if self.on:
            self.t0, self.ru0 = time.time(), resource.getrusage(resource.RUSAGE_SELF)
            print(f'[{time.strftime("%F %T")}] step {self.name} begin rss={self._rss_mb():.0f}MB', flush=True)
        return self

    def __exit__(self, *exc):
        if self.on:
            ru = resource.getrusage(resource.RUSAGE_SELF)
            print(f'[{time.strftime("%F %T")}] step {self.name} end wall={time.time()-self.t0:.1f}s '
                  f'user={ru.ru_utime-self.ru0.ru_utime:.1f}s sys={ru.ru_stime-self.ru0.ru_stime:.1f}s '
                  f'majflt={ru.ru_majflt-self.ru0.ru_majflt} minflt={ru.ru_minflt-self.ru0.ru_minflt} '
                  f'rss={self._rss_mb():.0f}MB peak={peak_rss_mb():.0f}MB', flush=True)
        return False


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == 'darwin' else r / 2**10


def dequant_of(sp):
    """(scale, offset) for an int8 Space, else None."""
    return (np.asarray(sp.scale), np.asarray(sp.offset)) if sp.dtype == 'int8' else None


def blocked_medoid(X, ids, dequant=None, block=1 << 20):
    """Exact medoid of X[ids] (nearest point to the mean) without materialising X[ids]: float64
    mean over blocks, then the argmin of the squared distance over blocks."""
    from bench.driver.traces import as_f32
    d = X.shape[1]
    acc = np.zeros(d, dtype=np.float64)
    for s in range(0, len(ids), block):
        acc += as_f32(X, ids[s:s + block], dequant).astype(np.float64).sum(0)
    mean = (acc / len(ids)).astype(np.float32)
    best, best_id = np.inf, int(ids[0])
    for s in range(0, len(ids), block):
        dd = ((as_f32(X, ids[s:s + block], dequant) - mean) ** 2).sum(1)
        j = int(np.argmin(dd))
        if dd[j] < best:
            best, best_id = float(dd[j]), int(ids[s + j])
    return best_id


def load_raw(base, queries, gt, n, nq, dtype):
    """Raw-file mode: base .fbin/.u8bin/.i8bin (+ .tab.npz), queries .fbin/.u8bin/.fvecs, gt .npy or
    big-ann bin (or None -> block-wise exact GT, cached next to the base).
    Returns (X, Q, gt int64[nq,10], dequant)."""
    dq = None
    if base.endswith('.i8bin'):
        X = datasets.read_bin_prefix(base, n, np.int8, keep_dtype=True)
        tab = np.load(base + '.tab.npz')
        dq = (tab['scale'].astype(np.float32), tab['offset'].astype(np.float32))
        if dtype not in ('auto', 'int8'):
            raise SystemExit('an .i8bin base is int8 only')
    elif base.endswith('.f16bin'):   # bench/driver/tofp16.py output
        X = datasets.read_bin_prefix(base, n, np.float16, keep_dtype=(dtype in ('auto', 'float16')))
    elif base.endswith('.u8bin'):
        X = datasets.read_bin_prefix(base, n, np.uint8, keep_dtype=(dtype in ('auto', 'uint8')))
    else:
        X = datasets.read_bin_prefix(base, n, np.float32)
    if queries.endswith('.fvecs'):
        Q = datasets.read_fvecs(queries, nq)
    else:
        Q = datasets.read_bin_prefix(queries, nq, np.uint8 if queries.endswith('.u8bin') else np.float32)
    if gt and gt.endswith('.npy'):
        G = np.load(gt)[:len(Q), :10].astype(np.int64)
    elif gt:
        G = datasets.read_gt_bin(gt, len(Q), 10)[0]
    else:
        cp = f'{base}.gt_n{len(X)}_q{len(Q)}_k10.npy'
        if os.path.exists(cp):
            G = np.load(cp)
        else:
            G = datasets.knn_blocked(X, Q, 10, scale=dq[0] if dq else None, offset=dq[1] if dq else None)[0]
            np.save(cp, G)
    return X, Q, G, dq


def quantize_in_memory(X, sample_n=1_000_000, seed=3, block=1 << 20):
    """int8 codes + (scale, offset) of a float32 matrix (table fitted on a random sample)."""
    rng = np.random.default_rng(seed)
    samp = np.sort(rng.choice(len(X), min(sample_n, len(X)), replace=False))
    scale, offset = mb.Space.quantize_int8_table(np.ascontiguousarray(X[samp], dtype=np.float32))
    X8 = np.empty(X.shape, dtype=np.int8)
    for s in range(0, len(X), block):
        X8[s:s + block] = mb.Space.encode_int8(np.ascontiguousarray(X[s:s + block], dtype=np.float32), scale, offset)
    return X8, (scale, offset)


DATASET_DIMS = {'siftsmall': 128, 'sift1m': 128, 'sift': 128, 'bigann10m': 128, 'bigann100m': 128, 'bigann1b': 128,
                'gist1m': 960, 'deep1m': 96, 'deep10m': 96, 'deep100m': 96, 'deep1b': 96, 'glove100': 100,
                'openai1m': 1536}
# live FlatGraphs / hnswlib indexes (in units of n elements) at the peak of each operator's run:
# leaves + current graph + insert_merge copy / union + fresh reference (see estimate()). With
# --free_leaves (default) the leaves are dropped as they are consumed and insert_merge runs in place:
# insert = base(+incoming) + fresh reference, closure = inputs + union + reverse adjacency, stitch = inputs + union.
FLAT_LIVE = {'fresh': 2, 'insert': 3, 'closure': 4, 'stitch': 3}
FLAT_LIVE_FREE = {'fresh': 2, 'insert': 2, 'closure': 3, 'stitch': 2}
HNSW_LIVE = {'hnsw_fresh': 2, 'hnsw_insert': 3, 'hnsw_separate': 2, 'hnsw_separate_shared': 2, 'hnsw_separate_optimistic': 2}


def estimate(n, d, dtype, ops, deg=32, threads=1, hnsw_M=16, hnsw_external=False, snapshot='none',
             node_stats_sample=None, visit='bitset', nq=1000, free_leaves=True):
    """Expected peak RSS (bytes) of a lifecycle run, by component. Returns (rows, total)."""
    GB = 2.0 ** 30
    vb = {'float32': 4, 'float16': 2}.get(dtype, 1)
    rows = []
    rows.append(('vectors', f'n x d x {vb} B ({dtype})', n * d * vb))
    flat_ops = [o for o in ops if o in FLAT_LIVE]
    hnsw_ops = [o for o in ops if o in HNSW_LIVE]
    per_graph = n * (4 * deg + 9)   # adjacency int32[n*R] + deg int32 + present uint8 + stamp int32
    if flat_ops:
        live = FLAT_LIVE_FREE if free_leaves else FLAT_LIVE
        k = max(live[o] for o in flat_ops)
        rows.append(('FlatGraphs', f'{k} live x n x (4R + 9) B (R={deg}; {"/".join(flat_ops)}; '
                     f'{"free_leaves + in-place insert" if free_leaves else "leaves kept"})', k * per_graph))
        rows.append(('visit sets (flat)', f'{threads} threads x ' + ('n/8 B (bitset)' if visit == 'bitset' else '4n B (tags)'),
                     threads * (n // 8 if visit == 'bitset' else 4 * n)))
    if hnsw_ops:
        k = max(HNSW_LIVE[o] for o in hnsw_ops)
        links = 4 * (2 * hnsw_M + 1) + 8 + 4 + 8 + 56   # level-0 links+count, label, level, linklist ptr, label_lookup
        per_el = links + (8 if hnsw_external else d * vb)
        rows.append(('hnswlib', f'{k} live x n x ({"8 (external)" if hnsw_external else f"d x {vb}"} + 8M + 80) B (M={hnsw_M}; '
                     f'{"/".join(hnsw_ops)})', k * n * per_el))
        rows.append(('hnswlib visited lists', f'{threads} threads x 2n B', threads * 2 * n))
    rows.append(('ground truth / queries', 'knn_blocked block 2^20 x d x 4 B + Q, gt', min(n, 1 << 20) * d * 4 + nq * d * 4 + nq * 80))
    if snapshot != 'none' or node_stats_sample == 0:
        rows.append(('trace CSR + node stats', 'n x (8 + 4R) B + 9n B (snapshot or full node_stats)', n * (8 + 4 * deg) + 9 * n))
    else:
        rows.append(('trace node stats (sampled)', 'degrees + in_degrees + present = 9n B', 9 * n))
    rows.append(('python + faiss + numpy baseline', '', int(0.5 * GB)))
    total = sum(r[2] for r in rows)
    return rows, total


def print_estimate(a):
    ops = [o.strip() for o in a.operators.split(',') if o.strip()]
    d = a.d or DATASET_DIMS.get(a.src)
    if d is None:
        raise SystemExit('--estimate needs --d for this --src')
    dtype = a.dtype
    if dtype == 'auto':
        b = a.base or ''
        dtype = 'uint8' if a.src.startswith('bigann') else 'int8' if b.endswith('.i8bin') else 'float16' if b.endswith('.f16bin') else 'float32'
    snap = a.snapshot if a.snapshot != 'auto' else ('every' if a.n <= 100000 else 'final')
    nss = a.node_stats_sample if a.node_stats_sample is not None else (0 if a.n <= 2_000_000 else 100000)
    rows, total = estimate(a.n, d, dtype, ops, a.deg, a.threads, a.hnsw_M, a.hnsw_external, snap, nss, a.visit, a.nq, a.free_leaves)
    GB = 2.0 ** 30
    print(f'peak RSS estimate: src={a.src} n={a.n:,} d={d} dtype={dtype} R={a.deg} threads={a.threads} '
          f'operators={",".join(ops)} hnsw_M={a.hnsw_M} hnsw_external={a.hnsw_external} snapshot={snap} node_stats_sample={nss} '
          f'free_leaves={a.free_leaves}')
    for name, how, b in rows:
        print(f'  {name:34s} {b / GB:9.1f} GB   {how}')
    print(f'  {"TOTAL":34s} {total / GB:9.1f} GB   (request ~1.2x in slurm)')
    return total


class SeparateIndex:
    """'Search separately' baseline: a list of hnswlib leaf indexes over disjoint id sets."""
    supports_entries = False

    def __init__(self, indexes, n):
        self.indexes = list(indexes)
        self.n = n

    def search_batch(self, Q, ef, k, entries=None, threads=1):
        return mb.search_separate(Q, ef, k, self.indexes, threads)

    def n_edges(self):
        return sum(h.n_edges() for h in self.indexes)

    def degrees(self):
        d = np.zeros(self.n, dtype=np.int32)
        for h in self.indexes:
            d += h.degrees()
        return d

    def present(self):
        p = np.zeros(self.n, dtype=np.uint8)
        for h in self.indexes:
            p |= h.present()
        return p

    @property
    def entries(self):
        return np.array([h.entry_point() for h in self.indexes], dtype=np.int64)

    def in_degrees(self):
        d = np.zeros(self.n, dtype=np.int32)
        for h in self.indexes:
            d += h.in_degrees()
        return d

    def neighbors(self, u):
        for h in self.indexes:
            nb = h.neighbors(u)
            if len(nb):
                return nb
        return np.empty(0, dtype=np.int64)

    def to_csr(self):
        deg = self.degrees()
        indptr = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(deg, out=indptr[1:])
        indices = np.empty(indptr[-1], dtype=np.int32)
        for h in self.indexes:
            ip, ix = h.to_csr()
            rows = np.where(np.diff(ip) > 0)[0]
            for u in rows:
                indices[indptr[u]:indptr[u + 1]] = ix[ip[u]:ip[u + 1]]
        return indptr, indices


class SharedSeparateIndex(SeparateIndex):
    """E4: the same leaf indexes, searched with one shared global top-K bound (mergebench.search_separate_shared)."""

    def __init__(self, indexes, n, shared_k=0, greediness=-1.0, size_desc=True, sync='live'):
        super().__init__(indexes, n)
        self.shared_k, self.greediness, self.size_desc = int(shared_k), float(greediness), bool(size_desc)
        self.sync = sync

    def search_batch(self, Q, ef, k, entries=None, threads=1):
        if self.sync == 'live':   # the E4 call, unchanged
            return mb.search_separate_shared(Q, ef, k, self.indexes, threads, self.shared_k, self.greediness, self.size_desc)
        return mb.search_separate_shared(Q, ef, k, self.indexes, threads, self.shared_k, self.greediness, self.size_desc,
                                         sync=self.sync)

    def order(self):
        return list(mb.shared_search_order(self.indexes, self.size_desc))


class OptimisticSeparateIndex(SeparateIndex):
    """E4b: the same leaf indexes, Lucene >= 10.3 optimistic search (mergebench.search_separate_optimistic)."""

    def __init__(self, indexes, n, lam=16.0):
        super().__init__(indexes, n)
        self.lam = float(lam)

    def search_batch(self, Q, ef, k, entries=None, threads=1):
        return mb.search_separate_optimistic(Q, ef, k, self.indexes, threads, self.lam)


def thp_disable():
    """prctl(PR_SET_THP_DISABLE=41, 1): no THP for this process; read back with PR_GET_THP_DISABLE=42.
    No root needed (Linux >= 3.15). Returns a short status string; never raises."""
    try:
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        rc = libc.prctl(41, 1, 0, 0, 0)
        if rc != 0:
            return f'failed errno={ctypes.get_errno()}'
        return f'ok (PR_GET_THP_DISABLE={libc.prctl(42, 0, 0, 0, 0)})'
    except Exception as e:  # non-Linux (macOS has no prctl)
        return f'unavailable ({type(e).__name__}: {e})'


def main(argv=None):
    a = parse_args(argv)
    metrics.numa_setup(a)   # before any data is loaded
    StepLog.on = bool(a.step_log)
    if a.thp_disable:
        print(f'[{time.strftime("%F %T")}] thp_disable: {thp_disable()}', flush=True)
    machine = a.machine or machine_name()
    ops = [o.strip() for o in a.operators.split(',') if o.strip()]
    for o in ops:
        if o not in OPERATORS:
            raise SystemExit(f'unknown operator {o}; choose from {OPERATORS}')
    if 'hnsw_separate_shared' in ops and not getattr(mb, 'has_shared_bound', False):
        raise SystemExit('hnsw_separate_shared needs search_separate_shared (rebuild bench/cpp: has_shared_bound)')
    if 'hnsw_separate_optimistic' in ops and not getattr(mb, 'has_optimistic', False):
        raise SystemExit('hnsw_separate_optimistic needs search_separate_optimistic (rebuild bench/cpp: has_optimistic)')
    if a.shared_sync == 'lucene' and not (0 <= a.shared_greediness <= 1):
        raise SystemExit('--shared_sync lucene needs --shared_greediness in [0, 1] (Lucene default 0.9)')
    capped.check(a, ops, ('hnsw_insert',))   # E8 (no-op for the other schedules)
    if capped.is_capped(a) and a.eval_entries == 'medoid':
        raise SystemExit('--schedule tiered_capped needs the own (hierarchy) policy: --eval_entries own|both')
    efs = tuple(int(x) for x in a.efs.split(','))
    n = a.n
    if a.estimate:
        print_estimate(a)
        return 0

    def sd(base):   # Python-side seed: today's value unless --seed_all
        return histories.derive_seed(base, a.seed_all)
    seed_info = {'order': a.order_seed, 'segments_flat': f'{sd(100)}+i', 'segments_hnsw': f'{sd(100)}+i', 'fresh_flat': sd(0),
             'insert_merge': sd(0), 'fresh_hnsw': sd(100), 'closure_stitch_rng': a.seed_rng, 'int8_sample': sd(3),
             'order_kmeans': sd(7), 'trace_node_stats_sample': sd(3), 'trace_region_of': 3}
    mb.set_num_threads(a.threads)
    # ---- compatibility with an older compiled mergebench: every later binding is optional ----
    NEW_CORE = hasattr(mb, 'set_visit_mode')   # newer .so: threads/batch, dtypes, external storage, visit modes
    HAS_FP16 = getattr(mb, 'has_fp16', False)   # newer .so: float16 Space, insert_merge_inplace
    if a.dtype == 'float16' and not HAS_FP16:
        raise SystemExit('rebuild bench/cpp (bench/build.sh) for --dtype float16')
    if NEW_CORE:
        mb.set_visit_mode(a.visit)
    elif a.visit != 'bitset':
        print('old mergebench .so: --visit ignored (uint32 tags)', flush=True)
    visit_mode = mb.get_visit_mode() if NEW_CORE else 'tags'
    DIAG = hasattr(mb, 'has_diag')   # diagnosis-family .so (phases / perf / provenance)
    if (a.phases or a.perf or a.provenance) and not DIAG:
        print('old mergebench .so: --phases/--perf/--provenance ignored (rebuild bench/cpp)', flush=True)
        a.phases = a.perf = a.provenance = False
    if a.phases:
        if not mb.phases_compiled:
            print('--phases: this .so was built without -DMB_PHASES=ON; phase tables will be empty', flush=True)
        mb.phases_enable(True)
    perf_ok = False
    if a.perf:
        perf_ok, why = mb.perf_available()
        print(f'--perf: perf_event_open available={perf_ok} {why}', flush=True)
    if a.provenance:
        mb.set_provenance(True)
    if not NEW_CORE and (a.threads > 1 or a.hnsw_external or a.dtype in ('uint8', 'int8') or a.src == 'raw'):
        print('old mergebench .so: FlatGraph builds run sequentially; --hnsw_external / --dtype uint8|int8 / --src raw '
              'need a rebuilt .so', flush=True)
        if a.hnsw_external or a.dtype in ('uint8', 'int8', 'float16') or a.src == 'raw':
            raise SystemExit('rebuild bench/cpp (bench/build.sh) for --hnsw_external, --dtype uint8|int8|float16 or --src raw')
    if a.snapshot == 'auto':
        a.snapshot = 'every' if n <= 100000 else 'none'   # lean outputs: no CSR snapshots above 100K (storage policy 2026-11-06); pass --snapshot final explicitly when a graph must be kept

    t_load = time.time()
    dequant = None
    if a.src == 'raw':
        if not (a.base and a.queries):
            raise SystemExit('--src raw needs --base and --queries')
        X, Q, gt_full, dequant = load_raw(a.base, a.queries, a.gt, n, a.nq, a.dtype)
        n = a.n = len(X)
    else:
        dtype = a.dtype
        if dtype == 'auto':
            dtype = 'uint8' if a.src.startswith('bigann') else 'float32'
        if dtype == 'uint8':
            X, Q, gt_full, _ = datasets.load(a.src, n, a.nq, data_root=a.data_root, dtype='uint8')
        else:   # the older call, unchanged
            X, Q, gt_full, _ = datasets.load(a.src, n, a.nq, data_root=a.data_root)
        if dtype == 'int8':
            X, dequant = quantize_in_memory(X, seed=sd(3))
        elif dtype == 'float16':
            X = X.astype(np.float16)
    a.dtype = str(X.dtype)
    Q = np.ascontiguousarray(Q[:a.nq], dtype=np.float32)
    gt_full = gt_full[:len(Q)]
    hist = histories.build_history(n, a.order, a.schedule, X, n_merges=a.R, n_segments=a.n_segments,
                                   segment_size=a.segment_size, fanout=a.fanout, ratio=a.ratio,
                                   order_seed=a.order_seed, kmeans_seed=sd(7), max_segment=a.max_segment)
    segs, events, L, R = hist['segments'], hist['events'], hist['L'], hist['R']
    node_segment, node_round = hist['node_segment'], hist['node_round']
    print(f'loaded {a.src} n={n} d={X.shape[1]} dtype={X.dtype} nq={len(Q)} in {time.time()-t_load:.1f}s; order={a.order} '
          f'order_seed={a.order_seed} seed_all={a.seed_all} '
          f'schedule={a.schedule} L={L} R={R}; machine={machine} threads={a.threads} openmp={mb.has_openmp} '
          f'visit={visit_mode} hnsw_external={a.hnsw_external} rss={peak_rss_mb():.0f}MB harness={harness_version()}', flush=True)
    print('history:', histories.describe(events), flush=True)

    if a.fresh_every == 'auto':
        a.fresh_every = 'all' if n <= 100000 else 'proto'
    if a.fresh_every == 'all':
        fresh_rounds = set(range(1, R + 1))
    elif a.fresh_every == 'proto':
        fresh_rounds = {max(1, R // 2), R}
    elif a.fresh_every == 'none':
        fresh_rounds = set()
    else:
        fresh_rounds = {int(x) for x in a.fresh_every.split(',')}
    fresh_rounds.add(R)
    by_round = {e['round']: e for e in events}
    out_ids = {e['output_id']: histories.ids_of(segs, e['output_leaves']) for e in events}
    CAPPED = capped.is_capped(a)
    if CAPPED:   # E8: final rounds get their reference in the final stage (kept for the k-segment search), not here
        cap_info = capped.info(a, hist)
        fresh_rounds -= set(cap_info['final_rounds'])
        for f in hist['final']:
            out_ids.setdefault(f['gid'], histories.ids_of(segs, f['leaves']))   # never-merged leaves
        out_ids[-1] = histories.ids_of(segs, list(range(L)))   # gid -1 = the whole live set
        print(f'capped: max_segment={a.max_segment} final k={cap_info["k_final"]} sizes='
              f'{[f["size"] for f in hist["final"]]} rounds={cap_info["final_rounds"]} in-loop fresh={sorted(fresh_rounds)}',
              flush=True)
    sp = mb.Space(X, dequant[0], dequant[1]) if dequant is not None else mb.Space(X)
    policies = ['own', 'medoid'] if a.eval_entries == 'both' else [a.eval_entries]

    os_tag = '' if a.order_seed == histories.DEFAULT_ORDER_SEED else f'_os{a.order_seed}'

    def op_key(op):   # hnsw_separate_shared with non-default settings: suffixed key (file name, per-query npz)
        if op == 'hnsw_separate_optimistic' and a.opt_lambda != 16.0:
            return op + f'_lam{a.opt_lambda:g}'
        return op + shared_suffix(a) if op == 'hnsw_separate_shared' else op

    def out_path(op):
        op = op_key(op)
        if a.out is None:
            return os.path.join(ROOT, 'results', 'A', machine, f'lc_{a.src}_n{n}_{a.order}{os_tag}_{a.schedule}_R{R}_{op}.json')
        if a.out.endswith('.json') and len(ops) == 1:
            return a.out
        return a.out.rstrip('/') + f'_{op}.json'

    if a.out is None:
        run_stem = f'lc_{a.src}_n{n}_{a.order}{os_tag}_{a.schedule}_R{R}'
    else:
        run_stem = os.path.basename(a.out.rstrip('/'))
        run_stem = run_stem[:-5] if run_stem.endswith('.json') else run_stem

    def pq_path(who, r, kind):
        """--per_query npz of one evaluated graph: run tag, order seed, operator (or 'ref'), round, graph kind"""
        return os.path.join(a.per_query, f'{run_stem}_s{a.order_seed}_{who}_r{r}_{kind}.npz') if a.per_query else None

    # ---- shared caches: ground truth, medoids, fresh references ----
    gt_cache, medoid_cache = {}, {}

    def gt_for(gid):
        if gid not in gt_cache:
            ids = out_ids[gid]
            if len(ids) == n:
                gt_cache[gid] = gt_full
            else:   # block-wise exact GT on the live set (no X[ids] copy; int8 codes dequantised)
                with StepLog(f'gt gid={gid} n={len(ids)}'):
                    gt_cache[gid] = datasets.knn_blocked(X, Q, 10, ids=ids, scale=dequant[0] if dequant else None,
                                                         offset=dequant[1] if dequant else None)[0]
        return gt_cache[gid]

    def medoid_for(gid):
        if gid not in medoid_cache:
            with StepLog(f'medoid gid={gid} n={len(out_ids[gid])}'):
                medoid_cache[gid] = blocked_medoid(X, out_ids[gid], dequant)
        return medoid_cache[gid]

    def evaluate(g, gid, npz=None):
        """{policy: (curve, cost, cost_us, ext)}; ext = metrics.extended_eval additions (empty without the E1/E2 flags)
        plus per_query_npz when --per_query saved this graph's per-query arrays to `npz`."""
        ev = {}
        gt = gt_for(gid)
        pqs = {}
        for pol in policies:
            if pol == 'medoid' and not getattr(g, 'supports_entries', True):
                continue
            entries = None if pol == 'own' else np.array([medoid_for(gid)], dtype=np.int64)
            pq = {} if (a.per_query and npz) else None
            with StepLog(f'eval gid={gid} policy={pol}'):
                curve = metrics.eval_curve(g, Q, gt, 10, efs, entries=entries, repeats=a.repeats,
                                           recall_ceiling=a.recall_ceiling, ef_max=a.ef_max, pq=pq)
            cost, cost_us = metrics.costs_at(curve, T)
            ext = metrics.extended_eval(g, Q, gt, curve, a, 10, entries, pq, T)
            if pq is not None:
                pqs[pol] = pq
            ev[pol] = (curve, cost, cost_us, ext)
        if pqs:
            metrics.save_per_query(npz, pqs, {'gid': int(gid), 'size': int(len(out_ids[gid])), 'order_seed': a.order_seed,
                                              'policies': list(pqs), 'efs': list(efs)})
            for pol in pqs:
                ev[pol][3]['per_query_npz'] = npz
        return ev

    KEYS = {'own': ('curve', 'cost', 'cost_us'), 'medoid': ('curve_medoid', 'cost_medoid', 'cost_us_medoid')}
    CFG_KEYS = {'own': ('curve', 'cost_at_recall', 'cost_at_recall_us'), 'medoid': KEYS['medoid']}
    EFS_USED = {'own': 'efs_used', 'medoid': 'efs_used_medoid'}
    HKEYS = {'own': ('H_r', 'H_r_us', 'fresh_cost'), 'medoid': ('H_r_medoid', 'H_r_us_medoid', 'fresh_cost_medoid')}

    EXT_KEYS = ('curve_time', 'cost_time', 'wall_us_per_query', 'qps_at_recall')

    def fields(ev, keys=KEYS):
        out = {}
        for pol, (curve, cost, cost_us, ext) in ev.items():
            kc, kcost, kus = keys[pol]
            out[kc], out[kcost], out[kus] = curve, cost, cost_us
            out[EFS_USED[pol]] = [c[0] for c in curve]   # configured efs + adaptive extension, if any
            for kk in EXT_KEYS:   # --time_curve / --qps_threads only
                if kk in ext:
                    out[kk + ('' if pol == 'own' else '_medoid')] = ext[kk]
            if 'per_query_npz' in ext:
                out['per_query_npz'] = ext['per_query_npz']
        return out

    def h_ratio(cost, ref):
        return {k: (cost[k] / ref[k] if ref.get(k) and ref[k] == ref[k] else float('nan')) for k in cost}

    def h_fields(ev, ref):
        out = {}
        for pol, (curve, cost, cost_us, ext) in ev.items():
            if pol not in ref['ev']:
                continue
            kh, khus, kfc = HKEYS[pol]
            rc, rcu, rext = ref['ev'][pol][1], ref['ev'][pol][2], ref['ev'][pol][3]
            out[kh], out[khus], out[kfc] = h_ratio(cost, rc), h_ratio(cost_us, rcu), rc
            if 'cost_time' in ext and 'cost_time' in rext:   # --time_curve: time-based H at the same targets
                out[kh.replace('H_r', 'H_r_time')] = h_ratio(ext['cost_time'], rext['cost_time'])
            if 'per_query_npz' in rext:
                out['fresh_per_query_npz'] = rext['per_query_npz']
        return out

    def fmt_cost(ev):
        pol = 'own' if 'own' in ev else 'medoid'
        cost = ev[pol][1]
        tag = '' if pol == 'own' else 'med:'
        return ' '.join(f'{tag}dcs@{t}={cost[str(t)]:6.0f}' for t in T)

    def fmt_h(row):
        parts = []
        if 'H_r' in row:
            parts.append('H_own ' + ' '.join(f'@{t}={row["H_r"][str(t)]:.3f}' for t in T))
        if 'H_r_medoid' in row:
            parts.append('H_med ' + ' '.join(f'@{t}={row["H_r_medoid"][str(t)]:.3f}' for t in T))
        return (' | ' + ' / '.join(parts)) if parts else ''

    fresh_flat, fresh_hnsw = {}, {}

    def diag_begin():
        if a.phases:
            mb.phases_reset()
        if a.perf and perf_ok:
            mb.perf_begin(a.threads)

    def diag_end(out):
        """phase table + counters of the operation that diag_begin() opened, into dict `out`"""
        if a.phases:
            out['phases'] = mb.phases_get()
        if a.perf and perf_ok:
            out['perf'] = mb.perf_end()

    CL_THREADS = getattr(mb, 'has_closure_threads', False)
    cl_threads = [int(x) for x in str(a.closure_threads or a.threads).split(',') if x.strip()]
    if not CL_THREADS and (len(cl_threads) > 1 or cl_threads[0] > 1) and 'closure' in a.operators:
        print('old mergebench .so: closure runs single-threaded (no has_closure_threads); --closure_threads ignored', flush=True)
        cl_threads = [1]

    def run_closure(gA_, gB_, side, seeds, nt):
        """union + closure at T threads -> (graph, stats, {merge_wall_s, merge_cpu_s, closure_wall_s, threads})"""
        t0_, u0_ = time.time(), cpu_s()
        g_ = mb.union_graphs(gA_, gB_)
        t1_ = time.time()
        if CL_THREADS:
            st_ = mb.closure_merge_batched_stats(g_, side, seeds, gA_, gB_, a.ef_c, a.refine, threads=nt)
        else:
            st_ = mb.closure_merge_batched_stats(g_, side, seeds, gA_, gB_, a.ef_c, a.refine)
        t2_ = time.time()
        return g_, st_, {'threads': int(nt), 'merge_wall_s': t2_ - t0_, 'merge_cpu_s': cpu_s() - u0_,
                         'closure_wall_s': t2_ - t1_, 'merge_dcs': int(st_['dcs'])}

    def list_diff(g1, g2, n_live):
        """vertices whose out-lists differ between two graphs over the same ids: exactly (order) and as sets"""
        a1, i1 = g1.to_csr()
        a2, i2 = g2.to_csr()
        if np.array_equal(a1, a2) and np.array_equal(i1, i2):
            return {'lists_differ': 0, 'lists_differ_frac': 0.0, 'lists_differ_set': 0, 'lists_differ_set_frac': 0.0,
                    'edges_only_kept': 0, 'edges_only_variant': 0}
        d1, d2 = np.diff(a1), np.diff(a2)
        r1, r2 = np.repeat(np.arange(len(d1)), d1), np.repeat(np.arange(len(d2)), d2)
        same = d1 == d2

        def differ(x1, x2):
            m1, m2 = same[r1], same[r2]
            bad = ~same
            mis = x1[m1] != x2[m2]
            bad[np.unique(r1[m1][mis])] = True
            return int(bad.sum())
        o1, o2 = np.lexsort((i1, r1)), np.lexsort((i2, r2))
        k1 = r1.astype(np.int64) * (1 << 32) + i1.astype(np.int64)
        k2 = r2.astype(np.int64) * (1 << 32) + i2.astype(np.int64)
        ex, st_ = differ(i1, i2), differ(i1[o1], i2[o2])
        return {'lists_differ': ex, 'lists_differ_frac': ex / max(n_live, 1), 'lists_differ_set': st_,
                'lists_differ_set_frac': st_ / max(n_live, 1),
                'edges_only_kept': int(np.setdiff1d(k1, k2, assume_unique=True).size),
                'edges_only_variant': int(np.setdiff1d(k2, k1, assume_unique=True).size)}

    def perf_search(g, gid):
        """counters around one single-threaded search batch at --perf_ef (medoid entry for flat graphs)"""
        if not (a.perf and perf_ok):
            return None
        entries = np.array([medoid_for(gid)], dtype=np.int64) if getattr(g, 'supports_entries', True) and 'medoid' in policies \
            and not hasattr(g, 'add_items') else None
        mb.perf_begin(1)
        t0 = time.perf_counter()
        ids_, _, dcs_, ns_ = g.search_batch(Q, max(a.perf_ef, 10), 10, entries, 1)
        wall_ = time.perf_counter() - t0
        pr = mb.perf_end()
        tot = float(dcs_.sum())
        out = {'ef': a.perf_ef, 'nq': len(Q), 'dcs': tot, 'wall_s': wall_, 'ns_per_dcs': ns_.sum() / max(tot, 1.0),
               'recall10': metrics.recall_at_k(ids_, gt_for(gid), 10), 'entry': 'medoid' if entries is not None else 'own',
               'counters': pr}
        if pr.get('ok'):
            out['per_dcs'] = {k: v / max(tot, 1.0) for k, v in pr.items() if isinstance(v, float) and k not in
                              ('time_enabled_ns', 'time_running_ns')}
        return out

    def prov_summary(g):
        if not (a.provenance and hasattr(g, 'has_provenance') and g.has_provenance()):
            return None
        pv, bn = g.provenance_csr()
        names = list(mb.PROV_CLASSES)
        cls = np.bincount(pv & 7, minlength=8)
        surv = np.bincount(pv[(pv & 8) > 0] & 7, minlength=8)
        return {'by_class': {names[i]: int(cls[i]) for i in range(8) if cls[i]},
                'survivor_by_class': {names[i]: int(surv[i]) for i in range(8) if surv[i]},
                'by_round': {str(i): int(c) for i, c in enumerate(np.bincount(bn)) if c}}

    def save_round(r):
        if not a.save_rounds:
            return r == R
        return a.save_rounds == 'all' or r in {int(x) for x in a.save_rounds.split(',')}

    def save_graph_npz(g, path, gid):
        ip, ix = g.to_csr()
        extra = {}
        if hasattr(g, 'has_provenance') and g.has_provenance():
            extra['prov'], extra['born'] = g.provenance_csr()
        np.savez(path, indptr=ip, indices=ix, present=g.present(), entries=np.asarray(g.entries, dtype=np.int64),
                 node_segment=node_segment, node_round=node_round, medoid=np.int64(medoid_for(gid)),
                 R=np.int64(a.deg), alpha=np.float32(a.alpha), **extra)
        print(f'  saved {path} ({os.path.getsize(path)/2**20:.0f} MB)', flush=True)

    def build_flat(ids, seed, epoch):
        mb.set_change_epoch(epoch)
        c0, t0, u0 = sp.dcs(), time.time(), cpu_s()
        if NEW_CORE:
            g = mb.FlatGraph.build(sp, ids, a.deg, a.alpha, a.ef_c, seed, threads=a.threads, batch=a.batch)
        else:
            g = mb.FlatGraph.build(sp, ids, a.deg, a.alpha, a.ef_c, seed)
        return g, int(sp.dcs() - c0), time.time() - t0, cpu_s() - u0

    def build_hnsw(ids, seed):
        t0, u0 = time.time(), cpu_s()
        if a.hnsw_external:
            h = mb.HnswIndex(sp, a.hnsw_M, a.hnsw_efc, len(ids), seed, a.hnsw_kernel, True)
        else:   # the older call, unchanged
            h = mb.HnswIndex(sp, a.hnsw_M, a.hnsw_efc, len(ids), seed, a.hnsw_kernel)
        d = int(h.add_items(ids, a.threads))
        return h, d, time.time() - t0, cpu_s() - u0

    def get_fresh(gid, kind, keep_graph=False):
        """Fresh reference (FlatGraph or hnswlib) over the output set of gid; evaluated once per process."""
        cache = fresh_flat if kind == 'flat' else fresh_hnsw
        if gid not in cache or (keep_graph and cache[gid].get('g') is None):
            ids = out_ids[gid]
            r = next((e['round'] for e in events if e['output_id'] == gid),
                     'final_all' if gid == -1 else f'final{gid}')   # E8 final stage: whole live set / final segment
            dg = {}
            diag_begin()
            with StepLog(f'fresh build {kind} gid={gid} n={len(ids)}'):
                if kind == 'flat':
                    g, d, w, u = build_flat(ids, sd(0), r)
                else:
                    g, d, w, u = build_hnsw(ids, sd(100))
            diag_end(dg)
            ev = evaluate(g, gid, pq_path('ref', r, f'fresh_{kind}'))
            ps = perf_search(g, gid)
            if ps:
                dg['perf_search'] = ps
            if a.save_graph and kind == 'flat' and save_round(r):
                os.makedirs(a.save_graph, exist_ok=True)
                save_graph_npz(g, os.path.join(a.save_graph, f'fresh_flat_r{r}.npz'), gid)
            cache[gid] = {'dcs': d, 'wall_s': w, 'cpu_s': u, 'edges': g.n_edges(), 'size': len(ids), 'round': r,
                          **fields(ev), **dg, 'ev': ev, 'g': g if keep_graph else None}
            print(f'  fresh[{kind}]@round{r}: size={len(ids)} build_dcs={d:,} wall={w:.1f}s edges={g.n_edges():,} '
                  f'{fmt_cost(ev)} rss={peak_rss_mb():.0f}MB', flush=True)
        return cache[gid]

    # ---- traces ----
    tracer = None
    if a.trace:
        manifest = {'src': a.src, 'n': n, 'nq': len(Q), 'metric': 'l2', 'order': a.order, 'schedule': a.schedule,
                    'n_segments': L, 'n_merges': R, 'S': L, 'R': a.deg, 'alpha': a.alpha, 'ef_c': a.ef_c,
                    'seed_frac': a.seed_frac, 'refine': a.refine, 'stitch_p': a.stitch_p,
                    'hnsw': {'version': '0.8.0', 'M': a.hnsw_M, 'ef_construction': a.hnsw_efc, 'kernel': a.hnsw_kernel,
                             'external_storage': a.hnsw_external},
                    'dtype': a.dtype, 'batch': a.batch,
                    'operators': {op: {'label': LABELS[op], 'description': OP_DESC[op]} for op in ops},
                    'history': events, 'segment_sizes': [len(s) for s in segs], 'seeds': {'segments': '100+i', 'fresh': 0,
                    'insert_merge': 0, 'closure_seed_rng': a.seed_rng, 'hnsw': 100} if a.seed_all is None else seed_info,
                    'order_seed': a.order_seed,
                    'eval_entries': a.eval_entries, 'hnsw_medoid_policy': 'layer-0 search from the live-set medoid '
                    '(no hierarchy); own = hierarchy from the top-level entry point',
                    'machine': machine, 'threads': a.threads, 'harness_version': harness_version(), 'args': vars(a),
                    'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'command': ' '.join(sys.argv)}
        tracer = TraceWriter(a.trace, manifest, Q, a.trace_ef, policies, a.snapshot, a.node_stats_sample, n, seed=sd(3))
        try:
            t0 = time.time()
            if a.region_of:   # reuse labels computed by an earlier run over the same base, n and order
                import shutil
                lab = np.load(a.region_of, mmap_mode='r')
                if len(lab) != n:
                    raise SystemExit(f'--region_of {a.region_of}: {len(lab)} labels, n={n}')
                shutil.copyfile(a.region_of, os.path.join(a.trace, 'region_of.npy'))
                mf = os.path.join(os.path.dirname(a.region_of), 'manifest.json')
                info = json.load(open(mf)).get('region_of', {}) if os.path.exists(mf) else {}
                tracer.manifest['region_of'] = {**info, 'reused_from': os.path.abspath(a.region_of)}
                tracer.dump_manifest()
            else:
                with StepLog('region_of'):
                    tracer.write_region_of(X, dequant=dequant)
            print(f'region_of.npy {"reused" if a.region_of else "written"} (K={tracer.manifest["region_of"].get("K")}) in {time.time()-t0:.1f}s', flush=True)
        except ImportError:
            print('faiss not available: region_of.npy not written', flush=True)

    # ---- shared FlatGraph leaves (never mutated by the flat operators) ----
    flat_leaves = {}
    seg_stats = {'flat': None, 'hnsw': None}

    def flat_leaf_graphs():
        if not flat_leaves:   # (re)built when empty: with --free_leaves consumed leaves are dropped, so every flat operator rebuilds them
            c0, t0 = sp.dcs(), time.time()
            each = []
            for i, s in enumerate(segs):
                g, d, w, u = build_flat(s, sd(100 + i), 0)
                flat_leaves[i] = g
                each.append(d)
            seg_stats['flat'] = {'segment_build_dcs': int(sp.dcs() - c0), 'segment_build_dcs_each': each,
                                 'segment_builds_wall_s': time.time() - t0}
            print(f'segment builds [flat]: {L} x ~{len(segs[0])} dcs={seg_stats["flat"]["segment_build_dcs"]:,} '
                  f'wall={seg_stats["flat"]["segment_builds_wall_s"]:.1f}s', flush=True)
        return flat_leaves

    def hnsw_leaf_graphs():
        """hnsw_insert mutates its base index, so leaves are rebuilt per operator (deterministic seeds)."""
        t0 = time.time()
        leaves, each = {}, []
        for i, s in enumerate(segs):
            h, d, w, u = build_hnsw(s, sd(100 + i))
            leaves[i] = h
            each.append(d)
        seg_stats['hnsw'] = {'segment_build_dcs': int(sum(each)), 'segment_build_dcs_each': each,
                             'segment_builds_wall_s': time.time() - t0}
        print(f'segment builds [hnsw]: {L} x ~{len(segs[0])} dcs={sum(each):,} wall={time.time()-t0:.1f}s', flush=True)
        return leaves

    # ---- one operator ----
    def run_operator(op):
        out = out_path(op)
        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        kind = 'hnsw' if op.startswith('hnsw') else 'flat'
        res = {'n': n, 'S': L, 'n_segments': L, 'n_merges': R, 'seed_frac': a.seed_frac, 'refine': a.refine,
               'stitch_p': a.stitch_p, 'src': a.src, 'nq': len(Q), 'R': a.deg, 'alpha': a.alpha, 'ef_c': a.ef_c,
               'efs': list(efs), 'recall_ceiling': a.recall_ceiling, 'ef_max': a.ef_max,
               'targets': [str(t) for t in T], 'order': a.order, 'order_seed': a.order_seed, 'seed_all': a.seed_all,
               'seeds': seed_info, 'schedule': a.schedule, 'per_query_dir': a.per_query, 'time_curve': bool(a.time_curve),
               'qps_threads': a.qps_threads, 'numa': dict(metrics.NUMA_INFO),
               'operator': op, 'label': LABELS[op], 'operator_description': OP_DESC[op],
               'hnsw': {'version': '0.8.0', 'M': a.hnsw_M, 'ef_construction': a.hnsw_efc, 'kernel': a.hnsw_kernel,
                        'external_storage': a.hnsw_external},
               'dtype': a.dtype, 'batch': a.batch, 'visit_mode': visit_mode, 'free_leaves': a.free_leaves,
               'history': events, 'segment_sizes': [len(s) for s in segs],
               'rounds': [], 'configs': {}, 'fresh_refs': {}, 'wall_s': {}, 'eval_entries': a.eval_entries,
               'hnsw_medoid_policy': 'layer-0 search from the live-set medoid' if kind == 'hnsw' else None,
               'medoid_by_round': {}, 'fresh_rounds': sorted(fresh_rounds),
               'machine': machine, 'threads': a.threads, 'harness_version': harness_version(),
               'openmp': bool(mb.has_openmp), 'platform': platform.platform(), 'args': vars(a),
               'diag': {'phases': bool(a.phases), 'phases_compiled': bool(getattr(mb, 'phases_compiled', False)),
                        'perf': bool(a.perf and perf_ok), 'provenance': bool(a.provenance),
                        'module': os.path.dirname(mb.__file__)},
               'command': ' '.join(sys.argv), 'started': time.strftime('%Y-%m-%d %H:%M:%S')}

        if op == 'hnsw_separate_shared':   # E4 settings (only in this operator's JSON)
            res['operator_key'] = op_key(op)
            res['shared_bound'] = shared_info(a)
        if op == 'hnsw_separate_optimistic':   # E4b settings (only in this operator's JSON)
            res['operator_key'] = op_key(op)
            res['optimistic'] = optimistic_info(a)

        def dump():
            json.dump(res, open(out, 'w'), indent=1)

        t_op = time.time()
        rng = np.random.default_rng(a.seed_rng)
        is_fresh_op = op in ('fresh', 'hnsw_fresh')
        want_fresh = set(range(1, R + 1)) if is_fresh_op else fresh_rounds
        graphs = {}
        if op in SEP_OPS or op == 'hnsw_insert':
            leaves = hnsw_leaf_graphs()
            graphs.update(leaves)
        elif op in ('insert', 'closure', 'stitch'):
            leaves = flat_leaf_graphs()
            graphs.update(leaves)
        else:
            leaves = {}
        if seg_stats[kind]:
            res.update(seg_stats[kind])
            res['wall_s']['segment_builds'] = seg_stats[kind]['segment_builds_wall_s']
        total, total_wall, total_cpu = 0, 0.0, 0.0
        hist_rows = []
        for e in events:
            r, (base, inc), gid = e['round'], e['inputs'], e['output_id']
            A_ids, B_ids = (out_ids[base] if base >= L else segs[base]), (out_ids[inc] if inc >= L else segs[inc])
            ids = out_ids[gid]
            mb.set_change_epoch(r)
            extra = {}
            cl_evs = {}   # closure variants (other thread counts) whose lists differ: their evaluations
            diag = {}
            if op not in ('fresh', 'hnsw_fresh') + SEP_OPS:
                diag_begin()
            c0, t0, u0 = sp.dcs(), time.time(), cpu_s()
            if op == 'fresh':
                ref = get_fresh(gid, 'flat', keep_graph=True)
                g, d, wall, cpu = ref['g'], ref['dcs'], ref['wall_s'], ref['cpu_s']
            elif op == 'hnsw_fresh':
                ref = get_fresh(gid, 'hnsw', keep_graph=True)
                g, d, wall, cpu = ref['g'], ref['dcs'], ref['wall_s'], ref['cpu_s']
            elif op == 'insert':
                # in place when the base is not needed again (intermediate graph, or a leaf that --free_leaves drops)
                inplace = hasattr(mb, 'insert_merge_inplace') and (base >= L or a.free_leaves)
                if inplace:
                    g = graphs[base]
                    mb.insert_merge_inplace(g, B_ids, a.ef_c, sd(0), a.threads, a.batch)
                elif NEW_CORE:
                    g = mb.insert_merge(graphs[base], B_ids, a.ef_c, sd(0), a.threads, a.batch)
                else:
                    g = mb.insert_merge(graphs[base], B_ids, a.ef_c, sd(0))
                extra = {'inplace': bool(inplace)}
                d, wall, cpu = int(sp.dcs() - c0), time.time() - t0, cpu_s() - u0
            elif op == 'closure':
                side = np.zeros(n, dtype=np.int8)
                side[B_ids] = 1
                new_seeds = rng.choice(B_ids, max(1, int(a.seed_frac * len(B_ids))), replace=False)
                seeds = np.concatenate([rng.choice(A_ids, max(1, int(a.seed_frac * len(A_ids))), replace=False), new_seeds])
                # extra thread counts first (each on its own union, timed and compared below), the kept run last so
                # that the round's phase table / wall / CPU are the kept run's
                cl_runs = {}
                for Tc in cl_threads[1:]:
                    diag_begin()
                    gT, sT, cT = run_closure(graphs[base], graphs[inc], side, seeds, Tc)
                    diag_end(cT)
                    cl_runs[Tc] = (gT, sT, cT)
                diag_begin()
                g, st, c_main = run_closure(graphs[base], graphs[inc], side, seeds, cl_threads[0])
                d, wall, cpu = int(st['dcs']), c_main['merge_wall_s'], c_main['merge_cpu_s']
                extra = {'n_seeds': int(st['n_seeds']), 'closure_rounds': int(st['n_rounds']),
                         'fallback_searches': int(st['n_fallback']), 'closure_wall_s': c_main['closure_wall_s'],
                         'closure_threads_used': int(cl_threads[0]) if CL_THREADS else 1}
                if cl_runs:
                    cmp_ = {}
                    for Tc, (gT, sT, cT) in cl_runs.items():
                        cT.update(list_diff(g, gT, len(ids)))
                        cT['dcs_equal'] = int(sT['dcs']) == d
                        cT['speedup_vs_kept'] = wall / max(cT['merge_wall_s'], 1e-9)
                        cT['closure_speedup_vs_kept'] = c_main['closure_wall_s'] / max(cT['closure_wall_s'], 1e-9)
                        if cT['lists_differ'] > 0 and r in want_fresh:   # not bit-identical: evaluate the variant too
                            cl_evs[str(Tc)] = evaluate(gT, gid, pq_path(op, r, f'closure_t{Tc}'))
                        cmp_[str(Tc)] = cT
                        print(f'    closure threads={Tc}: merge {cT["merge_wall_s"]:.1f}s wall {cT["merge_cpu_s"]:.0f} CPU-s '
                              f'(kept threads={cl_threads[0]}: {wall:.1f}s) dcs_equal={cT["dcs_equal"]} '
                              f'lists differ {cT["lists_differ_frac"]:.2e} (as sets {cT["lists_differ_set_frac"]:.2e})', flush=True)
                    extra['closure_threads'] = cmp_
                    gT = sT = cT = cl_runs = None
                if 'round_log' in st:   # (round, stitched, dcs, ns) per propagation round
                    extra['closure_round_log'] = [list(map(int, x)) for x in st['round_log']]
            elif op == 'stitch':
                g = mb.union_graphs(graphs[base], graphs[inc])
                SA = rng.choice(A_ids, max(1, int(a.stitch_p * len(A_ids))), replace=False)
                SB = rng.choice(B_ids, max(1, int(a.stitch_p * len(B_ids))), replace=False)
                mb.stitch_by_search(g, SA, graphs[inc], a.ef_c)
                mb.stitch_by_search(g, SB, graphs[base], a.ef_c)
                d, wall, cpu = int(sp.dcs() - c0), time.time() - t0, cpu_s() - u0
                extra = {'n_stitched': int(len(SA) + len(SB))}
            elif op == 'hnsw_insert':
                g = graphs[base]
                d = int(g.add_items(B_ids, a.threads))
                wall, cpu = time.time() - t0, cpu_s() - u0
            elif op == 'hnsw_separate':
                g = SeparateIndex([leaves[i] for i in e['output_leaves']], n)
                d, wall, cpu = 0, 0.0, 0.0
            elif op == 'hnsw_separate_shared':
                g = SharedSeparateIndex([leaves[i] for i in e['output_leaves']], n, a.shared_k, a.shared_greediness,
                                        a.shared_order == 'size_desc', a.shared_sync)
                d, wall, cpu = 0, 0.0, 0.0
                extra = {'n_indexes': len(g.indexes), 'search_order_leaves': [int(e['output_leaves'][j]) for j in g.order()]}
            elif op == 'hnsw_separate_optimistic':
                g = OptimisticSeparateIndex([leaves[i] for i in e['output_leaves']], n, a.opt_lambda)
                d, wall, cpu = 0, 0.0, 0.0
                extra = {'n_indexes': len(g.indexes)}
            if op not in ('fresh', 'hnsw_fresh') + SEP_OPS:
                diag_end(diag)
            with StepLog(f'perf {op} r{r}'):
                ps = perf_search(g, gid) if op not in SEP_OPS else None
            if ps:
                diag['perf_search'] = ps
            with StepLog(f'prov {op} r{r}'):
                pvs = prov_summary(g)
            if pvs:
                diag['provenance'] = pvs
            if a.save_graph and save_round(r) and op in ('insert', 'closure', 'stitch'):
                os.makedirs(a.save_graph, exist_ok=True)
                save_graph_npz(g, os.path.join(a.save_graph, f'{op}_r{r}.npz'), gid)
            graphs[gid] = g
            graphs.pop(base, None)
            graphs.pop(inc, None)
            if a.free_leaves and op not in SEP_OPS:   # consumed leaves are dropped (shared flat cache too)
                for x in (base, inc):
                    if x < L:
                        leaves.pop(x, None)
                        flat_leaves.pop(x, None)
            total += d
            total_wall += wall
            total_cpu += cpu
            print(f'[{time.strftime("%F %T")}] {op} r{r} merge done wall={wall:.1f}s', flush=True) if StepLog.on else None
            with StepLog(f'evaluate {op} r{r} (gt+medoid+policies)'):
                ev = evaluate(g, gid, pq_path(op_key(op), r, 'merged'))
            row = {'round': r, 'size': len(ids), 'inputs': [base, inc], 'output_id': gid,
                   'input_sizes': e['input_sizes'], 'merge_dcs': d, 'merge_wall_s': wall, 'merge_cpu_s': cpu,
                   'peak_rss_mb': peak_rss_mb(), 'cum_dcs': total, 'cum_wall_s': total_wall, 'cum_cpu_s': total_cpu,
                   'edges': g.n_edges(), 'avg_degree': g.n_edges() / len(ids), **fields(ev), **extra, **diag,
                   'medoid': medoid_for(gid) if 'medoid' in ev else None}
            res['medoid_by_round'][str(r)] = medoid_for(gid)
            if r in want_fresh:
                ref = get_fresh(gid, kind)
                row.update(h_fields(ev, ref))
                for tc_, ev_ in cl_evs.items():
                    row['closure_threads'][tc_]['H'] = h_fields(ev_, ref)
                res['fresh_refs'][str(r)] = {k: v for k, v in ref.items() if k not in ('ev', 'g')}
                if 'phases' in ref:   # the rebuild's phase table (insertion phases of a fresh build at --threads)
                    row['phases_rebuild'] = ref['phases']
                ref['g'] = None
            # D_r so far = mean over evaluated rounds of (H_r - 1), per policy and target
            for kh, kd in (('H_r', 'D_r'), ('H_r_medoid', 'D_r_medoid')):
                hs = [x[kh] for x in res['rounds'] + [row] if kh in x]
                if hs:
                    row[kd] = {str(t): float(np.mean([h[str(t)] - 1 for h in hs])) for t in T}
            res['rounds'].append(row)
            print(f'  {op} round {r}: {base}+{inc}->{gid} size={len(ids)} merge_dcs={d:,} wall={wall:.1f}s '
                  f'avgdeg={row["avg_degree"]:.1f} rss={row["peak_rss_mb"]:.0f}MB {fmt_cost(ev)}{fmt_h(row)}', flush=True)
            hist_rows.append({**{k: e[k] for k in ('round', 'inputs', 'output_id', 'input_sizes', 'output_size')},
                              'cost': {'dcs': d, 'cpu_s': cpu, 'wall_s': wall, 'peak_rss_mb': row['peak_rss_mb']},
                              **{k: row[k] for k in ('H_r', 'H_r_us', 'H_r_medoid', 'H_r_us_medoid', 'D_r', 'D_r_medoid',
                                                     'H_r_time', 'H_r_time_medoid') if k in row}})
            if tracer:
                tracer.write_history(op_key(op), hist_rows)
                gt_, med_ = gt_for(gid), medoid_for(gid)
                with StepLog(f'trace {op} r{r}'):
                    tracer.write_round(op_key(op), r, g, node_segment, node_round, row, X, gt_, med_, sp, final=(r == R))
            dump()
        # final configs (E5 names)
        if CAPPED:   # E8: whole live set over the k final segments (capped.run_final; bench/E8_capped_tiered.md)
            def norm(ev_):
                c_, k_, ku_, ext_ = ev_['own']
                return {'curve': c_, 'cost': k_, 'cost_us': ku_, **ext_}
            rows_by_r = {x['round']: x for x in res['rounds']}

            def cev(g_, f, kind_):
                return norm(evaluate(g_, -1 if f is None else f['gid'], pq_path(op_key(op), 'final', kind_)))

            def fresh_of(f):
                ref_ = get_fresh(-1 if f is None else f['gid'], kind, keep_graph=True)
                g_, ref_['g'] = ref_['g'], None
                return g_, {'build_dcs': ref_['dcs'], 'build_wall_s': ref_['wall_s'], 'build_cpu_s': ref_['cpu_s'],
                            'size': ref_['size'], 'seed': sd(100)}, norm(ref_['ev'])

            def row_cost(f):
                x = rows_by_r.get(f['round'])
                return {'cost': x['cost'], 'cost_us': x['cost_us']} if x else None

            def release():
                graphs.clear()
                leaves.clear()
            g = ev = None
            fe, per_seg = capped.run_final(a, hist['final'], evaluate=cev, merged_of=lambda f: graphs[f['gid']],
                                           release_merged=release, build_fresh=fresh_of, row_cost=row_cost)
            for f, mev, fev, inf in per_seg:   # H of the rounds that produced a final segment
                if f['round'] in rows_by_r:
                    x = rows_by_r[f['round']]
                    x.update({'H_r': h_ratio(mev['cost'], fev['cost']), 'H_r_us': h_ratio(mev['cost_us'], fev['cost_us']),
                              'fresh_cost': fev['cost']})
                    if 'cost_time' in fev and 'cost_time' in x:
                        x['H_r_time'] = h_ratio(x['cost_time'], fev['cost_time'])
                    if 'per_query_npz' in fev:
                        x['fresh_per_query_npz'] = fev['per_query_npz']
                    res['fresh_refs'][str(f['round'])] = {k: v for k, v in fresh_hnsw[f['gid']].items() if k not in ('ev', 'g')}
            capped.d_r(res['rounds'], 'H_r')
            res['capped'] = cap_info
            res['final_live_set'] = fe
            ff = fresh_hnsw[-1]
            res['fresh_build_dcs'] = ff['dcs']
            res['wall_s']['fresh_build'] = ff['wall_s']
            res['wall_s']['final_stage'] = fe['wall_s']
            res['configs']['fresh_full'] = {'merge_dcs': ff['dcs'], 'merge_wall_s': ff['wall_s'], 'curve': ff['curve'],
                                            'cost_at_recall': ff['cost'], 'cost_at_recall_us': ff['cost_us'],
                                            'edges': ff['edges'], 'avg_degree': ff['edges'] / n, 'size': n}
            ms = fe['merged']['separate']
            res['configs'][f'{op}_final'] = {'merge_dcs': total, 'merge_wall_s': total_wall, 'merge_cpu_s': total_cpu,
                                             'curve': ms['curve'], 'cost_at_recall': ms['cost'], 'cost_at_recall_us': ms['cost_us'],
                                             'edges': fe['merged']['edges'], 'avg_degree': fe['merged']['edges'] / n, 'size': n,
                                             'k_segments': fe['k'], 'search': 'separate across the k final segments'}
        else:
            gF = gid
            fref = get_fresh(gF, kind)
            res['fresh_build_dcs'] = fref['dcs']
            res['wall_s']['fresh_build'] = fref['wall_s']
            res['configs']['fresh_full'] = {'merge_dcs': fref['dcs'], 'merge_wall_s': fref['wall_s'],
                                            **fields(fref['ev'], CFG_KEYS), 'edges': fref['edges'],
                                            'avg_degree': fref['edges'] / n, 'size': n, 'medoid': medoid_for(gF)}
            res['configs'][f'{op}_final'] = {'merge_dcs': total, 'merge_wall_s': total_wall, 'merge_cpu_s': total_cpu,
                                             **fields(ev, CFG_KEYS), 'edges': g.n_edges(), 'avg_degree': g.n_edges() / n,
                                             'size': n, 'medoid': medoid_for(gF)}
        res['H_r'] = [{'round': x['round'], **x['H_r']} for x in res['rounds'] if 'H_r' in x]
        res['H_r_medoid'] = [{'round': x['round'], **x['H_r_medoid']} for x in res['rounds'] if 'H_r_medoid' in x]
        res['D_R'] = {k: res['rounds'][-1][k] for k in ('D_r', 'D_r_medoid') if k in res['rounds'][-1]}
        res['wall_s']['operator_total'] = time.time() - t_op
        res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
        dump()
        print(f'{op} done -> {out}  cum_merge_dcs={total:,} wall={total_wall:.1f}s  D_R={res["D_R"]}', flush=True)
        graphs.clear()

    for op in ops:
        run_operator(op)
    if tracer:
        tracer.manifest['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
        tracer.dump_manifest()
    return 0


if __name__ == '__main__':
    sys.exit(main())
