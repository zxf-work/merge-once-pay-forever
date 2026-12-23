"""Evaluation: recall/cost curves over an ef sweep and cost-at-recall interpolation.
eval_curve/interp_cost_at_recall reproduce mvi/graph.py (with an added mean µs/query column)."""
import contextlib
import ctypes
import glob
import os
import time
import numpy as np

DEFAULT_EFS = (10, 20, 30, 50, 75, 100, 150, 200, 300)
TARGETS = (0.9, 0.95, 0.99)


def recall_at_k(found, gt, k):
    """|found[:k] ∩ gt[:k]| summed over queries / (nq*k). found/gt: (nq, >=k) int arrays."""
    hits = 0
    for f, g in zip(found, gt):
        hits += len(set(f[:k].tolist()) & set(g[:k].tolist()))
    return hits / (len(gt) * k)


def search_all(graph, Q, ef, k, entries=None, threads=1):
    """Run graph.search_batch on all queries. Returns (ids, dists, dcs per query, ns per query)."""
    return graph.search_batch(np.ascontiguousarray(Q, dtype=np.float32), max(ef, k), k, entries, threads)


def recall_hits(found, gt, k):
    """Per-query |found[:k] ∩ gt[:k]| (int16[nq]); recall_at_k == hits.sum() / (nq * k)."""
    return np.fromiter((len(set(f[:k].tolist()) & set(g[:k].tolist())) for f, g in zip(found, gt)),
                       dtype=np.int16, count=len(gt))


def eval_curve(graph, Q, gt, k=10, efs=DEFAULT_EFS, entries=None, repeats=1, recall_ceiling=None, ef_max=None, pq=None):
    """List of (ef, recall@k, mean dcs/query, mean µs/query). Timing is single-threaded;
    with repeats>1 the median of per-repeat mean µs is reported (dcs/recall from the first).
    Adaptive extension (off when recall_ceiling is None, so callers without it are unchanged):
    after the configured sweep, while the recall at the largest ef is below recall_ceiling and
    ef < ef_max, append ef = ceil(1.5 * last ef) and evaluate it, so that dcs@0.95/0.99 exist on
    hard datasets (GIST). The configured list is always the minimum; the ef values actually used
    are the first column of the result (lifecycle.py records them as efs_used).
    pq (optional dict, filled in place; the curve is unchanged): per ef of the curve, pq['ef'] (int), pq['dcs']
    (dcs per query, first repeat) and pq['hits'] (recall_hits); see check_per_query / save_per_query."""
    with timing_pin():   # same core for every single-thread timing
        return _eval_curve_body(graph, Q, gt, k, efs, entries, repeats, recall_ceiling, ef_max, pq)


def _eval_curve_body(graph, Q, gt, k, efs, entries, repeats, recall_ceiling, ef_max, pq):

    out = []
    if pq is not None:
        pq.update({'ef': [], 'dcs': [], 'hits': [], 'k': int(k)})
    Q = np.ascontiguousarray(Q, dtype=np.float32)

    def one(ef):
        ids, _, dcs, ns = search_all(graph, Q, ef, k, entries)
        us = [ns.mean() / 1e3]
        for _ in range(repeats - 1):
            _, _, _, ns2 = search_all(graph, Q, ef, k, entries)
            us.append(ns2.mean() / 1e3)
        out.append((int(ef), float(recall_at_k(ids, gt, k)), float(dcs.mean()), float(np.median(us))))
        if pq is not None:
            pq['ef'].append(int(ef))
            pq['dcs'].append(np.array(dcs, copy=True))
            pq['hits'].append(recall_hits(ids, gt, k))

    for ef in efs:
        one(ef)
    if recall_ceiling is not None and out:
        ef_max = ef_max or 3000
        while out[-1][1] < recall_ceiling and out[-1][0] < ef_max:
            one(min(int(np.ceil(1.5 * out[-1][0])), ef_max))
    return out


def interp_cost_at_recall(curve, target, cost_index=2):
    """Linear interpolation of the cost needed to reach target recall (identical to
    mvi/graph.py::interp_cost_at_recall; cost_index selects dcs (2) or µs (3)). Returns nan only
    when the target is still above the recall of the most expensive point (and no cheaper pair of
    points brackets it), i.e. the sweep never reached the target: extend the sweep (eval_curve's
    recall_ceiling / ef_max) rather than treating nan as a cost."""
    pts = sorted(curve, key=lambda t: t[cost_index])
    if pts and pts[0][1] >= target:      # already above target at the cheapest setting
        return pts[0][cost_index]
    for p0, p1 in zip(pts, pts[1:]):
        r0, c0 = p0[1], p0[cost_index]
        r1, c1 = p1[1], p1[cost_index]
        if r0 < target <= r1:
            return c0 + (c1 - c0) * (target - r0) / (r1 - r0)
    if pts and pts[-1][1] >= target:
        return pts[-1][cost_index]
    return float('nan')


def costs_at(curve, targets=TARGETS):
    """{'0.9': dcs, ...} and {'0.9': µs, ...}"""
    return ({str(t): interp_cost_at_recall(curve, t, 2) for t in targets},
            {str(t): interp_cost_at_recall(curve, t, 3) for t in targets})


def timed(fn, *a, **kw):
    t0 = time.perf_counter()
    r = fn(*a, **kw)
    return r, time.perf_counter() - t0


# ---- per-query output, matched-recall time curve, multi-thread QPS ----
def add_eval_args(ap):
    """--per_query DIR / --time_curve / --time_reps / --qps_threads (shared by the lifecycle drivers)."""
    ap.add_argument('--per_query', default=None, metavar='DIR',
                    help='save per-query dcs and recall@k at every ef of the sweep for every evaluated graph (merged and fresh '
                         'reference) and round as compressed .npz in DIR (the JSON keeps aggregates + the npz path); asserts '
                         'that the per-query means equal the stored curve')
    ap.add_argument('--time_curve', action='store_true',
                    help='at every ef of the sweep: single-thread wall per query (steady_clock per query, best of '
                         '--time_reps per query, warm cache) -> curve_time / cost_time and time-based H (H_r_time)')
    ap.add_argument('--time_reps', type=int, default=3, help='--time_curve / --qps_threads repetitions (best of)')
    ap.add_argument('--qps_threads', type=int, default=None,
                    help='with any value T: multi-thread QPS (T threads, best of --time_reps) at the ef matched to each target recall')
    ap.add_argument('--numa', default='interleave', choices=('interleave', 'none'),
                    help='on machines with >1 NUMA node (cluster): interleave all memory over the nodes from driver start '
                         '(inherited by threads and child processes), and run every single-thread timing on one fixed core, '
                         'so merged and fresh graphs are timed under the same placement. '
                         'No effect on one-node machines (cpu, gpu) or on dcs/recall.')


# ---- NUMA control ----
NUMA_INFO = {'policy': 'none', 'nodes': 1, 'timing_core': None}
_MPOL_INTERLEAVE, _SYS_SET_MEMPOLICY = 3, 238   # linux x86_64


def _node_cpus():
    out = {}
    for p in sorted(glob.glob('/sys/devices/system/node/node[0-9]*/cpulist')):
        nid = int(p.split('/node')[-1].split('/')[0])
        cpus = []
        for part in open(p).read().strip().split(','):
            if part:
                x, _, y = part.partition('-')
                cpus += list(range(int(x), int(y or x) + 1))
        out[nid] = cpus
    return out


def numa_setup(a):
    """Call right after parse_args, before data is loaded. Sets NUMA_INFO (recorded in the JSON as 'numa')."""
    nodes = _node_cpus()
    NUMA_INFO.update({'policy': 'none', 'nodes': max(1, len(nodes)), 'timing_core': None})
    if getattr(a, 'numa', 'none') != 'interleave' or len(nodes) < 2:
        return NUMA_INFO
    mask = ctypes.c_ulong(sum(1 << n for n in nodes))
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.syscall(_SYS_SET_MEMPOLICY, _MPOL_INTERLEAVE, ctypes.byref(mask), 64) != 0:
        raise OSError(ctypes.get_errno(), 'set_mempolicy(MPOL_INTERLEAVE) failed')
    allowed = sorted(os.sched_getaffinity(0))
    first = min(n for n, c in nodes.items() if set(c) & set(allowed))
    own = [c for c in nodes[first] if c in allowed]
    NUMA_INFO.update({'policy': 'interleave', 'timing_core': own[1] if len(own) > 1 else own[0]})   # avoid core 0 (interrupts)
    print(f'numa: interleave over {len(nodes)} nodes; single-thread timing on core {NUMA_INFO["timing_core"]}', flush=True)
    return NUMA_INFO


@contextlib.contextmanager
def timing_pin():
    """Pin the calling (main) thread to NUMA_INFO['timing_core'] for a single-thread timing, then restore."""
    core = NUMA_INFO.get('timing_core')
    if core is None:
        yield
        return
    old = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {core})
    try:
        yield
    finally:
        os.sched_setaffinity(0, old)


def check_per_query(curve, pq, tol=1e-9):
    """Assert that the per-query arrays reproduce the curve: same efs, mean(hits/k) == recall, mean(dcs) == dcs
    (relative tolerance tol); with pq['ns_best'] also mean == the time curve's µs (pq['us'])."""
    k = pq['k']
    assert [int(c[0]) for c in curve] == list(pq['ef']), (pq['ef'], [c[0] for c in curve])
    for i, c in enumerate(curve):
        rec = float(np.mean(np.asarray(pq['hits'][i], dtype=np.float64) / k))
        dcs = float(np.mean(pq['dcs'][i]))
        assert abs(rec - c[1]) <= tol, f'ef={c[0]} per-query recall mean {rec!r} != curve {c[1]!r}'
        assert abs(dcs - c[2]) <= tol * max(1.0, abs(c[2])), f'ef={c[0]} per-query dcs mean {dcs!r} != curve {c[2]!r}'
    if 'ns_best' in pq:
        for i, us in enumerate(pq['us']):
            m = float(np.mean(pq['ns_best'][i])) / 1e3
            assert abs(m - us) <= tol * max(1.0, abs(us)), f'per-query time mean {m!r} != curve {us!r}'
    return True


def time_curve(graph, Q, curve, k=10, entries=None, reps=3, pq=None):
    """Single-thread time at every ef of `curve` (same queries): each query's steady_clock ns (search_batch's per-query
    timer), best (minimum) of `reps` runs per query; the curve's (recall, dcs) are kept. Run after eval_curve on the same
    graph, so caches are warm. Returns (curve_time [(ef, recall, dcs, µs/query)], wall_us [best batch wall / nq per ef]).
    With pq: adds pq['ns_best'] (per ef, int64[nq]) and pq['us'] (the curve's µs)."""
    Q = np.ascontiguousarray(Q, dtype=np.float32)
    out, wall = [], []
    nsb = []
    with timing_pin():
        out, wall, nsb = _time_curve_body(graph, Q, curve, k, entries, reps)
    if pq is not None:
        pq['ns_best'] = nsb
        pq['us'] = [x[3] for x in out]
    return out, wall


def _time_curve_body(graph, Q, curve, k, entries, reps):
    out, wall, nsb = [], [], []
    for c in curve:
        ef = int(c[0])
        best, bw = None, float('inf')
        for _ in range(max(1, reps)):
            t0 = time.perf_counter()
            _, _, _, ns = search_all(graph, Q, ef, k, entries, 1)
            bw = min(bw, time.perf_counter() - t0)
            ns = np.asarray(ns, dtype=np.int64)
            best = ns.copy() if best is None else np.minimum(best, ns)
        us = float(best.mean()) / 1e3
        out.append((ef, float(c[1]), float(c[2]), us))
        wall.append(bw / len(Q) * 1e6)
        nsb.append(best)
    return out, wall, nsb


def matched_ef(curve, target, k=10):
    """Smallest integer ef reaching `target` recall by linear interpolation of ef over the curve (None if never)."""
    e = interp_cost_at_recall([(c[0], c[1], float(c[0])) for c in curve], target, 2)
    return None if e != e else max(int(np.ceil(e - 1e-9)), k)


def qps_at_recall(graph, Q, gt, curve, k=10, targets=TARGETS, threads=2, entries=None, reps=3):
    """Multi-thread QPS (best of reps, `threads` threads) at the ef matched to each target recall."""
    Q = np.ascontiguousarray(Q, dtype=np.float32)
    out = {}
    for t in targets:
        ef = matched_ef(curve, t, k)
        if ef is None:
            out[str(t)] = {'ef': None, 'qps': float('nan')}
            continue
        bw, ids = float('inf'), None
        for _ in range(max(1, reps)):
            t0 = time.perf_counter()
            ids, _, _, _ = search_all(graph, Q, ef, k, entries, threads)
            bw = min(bw, time.perf_counter() - t0)
        out[str(t)] = {'ef': ef, 'qps': len(Q) / bw, 'wall_s': bw, 'threads': int(threads),
                       'recall': float(recall_at_k(ids, gt, k))}
    return out


def save_per_query(path, per_policy, meta=None):
    """Compressed npz of per-query arrays: for every policy p: p_ef int32[nef], p_dcs [nef, nq], p_hits int16[nef, nq]
    (recall@k = hits / k), p_ns_best int64[nef, nq] (with --time_curve); plus k, nq, policies, meta (JSON string)."""
    import json as _json
    arrs = {}
    k = nq = None
    for pol, pq in per_policy.items():
        k = pq['k']
        arrs[f'{pol}_ef'] = np.asarray(pq['ef'], dtype=np.int32)
        arrs[f'{pol}_dcs'] = np.stack(pq['dcs'])
        arrs[f'{pol}_hits'] = np.stack(pq['hits']).astype(np.int16)
        nq = arrs[f'{pol}_hits'].shape[1]
        if 'ns_best' in pq:
            arrs[f'{pol}_ns_best'] = np.stack(pq['ns_best']).astype(np.int64)
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    np.savez_compressed(path, k=np.int32(k), nq=np.int32(nq), policies=np.array(list(per_policy)),
                        meta=np.array(_json.dumps(meta or {}, default=str)), **arrs)
    return path


def extended_eval(graph, Q, gt, curve, a, k=10, entries=None, pq=None, targets=TARGETS):
    """The optional E1/E2 additions for one evaluated graph and policy, from the driver args `a` (add_eval_args):
    {'curve_time', 'cost_time', 'wall_us_per_query', 'qps_at_recall'} (only what was asked) and the per-query check."""
    ext = {}
    if getattr(a, 'time_curve', False):
        ct, wall = time_curve(graph, Q, curve, k, entries, a.time_reps, pq)
        ext.update({'curve_time': ct, 'cost_time': {str(t): interp_cost_at_recall(ct, t, 3) for t in targets},
                    'wall_us_per_query': wall})
    if getattr(a, 'qps_threads', None):
        ext['qps_at_recall'] = qps_at_recall(graph, Q, gt, curve, k, targets, a.qps_threads, entries, a.time_reps)
    if pq is not None:
        check_per_query(curve, pq)
    return ext
