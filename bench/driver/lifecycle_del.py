"""Repeated compaction under deletes and updates.

Sequential history (leaf 0 is the first base; event r merges the accumulated index A with leaf r = B). Before
every merge r a fraction p of the *live* vertices of A and of B is deleted:
  uniform    seeded random sample of the segment's live ids;
  clustered  a seeded random live centre per segment; the p*|live| live ids of that segment nearest to it.
Update workloads (--update same|perturbed): A's deleted vectors are re-inserted into B under new ids (an update
writes to the newest segment), identical or perturbed (x + eps*g, ||x'-x|| = 0.5 x median 1-NN distance); B then
gets no plain deletes. The whole workload is simulated first (it depends only on ids, vectors and seeds), so every
operator sees the same dead sets and the same appended rows.

Operators (per-operator delete policy, recorded as del_policy):
  insert         flat insert_merge (reimplementation): consolidate A (--consolidate fresh|drop), insert B's live ids
  closure        flat seed 5% + propagation (proxy): consolidate A and B, union, closure merge
  hnsw_insert    hnswlib 0.8.0 own mechanism (faithful): markDelete dead labels, add_items(B live, replace_deleted)
  hnsw_separate  no merge (faithful): every segment index keeps its tombstones, filtered at search
  hnsw_separate_shared  as hnsw_separate, searched with one shared global top-K bound across segments (E4;
                 --shared_k / --shared_greediness / --shared_order as in lifecycle.py; bench/E4_shared_bound.md)
  lucene_rule    Lucene's current merge rule on hnswlib graphs (reimplementation; HnswIndex.lucene_merge): base reuse +
                 prune/repair; a deletion-free incoming segment is JOINED (MergingHnswGraphBuilder join-set path), one
                 with deletions is re-inserted (IncrementalHnswGraphMerger only joins deletion-free graphs)
  lucene_reinsert  ablation: as lucene_rule but the incoming segment is always re-inserted (an earlier model;
                 at p=0 it is insertion on a reused base, not Lucene)
References per round: fresh flat build / fresh hnswlib over the round's live set. Flat graphs are searched from the
exact medoid of the live set, hnswlib graphs through their hierarchy. H_r = cost at matched recall / fresh cost.

Seeds and E1/E2 outputs (off by default, default runs unchanged): --order_seed S = random order
default_rng(S) (default 11; echoed as order_seed, and as _os<S> in the tag when S != 11). --seed_all S derives (via
histories.derive_seed; S = 11 = today's values) the workload --seed 7, --seed_rng 5, leaf builds 100 / 100+r (flat seed,
hnswlib random_seed and its insertion permutation), fresh references 0, hnsw_insert / lucene permutations and the
lucene_merge seed 100+r, and the degree-matching cap sample 0; explicitly given --seed / --seed_rng win. --per_query DIR
saves per-query npz (<DIR>/<tag>_s<S>_<op|ref>_r<r>_<merged|fresh_flat|fresh_hnsw|...>.npz; row keys per_query_npz /
fresh_per_query_npz); --time_curve adds curve_time / cost_time to every ev and H_r_time; --qps_threads T adds qps_at_recall.

Tombstone consolidation (E4; off by default, default runs unchanged): --tomb_policy rebuild rebuilds an hnswlib index
from its live labels (fresh hnswlib build, charged to merge_dcs as tomb_dcs) whenever its deleted fraction
n_deleted / n_elements exceeds --tomb_threshold (default 0.20). This is our own per-segment consolidation rule, not
Lucene's: the 0.20 only borrows the value of Lucene TieredMergePolicy deletesPctAllowed (33 since 7.5, LUCENE-8263; 20
since 9.5, GITHUB#11761), which is an index-wide target that only steers merge selection. Applies to the operators that
keep tombstones: hnsw_separate, hnsw_separate_shared, hnsw_separate_optimistic (per segment index) and hnsw_insert (its
single index). Checked after each round's merge step. Tag suffix _tomb<pct>.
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

import mergebench as mb  # noqa: E402
from bench.driver import capped, datasets, histories, metrics  # noqa: E402
from bench.driver.version import harness_version, machine_name  # noqa: E402
from bench.driver.lifecycle import add_shared_args, shared_info, shared_suffix, optimistic_info  # noqa: E402

OPERATORS = ('insert', 'closure', 'closure_search', 'hnsw_insert', 'hnsw_separate', 'hnsw_separate_shared', 'lucene_rule',
             'lucene_reinsert', 'hnsw_separate_optimistic')
SEP_OPS = ('hnsw_separate', 'hnsw_separate_shared', 'hnsw_separate_optimistic')
TOMB_OPS = ('hnsw_insert',) + SEP_OPS   # operators whose indexes keep tombstones (--tomb_policy)
LABELS = {'insert': 'reimplementation', 'closure': 'proxy', 'closure_search': 'proxy (ablation)', 'hnsw_insert': 'faithful', 'hnsw_separate': 'faithful',
          'hnsw_separate_shared': 'reimplementation', 'hnsw_separate_optimistic': 'reimplementation',
          'lucene_rule': 'reimplementation', 'lucene_reinsert': 'reimplementation (ablation)'}
T = metrics.TARGETS


def cpu_s():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 / 1024 if sys.platform == 'darwin' else r / 1024


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default='sift1m')
    ap.add_argument('--n', type=int, default=20000)
    ap.add_argument('--nq', type=int, default=1000)
    ap.add_argument('--data_root', default='data')
    ap.add_argument('--dtype', default='float32', choices=['float32', 'uint8'])
    ap.add_argument('--R', type=int, default=5)
    ap.add_argument('--operators', default='insert,closure,hnsw_insert,hnsw_separate,lucene_rule')
    ap.add_argument('--del_frac', type=float, default=0.2, help='fraction of each input segment\'s live ids deleted before each merge')
    ap.add_argument('--pattern', default='uniform', choices=['uniform', 'clustered'])
    ap.add_argument('--update', default='none', choices=['none', 'same', 'perturbed'])
    ap.add_argument('--perturb_scale', type=float, default=0.5, help='|x\'-x| as a multiple of the median 1-NN distance')
    ap.add_argument('--consolidate', default='fresh', choices=['fresh', 'drop'], help='flat-graph delete repair policy')
    ap.add_argument('--lucene_keep', type=float, default=0.85)
    ap.add_argument('--lucene_floor', type=float, default=0.5)
    ap.add_argument('--lucene_base_max_del', type=float, default=0.40)
    ap.add_argument('--lucene_degree_floor', type=float, default=0.0,
                    help='E5 (bench/E5_E6.md): > 0 repairs, after each lucene_rule/lucene_reinsert merge, every node whose degree '
                         'on a level is < this x the level budget (2M layer 0, M above); no loss gate; 0 = off (unchanged)')
    ap.add_argument('--lucene_join_ef', type=int, default=0,
                    help='beam of the seeded layer-0 insertion in the join path (0 = Lucene min(ef_c/2, 3M) = 48)')
    ap.add_argument('--tag_suffix', default='', help='appended to the output tag')
    ap.add_argument('--lucene_threads', type=int, default=None,
                    help='threads of the Lucene merge only (1 = serial MergingHnswGraphBuilder seeding v<u or v in J; '
                         '>1 = concurrent merger seeding from J only); default --threads')
    ap.add_argument('--seed_frac', type=float, default=0.05)
    ap.add_argument('--cover', type=int, default=0, choices=[0, 1, 2],
                    help='closure/closure_search coverage rule: 0 default, 1 incoming vertices must step, 2 all')
    ap.add_argument('--prop_beam', type=int, default=8,
                    help='closure_search: beam width of the per-vertex search that replaces the closure hop')
    ap.add_argument('--deg', type=int, default=32)
    ap.add_argument('--alpha', type=float, default=1.2)
    ap.add_argument('--ef_c', type=int, default=100)
    ap.add_argument('--hnsw_M', type=int, default=16)
    ap.add_argument('--hnsw_efc', type=int, default=100)
    ap.add_argument('--efs', default='10,20,30,50,75,100,150,200,300,400')
    ap.add_argument('--recall_ceiling', type=float, default=0.995)
    ap.add_argument('--ef_max', type=int, default=3000)
    ap.add_argument('--reach', action='store_true', help='flat graphs: directed BFS from the medoid entry; record unreachable live vertices and out-degree<=1 counts (fresh and merged)')
    ap.add_argument('--extra_refs', default='',
                    help='extra fresh flat references "deg:ef_c,..." (same alpha); merged flat graphs also get H against each')
    ap.add_argument('--match_deg', action='store_true',
                    help='flat ops: also re-prune each round\'s merged graph (alpha-RNG over its own lists, then per-node '
                         'prefix caps) to each reference\'s mean out-degree and evaluate it (diagnostic; not charged)')
    ap.add_argument('--threads', type=int, default=1, help='threads for builds / merges / consolidation (search is single-threaded)')
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--seed', type=int, default=None, help='workload seed (deletes, centres, perturbations; default 7 or '
                    'derived from --seed_all)')
    ap.add_argument('--seed_rng', type=int, default=None, help='closure seeds (default 5 or derived from --seed_all)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--machine', default=None)
    add_shared_args(ap)
    capped.add_args(ap, history_args=True, fresh_every=True)   # E8 --schedule tiered_capped (bench/driver/capped_del.py)
    ap.add_argument('--tomb_policy', default='none', choices=['none', 'rebuild'],
                    help='E4: rebuild an hnswlib index (hnsw_insert, hnsw_separate[_shared] segments) from its live labels '
                    'when its deleted fraction exceeds --tomb_threshold (default none = today\'s behaviour)')
    ap.add_argument('--tomb_threshold', type=float, default=0.20,
                    help='deleted fraction that triggers --tomb_policy rebuild (our per-segment rule; 0.20 borrows the '
                    'value of Lucene TieredMergePolicy deletesPctAllowed, 20 since 9.5 / GITHUB#11761, an index-wide '
                    'merge-selection target)')
    histories.add_seed_args(ap)
    metrics.add_eval_args(ap)
    a = ap.parse_args(argv)
    histories.resolve_seed_args(a)
    if a.seed is None:
        a.seed = histories.derive_seed(7, a.seed_all)
    if a.seed_rng is None:
        a.seed_rng = histories.derive_seed(5, a.seed_all)
    return a


def reach_stats(g, entry):
    """Directed BFS over a FlatGraph's CSR from `entry`: live vertices never reached, and live out-degree <= 1."""
    ip, ix = g.to_csr()
    ip, ix = np.asarray(ip, dtype=np.int64), np.asarray(ix, dtype=np.int64)
    pr_ = np.asarray(g.present()).astype(bool)
    seen = np.zeros(len(pr_), dtype=bool)
    seen[entry] = True
    fr = np.array([entry], dtype=np.int64)
    while len(fr):
        s_, e_ = ip[fr], ip[fr + 1]
        ln = e_ - s_
        if ln.sum() == 0:
            break
        off = np.repeat(s_ - np.concatenate(([0], np.cumsum(ln)[:-1])), ln) + np.arange(ln.sum())
        nb = np.unique(ix[off])
        nb = nb[~seen[nb]]
        seen[nb] = True
        fr = nb
    deg = ip[1:] - ip[:-1]
    n_live = int(pr_.sum())
    unr = int((pr_ & ~seen).sum())
    return {'entry': int(entry), 'n_live': n_live, 'unreachable': unr, 'unreachable_frac': unr / max(n_live, 1),
            'deg_le1': int((pr_ & (deg <= 1)).sum())}


def knn_rows(X, ids, centre_row, k):
    """the k ids (subset `ids`) nearest to X[centre_row], exact, block-wise"""
    c = X[centre_row].astype(np.float32)
    d = np.empty(len(ids), dtype=np.float32)
    B = 1 << 18
    for s in range(0, len(ids), B):
        blk = X[ids[s:s + B]].astype(np.float32)
        d[s:s + B] = ((blk - c) ** 2).sum(1)
    sel = np.argpartition(d, k - 1)[:k] if k < len(ids) else np.arange(len(ids))
    return ids[sel]


def median_nn_dist(X, rng, sample=2000):
    import faiss
    idx = rng.choice(len(X), min(sample, len(X)), replace=False)
    xb = np.ascontiguousarray(X.astype(np.float32)) if X.dtype != np.float32 else X
    D, _ = faiss.knn(np.ascontiguousarray(xb[idx]), xb, 2)
    return float(np.median(np.sqrt(np.maximum(D[:, 1], 0))))


def simulate(X, segs, R, p, pattern, update, perturb_scale, seed):
    """-> (X_ext, plan): plan[r] = {'A_live_before', 'B_ids', 'dead_A', 'dead_B', 'new_rows'}; ids are global rows of
    X_ext (appended update rows start at len(X))."""
    rng = np.random.default_rng(seed)
    n0 = len(X)
    extra, next_id = [], n0
    scale = None
    if update == 'perturbed':
        scale = perturb_scale * median_nn_dist(X, rng) / np.sqrt(X.shape[1])
    A_live = np.sort(segs[0]).astype(np.int64)
    plan = []

    def pick(live, k):
        if k <= 0 or len(live) == 0:
            return np.empty(0, np.int64)
        if pattern == 'uniform':
            return np.sort(rng.choice(live, k, replace=False))
        c = int(rng.choice(live))
        return np.sort(knn_rows(Xcat, live, c, k))

    Xcat = X
    for r in range(1, R + 1):
        B = np.sort(segs[r]).astype(np.int64)
        dA = pick(A_live, int(round(p * len(A_live))))
        new_rows = np.empty(0, np.int64)
        if update != 'none' and len(dA):
            src = Xcat[dA]
            if update == 'perturbed':
                v = src.astype(np.float32) + scale * rng.standard_normal(src.shape).astype(np.float32)
                if X.dtype == np.uint8:
                    v = np.clip(np.rint(v), 0, 255)
                v = v.astype(X.dtype)
            else:
                v = src.copy()
            new_rows = np.arange(next_id, next_id + len(dA), dtype=np.int64)
            next_id += len(dA)
            extra.append(v)
            Xcat = np.concatenate([Xcat, v])
            B = np.concatenate([B, new_rows])
            dB = np.empty(0, np.int64)
        else:
            dB = pick(B, int(round(p * len(B))))
        plan.append({'round': r, 'A_live_before': A_live, 'B_ids': B, 'dead_A': dA, 'dead_B': dB, 'new_rows': new_rows})
        A_live = np.sort(np.concatenate([np.setdiff1d(A_live, dA, assume_unique=True),
                                         np.setdiff1d(B, dB, assume_unique=True)]))
        plan[-1]['live_after'] = A_live
    X_ext = np.ascontiguousarray(Xcat)
    return X_ext, plan, (float(scale) if scale is not None else None)


def main(argv=None):
    a = parse_args(argv)
    metrics.numa_setup(a)   # before any data is loaded
    machine = a.machine or machine_name()
    ops = [o.strip() for o in a.operators.split(',') if o.strip()]
    for o in ops:
        if o not in OPERATORS:
            raise SystemExit(f'unknown operator {o}; choose from {OPERATORS}')
    if not getattr(mb, 'has_deletes', False):
        raise SystemExit('this mergebench .so has no delete support (rebuild bench/cpp)')
    efs = tuple(int(x) for x in a.efs.split(','))
    mb.set_num_threads(a.threads)
    t_load = time.time()
    X, Q, _, _ = datasets.load(a.src, a.n, a.nq, data_root=a.data_root, with_gt=False, dtype=a.dtype)
    Q = np.ascontiguousarray(Q[:a.nq], dtype=np.float32)
    n0 = len(X)

    def sd(base):   # Python-side seed: today's value unless --seed_all
        return histories.derive_seed(base, a.seed_all)
    seed_info = {'order': a.order_seed, 'workload': a.seed, 'closure_rng': a.seed_rng, 'leaf0': sd(100), 'leaf_r': f'{sd(100)}+r',
             'fresh': sd(0), 'hnsw_insert_perm': f'{sd(100)}+r', 'lucene_merge': f'{sd(100)}+r', 'match_deg_caps': sd(0)}
    if capped.is_capped(a):   # E8: size-capped tiered history without deletes (bench/driver/capped_del.py)
        from bench.driver import capped_del
        return capped_del.run(a, X, Q, machine, efs, seed_info, cpu_s, peak_rss_mb, ROOT)
    capped.check(a, ops, ())
    hist = histories.build_history(n0, 'random', 'sequential', X, n_merges=a.R, order_seed=a.order_seed)
    segs, events, R = hist['segments'], hist['events'], hist['R']
    X, plan, pscale = simulate(X, segs, R, a.del_frac, a.pattern, a.update, a.perturb_scale, a.seed)
    n = len(X)
    sp = mb.Space(X)
    print(f'loaded {a.src} n0={n0} n_ext={n} d={X.shape[1]} dtype={X.dtype} nq={len(Q)} R={R} p={a.del_frac} '
          f'order_seed={a.order_seed} seed_all={a.seed_all} pattern={a.pattern} update={a.update} consolidate={a.consolidate} threads={a.threads} '
          f'machine={machine} load+simulate {time.time()-t_load:.1f}s', flush=True)

    gt_c, med_c, fresh_c = {}, {}, {}

    def live_of(r):
        return plan[r - 1]['live_after']

    def gt_for(r):
        if r not in gt_c:
            gt_c[r] = datasets.knn_blocked(X, Q, 10, ids=live_of(r))[0]
        return gt_c[r]

    def medoid_for(r):
        if r not in med_c:
            from bench.driver.lifecycle import blocked_medoid
            med_c[r] = blocked_medoid(X, live_of(r))
        return med_c[r]

    def evaluate(g, r, flat, npz=None):
        entries = np.array([medoid_for(r)], dtype=np.int64) if flat else None
        pq = {} if (a.per_query and npz) else None
        curve = metrics.eval_curve(g, Q, gt_for(r), 10, efs, entries=entries, recall_ceiling=a.recall_ceiling,
                                   ef_max=a.ef_max, pq=pq)
        cost, cost_us = metrics.costs_at(curve, T)
        out = {'curve': curve, 'cost': cost, 'cost_us': cost_us, 'entry': 'medoid' if flat else 'hierarchy'}
        out.update(metrics.extended_eval(g, Q, gt_for(r), curve, a, 10, entries, pq, T))   # no-op without E1/E2 flags
        if pq is not None:
            pol = 'medoid' if flat else 'own'
            metrics.save_per_query(npz, {pol: pq}, {'round': int(r), 'live': int(len(live_of(r))), 'order_seed': a.order_seed,
                                                    'efs': list(efs)})
            out['per_query_npz'] = npz
        return out

    class Sep:   # several hnswlib indexes searched separately (top-k merge)
        def __init__(self, idx):
            self.idx = idx

        def search_batch(self, Q_, ef, k, entries=None, threads=1):
            return mb.search_separate(Q_, ef, k, self.idx, threads)

    class SepShared(Sep):   # E4: the same indexes, one shared global top-K bound across segments
        def search_batch(self, Q_, ef, k, entries=None, threads=1):
            if a.shared_sync == 'live':   # the E4 call, unchanged
                return mb.search_separate_shared(Q_, ef, k, self.idx, threads, a.shared_k, a.shared_greediness,
                                                 a.shared_order == 'size_desc')
            return mb.search_separate_shared(Q_, ef, k, self.idx, threads, a.shared_k, a.shared_greediness,
                                             a.shared_order == 'size_desc', sync=a.shared_sync)

    class SepOpt(Sep):   # E4b: the same indexes, Lucene >= 10.3 optimistic search
        def search_batch(self, Q_, ef, k, entries=None, threads=1):
            return mb.search_separate_optimistic(Q_, ef, k, self.idx, threads, a.opt_lambda)

    dead_all = np.zeros(n, np.uint8)   # --tomb_policy: every label deleted so far (reset per operator)

    def tomb_consolidate(h, seed, replace=False):
        """--tomb_policy rebuild: (index, info) -- `h` rebuilt from its live labels if its deleted fraction exceeds
        --tomb_threshold, else `h` unchanged (info None)."""
        nn, nd = int(h.n_nodes()), int(h.n_deleted())
        frac = nd / max(nn, 1)
        if a.tomb_policy == 'none' or frac <= a.tomb_threshold:
            return h, None
        live = np.flatnonzero((np.asarray(h.present()) == 1) & (dead_all == 0)).astype(np.int64)
        t_ = time.time()
        h2, dcs_ = build_hnsw(live, seed, replace=replace)
        return h2, {'n_elements': nn, 'n_deleted': nd, 'deleted_frac': frac, 'live': int(len(live)), 'dcs': int(dcs_),
                    'wall_s': time.time() - t_, 'seed': int(seed)}

    def pq_path(who, r, kind):
        return os.path.join(a.per_query, f'{tag}_s{a.order_seed}_{who}_r{r}_{kind}.npz') if a.per_query else None

    def build_flat(ids, seed, deg=None, efc=None):
        return mb.FlatGraph.build(sp, ids, deg or a.deg, a.alpha, efc or a.ef_c, seed, 'medoid', False, a.threads, a.batch)

    extra_refs = [tuple(int(v) for v in x.split(':')) for x in a.extra_refs.split(',') if x.strip()]

    def alpha_reprune(G0):
        """Copy of G0 with every live list re-selected by the alpha-RNG rule over its own current neighbours
        (ascending distance, cap G0.R). Lists come back in selection order, so any prefix is the capped result.
        Also returns (nodes, candidates sorted by distance, raw degrees) for a top-up."""
        Gc = G0.copy()
        ip, ix = (np.asarray(v) for v in Gc.to_csr())
        pres = np.asarray(Gc.present()).astype(bool)
        nodes = np.flatnonzero(pres).astype(np.int64)
        dg = (ip[1:] - ip[:-1])[nodes]
        K = max(int(dg.max()) if len(dg) else 1, 1)
        cand = np.full((len(nodes), K), -1, np.int32)
        cd = np.full((len(nodes), K), np.inf, np.float32)
        step = max(256, int(2e8 // (K * X.shape[1] * 4)))
        ar = np.arange(K)
        for s0 in range(0, len(nodes), step):
            rows = nodes[s0:s0 + step]
            msk = ar[None, :] < dg[s0:s0 + step, None]
            idx = ip[rows][:, None] + ar[None, :]
            c = np.where(msk, ix[np.minimum(idx, len(ix) - 1)], -1).astype(np.int32)
            xc = X[np.maximum(c, 0)].astype(np.float32)
            d = np.where(msk, ((xc - X[rows].astype(np.float32)[:, None, :]) ** 2).sum(-1), np.inf)
            o = np.argsort(d, axis=1, kind='stable')
            cand[s0:s0 + step] = np.take_along_axis(c, o, 1)
            cd[s0:s0 + step] = np.take_along_axis(d, o, 1)
        rd = mb.refill_lists(Gc, nodes, np.zeros(len(ix), np.uint8), cand, cand_d=cd, target_deg=None, prune=True,
                             threads=a.threads)
        return Gc, int(rd), nodes, cand, dg

    def caps_for_mean(lo, hi, target, seed=0):
        """Per-node caps clip(c, lo, hi), with c-1 / c mixed so mean(caps) == target (as far as lo/hi allow)."""
        N = len(lo)
        f = lambda c: np.clip(c, lo, hi).mean()
        c = int(lo.min()) if N else 0
        while c < int(hi.max()) and f(c) < target:
            c += 1
        cap = np.clip(c - 1, lo, hi)
        need = int(round((target - cap.mean()) * N))
        elig = np.flatnonzero((lo <= c - 1) & (hi >= c))
        if need > 0 and len(elig):
            up = np.random.default_rng(sd(seed)).choice(elig, min(need, len(elig)), replace=False)
            cap[up] = c
        return cap.astype(np.int64), c

    def match_degree(Gs, nodes, cand, rawdeg, target, entry):
        """Bring the alpha-repruned graph Gs to mean out-degree `target`: prefix caps if it is above, or a top-up
        from its own dominated candidates in ascending distance (no alpha) if it is below."""
        ip, ix = (np.asarray(v) for v in Gs.to_csr())
        rep = (ip[1:] - ip[:-1])[nodes]
        info = {'target_deg': float(target), 'repruned_deg': float(rep.mean()), 'raw_deg': float(rawdeg.mean())}
        if abs(rep.mean() - target) < 0.05:
            info.update({'achieved_deg': float(rep.mean()), 'mode': 'repruned'})
            return Gs, info
        if rep.mean() > target:
            cap, c = caps_for_mean(np.zeros_like(rep), rep, target)
            capn = np.zeros(len(ip) - 1, np.int64)
            capn[nodes] = cap
            ip2 = np.zeros(len(capn) + 1, np.int64)
            ip2[1:] = np.cumsum(capn)
            keep = np.repeat(ip[:-1], capn) + (np.arange(ip2[-1]) - np.repeat(ip2[:-1], capn))
            pres = np.zeros(len(capn), np.uint8)
            pres[nodes] = 1
            G2 = mb.FlatGraph.from_csr(sp, ip2, ix[keep].astype(np.int32), pres, np.array([entry], np.int64), Gs.R,
                                       a.alpha, False)
            info.update({'achieved_deg': float(cap.mean()), 'mode': 'truncate', 'cap_c': int(c)})
            return G2, info
        cap, c = caps_for_mean(rep, rawdeg, target)
        G2 = Gs.copy()
        mb.refill_lists(G2, nodes, np.ones(len(ix), np.uint8), cand, cand_d=None, target_deg=cap.astype(np.int32),
                        prune=False, threads=a.threads)
        d2 = np.asarray(G2.degrees())[nodes]
        info.update({'achieved_deg': float(d2.mean()), 'mode': 'topup', 'cap_c': int(c)})
        return G2, info

    def build_hnsw(ids, seed, replace=False):   # seed: already derived (sd) by the caller
        h = mb.HnswIndex(sp, a.hnsw_M, a.hnsw_efc, max(len(ids), 1), seed, 'hnswlib', False)
        if replace:
            h.enable_replace_deleted()
        rng_ = np.random.default_rng(seed)
        d = h.add_items(rng_.permutation(ids), a.threads)
        return h, int(d)

    def fresh(r, kind, spec=None):
        key = (r, kind if spec is None else f'flat_d{spec[0]}_e{spec[1]}')
        if key not in fresh_c:
            ids = live_of(r)
            c0, t0, u0 = sp.dcs(), time.time(), cpu_s()
            if kind == 'flat':
                g = build_flat(ids, sd(0), *(spec or (None, None)))
                d = int(sp.dcs() - c0)
            else:
                g, d = build_hnsw(ids, sd(0))
            wall, cpu = time.time() - t0, cpu_s() - u0
            ev = evaluate(g, r, kind == 'flat', pq_path('ref', r, 'fresh_' + key[1]))
            dg, pr_ = np.asarray(g.degrees()), np.asarray(g.present()).astype(bool)
            fresh_c[key] = {'build_dcs': d, 'build_wall_s': wall, 'build_cpu_s': cpu, 'ev': ev,
                            'out_degree_mean': float(dg[pr_].mean())}
            if a.reach and kind == 'flat':
                fresh_c[key]['reach'] = reach_stats(g, medoid_for(r))
            print(f'  fresh[{key[1]}] r{r} live={len(ids)} build {wall:.1f}s dcs@0.9={ev["cost"]["0.9"]:.0f} '
                  f'@0.95={ev["cost"]["0.95"]:.0f}', flush=True)
            g = None
        return fresh_c[key]

    def hfields(ev, ref):
        out = {'H_r': {k: ev['cost'][k] / ref['cost'][k] if ref['cost'][k] == ref['cost'][k] and ref['cost'][k] else float('nan')
                       for k in ev['cost']},
               'H_r_us': {k: ev['cost_us'][k] / ref['cost_us'][k] if ref['cost_us'][k] == ref['cost_us'][k] and ref['cost_us'][k]
                          else float('nan') for k in ev['cost_us']}}
        if 'cost_time' in ev and 'cost_time' in ref:   # --time_curve
            out['H_r_time'] = {k: ev['cost_time'][k] / ref['cost_time'][k] if ref['cost_time'][k] == ref['cost_time'][k]
                               and ref['cost_time'][k] else float('nan') for k in ev['cost_time']}
        return out

    os_tag = '' if a.order_seed == histories.DEFAULT_ORDER_SEED else f'_os{a.order_seed}'
    tomb_tag = '' if a.tomb_policy == 'none' else f'_tomb{int(round(100 * a.tomb_threshold))}'
    tag = (f'{a.src}_n{n0}_R{R}_p{int(round(100*a.del_frac))}_{a.pattern}_{a.update}_{a.consolidate}{os_tag}{tomb_tag}'
           f'{a.tag_suffix}')
    out = a.out or os.path.join(ROOT, 'results', 'A', machine, 'del', f'del_{tag}.json')
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    res = {'tag': tag, 'src': a.src, 'n0': n0, 'n_ext': n, 'd': int(X.shape[1]), 'dtype': str(X.dtype), 'nq': len(Q),
           'R_merges': R, 'order': 'random', 'order_seed': a.order_seed, 'seed_all': a.seed_all, 'seeds': seed_info,
           'per_query_dir': a.per_query, 'time_curve': bool(a.time_curve), 'qps_threads': a.qps_threads, 'numa': dict(metrics.NUMA_INFO), 'del_frac': a.del_frac, 'pattern': a.pattern, 'update': a.update,
           'perturb_sigma': pscale, 'consolidate': a.consolidate, 'deg': a.deg, 'alpha': a.alpha, 'ef_c': a.ef_c,
           'hnsw': {'version': '0.8.0', 'M': a.hnsw_M, 'ef_construction': a.hnsw_efc},
           'lucene': {'keep': a.lucene_keep, 'floor': a.lucene_floor, 'base_max_del': a.lucene_base_max_del},
           'efs': list(efs), 'recall_ceiling': a.recall_ceiling, 'ef_max': a.ef_max, 'targets': [str(t) for t in T],
           'threads': a.threads, 'machine': machine, 'harness_version': harness_version(), 'platform': platform.platform(),
           'args': vars(a), 'command': ' '.join(sys.argv), 'started': time.strftime('%Y-%m-%d %H:%M:%S'),
           'workload': [{'round': p_['round'], 'A_live_before': len(p_['A_live_before']), 'B': len(p_['B_ids']),
                         'dead_A': len(p_['dead_A']), 'dead_B': len(p_['dead_B']), 'new_rows': len(p_['new_rows']),
                         'live_after': len(p_['live_after'])} for p_ in plan],
           'operators': {}, 'fresh': {}}
    if a.tomb_policy != 'none':   # E4 keys only when the policy is on (default JSON unchanged)
        res['tomb_policy'] = {'policy': a.tomb_policy, 'threshold': a.tomb_threshold, 'applies_to': list(TOMB_OPS),
                              'rule': 'rebuild an index from its live labels when n_deleted / n_elements > threshold, '
                                      'checked after each round\'s merge step; dcs charged to merge_dcs',
                              'threshold_source': 'our own per-segment rule; value borrowed from Lucene TieredMergePolicy '
                                                  'deletesPctAllowed (20 since 9.5, GITHUB#11761; index-wide, merge '
                                                  'selection only)'}

    def dump():
        res['fresh'] = {f'{k}_r{r}': {kk: vv for kk, vv in v.items()} for (r, k), v in fresh_c.items()}
        res['peak_rss_mb'] = peak_rss_mb()
        json.dump(res, open(out, 'w'), indent=1)

    if 'hnsw_separate_shared' in ops and not getattr(mb, 'has_shared_bound', False):
        raise SystemExit('hnsw_separate_shared needs search_separate_shared (rebuild bench/cpp: has_shared_bound)')
    if 'hnsw_separate_optimistic' in ops and not getattr(mb, 'has_optimistic', False):
        raise SystemExit('hnsw_separate_optimistic needs search_separate_optimistic (rebuild bench/cpp: has_optimistic)')
    if a.shared_sync == 'lucene' and not (0 <= a.shared_greediness <= 1):
        raise SystemExit('--shared_sync lucene needs --shared_greediness in [0, 1] (Lucene default 0.9)')
    for op in ops:
        flat = op in ('insert', 'closure', 'closure_search')
        opk = op + shared_suffix(a) if op == 'hnsw_separate_shared' else op   # results key / per-query name
        if op == 'hnsw_separate_optimistic' and a.opt_lambda != 16.0:
            opk = op + f'_lam{a.opt_lambda:g}'
        dead_all[:] = 0
        if a.cover and not getattr(mb, 'has_closure_cover', False):
            raise SystemExit('--cover needs has_closure_cover (rebuild bench/cpp)')
        if op == 'closure_search' and not getattr(mb, 'has_closure_search', False):
            raise SystemExit('closure_search needs prop_beam (rebuild bench/cpp: has_closure_search)')
        if op == 'lucene_rule' and not getattr(mb, 'has_lucene_join', False):
            raise SystemExit('lucene_rule needs the join path (rebuild bench/cpp: has_lucene_join)')
        kind = 'flat' if flat else 'hnsw'
        rows = []
        res['operators'][opk] = {'label': LABELS[op], 'rounds': rows,
                                'del_policy': {'insert': f'consolidate A ({a.consolidate}), insert B live',
                                               'closure': f'consolidate A and B ({a.consolidate}), union + closure',
                                               'closure_search': f'as closure, but each propagated vertex searches the other '
                                                                 f'side (beam {a.prop_beam}) entered at its closure-hop set',
                                               'hnsw_insert': 'hnswlib markDelete + add_items(replace_deleted=True)',
                                               'hnsw_separate': 'tombstones filtered at search, no merge',
                                               'hnsw_separate_shared': 'tombstones filtered at search, no merge; '
                                                                       'shared global top-K bound across segments',
                                               'hnsw_separate_optimistic': 'tombstones filtered at search, no merge; '
                                                                           'Lucene >= 10.3 optimistic search',
                                               'lucene_rule': 'Lucene base reuse (<=40% deleted) + prune/repair; '
                                                              'deletion-free incoming segment joined (join set + '
                                                              'seeded insertion), incoming with deletes reinserted',
                                               'lucene_reinsert': 'Lucene base reuse + prune/repair; incoming always '
                                                                  'reinserted (ablation)'}[op]}
        if op == 'hnsw_separate_shared':
            res['operators'][opk]['shared_bound'] = shared_info(a)
        if op == 'hnsw_separate_optimistic':
            res['operators'][opk]['optimistic'] = optimistic_info(a)
        t_op = time.time()
        rng = np.random.default_rng(a.seed_rng)
        # base (leaf 0)
        if flat:
            G = build_flat(segs[0], sd(100))
        elif op in SEP_OPS:
            G = [build_hnsw(segs[0], sd(100))[0]]
        else:
            G = build_hnsw(segs[0], sd(100), replace=(op == 'hnsw_insert'))[0]
        for pr in plan:
            r = pr['round']
            B, dA, dB = pr['B_ids'], pr['dead_A'], pr['dead_B']
            B_live = np.setdiff1d(B, dB, assume_unique=True)
            row = {'round': r, 'live': int(len(pr['live_after']))}
            # B's own segment graph is built at flush time (not charged to the merge)
            gB = build_flat(B, sd(100 + r)) if op in ('closure', 'closure_search') else None
            hb = build_hnsw(B, sd(100 + r))[0] if (op in SEP_OPS or (op == 'lucene_rule' and len(dB) == 0)) else None
            c0, t0, u0 = sp.dcs(), time.time(), cpu_s()
            if op == 'insert':
                deadv = np.zeros(n, np.uint8)
                deadv[dA] = 1
                cst = mb.consolidate(G, deadv, a.consolidate, a.threads)
                t1, u1 = time.time(), cpu_s()
                c1 = sp.dcs()
                mb.insert_merge_inplace(G, B_live, a.ef_c, 0, a.threads, a.batch)
                row.update({'consolidate': cst, 'consolidate_wall_s': t1 - t0, 'consolidate_cpu_s': u1 - u0,
                            'insert_dcs': int(sp.dcs() - c1), 'insert_wall_s': time.time() - t1})
                merge_dcs = int(sp.dcs() - c0)
            elif op in ('closure', 'closure_search'):
                deadv = np.zeros(n, np.uint8)
                deadv[dA] = 1
                cA = mb.consolidate(G, deadv, a.consolidate, a.threads)
                deadv[:] = 0
                deadv[dB] = 1
                cB = mb.consolidate(gB, deadv, a.consolidate, a.threads)
                t1, u1 = time.time(), cpu_s()
                A_ids = G.nodes()
                side = np.zeros(n, dtype=np.int8)
                side[B_live] = 1
                seeds = np.concatenate([rng.choice(A_ids, max(1, int(a.seed_frac * len(A_ids))), replace=False),
                                        rng.choice(B_live, max(1, int(a.seed_frac * len(B_live))), replace=False)])
                U = mb.union_graphs(G, gB)
                st = mb.closure_merge_batched_stats(U, side, seeds, G, gB, a.ef_c, 0, threads=a.threads,
                                                    prop_beam=a.prop_beam if op == 'closure_search' else 0, cover=a.cover)
                G, gB = U, None
                row.update({'consolidate_A': cA, 'consolidate_B': cB, 'closure_dcs': int(st['dcs']),
                            'closure_wall_s': time.time() - t1, 'n_seeds': int(st['n_seeds']),
                            'n_prop_rounds': int(st['n_rounds']), 'n_fallback': int(st['n_fallback']),
                            'n_cross_after_seeds': int(st['n_cross_after_seeds']),
                            'prop_round_log': [list(map(int, x)) for x in st['round_log']]})
                merge_dcs = int(sp.dcs() - c0)
            elif op == 'hnsw_insert':
                G.mark_deleted(dA)
                d = G.add_items(np.random.default_rng(sd(100 + r)).permutation(B_live), a.threads, True)
                merge_dcs = int(d)
                row.update({'n_deleted_after': int(G.n_deleted()), 'n_elements': int(G.n_nodes())})
            elif op in SEP_OPS:
                # deletes land in whichever segment index holds the label
                for h in G:
                    pres = h.present()
                    mine = dA[pres[dA] == 1] if len(dA) else dA
                    if len(mine):
                        h.mark_deleted(mine)
                if len(dB):
                    hb.mark_deleted(dB)
                G.append(hb)
                merge_dcs = 0
                row.update({'n_indexes': len(G), 'n_deleted_after': int(sum(h.n_deleted() for h in G))})
            elif op in ('lucene_rule', 'lucene_reinsert'):
                deadv = np.zeros(n, np.uint8)
                deadv[dA] = 1
                base_del = len(dA) / max(1, G.n_nodes())
                if base_del <= a.lucene_base_max_del:
                    join = hb if op == 'lucene_rule' and len(dB) == 0 else None
                    reins = np.empty(0, np.int64) if join is not None else np.random.default_rng(sd(100 + r)).permutation(B_live)
                    G, lst = mb.HnswIndex.lucene_merge(G, deadv, reins, a.lucene_threads or a.threads, sd(100 + r),
                                                       a.lucene_keep, a.lucene_floor, join, a.lucene_join_ef,
                                                       **({'degree_floor': a.lucene_degree_floor} if a.lucene_degree_floor > 0 else {}))
                    merge_dcs = int(lst['dcs_repair'] + lst['dcs_reinsert'] + lst.get('dcs_join_set', 0)
                                    + lst.get('dcs_join_rest', 0) + lst.get('dcs_floor', 0))
                    row.update({'lucene': lst, 'lucene_path': 'base_reuse+' + ('join' if join is not None else 'reinsert')})
                    hb = None
                else:
                    G, merge_dcs = build_hnsw(pr['live_after'], sd(100 + r))
                    row.update({'lucene_path': 'rebuild', 'base_del_frac': base_del})
            if a.tomb_policy != 'none' and op in TOMB_OPS:   # E4 consolidation (off by default)
                dead_all[dA] = 1
                dead_all[dB] = 1
                tomb = []
                if op == 'hnsw_insert':
                    G, info = tomb_consolidate(G, sd(2000 + r), replace=True)
                    if info:
                        tomb.append({'index': 0, **info})
                else:
                    for i_, h_ in enumerate(G):
                        G[i_], info = tomb_consolidate(h_, sd(2100 + 100 * r + i_))
                        if info:
                            tomb.append({'index': i_, **info})
                tdcs = int(sum(t['dcs'] for t in tomb))
                merge_dcs += tdcs
                row.update({'tomb': tomb, 'tomb_dcs': tdcs, 'n_deleted_after_tomb': int(
                    G.n_deleted() if op == 'hnsw_insert' else sum(h.n_deleted() for h in G))})
            wall, cpu = time.time() - t0, cpu_s() - u0
            try:   # final out-degree (flat: all lists; hnswlib: layer 0), present vertices only
                gg = G[-1] if isinstance(G, list) else G
                dg = np.asarray(gg.degrees())
                pr_ = np.asarray(gg.present()).astype(bool)
                row['out_degree_mean'] = float(dg[pr_].mean()) if pr_.any() else 0.0
            except Exception:
                pass
            if a.reach and kind == 'flat' and hasattr(gg, 'to_csr') and not hasattr(gg, 'add_items'):
                row['reach'] = reach_stats(gg, medoid_for(r))
            ref = fresh(r, kind)
            ev = evaluate(Sep(G) if op == 'hnsw_separate' else SepShared(G) if op == 'hnsw_separate_shared' else
                          SepOpt(G) if op == 'hnsw_separate_optimistic' else G, r, flat,
                          pq_path(opk, r, 'merged'))
            if 'per_query_npz' in ref['ev']:
                row['fresh_per_query_npz'] = ref['ev']['per_query_npz']
            row.update({'merge_dcs': merge_dcs, 'merge_wall_s': wall, 'merge_cpu_s': cpu,
                        'merge_cpu_over_fresh': cpu / max(ref['build_cpu_s'], 1e-9),
                        'merge_dcs_over_fresh': merge_dcs / max(ref['build_dcs'], 1),
                        'ev': ev, **hfields(ev, ref['ev'])})
            if flat and (extra_refs or a.match_deg):
                refs = [('base', ref)] + [(f'd{d_}_e{e_}', fresh(r, kind, (d_, e_))) for d_, e_ in extra_refs]
                row['H_extra'] = {nm: hfields(ev, rf['ev']) for nm, rf in refs[1:]}
                for nm, rf in refs[1:]:
                    print(f'  {op} r{r} vs {nm}: H@0.9={row["H_extra"][nm]["H_r"]["0.9"]:.3f} '
                          f'H@0.95={row["H_extra"][nm]["H_r"]["0.95"]:.3f}', flush=True)
                if a.match_deg:
                    t2 = time.time()
                    Gs, rp_dcs, rp_nodes, rp_cand, rp_raw = alpha_reprune(G)
                    row['matched'] = {'reprune_dcs': rp_dcs, 'reprune_wall_s': time.time() - t2}
                    for nm, rf in refs:
                        Gm, info = match_degree(Gs, rp_nodes, rp_cand, rp_raw, rf['out_degree_mean'], medoid_for(r))
                        evm = evaluate(Gm, r, True, pq_path(opk, r, f'matched_{nm}'))
                        info.update({'ev': evm, **hfields(evm, rf['ev'])})
                        info['H_vs_all'] = {nm2: hfields(evm, rf2['ev'])['H_r'] for nm2, rf2 in refs}
                        if a.reach:
                            info['reach'] = reach_stats(Gm, medoid_for(r))
                        row['matched'][nm] = info
                        print(f'  {op} r{r} matched to {nm} ({info["mode"]}) deg {info["achieved_deg"]:.1f} '
                              f'(target {info["target_deg"]:.1f}, repruned {info["repruned_deg"]:.1f}, raw '
                              f'{info["raw_deg"]:.1f}): '
                              f'H@0.9={info["H_r"]["0.9"]:.3f} H@0.95={info["H_r"]["0.95"]:.3f}'
                              + (f' unr={info["reach"]["unreachable"]}' if a.reach else ''), flush=True)
                        Gm = None
                    Gs = rp_cand = None
            rows.append(row)
            print(f'{op} r{r}: live={row["live"]} merge {wall:.1f}s cpu/fresh={row["merge_cpu_over_fresh"]:.2f} '
                  f'H@0.9={row["H_r"]["0.9"]:.3f} H@0.95={row["H_r"]["0.95"]:.3f} rss={peak_rss_mb():.0f}MB', flush=True)
            dump()
        hs = [rw['H_r']['0.9'] for rw in rows]
        res['operators'][opk]['D_R_0.9'] = float(np.nanmean(np.array(hs) - 1))
        res['operators'][opk]['wall_s'] = time.time() - t_op
        G = None
        dump()
    res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    dump()
    print('wrote', out, flush=True)


if __name__ == '__main__':
    main()
