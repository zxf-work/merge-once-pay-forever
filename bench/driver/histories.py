"""Merge histories: ingestion order × segmentation × merge schedule.

Order:
  random  : default_rng(11).permutation(n)
  local20 : points sorted by k-means label (20 clusters, faiss.Kmeans seed 7, niter 20, trained on a
            default_rng(7) sample of <= 100K points), random key (default_rng(12)) within a label
  shift4  : same with 4 clusters, key rng 13
Order seed: make_order(..., seed=S). random uses default_rng(S); local20/shift4 use the tie-break key
rng derive_seed(12|13, S) (= 12|13 at S = 11). S = None or 11 (DEFAULT_ORDER_SEED) reproduces the orders above exactly.
`kmeans_seed` (default 7, the k-means and its sample) is changed only by the drivers' --seed_all.
Segments: the order cut into L consecutive chunks (np.array_split, so sizes differ by <= 1); leaf
segment i holds the i-th chunk (ids sorted ascending). The final live set is the whole prefix
for every schedule; R = L - 1 merge events for every schedule (every merge event joins two graphs).

Schedules (events in time order; `inputs` = [base, incoming] graph ids, base = the older/larger
input; graph ids: leaves 0..L-1, merged outputs L, L+1, ... in event order):
  sequential          acc ⊕ seg_i, i = 1..L-1 (size ratio grows from 1:1 to R:1)
  tiered (fanout 2)   size-tiered binary carry: a leaf arrives; while the two newest tiers have the
                      same level they are merged (equal sizes); at the end the remaining tiers are
                      merged smallest-first so that the final index is one graph
  leveled (ratio 10)  L1 accumulates arriving segments sequentially; when L1 holds `ratio`
                      segments it is flushed into L2 (L2 ⊕ L1, or L2 := L1 when L2 is empty) and
                      restarts; at the end L2 ⊕ L1. Identical to sequential while L <= ratio.
Every event carries `output_leaves` (leaf ids composing the output graph: what is searched and
what the fresh reference is built on) and `live_leaves` (every leaf arrived so far).

Size-capped schedule (E8; CAPPED_SCHEDULES, not in SCHEDULES, so the three schedules above and their
tests are unchanged):
  tiered_capped (fanout f, cap C = max_segment vectors)  the tiered binary carry above, except that a merge whose output
                      would exceed C is not done. Arrival: while the f newest tiers share a level, they are merged if
                      their total size <= C; otherwise they are retired as "full" (removed from the tier stack, never
                      merged again; Lucene TieredMergePolicy does not select a merge whose result would exceed
                      maxMergedSegmentMB). End: the two newest (smallest) remaining tiers are merged while their total
                      is <= C; the cascade stops at the first pair that would exceed C (every other pair is larger).
                      The history ends with k >= 1 graphs (final_graphs: retired graphs in retirement order, then the
                      remaining tiers oldest first); R = number of merges done (R = L - k, not L - 1). With equal
                      leaves of size s and C = s * f^j every final graph holds exactly f^j leaves (size C) except a
                      remainder. A leaf larger than C is never merged (node_round -1).
"""
import numpy as np

ORDERS = ('random', 'local20', 'shift4')
SCHEDULES = ('sequential', 'tiered', 'leveled')
CAPPED_SCHEDULES = ('tiered_capped',)   # E8: ends with several graphs (final_graphs), R < L - 1
ALL_SCHEDULES = SCHEDULES + CAPPED_SCHEDULES
DEFAULT_ORDER_SEED = 11


def derive_seed(base, seed_all):
    """Seed derived from a run seed S (--seed_all): `base` itself when S is None or S == 11 (today's values), else
    base + 10000 * ((S - 11) mod 10^6) (non-negative; distinct S give distinct seeds for every base < 10000)."""
    if seed_all is None:
        return int(base)
    return int(base) + 10_000 * ((int(seed_all) - DEFAULT_ORDER_SEED) % 1_000_000)


def add_seed_args(ap):
    """--order_seed / --seed_all, shared by lifecycle.py, lifecycle_ext.py and lifecycle_del.py."""
    ap.add_argument('--order_seed', type=int, default=None,
                    help=f'seed S of the random ingestion order (default {DEFAULT_ORDER_SEED} = today\'s order; default '
                         '--seed_all when that is given); also the local20/shift4 tie-break key rng (derive_seed)')
    ap.add_argument('--seed_all', type=int, default=None,
                    help='derive every Python-side seed (leaf / fresh / insert builds, hnswlib random_seed, closure/stitch '
                         'samples, workload, ...) from S via histories.derive_seed (S = 11 keeps today\'s values); explicitly '
                         'given seeds win. Unset: every seed as today')


def resolve_seed_args(a):
    """order_seed := explicit | seed_all | 11 (in place); returns it."""
    if a.order_seed is None:
        a.order_seed = a.seed_all if a.seed_all is not None else DEFAULT_ORDER_SEED
    return a.order_seed


def make_order(name, X, n=None, seed=None, kmeans_seed=7):
    """Ingestion order over the first n rows of X (local20/shift4 need faiss).
    seed: order seed S (None = 11, today's orders); kmeans_seed: local20/shift4 k-means + sample seed (default 7)."""
    n = len(X) if n is None else n
    if name == 'random':
        rng = np.random.default_rng(DEFAULT_ORDER_SEED if seed is None else int(seed))
    else:
        rng = np.random.default_rng(derive_seed({'local20': 12, 'shift4': 13}[name], seed))
    if name == 'random':
        return rng.permutation(n)
    import faiss
    rs = np.random.default_rng(kmeans_seed)
    samp = np.sort(rs.choice(n, min(n, 100_000), replace=False))
    km = faiss.Kmeans(X.shape[1], 20 if name == 'local20' else 4, niter=20, seed=kmeans_seed, verbose=False)
    km.train(np.ascontiguousarray(X[samp], dtype=np.float32))
    lab = np.empty(n, dtype=np.int64)
    for s in range(0, n, 65536):
        _, I = km.index.search(np.ascontiguousarray(X[s:min(n, s + 65536)], dtype=np.float32), 1)
        lab[s:s + len(I)] = I[:, 0]
    return np.lexsort((rng.random(n), lab))   # primary: cluster id, ties: random key


def n_segments_for(n, n_merges=None, n_segments=None, segment_size=None):
    """Number of leaf segments L from one of: merge events R (L = R+1), L, or a segment size."""
    given = [v for v in (n_merges, n_segments, segment_size) if v is not None]
    if len(given) != 1:
        raise ValueError('give exactly one of n_merges, n_segments, segment_size')
    if n_merges is not None:
        L = int(n_merges) + 1
    elif n_segments is not None:
        L = int(n_segments)
    else:
        L = int(np.ceil(n / float(segment_size)))
    if L < 2 or L > n:
        raise ValueError(f'need 2 <= L <= n, got L={L}')
    return L


def make_segments(order, L):
    """L consecutive chunks of the order, each sorted ascending (np.array_split sizes)."""
    return [np.sort(np.asarray(s, dtype=np.int64)) for s in np.array_split(np.asarray(order), L)]


class _Builder:
    def __init__(self, sizes):
        self.sizes = list(int(s) for s in sizes)
        self.L = len(self.sizes)
        self.events = []
        self.leaves = {i: [i] for i in range(self.L)}      # graph id -> leaf ids (sorted)
        self.size = {i: self.sizes[i] for i in range(self.L)}
        self.next_id = self.L
        self.arrived = []

    def merge(self, base, inc):
        gid = self.next_id
        self.next_id += 1
        self.leaves[gid] = sorted(self.leaves[base] + self.leaves[inc])
        self.size[gid] = self.size[base] + self.size[inc]
        self.events.append({'round': len(self.events) + 1, 'inputs': [base, inc], 'output_id': gid,
                            'input_sizes': [self.size[base], self.size[inc]], 'output_size': self.size[gid],
                            'output_leaves': list(self.leaves[gid]), 'live_leaves': list(self.arrived)})
        return gid


def make_history(sizes, schedule, fanout=2, ratio=10, max_segment=None):
    """List of merge events over leaf segments with the given sizes (see module doc).
    max_segment: cap C in vectors, used (and required) by tiered_capped only."""
    b = _Builder(sizes)
    L = b.L
    if schedule == 'tiered_capped':
        if max_segment is None or int(max_segment) < 1:
            raise ValueError('tiered_capped needs max_segment >= 1')
        cap = int(max_segment)
        tiers, full = [], []   # active (gid, level), oldest first; retired graph ids
        for i in range(L):
            b.arrived.append(i)
            tiers.append((i, 0))
            while len(tiers) >= fanout and len({lv for _, lv in tiers[-fanout:]}) == 1:
                group = tiers[-fanout:]
                del tiers[-fanout:]
                if sum(b.size[g] for g, _ in group) > cap:   # would exceed the cap: retire the group
                    full.extend(g for g, _ in group)
                    continue
                gid = group[0][0]
                for g2, _ in group[1:]:
                    gid = b.merge(gid, g2)
                tiers.append((gid, group[0][1] + 1))
        while len(tiers) > 1 and b.size[tiers[-2][0]] + b.size[tiers[-1][0]] <= cap:   # capped final cascade
            (g1, l1), (g2, l2) = tiers[-2], tiers[-1]
            del tiers[-2:]
            tiers.append((b.merge(g1, g2), max(l1, l2) + 1))
        return b.events   # final graphs: final_graphs(events, L) (= full + remaining tiers, ordered by first leaf)
    if schedule == 'sequential':
        acc = 0
        b.arrived.append(0)
        for i in range(1, L):
            b.arrived.append(i)
            acc = b.merge(acc, i)
    elif schedule == 'tiered':
        tiers = []   # (gid, level), oldest first
        for i in range(L):
            b.arrived.append(i)
            tiers.append((i, 0))
            while len(tiers) >= fanout and len({lv for _, lv in tiers[-fanout:]}) == 1:
                group = tiers[-fanout:]
                del tiers[-fanout:]
                gid = group[0][0]
                for g2, _ in group[1:]:
                    gid = b.merge(gid, g2)
                tiers.append((gid, group[0][1] + 1))
        while len(tiers) > 1:   # final cascade, smallest (newest) first
            (g1, l1), (g2, l2) = tiers[-2], tiers[-1]
            del tiers[-2:]
            tiers.append((b.merge(g1, g2), max(l1, l2) + 1))
    elif schedule == 'leveled':
        l1, l1_count, l2 = None, 0, None
        for i in range(L):
            b.arrived.append(i)
            if l1 is None:
                l1, l1_count = i, 1
            else:
                l1 = b.merge(l1, i)
                l1_count += 1
            if l1_count >= ratio:
                l2 = l1 if l2 is None else b.merge(l2, l1)
                l1, l1_count = None, 0
        if l1 is not None and l2 is not None:
            b.merge(l2, l1)
    else:
        raise ValueError(f'unknown schedule {schedule}')
    return b.events


def ids_of(segments, leaves):
    """Sorted node ids of the union of the given leaf segments."""
    return np.sort(np.concatenate([segments[i] for i in leaves]))


def final_graphs(events, L):
    """Graphs alive after the history (never consumed by a merge): [{gid, leaves, size?, round}], ordered by their
    smallest leaf (data arrival order). round = the event that produced the graph (0 for a leaf never merged).
    For sequential / tiered / leveled this is the single last output."""
    leaves = {i: [i] for i in range(L)}
    made = {}
    for e in events:
        leaves[e['output_id']] = list(e['output_leaves'])
        made[e['output_id']] = e
    used = {g for e in events for g in e['inputs']}
    out = [{'gid': int(g), 'leaves': [int(x) for x in lv], 'round': int(made[g]['round']) if g in made else 0}
           for g, lv in leaves.items() if g not in used]
    return sorted(out, key=lambda f: f['leaves'][0])


def build_history(n, order_name, schedule, X=None, n_merges=None, n_segments=None, segment_size=None,
                  fanout=2, ratio=10, order_seed=None, kmeans_seed=7, max_segment=None):
    """Convenience: order (needs X for local20/shift4) -> segments -> events (order_seed / kmeans_seed: make_order).
    Returns dict(order=perm, segments=[...], events=[...], L, R, node_segment int16[n],
    node_round int16[n] (first event round in which the node's leaf is merged; -1 if never merged),
    final=[{gid, leaves, size, round}] (graphs alive at the end; one for the uncapped schedules)).
    max_segment: tiered_capped only (the cap in vectors)."""
    if n_merges is not None and schedule in CAPPED_SCHEDULES:
        raise ValueError(f'{schedule}: give n_segments or segment_size (R follows from the cap)')
    L = n_segments_for(n, n_merges, n_segments, segment_size)
    if order_name != 'random' and X is None:
        raise ValueError(f'order {order_name} needs X')
    order = make_order(order_name, X, n, seed=order_seed, kmeans_seed=kmeans_seed)
    segs = make_segments(order, L)
    if schedule in CAPPED_SCHEDULES:
        events = make_history([len(s) for s in segs], schedule, fanout, ratio, max_segment=max_segment)
    else:   # the call of every existing schedule, unchanged
        events = make_history([len(s) for s in segs], schedule, fanout, ratio)
    node_segment = np.full(n, -1, dtype=np.int16)
    node_round = np.full(n, -1, dtype=np.int16)
    first_round = {}
    for e in events:
        for leaf in e['output_leaves']:
            first_round.setdefault(leaf, e['round'])
    for i, s in enumerate(segs):
        node_segment[s] = i
        node_round[s] = first_round.get(i, -1)
    fin = final_graphs(events, L)
    for f in fin:
        f['size'] = int(sum(len(segs[i]) for i in f['leaves']))
    return {'order': order, 'segments': segs, 'events': events, 'L': L, 'R': len(events),
            'node_segment': node_segment, 'node_round': node_round, 'final': fin}


def describe(events):
    return ' '.join(f"r{e['round']}:{e['inputs'][0]}+{e['inputs'][1]}->{e['output_id']}"
                    f"({e['input_sizes'][0]}+{e['input_sizes'][1]})" for e in events)
