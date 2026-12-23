"""Flat proximity graph with instrumented distance computations.

Design choices (deliberately HNSW-layer-0 / Vamana like):
  * max out-degree R, insertion-based build with beam search (ef_c),
  * neighbor selection = HNSW heuristic / alpha-RNG prune
    (candidate c kept iff d(u,c) < alpha * d(c,s) for every already-selected s),
  * reverse edges added with re-pruning when a list overflows,
  * search = beam search (ef) from one or more entry points.
Vertex ids are global (0..N-1) over the whole vector matrix, so two graphs
over disjoint id sets can be unioned by concatenating adjacency lists.
"""
import numpy as np
import heapq

class Counter:
    def __init__(self):
        self.n = 0
    def add(self, k):
        self.n += int(k)

class Space:
    """Holds vectors; every distance computation goes through here and is counted."""
    def __init__(self, X):
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.sq = (self.X * self.X).sum(1)
        self.counter = Counter()

    def dist_one_many(self, q, ids):
        """squared L2 from vector q to X[ids]."""
        ids = np.asarray(ids)
        self.counter.add(len(ids))
        V = self.X[ids]
        return (V * V).sum(1) - 2.0 * (V @ q) + float(q @ q)

    def dist_pt_many(self, u, ids):
        return self.dist_one_many(self.X[u], ids)

    def dist(self, u, v):
        self.counter.add(1)
        d = self.X[u] - self.X[v]
        return float(d @ d)


class Graph:
    def __init__(self, space, R=32, alpha=1.2, keep_pruned=False):
        self.sp = space
        self.R = R
        self.alpha = alpha
        self.keep_pruned = keep_pruned   # backfill up to R with closest pruned candidates
        self.nbrs = {}          # id -> np.int64 array of out-neighbors
        self.entries = []       # entry point ids

    # ---------- basic ----------
    def nodes(self):
        return list(self.nbrs.keys())

    def n_edges(self):
        return sum(len(v) for v in self.nbrs.values())

    def copy(self):
        g = Graph(self.sp, self.R, self.alpha, self.keep_pruned)
        g.nbrs = {k: v.copy() for k, v in self.nbrs.items()}
        g.entries = list(self.entries)
        return g

    # ---------- search ----------
    def search(self, q, ef, k=None, entries=None, return_visited=False):
        """Beam search. Returns (ids, dists) of the k (or ef) closest found.
        If return_visited, also returns dict id->dist of all visited nodes."""
        if entries is None:
            entries = self.entries
        sp = self.sp
        visited = {}
        ed = sp.dist_one_many(q, entries)
        for e, d in zip(entries, ed):
            visited[int(e)] = float(d)
        cand = [(float(d), int(e)) for e, d in zip(entries, ed)]   # min-heap
        heapq.heapify(cand)
        top = [(-float(d), int(e)) for e, d in zip(entries, ed)]   # max-heap of best ef
        heapq.heapify(top)
        while len(top) > ef:
            heapq.heappop(top)
        while cand:
            d, u = heapq.heappop(cand)
            if len(top) >= ef and d > -top[0][0]:
                break
            nb = self.nbrs[u]
            if len(nb) == 0:
                continue
            new = [int(v) for v in nb if int(v) not in visited]
            if not new:
                continue
            nd = sp.dist_one_many(q, new)
            for v, dv in zip(new, nd):
                dv = float(dv)
                visited[v] = dv
                if len(top) < ef or dv < -top[0][0]:
                    heapq.heappush(cand, (dv, v))
                    heapq.heappush(top, (-dv, v))
                    if len(top) > ef:
                        heapq.heappop(top)
        res = sorted([(-d, v) for d, v in top])
        if k is not None:
            res = res[:k]
        ids = np.array([v for _, v in res], dtype=np.int64)
        ds = np.array([d for d, _ in res], dtype=np.float32)
        if return_visited:
            return ids, ds, visited
        return ids, ds

    # ---------- neighbor selection ----------
    def prune(self, u, cand_ids, cand_d):
        """alpha-RNG / HNSW heuristic. cand sorted by distance to u.
        Returns selected ids (<= R). Distance computations between
        candidates are counted exactly as a lazy implementation would."""
        order = np.argsort(cand_d)
        cand_ids = np.asarray(cand_ids)[order]
        cand_d = np.asarray(cand_d)[order]
        sel = []
        pruned = []
        sp = self.sp
        for c, dc in zip(cand_ids, cand_d):
            c = int(c)
            if c == u:
                continue
            if sel:
                ds = sp.dist_pt_many(c, sel)
                if np.any(dc >= self.alpha * ds):   # dominated by a selected point
                    pruned.append(c)
                    continue
            sel.append(c)
            if len(sel) >= self.R:
                break
        if self.keep_pruned and len(sel) < self.R:
            sel += pruned[: self.R - len(sel)]
        return np.array(sel, dtype=np.int64)

    def set_neighbors(self, u, cand_ids, cand_d):
        self.nbrs[u] = self.prune(u, cand_ids, cand_d)

    def add_reverse_edges(self, u, du_to_nbrs=None):
        """Add u into each of its out-neighbors' lists, re-pruning on overflow."""
        sp = self.sp
        nb = self.nbrs[u]
        if du_to_nbrs is None:
            du_to_nbrs = sp.dist_pt_many(u, nb)
        for v, duv in zip(nb, du_to_nbrs):
            v = int(v)
            lst = self.nbrs.get(v)
            if lst is None:
                continue
            if u in set(lst.tolist()):
                continue
            if len(lst) < self.R:
                self.nbrs[v] = np.append(lst, u)
            else:
                cand = np.append(lst, u)
                cd = sp.dist_pt_many(v, cand)
                self.nbrs[v] = self.prune(v, cand, cd)

    # ---------- build ----------
    def insert(self, u, ef_c, use_visited=False):
        """Insert point u by searching the current graph."""
        if not self.nbrs:
            self.nbrs[u] = np.array([], dtype=np.int64)
            self.entries = [u]
            return
        q = self.sp.X[u]
        ids, ds, visited = self.search(q, ef_c, return_visited=True)
        if use_visited:
            cids = np.fromiter(visited.keys(), dtype=np.int64, count=len(visited))
            cds = np.fromiter(visited.values(), dtype=np.float32, count=len(visited))
        else:
            cids, cds = ids, ds
        self.nbrs[u] = self.prune(u, cids, cds)
        dmap = dict(zip(cids.tolist(), cds.tolist()))
        self.add_reverse_edges(u, np.array([dmap[int(v)] for v in self.nbrs[u]]))

    @classmethod
    def build(cls, space, ids, R=32, alpha=1.2, ef_c=100, seed=0, entry='medoid', log=None, keep_pruned=False):
        rng = np.random.default_rng(seed)
        ids = np.array(ids, dtype=np.int64)
        order = rng.permutation(ids)
        g = cls(space, R, alpha, keep_pruned)
        if entry == 'medoid':
            # medoid of the set (approx via sample): makes a good single entry point
            samp = ids if len(ids) <= 5000 else rng.choice(ids, 5000, replace=False)
            mean = space.X[samp].mean(0)
            m = int(samp[np.argmin(((space.X[samp] - mean) ** 2).sum(1))])
            order = np.concatenate([[m], order[order != m]])
        for i, u in enumerate(order):
            g.insert(int(u), ef_c)
            if log and (i + 1) % log == 0:
                print(f"  inserted {i+1}/{len(order)}  dcs={space.counter.n:,}", flush=True)
        g.entries = [int(order[0])]
        return g


# ---------- evaluation ----------
def recall_at_k(found, gt, k):
    hits = 0
    for f, g in zip(found, gt):
        hits += len(set(f[:k].tolist()) & set(g[:k].tolist()))
    return hits / (len(gt) * k)

def eval_curve(graph, Q, gt, k=10, efs=(10, 20, 30, 50, 75, 100, 150, 200, 300), entries=None):
    """Return list of (ef, recall@k, mean distance computations per query)."""
    out = []
    for ef in efs:
        c0 = graph.sp.counter.n
        found = []
        for q in Q:
            ids, _ = graph.search(q, max(ef, k), k=k, entries=entries)
            found.append(ids)
        dcs = (graph.sp.counter.n - c0) / len(Q)
        out.append((ef, recall_at_k(found, gt, k), dcs))
    return out

def interp_cost_at_recall(curve, target):
    """Linear interpolation of distance computations needed to reach target recall."""
    pts = sorted(curve, key=lambda t: t[2])
    if pts and pts[0][1] >= target:      # already above target at the cheapest setting
        return pts[0][2]
    for (e0, r0, c0), (e1, r1, c1) in zip(pts, pts[1:]):
        if r0 < target <= r1:
            return c0 + (c1 - c0) * (target - r0) / (r1 - r0)
    if pts and pts[-1][1] >= target:
        return pts[-1][2]
    return float('nan')
