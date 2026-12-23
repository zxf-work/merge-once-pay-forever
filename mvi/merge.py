"""Merge operators over flat graphs with disjoint vertex sets."""
import numpy as np
from .graph import Graph

def union(gA, gB):
    """O(1)-ish merge: concatenate adjacency, keep both entry points. No cross edges."""
    g = Graph(gA.sp, gA.R, gA.alpha, gA.keep_pruned)
    g.nbrs = {**{k: v.copy() for k, v in gA.nbrs.items()},
              **{k: v.copy() for k, v in gB.nbrs.items()}}
    g.entries = list(gA.entries) + list(gB.entries)
    return g

def stitch_by_search(g, nodes, other, ef_s, use_visited=False, reverse=True):
    """For each node u (whose current neighbors live in its own side), search the
    *other* original graph for u, merge the found candidates with u's current
    out-neighbors, re-prune, and (optionally) add reverse edges in g.
    This is the per-node operation of insertion-style merging (SIGM / NGM)."""
    sp = g.sp
    for u in nodes:
        u = int(u)
        q = sp.X[u]
        ids, ds, visited = other.search(q, ef_s, return_visited=True)
        if use_visited:
            cids = np.fromiter(visited.keys(), dtype=np.int64, count=len(visited))
            cds = np.fromiter(visited.values(), dtype=np.float32, count=len(visited))
        else:
            cids, cds = ids, ds
        own = g.nbrs[u]
        own_d = sp.dist_pt_many(u, own) if len(own) else np.array([], dtype=np.float32)
        cand = np.concatenate([own, cids])
        cd = np.concatenate([own_d, cds])
        # dedupe (own list may already contain cross nodes from reverse edges)
        _, keep = np.unique(cand, return_index=True)
        cand, cd = cand[keep], cd[keep]
        g.nbrs[u] = g.prune(u, cand, cd)
        if reverse:
            dmap = dict(zip(cand.tolist(), cd.tolist()))
            g.add_reverse_edges(u, np.array([dmap[int(v)] for v in g.nbrs[u]]))

def stitch_by_closure(g, nodes, side_of, hops=1, reverse=True):
    """Local (search-free) stitching: candidates for u are the cross-side
    out-neighbors of u's current out-neighbors (and optionally their neighbors).
    Requires that some of u's neighbors already carry cross edges (seeds)."""
    sp = g.sp
    for u in nodes:
        u = int(u)
        su = side_of[u]
        own = g.nbrs[u]
        cand = set()
        frontier = [int(v) for v in own]
        for h in range(hops + 1):
            nxt = []
            for v in frontier:
                for w in g.nbrs[v]:
                    w = int(w)
                    if w != u and side_of[w] != su and w not in cand:
                        cand.add(w)
                        nxt.append(w)
            frontier = nxt
        if not cand:
            continue
        cand = np.array(sorted(cand), dtype=np.int64)
        allc = np.concatenate([own, cand])
        _, keep = np.unique(allc, return_index=True)
        allc = allc[keep]
        cd = sp.dist_pt_many(u, allc)
        g.nbrs[u] = g.prune(u, allc, cd)
        if reverse:
            dmap = dict(zip(allc.tolist(), cd.tolist()))
            g.add_reverse_edges(u, np.array([dmap[int(v)] for v in g.nbrs[u]]))

def insert_merge(gA, B_ids, ef_c, seed=0):
    """SIGM baseline: insert B's points one by one into a copy of gA."""
    g = gA.copy()
    rng = np.random.default_rng(seed)
    for u in rng.permutation(np.asarray(B_ids)):
        g.insert(int(u), ef_c)
    return g

def reverse_adjacency(g):
    rev = {u: [] for u in g.nbrs}
    for u, nb in g.nbrs.items():
        for v in nb:
            rev[int(v)].append(u)
    return {u: np.array(v, dtype=np.int64) for u, v in rev.items()}

def closure_merge(g, side_of, seeds_A, seeds_B, gA, gB, ef_s, passes=1, hops=1, log=None):
    """Seed-and-propagate merge (local closure, search-free after seeding).
    1. stitch seeds by search in the other original graph;
    2. BFS from seeds over the (static) undirected union graph within each side;
       each node takes as cross candidates the cross-side out-neighbors of its
       own out- and in-neighbors (hops=1) and prunes locally;
    3. optional extra passes re-run step 2 for every node (NN-descent style)."""
    stitch_by_search(g, seeds_A, gB, ef_s)
    stitch_by_search(g, seeds_B, gA, ef_s)
    rev = reverse_adjacency(g)
    sp = g.sp
    seeds = set(int(s) for s in np.concatenate([seeds_A, seeds_B]))
    # BFS order from seeds within sides (undirected, same side)
    order = []
    seen = set(seeds)
    frontier = list(seeds)
    while frontier:
        nxt = []
        for v in frontier:
            for w in np.concatenate([g.nbrs[v], rev[v]]):
                w = int(w)
                if w not in seen and side_of[w] == side_of[v]:
                    seen.add(w); nxt.append(w); order.append(w)
        frontier = nxt
    rest = [u for u in g.nbrs if u not in seen]      # disconnected leftovers
    order += rest
    for ps in range(passes):
        todo = order if ps == 0 else list(g.nbrs.keys())
        for i, u in enumerate(todo):
            su = side_of[u]
            own = g.nbrs[u]
            cand = set()
            frontier = set(int(v) for v in own) | set(int(v) for v in rev[u])
            for h in range(hops):
                nxt = set()
                for v in frontier:
                    for w in g.nbrs[v]:
                        w = int(w)
                        if w != u and side_of[w] != su and w not in cand:
                            cand.add(w); nxt.add(w)
                frontier = nxt
            if not cand:
                continue
            allc = np.concatenate([own, np.fromiter(cand, dtype=np.int64, count=len(cand))])
            _, keep = np.unique(allc, return_index=True)
            allc = allc[keep]
            cd = sp.dist_pt_many(u, allc)
            g.nbrs[u] = g.prune(u, allc, cd)
            dmap = dict(zip(allc.tolist(), cd.tolist()))
            g.add_reverse_edges(u, np.array([dmap[int(v)] for v in g.nbrs[u]]))
            if log and (i + 1) % log == 0:
                print(f"    pass {ps} {i+1}/{len(todo)} dcs={sp.counter.n:,}", flush=True)
    return len(rest)

def query_driven_stitch(g, u_list, visited, side_of, max_cand=None):
    """Design F: after a query, stitch result nodes using the beam's visited set.
    For each u in u_list, candidates = visited nodes on the other side of u
    (closest to the query first, capped at max_cand)."""
    sp = g.sp
    vis_ids = np.fromiter(visited.keys(), dtype=np.int64, count=len(visited))
    vis_d = np.fromiter(visited.values(), dtype=np.float32, count=len(visited))
    o = np.argsort(vis_d); vis_ids = vis_ids[o]
    for u in u_list:
        u = int(u)
        cross = vis_ids[side_of[vis_ids] != side_of[u]]
        if max_cand:
            cross = cross[:max_cand]
        if len(cross) == 0:
            continue
        own = g.nbrs[u]
        allc = np.concatenate([own, cross])
        _, keep = np.unique(allc, return_index=True)
        allc = allc[keep]
        cd = sp.dist_pt_many(u, allc)
        new = g.prune(u, allc, cd)
        if set(new.tolist()) == set(own.tolist()):
            continue
        g.nbrs[u] = new
        dmap = dict(zip(allc.tolist(), cd.tolist()))
        g.add_reverse_edges(u, np.array([dmap[int(v)] for v in new]))
