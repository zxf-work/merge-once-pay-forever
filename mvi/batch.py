"""Batched stitching: candidates are collected for many nodes first, then every
touched node is pruned once (plus one more prune if it receives reverse edges).
This is the cost model of FGIM / RNSM style merges, as opposed to per-node insertion
which re-prunes a neighbor's list every time a reverse edge arrives."""
import numpy as np
from .merge import reverse_adjacency

def collect_by_search(g, nodes, other, ef_s):
    sp = g.sp
    out = {}
    for u in nodes:
        u = int(u)
        ids, ds = other.search(sp.X[u], ef_s)
        out[u] = (ids, ds)
    return out

def collect_by_closure(g, nodes, side_of, rev, has_cross, hops=1):
    """Candidates for u = cross-side out-neighbors of u's out/in-neighbors that
    already carry cross edges. Returns dict u -> (ids, None) for nodes with >=1 candidate."""
    out = {}
    for u in nodes:
        u = int(u)
        su = side_of[u]
        frontier = set(int(v) for v in g.nbrs[u]) | set(int(v) for v in rev.get(u, ()))
        frontier = {v for v in frontier if has_cross[v]}
        cand = set()
        for h in range(hops):
            nxt = set()
            for v in frontier:
                for w in g.nbrs[v]:
                    w = int(w)
                    if w != u and side_of[w] != su and w not in cand:
                        cand.add(w); nxt.add(w)
            frontier = nxt
        if cand:
            out[u] = (np.fromiter(cand, dtype=np.int64, count=len(cand)), None)
    return out

def apply_batch(g, cands):
    """Prune each node once over own ∪ candidates, then deliver reverse edges and
    prune receivers once. Returns the set of nodes whose lists changed."""
    sp = g.sp
    pending = {}
    changed = set()
    for u, (cids, cds) in cands.items():
        own = g.nbrs[u]
        allc = np.unique(np.concatenate([own, cids]))
        cd = sp.dist_pt_many(u, allc)         # distances recomputed once (simple accounting)
        new = g.prune(u, allc, cd)
        old = set(own.tolist())
        g.nbrs[u] = new
        changed.add(u)
        for v in new:
            v = int(v)
            if v not in old:
                pending.setdefault(v, []).append(u)
    for v, srcs in pending.items():
        lst = g.nbrs.get(v)
        if lst is None:
            continue
        srcs = [s for s in srcs if s not in set(lst.tolist())]
        if not srcs:
            continue
        allc = np.concatenate([lst, np.array(srcs, dtype=np.int64)])
        if len(allc) <= g.R:
            g.nbrs[v] = allc
        else:
            cd = sp.dist_pt_many(v, allc)
            g.nbrs[v] = g.prune(v, allc, cd)
        changed.add(v)
    return changed

def closure_merge_batched(g, side_of, seeds, gA, gB, ef_s, refine_passes=0, log=print):
    """Rounds: seeds by search; then every unstitched node with a stitched neighbor
    takes closure candidates; batch prune; repeat until no progress.
    refine_passes: extra NN-descent-like passes over all nodes."""
    sp = g.sp
    n_nodes = len(g.nbrs)
    has_cross = {u: False for u in g.nbrs}
    sa = [s for s in seeds if side_of[s] == 0]; sb = [s for s in seeds if side_of[s] == 1]
    c0 = sp.counter.n
    cands = {**collect_by_search(g, sa, gB, ef_s), **collect_by_search(g, sb, gA, ef_s)}
    apply_batch(g, cands)
    for u in cands: has_cross[u] = True
    # reverse-edge receivers now have cross edges too
    for u, nb in g.nbrs.items():
        if not has_cross[u] and any(side_of[int(v)] != side_of[u] for v in nb):
            has_cross[u] = True
    if log: log(f"  seeds: {len(cands)} searched, {sum(has_cross.values())} nodes have cross edges, dcs={sp.counter.n-c0:,}")
    rnd = 0
    while True:
        rnd += 1
        rev = reverse_adjacency(g)
        todo = [u for u in g.nbrs if not has_cross[u]]
        if not todo:
            break
        cands = collect_by_closure(g, todo, side_of, rev, has_cross)
        if not cands:
            break
        apply_batch(g, cands)
        for u in cands: has_cross[u] = True
        for u, nb in g.nbrs.items():
            if not has_cross[u] and any(side_of[int(v)] != side_of[u] for v in nb):
                has_cross[u] = True
        if log: log(f"  round {rnd}: stitched {len(cands)}, total with cross {sum(has_cross.values())}/{n_nodes}, dcs={sp.counter.n-c0:,}")
    left = [u for u in g.nbrs if not has_cross[u]]
    if left:   # fall back to search for unreachable nodes
        cands = {**collect_by_search(g, [u for u in left if side_of[u]==0], gB, ef_s),
                 **collect_by_search(g, [u for u in left if side_of[u]==1], gA, ef_s)}
        apply_batch(g, cands)
        if log: log(f"  fallback searches: {len(left)}")
    for ps in range(refine_passes):
        rev = reverse_adjacency(g)
        all_true = {u: True for u in g.nbrs}
        cands = collect_by_closure(g, list(g.nbrs.keys()), side_of, rev, all_true)
        apply_batch(g, cands)
        if log: log(f"  refine pass {ps+1}: dcs={sp.counter.n-c0:,}")
    return sp.counter.n - c0

def query_stitch_batched(g, u_list, visited, side_of, stitched, max_cand=32):
    """Design F with bookkeeping: stitch only not-yet-stitched result nodes, using the
    beam's cross-side visited nodes (closest to q first, capped), one prune per node and
    batched reverse edges. Returns number of nodes stitched."""
    vis_ids = np.fromiter(visited.keys(), dtype=np.int64, count=len(visited))
    vis_d = np.fromiter(visited.values(), dtype=np.float32, count=len(visited))
    vis_ids = vis_ids[np.argsort(vis_d)]
    cands = {}
    for u in u_list:
        u = int(u)
        if stitched[u]:
            continue
        cross = vis_ids[side_of[vis_ids] != side_of[u]][:max_cand]
        if len(cross) == 0:
            continue
        cands[u] = (cross, None)
        stitched[u] = True
    if cands:
        apply_batch(g, cands)
    return len(cands)

def query_stitch_versioned(g, u_list, visited, block_of, block_epoch, stitch_epoch, max_cand=32):
    """Multi-block, versioned Design F. A result node u is repaired when the beam's visited
    set contains nodes from blocks newer than u's last repair (or u was never repaired).
    Candidates = visited nodes from other blocks, closest to q first, capped."""
    vis_ids = np.fromiter(visited.keys(), dtype=np.int64, count=len(visited))
    vis_d = np.fromiter(visited.values(), dtype=np.float32, count=len(visited))
    vis_ids = vis_ids[np.argsort(vis_d)]
    vis_ep = block_epoch[block_of[vis_ids]]
    cands = {}
    for u in u_list:
        u = int(u)
        newer = vis_ids[(block_of[vis_ids] != block_of[u]) & (vis_ep > stitch_epoch[u])]
        if len(newer) == 0:
            continue
        cross = vis_ids[block_of[vis_ids] != block_of[u]][:max_cand]
        cands[u] = (cross, None)
        stitch_epoch[u] = int(vis_ep.max())
    if cands:
        apply_batch(g, cands)
    return len(cands)


def apply_batch_known(g, cands):
    """Like apply_batch, but cands[u] = (allc, cd) where allc already contains u's own
    list and cd holds the distances d(u, allc) computed by the caller (no recomputation).
    Returns the set of nodes whose lists changed."""
    sp = g.sp
    pending = {}
    changed = set()
    for u, (allc, cd) in cands.items():
        old = set(g.nbrs[u].tolist())
        new = g.prune(u, allc, cd)
        g.nbrs[u] = new
        changed.add(u)
        for v in new:
            v = int(v)
            if v not in old:
                pending.setdefault(v, []).append(u)
    for v, srcs in pending.items():
        lst = g.nbrs.get(v)
        if lst is None:
            continue
        have = set(lst.tolist())
        srcs = [s for s in srcs if s not in have]
        if not srcs:
            continue
        allc = np.concatenate([lst, np.array(srcs, dtype=np.int64)])
        if len(allc) <= g.R:
            g.nbrs[v] = allc
        else:
            cd = sp.dist_pt_many(v, allc)
            g.nbrs[v] = g.prune(v, allc, cd)
        changed.add(v)
    return changed


def query_stitch_versioned_gated(g, u_list, visited, block_of, block_epoch, stitch_epoch, max_cand=8):
    """Cheaper versioned query-driven stitching. For each result node u whose beam
    visited nodes from blocks newer than u's last repair: candidates = those *newer* visited
    nodes not already in u's list, closest to q first, capped at max_cand; distances
    d(u, own ∪ cand) are computed once, and u is re-pruned only if some candidate is closer
    to u than u's current farthest neighbour (or u's list is empty). u's repair epoch is
    advanced either way. Returns (n_checked, n_repaired)."""
    sp = g.sp
    vis_ids = np.fromiter(visited.keys(), dtype=np.int64, count=len(visited))
    vis_d = np.fromiter(visited.values(), dtype=np.float32, count=len(visited))
    vis_ids = vis_ids[np.argsort(vis_d)]
    vis_blk = block_of[vis_ids]
    vis_ep = block_epoch[vis_blk]
    cands = {}
    n_checked = 0
    for u in u_list:
        u = int(u)
        newer = vis_ids[(vis_blk != block_of[u]) & (vis_ep > stitch_epoch[u])]
        if len(newer) == 0:
            continue
        stitch_epoch[u] = int(vis_ep.max())
        own = g.nbrs[u]
        have = set(own.tolist())
        cand = [int(v) for v in newer.tolist() if v not in have and v != u][:max_cand]
        if not cand:
            continue
        n_checked += 1
        allc = np.concatenate([own, np.array(cand, dtype=np.int64)])
        cd = sp.dist_pt_many(u, allc)
        no = len(own)
        if no == 0 or cd[no:].min() < cd[:no].max():
            cands[u] = (allc, cd)
    if cands:
        apply_batch_known(g, cands)
    return n_checked, len(cands)
