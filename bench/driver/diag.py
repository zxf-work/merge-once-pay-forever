"""Diagnosis family D on saved graphs: search-path anatomy, hardware counters per search, edge provenance
on successful search paths, and interventions; plus snapshot-based provenance for external (layer-0 CSR) outputs.

Inputs are the npz files written by `lifecycle.py --save_graph DIR` (<op>_r<R>.npz = the merged graph after R merges,
fresh_flat_r<R>.npz = the fresh reference over the same live set; CSR + per-slot provenance + node_segment/node_round +
the live-set medoid). Every graph is searched from the live-set medoid (the common-entry policy).

  python -m bench.driver.diag --src sift1m --n 1000000 --nq 1000 --data_root DATA --graph DIR/closure_r5.npz \
      --fresh DIR/fresh_flat_r5.npz --interventions a --threads 64 --out results/A/cluster/diag/diag_sift1m_closure_r5.json

Per graph (merged, fresh, and every intervention result): the recall/dcs curve (metrics.eval_curve), dcs@0.9/0.95/0.99,
H = dcs@target(graph) / dcs@target(fresh). Then, at matched recall (--target; the smallest swept ef reaching it):
  counters   cycles, instructions, L1D / LLC (or generic cache-miss) / dTLB misses over one single-threaded search batch of
             all nq queries (--perf_reps repeats, median), per query and per distance computation, plus ns per dcs; the
             same at a common ef (--common_ef) so "more distances" and "dearer distances" separate.
  anatomy    search_trace_batch on a --anatomy_frac sample of the queries: hops, dcs per hop, the navigation /
             local-convergence split (navigation ends at the first hop after which the best distance found is within the
             fresh graph's 10-NN radius of the query: the 10th distance the fresh graph returns at its matched ef), time
             split kernel / queue / visited set / other; grouped by whether the query's true top-10 straddles leaves and
             by the merge round of the leaf holding its nearest neighbour.
  paths      for each sampled query, the parent chains (visited -> the expanded node whose list produced it) of every
             true top-10 neighbour it found: the edges on successful search paths, by provenance class and creation
             round, against the class composition of the whole graph (share of class c on paths / share in the graph).
Interventions (--interventions a,b:<class>,c,d; each on a copy of the merged graph; recovery = (H0 - H) / (H0 - 1)):
  a   every cross-leaf edge replaced: per vertex the intra-leaf slots are kept and refilled from its exact K nearest
      neighbours outside its own leaf (faiss IndexFlatL2), alpha-RNG greedy against all selected (FlatGraph::prune's rule)
  b   edges of one provenance class replaced: the other slots are kept and refilled from the exact K-NN over the live set
  c   random backfill to the fresh graph's per-vertex out-degree (no pruning; quality-free control)
  d   re-search with the insertion beam (stitch_by_search over the graph itself, ef_c, reverse edges) of the vertices
      of the last merged leaf vs an equal-size sample of the oldest leaf (two results: d_last, d_oldest)
Snapshot provenance for external outputs: `--classify prev.l0csr,leaf.l0csr --out_csr merged.l0csr` classifies every
layer-0 edge of the merged output as kept-from-input / new cross-segment / new intra-segment (classify_snapshot()).
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (ROOT, os.path.join(ROOT, 'bench', 'python')):
    if p not in sys.path:
        sys.path.insert(0, p)
if os.environ.get('MB_PYDIR'):
    sys.path.insert(0, os.path.abspath(os.environ['MB_PYDIR']))

import mergebench as mb  # noqa: E402
from bench.driver import datasets, metrics  # noqa: E402
from bench.driver.version import harness_version, machine_name  # noqa: E402

T = metrics.TARGETS
PV_INTERVENTION, PV_RANDOM = 4, 5


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default='sift1m')
    ap.add_argument('--n', type=int, default=1000000)
    ap.add_argument('--nq', type=int, default=1000)
    ap.add_argument('--data_root', default='data')
    ap.add_argument('--graph', help='merged graph npz (lifecycle --save_graph)')
    ap.add_argument('--fresh', help='fresh reference npz over the same live set')
    ap.add_argument('--efs', default='10,20,30,50,75,100,150,200,300,400')
    ap.add_argument('--target', type=float, default=0.95, help='matched recall for counters / anatomy')
    ap.add_argument('--common_ef', type=int, default=100)
    ap.add_argument('--perf_reps', type=int, default=3)
    ap.add_argument('--anatomy_frac', type=float, default=0.1)
    ap.add_argument('--interventions', default='a', help="comma list of a | b:<class> | c | d ('' = none)")
    ap.add_argument('--K', type=int, default=64, help='exact-kNN candidates per vertex for interventions a/b')
    ap.add_argument('--ef_c', type=int, default=100)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--classify', default=None, help='external snapshots: comma list of input layer-0 CSRs (.l0csr)')
    ap.add_argument('--out_csr', default=None, help='external snapshots: the merged output .l0csr')
    ap.add_argument('--out', required=True)
    ap.add_argument('--machine', default=None)
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------------------------- graph I/O
def load_graph(sp, path):
    z = np.load(path)
    g = mb.FlatGraph.from_csr(sp, z['indptr'], z['indices'], z['present'], z['entries'], int(z['R']), float(z['alpha']))
    if 'prov' in z and hasattr(g, 'set_provenance_csr'):
        g.set_provenance_csr(z['prov'], z['born'])
    meta = {k: z[k] for k in ('node_segment', 'node_round', 'medoid') if k in z}
    return g, meta


def read_l0csr(path):
    """bench/third_party_merge/tools/{hm_merge,fgim_chain}.cpp export: int64 N, int64 indptr[N+1], int32 indices,
    int64 entry, int32 levels[N]"""
    with open(path, 'rb') as f:
        N = int(np.frombuffer(f.read(8), np.int64)[0])
        ip = np.frombuffer(f.read(8 * (N + 1)), np.int64)
        ix = np.frombuffer(f.read(4 * int(ip[-1])), np.int32)
        entry = int(np.frombuffer(f.read(8), np.int64)[0])
        lv = np.frombuffer(f.read(4 * N), np.int32)
    return ip, ix, entry, lv


def edge_keys(indptr, indices, n):
    rows = np.repeat(np.arange(len(indptr) - 1, dtype=np.int64), np.diff(indptr))
    return rows * np.int64(n) + indices.astype(np.int64), rows


def classify_snapshot(inputs, out, side=None):
    """External merges (no hooks): classify the edges of the merged layer-0 CSR `out` against the input CSRs.
    inputs/out: (indptr, indices) over global ids (same N). side: int array over ids (which input a vertex came from;
    default: the input whose CSR has a non-empty row / the vertex present in it). Returns counts and per-edge codes
    0 = kept from an input, 1 = new cross-segment, 2 = new intra-segment."""
    N = len(out[0]) - 1
    if side is None:
        side = np.full(N, -1, np.int32)
        for i, (ip, _) in enumerate(inputs):
            side[np.diff(ip[:N + 1]) > 0] = i
    keys_in = np.concatenate([edge_keys(ip, ix, N)[0] for ip, ix in inputs])
    keys_in.sort()
    k_out, rows = edge_keys(out[0], out[1], N)
    pos = np.searchsorted(keys_in, k_out)
    kept = (pos < len(keys_in)) & (keys_in[np.minimum(pos, len(keys_in) - 1)] == k_out)
    cross = side[rows] != side[out[1]]
    code = np.where(kept, 0, np.where(cross, 1, 2)).astype(np.int8)
    c = np.bincount(code, minlength=3)
    n_in = len(keys_in)
    return {'edges_out': int(len(code)), 'kept_from_input': int(c[0]), 'new_cross': int(c[1]), 'new_intra': int(c[2]),
            'input_edges': int(n_in), 'input_edges_survived_frac': float(c[0] / max(n_in, 1)),
            'cross_frac_out': float(cross.mean()) if len(cross) else 0.0}, code


# ----------------------------------------------------------------------------------------------- evaluation
def curve_of(g, Q, gt, efs, entries):
    c = metrics.eval_curve(g, Q, gt, 10, efs, entries=entries, recall_ceiling=0.995, ef_max=3000)
    cost, cost_us = metrics.costs_at(c, T)
    return {'curve': c, 'cost': cost, 'cost_us': cost_us}


def ef_at(curve, target):
    for ef, rec, _, _ in curve:
        if rec >= target:
            return int(ef)
    return int(curve[-1][0])


def h_of(ev, ref):
    return {t: (ev['cost'][t] / ref['cost'][t]) if ref['cost'][t] else float('nan') for t in ev['cost']}


def perf_batch(g, Q, ef, entries, reps):
    """median-of-reps counters over one single-threaded search batch"""
    rows = []
    for _ in range(reps):
        ok = mb.perf_begin(1) if hasattr(mb, 'perf_begin') else False
        t0 = time.perf_counter()
        ids, _, dcs, ns = g.search_batch(Q, ef, 10, entries, 1)
        wall = time.perf_counter() - t0
        pr = mb.perf_end() if ok else {'ok': False}
        tot = float(dcs.sum())
        r = {'dcs': tot, 'ns_sum': float(ns.sum()), 'wall_s': wall, 'ns_per_dcs': float(ns.sum()) / tot}
        for k, v in pr.items():
            if isinstance(v, float) and not k.startswith('time_'):
                r[k] = v
        rows.append(r)
    keys = rows[0].keys()
    med = {k: float(np.median([r[k] for r in rows])) for k in keys}
    out = {'ef': ef, 'nq': len(Q), 'reps': reps, 'median': med, 'counters_ok': bool(pr.get('ok', False))}
    if pr.get('error'):
        out['error'] = pr['error']
    ev_names = [k for k in med if k not in ('dcs', 'ns_sum', 'wall_s', 'ns_per_dcs')]
    out['per_query'] = {k: med[k] / len(Q) for k in ev_names + ['dcs']}
    out['per_dcs'] = {k: med[k] / med['dcs'] for k in ev_names}
    if 'cycles' in med and 'instructions' in med:
        out['ipc'] = med['instructions'] / med['cycles']
    return out


# ----------------------------------------------------------------------------------------------- anatomy + paths
def anatomy(g, Q, gt, ef, entries, radii, qsel, seg, rnd, prov=None):
    tr = g.search_trace_batch(Q[qsel], ef, 10, entries, radii[qsel].astype(np.float32))
    nq = len(qsel)
    hops, dcs = tr['hops'].astype(float), tr['dcs'].astype(float)
    nav_h, nav_d = tr['nav_hops'], tr['nav_dcs']
    reached = nav_h >= 0
    nav_d_eff = np.where(reached, nav_d, dcs)
    tot = tr['total_ns'].astype(float)
    ker, que, vis = tr['kernel_ns'].astype(float), tr['queue_ns'].astype(float), tr['visit_ns'].astype(float)
    found = tr['ids']
    gtq = gt[qsel]
    rec = np.array([len(set(found[i]) & set(gtq[i])) / 10 for i in range(nq)])
    straddle = np.array([len(set(seg[gtq[i]].tolist())) > 1 for i in range(nq)])
    nn_round = rnd[gtq[:, 0]]

    def agg(m):
        if m.sum() == 0:
            return None
        return {'nq': int(m.sum()), 'recall10': float(rec[m].mean()), 'hops': float(hops[m].mean()),
                'dcs': float(dcs[m].mean()), 'dcs_per_hop': float(dcs[m].sum() / max(hops[m].sum(), 1)),
                'nav_reached_frac': float(reached[m].mean()), 'nav_dcs': float(nav_d_eff[m].mean()),
                'local_dcs': float((dcs - nav_d_eff)[m].mean()),
                'nav_hops': float(np.where(reached, nav_h, hops)[m].mean()),
                'time_ns': float(tot[m].mean()), 'kernel_frac': float(ker[m].sum() / tot[m].sum()),
                'queue_frac': float(que[m].sum() / tot[m].sum()), 'visit_frac': float(vis[m].sum() / tot[m].sum()),
                'other_frac': float(1 - (ker[m].sum() + que[m].sum() + vis[m].sum()) / tot[m].sum()),
                'ns_per_dcs_traced': float(tot[m].sum() / dcs[m].sum())}
    out = {'ef': ef, 'all': agg(np.ones(nq, bool)), 'straddle': agg(straddle), 'single_leaf': agg(~straddle),
           'by_nn_round': {str(int(r)): agg(nn_round == r) for r in np.unique(nn_round)}}
    # successful-path edges: parent chains of every found true neighbour
    voff, vids, vpar = tr['vis_off'], tr['vis_ids'], tr['vis_parent']
    path_u, path_v = [], []
    for i in range(nq):
        a, b = voff[i], voff[i + 1]
        par = dict(zip(vids[a:b].tolist(), vpar[a:b].tolist()))
        hit = set(found[i].tolist()) & set(gtq[i].tolist())
        seen = set()
        for x in hit:
            while x in par and par[x] >= 0 and x not in seen:
                seen.add(x)
                path_u.append(par[x])
                path_v.append(x)
                x = par[x]
    out['path_edges'] = len(path_u)
    if prov is not None and path_u:
        ip, ix, pv, bn = prov
        n = len(ip) - 1
        keys = np.repeat(np.arange(n, dtype=np.int64), np.diff(ip)) * n + ix.astype(np.int64)   # sorted (rows ascending,
        order = np.argsort(keys, kind='stable')                                                  # ids within a row not)
        ks = keys[order]
        q = np.asarray(path_u, np.int64) * n + np.asarray(path_v, np.int64)
        pos = np.searchsorted(ks, q)
        ok = (pos < len(ks)) & (ks[np.minimum(pos, len(ks) - 1)] == q)
        slot = order[np.minimum(pos, len(ks) - 1)][ok]
        names = list(mb.PROV_CLASSES)
        g_cls = np.bincount(pv & 7, minlength=8) / len(pv)
        p_cls = np.bincount(pv[slot] & 7, minlength=8) / max(len(slot), 1)
        g_surv = float(((pv & 8) > 0).mean())
        p_surv = float(((pv[slot] & 8) > 0).mean()) if len(slot) else 0.0
        cross_g = seg[np.repeat(np.arange(n), np.diff(ip))] != seg[ix]
        cross_p = seg[np.asarray(path_u)[ok]] != seg[np.asarray(path_v)[ok]]
        out['paths'] = {'edges_found_in_graph': int(ok.sum()),
                        'share_graph': {names[c]: float(g_cls[c]) for c in range(8) if g_cls[c] > 0},
                        'share_paths': {names[c]: float(p_cls[c]) for c in range(8) if g_cls[c] > 0},
                        'enrichment': {names[c]: float(p_cls[c] / g_cls[c]) for c in range(8) if g_cls[c] > 0},
                        'survivor_share_graph': g_surv, 'survivor_share_paths': p_surv,
                        'cross_share_graph': float(cross_g.mean()), 'cross_share_paths': float(cross_p.mean()) if len(cross_p) else 0.0,
                        'born_share_paths': {str(int(r)): float(c / max(len(slot), 1))
                                             for r, c in enumerate(np.bincount(bn[slot])) if c}}
    return out


# ----------------------------------------------------------------------------------------------- interventions
def exact_knn(X, queries_ids, base_ids, K, threads):
    import faiss
    faiss.omp_set_num_threads(threads)
    index = faiss.IndexFlatL2(X.shape[1])
    index.add(np.ascontiguousarray(X[base_ids], dtype=np.float32))
    D, I = index.search(np.ascontiguousarray(X[queries_ids], dtype=np.float32), K)
    return base_ids[np.maximum(I, 0)].astype(np.int32), D.astype(np.float32)


def intervention_a(g, X, seg, K, threads, log):
    """replace every cross-leaf edge: keep intra-leaf slots, refill from exact K-NN outside the vertex's leaf"""
    ip, ix = g.to_csr()
    n = len(ip) - 1
    rows = np.repeat(np.arange(n), np.diff(ip))
    keep = (seg[rows] == seg[ix]).astype(np.uint8)
    present = np.asarray(g.present()).astype(bool)
    g2 = g.copy()
    dcs = 0
    t0 = time.time()
    for s in np.unique(seg[present]):
        mine = np.where(present & (seg == s))[0]
        other = np.where(present & (seg != s))[0]
        cand, cd = exact_knn(X, mine, other, K, threads)
        log(f'    a: leaf {s}: {len(mine)} vertices, exact {K}-NN over {len(other)} others ({time.time()-t0:.0f}s)')
        # the keep mask must be aligned with g2's current CSR (earlier leaves changed degrees): recompute it; rows outside
        # `mine` are not touched by this pass, so their (already rewritten) cross edges stay
        ip2, ix2 = g2.to_csr()
        rows2 = np.repeat(np.arange(n), np.diff(ip2))
        keep2 = (seg[rows2] == seg[ix2]).astype(np.uint8)
        dcs += int(mb.refill_lists(g2, mine, keep2, cand, cd, None, True, PV_INTERVENTION, threads))
    ip3, ix3 = g2.to_csr()
    return g2, {'K': K, 'dcs': dcs, 'wall_s': time.time() - t0, 'edges_before': int(len(ix)), 'edges_after': int(len(ix3)),
                'cross_edges_before': int((keep == 0).sum()),
                'cross_edges_after': int((seg[np.repeat(np.arange(n), np.diff(ip3))] != seg[ix3]).sum())}


def intervention_b(g, X, cls, K, threads, log):
    names = list(mb.PROV_CLASSES)
    c = names.index(cls)
    ip, ix = g.to_csr()
    pv, _ = g.provenance_csr()
    keep = ((pv & 7) != c).astype(np.uint8)
    present = np.where(np.asarray(g.present()).astype(bool))[0]
    t0 = time.time()
    cand, cd = exact_knn(X, present, present, K + 1, threads)
    g2 = g.copy()
    dcs = int(mb.refill_lists(g2, present, keep, cand, cd, None, True, PV_INTERVENTION, threads))
    return g2, {'class': cls, 'K': K, 'replaced_slots': int((keep == 0).sum()), 'dcs': dcs, 'wall_s': time.time() - t0,
                'edges_after': int(g2.n_edges())}


def intervention_c(g, fresh, seed, threads):
    ip, ix = g.to_csr()
    present = np.where(np.asarray(g.present()).astype(bool))[0]
    deg = np.asarray(g.degrees())[present]
    tdeg = np.asarray(fresh.degrees())[present].astype(np.int32)
    rng = np.random.default_rng(seed)
    K = int(max(1, (tdeg - deg).max())) + 8
    cand = present[rng.integers(0, len(present), (len(present), K))].astype(np.int32)
    g2 = g.copy()
    mb.refill_lists(g2, present, np.ones(len(ix), np.uint8), cand, None, tdeg, False, PV_RANDOM, threads)
    return g2, {'target': 'fresh per-vertex out-degree', 'deficit_vertices': int((deg < tdeg).sum()),
                'edges_before': int(len(ix)), 'edges_after': int(g2.n_edges())}


def intervention_d(g, nodes, medoid, ef_c):
    g2 = g.copy()
    g2.entries = np.array([medoid], dtype=np.int64)
    if hasattr(g2, 'insert_class'):
        g2.insert_class = 1   # merge-time edges
    t0 = time.time()
    mb.stitch_by_search(g2, nodes, g2, ef_c, True)
    return g2, {'n': int(len(nodes)), 'wall_s': time.time() - t0, 'edges_after': int(g2.n_edges())}


# ----------------------------------------------------------------------------------------------- main
def main(argv=None):
    a = parse_args(argv)
    machine = a.machine or machine_name()
    res = {'args': vars(a), 'machine': machine, 'harness_version': harness_version(), 'platform': platform.platform(),
           'module': os.path.dirname(mb.__file__), 'started': time.strftime('%Y-%m-%d %H:%M:%S'),
           'perf_available': list(mb.perf_available()) if hasattr(mb, 'perf_available') else [False, 'old .so']}

    def log(msg):
        print(msg, flush=True)

    def dump():
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))

    if a.classify:
        ins = [read_l0csr(p)[:2] for p in a.classify.split(',')]
        o = read_l0csr(a.out_csr)
        res['snapshot_classification'], _ = classify_snapshot(ins, o[:2])
        log(json.dumps(res['snapshot_classification']))
        dump()
        return 0

    mb.set_num_threads(a.threads)
    efs = tuple(int(x) for x in a.efs.split(','))
    X, Q, gt, _ = datasets.load(a.src, a.n, a.nq, data_root=a.data_root)
    Q = np.ascontiguousarray(Q[:a.nq], dtype=np.float32)
    gt = gt[:len(Q)]
    sp = mb.Space(X)
    t0 = time.time()
    g, meta = load_graph(sp, a.graph)
    fr, _ = load_graph(sp, a.fresh)
    seg, rnd, medoid = meta['node_segment'], meta['node_round'], int(meta['medoid'])
    ent = np.array([medoid], dtype=np.int64)
    present = np.asarray(g.present()).astype(bool)
    if present.sum() != len(X):
        raise SystemExit('diag assumes the live set is the whole prefix (sequential schedule, final round)')
    log(f'loaded {a.src} n={len(X)} nq={len(Q)}; graphs {g.n_edges():,} / fresh {fr.n_edges():,} edges in {time.time()-t0:.0f}s; '
        f'perf={res["perf_available"]}')
    ev_f = curve_of(fr, Q, gt, efs, ent)
    ev_g = curve_of(g, Q, gt, efs, ent)
    H0 = h_of(ev_g, ev_f)
    res['fresh'] = {**ev_f, 'edges': int(fr.n_edges())}
    res['merged'] = {**ev_g, 'edges': int(g.n_edges()), 'H': H0}
    log(f'fresh dcs@{T}: {[round(ev_f["cost"][str(t)]) for t in T]}; merged H: {H0}')
    dump()

    # ---- counters at matched recall and at a common ef
    tt = str(a.target)
    ef_f, ef_g = ef_at(ev_f['curve'], a.target), ef_at(ev_g['curve'], a.target)
    res['counters'] = {'target': a.target,
                       'fresh_matched': perf_batch(fr, Q, ef_f, ent, a.perf_reps),
                       'merged_matched': perf_batch(g, Q, ef_g, ent, a.perf_reps),
                       'fresh_common': perf_batch(fr, Q, a.common_ef, ent, a.perf_reps),
                       'merged_common': perf_batch(g, Q, a.common_ef, ent, a.perf_reps)}
    for k, v in res['counters'].items():
        if isinstance(v, dict):
            log(f'  counters {k}: ef={v["ef"]} dcs/q={v["per_query"]["dcs"]:.0f} ns/dcs={v["median"]["ns_per_dcs"]:.1f} '
                f'per_dcs={ {kk: round(vv, 3) for kk, vv in v["per_dcs"].items()} }')
    dump()

    # ---- anatomy + paths (fresh 10-NN radius from the fresh graph at its matched ef)
    rng = np.random.default_rng(a.seed)
    qsel = np.sort(rng.choice(len(Q), max(1, int(round(a.anatomy_frac * len(Q)))), replace=False))
    _, fd, _, _ = fr.search_batch(Q, ef_f, 10, ent, 1)
    radii = fd[:, 9].astype(np.float32)
    prov = None
    if hasattr(g, 'has_provenance') and g.has_provenance():
        ip, ix = g.to_csr()
        pv, bn = g.provenance_csr()
        prov = (ip, ix, pv, bn)
    res['anatomy'] = {'nq_sampled': int(len(qsel)), 'radius': 'fresh graph 10th result at its matched ef (squared L2)',
                      'fresh': anatomy(fr, Q, gt, ef_f, ent, radii, qsel, seg, rnd),
                      'merged': anatomy(g, Q, gt, ef_g, ent, radii, qsel, seg, rnd, prov),
                      'merged_at_fresh_ef': anatomy(g, Q, gt, ef_f, ent, radii, qsel, seg, rnd, prov)}
    for k in ('fresh', 'merged', 'merged_at_fresh_ef'):
        x = res['anatomy'][k]['all']
        log(f'  anatomy {k}: ef={res["anatomy"][k]["ef"]} hops={x["hops"]:.0f} dcs={x["dcs"]:.0f} nav_dcs={x["nav_dcs"]:.0f} '
            f'local_dcs={x["local_dcs"]:.0f} reached={x["nav_reached_frac"]:.2f} kernel/queue/visit/other='
            f'{x["kernel_frac"]:.2f}/{x["queue_frac"]:.2f}/{x["visit_frac"]:.2f}/{x["other_frac"]:.2f}')
    if 'paths' in res['anatomy']['merged']:
        log(f'  paths enrichment: {res["anatomy"]["merged"]["paths"]["enrichment"]}')
    dump()

    # ---- interventions
    res['interventions'] = {}
    for spec in [s for s in a.interventions.split(',') if s]:
        t1 = time.time()
        mb.set_change_epoch(250)
        if spec == 'a':
            outs = [('a', *intervention_a(g, X, seg, a.K, a.threads, log))]
        elif spec.startswith('b:'):
            outs = [(spec, *intervention_b(g, X, spec[2:], a.K, a.threads, log))]
        elif spec == 'c':
            outs = [('c', *intervention_c(g, fr, a.seed, a.threads))]
        elif spec == 'd':
            last = np.where(rnd == rnd.max())[0]
            oldest = rng.choice(np.where(rnd == rnd.min())[0], len(last), replace=False)
            outs = [('d_last', *intervention_d(g, last, medoid, a.ef_c)), ('d_oldest', *intervention_d(g, oldest, medoid, a.ef_c))]
        else:
            raise SystemExit(f'unknown intervention {spec}')
        for name, g2, info in outs:
            ev = curve_of(g2, Q, gt, efs, ent)
            H = h_of(ev, ev_f)
            rec = {t: ((H0[t] - H[t]) / (H0[t] - 1.0)) if H0[t] - 1.0 > 1e-9 else float('nan') for t in H}
            res['interventions'][name] = {**info, **ev, 'H': H, 'recovery': rec, 'total_wall_s': time.time() - t1}
            log(f'  intervention {name}: H={ {t: round(v, 3) for t, v in H.items()} } recovery={ {t: round(v, 3) for t, v in rec.items()} } '
                f'({time.time()-t1:.0f}s) {info}')
            del g2
            dump()
    res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    dump()
    log(f'-> {a.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
