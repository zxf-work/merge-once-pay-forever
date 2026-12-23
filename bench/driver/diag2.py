"""Diagnosis family D, full set of runs. Extends bench/driver/diag.py (whose
helpers it reuses unchanged) from one round-5 graph to whole histories, all provenance classes and the published merges.

Modes
  flat        our operators (closure, insert) from `lifecycle.py --provenance --save_graph DIR --save_rounds all`:
              <op>_r<r>.npz for every round r and fresh_flat_r<r>.npz at the intervention rounds.
              per round      composition by provenance class (class x survivor bit, cross/intra), per-class edge quality vs
                             exact kNN-10 on a vertex sample (precision = share of the class's edges that are true 10-NN,
                             contribution to the vertex's edge recall), survival of round r-1's edges into round r by class
                             (all edges and true-10-NN edges separately: does a merge prune good older edges?)
              --iv_rounds    H vs the fresh flat graph, search anatomy + successful-path class shares, interventions
                             a (cross-leaf edges -> exact nearest cross-leaf candidates, alpha-RNG), b:<class> (one
                             provenance class -> exact kNN, alpha-RNG), c (random backfill), d (re-search last vs oldest leaf);
                             E6 non-oracle controls arb / a=rb / a=rb_np = a / a= with the rebuild graph's own
                             cross-segment edges as candidates instead of exact kNN (RB_SPECS; not in the default list)
              final round    hardware counters at matched recall and at a common ef, with a counters-off control
  ext         HNSW-Merger / Lucene-style port from `lifecycle_ext.py --keep_exports` (run_dir): every round's layer 0
              (.l0csr) is classified against its inputs (accumulated index = previous round's output, leaf r exported with
              hm_export) and the classes are chained through the rounds: origin build (kept leaf-build edge), cross (new
              cross-segment edge created at merge k), intra (new same-side edge created at merge k), with the creation
              round. Same per-round outputs; interventions a, b:<origin>, c, d are applied to the exported layer 0
              (rewritten in the stock hnswlib file, hierarchy untouched) and evaluated through the hierarchy, against an
              hnswlib rebuild (seed 100, same M/ef_c) over the same live set. Anatomy/paths use layer 0 from the medoid.
  parclosure  measured estimate of a parallel closure: speedup of the seed searches (search_batch) and of the per-vertex
              alpha-RNG prune (refill_lists) at 1/8/64 threads on the round-R inputs, applied to the serial phase table of
              the instrumented lifecycle JSON.
Recovery of an intervention = (H0 - H) / (H0 - 1) at each target recall; H = dcs@target / fresh dcs@target.
Exact kNN (faiss IndexFlatL2, K+1 incl. self) is cached per live set in --knn_cache; --knn_approx_ef > 0 replaces it by a
search of the fresh flat graph (10M), whose recall vs exact is measured on the vertex sample and recorded.
"""
import argparse
import json
import os
import platform
import struct
import subprocess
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
from bench.driver import datasets, histories, metrics  # noqa: E402
from bench.driver import diag as D1  # noqa: E402
from bench.driver.version import harness_version, machine_name  # noqa: E402

T = metrics.TARGETS


def _ri(x):  # log helper: NaN (target above the recall ceiling, e.g. GIST at 0.99) -> None
    return None if x != x else round(x)


PV_INTERVENTION, PV_RANDOM = 4, 5
BIGF = np.float32(3.0e38)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['flat', 'ext', 'parclosure'])
    ap.add_argument('--src', default='sift1m')
    ap.add_argument('--n', type=int, default=1000000)
    ap.add_argument('--nq', type=int, default=1000)
    ap.add_argument('--data_root', default='data')
    ap.add_argument('--dtype', default='float32')
    ap.add_argument('--order', default='random')
    ap.add_argument('--R', type=int, default=5)
    ap.add_argument('--op', default='closure')
    ap.add_argument('--graph_dir', help='flat/parclosure: lifecycle --save_graph directory')
    ap.add_argument('--run_dir', help='ext: lifecycle_ext --run_dir')
    ap.add_argument('--hm_export', default=os.path.join(os.environ.get('MVI_EXT_BUILD') or os.path.join(ROOT, 'third_party', 'build'),
                                                        'hm', 'hm_export'))
    ap.add_argument('--M', type=int, default=16)
    ap.add_argument('--efc', type=int, default=100)
    ap.add_argument('--rounds', default='all', help="rounds for composition/quality/survival ('all' = 1..R)")
    ap.add_argument('--iv_rounds', default='1,3,5')
    ap.add_argument('--interventions', default='a,a=,topup,b:all,c,d')
    ap.add_argument('--a_mode', default='fromknn', choices=['fromknn', 'exact'],
                    help='a: cross-leaf candidates = cross-leaf members of the exact top-K over the live set (fromknn), '
                         'or a separate exact K-NN outside each leaf (exact, diag.py; needed for clustered orders)')
    ap.add_argument('--K', type=int, default=100, help='exact-kNN candidates per vertex (interventions a/b)')
    ap.add_argument('--K_exact_a', type=int, default=64)
    ap.add_argument('--knn_cache', default=None)
    ap.add_argument('--knn_approx_ef', type=int, default=0, help='> 0: candidate kNN from the fresh flat graph (ef) instead of faiss')
    ap.add_argument('--sample', type=int, default=20000, help='vertex sample for edge quality / survival')
    ap.add_argument('--efs', default='10,20,30,50,75,100,150,200,300,400')
    ap.add_argument('--target', type=float, default=0.95)
    ap.add_argument('--common_ef', type=int, default=100)
    ap.add_argument('--perf_reps', type=int, default=3)
    ap.add_argument('--anatomy_frac', type=float, default=0.1)
    ap.add_argument('--counters', default='final', help="'final' | 'none' | comma rounds")
    ap.add_argument('--ef_c', type=int, default=100)
    ap.add_argument('--threads', type=int, default=64)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--tmp', default='/tmp')
    ap.add_argument('--phase_json', default=None, help='parclosure: instrumented lifecycle JSON (closure)')
    ap.add_argument('--insert_json', default=None, help='parclosure: instrumented lifecycle JSON (insert)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--machine', default=None)
    return ap.parse_args(argv)


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ------------------------------------------------------------------------------------------- CSR helpers
def slots_of(ip, nodes):
    """CSR slot indices of the rows `nodes` (concatenated in order) and the row id of each slot"""
    nodes = np.asarray(nodes, np.int64)
    st = ip[nodes]
    dg = (ip[nodes + 1] - st).astype(np.int64)
    if dg.sum() == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    base = np.repeat(st - np.concatenate([[0], np.cumsum(dg)[:-1]]), dg)
    return base + np.arange(dg.sum(), dtype=np.int64), np.repeat(nodes, dg)


def keys_sorted(u, v, n):
    k = np.asarray(u, np.int64) * np.int64(n) + np.asarray(v, np.int64)
    return np.sort(k)


def member(q, ks):
    if len(ks) == 0:
        return np.zeros(len(q), bool)
    pos = np.searchsorted(ks, q)
    return (pos < len(ks)) & (ks[np.minimum(pos, len(ks) - 1)] == q)


def csr_keys(ip, ix, n):
    rows = np.repeat(np.arange(len(ip) - 1, dtype=np.int64), np.diff(ip))
    return rows * np.int64(n) + ix.astype(np.int64)


# ------------------------------------------------------------------------------------------- kNN
def live_tag(src, live):
    import zlib
    return f'{src}_live{len(live)}_{zlib.crc32(np.ascontiguousarray(live, np.int64).tobytes()):08x}'


def strip_self(I, D, own, K):
    mask = I != own[:, None]
    o = np.argsort(~mask, axis=1, kind='stable')[:, :K]
    return np.take_along_axis(I, o, 1), np.take_along_axis(D, o, 1)


def knn_full(X, live, K, threads, cache, tag, approx=None, approx_ef=0, entries=None):
    """exact (faiss) K-NN of every live vertex over the live set, self removed; aligned with `live`; cached"""
    path = os.path.join(cache, f'{tag}_K{K}{"_approx" + str(approx_ef) if approx is not None else ""}.npz') if cache else None
    if path and os.path.exists(path):
        z = np.load(path)
        if len(z['I']) == len(live):
            log(f'  knn {tag}: cached {path}')
            return z['I'], z['D']
    t0 = time.time()
    m = len(live)
    I = np.empty((m, K), np.int32)
    Dd = np.empty((m, K), np.float32)
    ch = 65536
    if approx is None:
        import faiss
        faiss.omp_set_num_threads(threads)
        index = faiss.IndexFlatL2(X.shape[1])
        for s in range(0, m, 1 << 20):
            index.add(np.ascontiguousarray(X[live[s:s + (1 << 20)]], dtype=np.float32))
        for s in range(0, m, ch):
            q = np.ascontiguousarray(X[live[s:s + ch]], dtype=np.float32)
            d, i = index.search(q, K + 1)
            gi = live[np.maximum(i, 0)].astype(np.int32)
            gi[i < 0] = -1
            I[s:s + ch], Dd[s:s + ch] = strip_self(gi, d.astype(np.float32), live[s:s + ch].astype(np.int32), K)
            if (s // ch) % 4 == 0:
                log(f'    knn {tag}: {s + len(q)}/{m} ({time.time() - t0:.0f}s)')
        del index
    else:
        for s in range(0, m, ch):
            q = np.ascontiguousarray(X[live[s:s + ch]], dtype=np.float32)
            ids, d, _, _ = approx.search_batch(q, max(approx_ef, K + 1), K + 1, entries, threads)
            I[s:s + ch], Dd[s:s + ch] = strip_self(ids.astype(np.int32), d.astype(np.float32), live[s:s + ch].astype(np.int32), K)
            if (s // ch) % 16 == 0:
                log(f'    approx knn {tag}: {s + len(q)}/{m} ({time.time() - t0:.0f}s)')
    log(f'  knn {tag}: {m} x K={K} in {time.time() - t0:.0f}s')
    if path:
        os.makedirs(cache, exist_ok=True)
        np.savez(path, I=I, D=Dd)
    return I, Dd


def knn10_sample(X, live, S, threads):
    """exact 10-NN of the sample S over the live set (self removed)"""
    import faiss
    faiss.omp_set_num_threads(threads)
    I, D = datasets.knn_blocked(X, np.ascontiguousarray(X[S], dtype=np.float32), 11, ids=live)
    I, _ = strip_self(I.astype(np.int64), D, np.asarray(S, np.int64), 10)
    return I


# ------------------------------------------------------------------------------------------- labels
def flat_labels(pv):
    """per-slot label code: class (low 3 bits) + 8 * survivor bit"""
    return (pv & 7).astype(np.int16) + 8 * ((pv & 8) > 0).astype(np.int16)


def flat_names():
    base = list(mb.PROV_CLASSES)
    return {c + 8 * s: base[c] + ('+surv' if s else '') for c in range(8) for s in (0, 1)}


EXT_NAMES = {0: 'build', 1: 'merge_cross', 2: 'merge_intra'}


# ------------------------------------------------------------------------------------------- per-round analyses
def composition(ip, ix, lab, names, seg, born=None):
    n = len(ip) - 1
    rows = np.repeat(np.arange(n), np.diff(ip))
    cross = seg[rows] != seg[ix]
    tot = len(ix)
    out = {'edges': int(tot), 'cross_share': float(cross.mean()) if tot else 0.0, 'by_label': {}}
    for c in np.unique(lab):
        m = lab == c
        out['by_label'][names[int(c)]] = {'share': float(m.mean()), 'edges': int(m.sum()), 'cross_share': float(cross[m].mean())}
    if born is not None:
        out['by_born'] = {str(int(r)): float(c / tot) for r, c in enumerate(np.bincount(born.astype(np.int64))) if c}
    return out


def quality(ip, ix, lab, names, seg, S, knn10, n):
    """edge quality on the vertex sample: per label, share of the sample's edges, precision (in the vertex's exact
    10-NN), contribution to edge recall (true-10-NN edges of that label / 10 per vertex), cross share"""
    sl, u = slots_of(ip, S)
    v = ix[sl].astype(np.int64)
    lb = lab[sl]
    kk = keys_sorted(np.repeat(np.asarray(S, np.int64), knn10.shape[1]), knn10.ravel(), n)
    good = member(u * n + v, kk)
    cross = seg[u] != seg[v]
    ns = len(S)
    out = {'sample': int(ns), 'avg_degree': float(len(v) / ns), 'edge_recall10': float(good.sum() / (10 * ns)),
           'precision': float(good.mean()) if len(v) else 0.0, 'by_label': {}, 'by_side': {}}
    for c in np.unique(lb):
        m = lb == c
        out['by_label'][names[int(c)]] = {'share': float(m.mean()), 'per_vertex': float(m.sum() / ns),
                                          'precision': float(good[m].mean()), 'recall_contrib': float(good[m].sum() / (10 * ns)),
                                          'cross_share': float(cross[m].mean())}
    for nm, m in (('cross', cross), ('intra', ~cross)):
        out['by_side'][nm] = {'share': float(m.mean()), 'precision': float(good[m].mean()) if m.any() else 0.0,
                              'recall_contrib': float(good[m].sum() / (10 * ns))}
    # where are the true 10-NN edges that are missing: cross or intra
    tu = np.repeat(np.asarray(S, np.int64), knn10.shape[1])
    tv = knn10.ravel().astype(np.int64)
    have = member(tu * n + tv, np.sort(u * n + v))
    tcross = seg[tu] != seg[tv]
    out['true10_cross_share'] = float(tcross.mean())
    out['true10_found_cross'] = float(have[tcross].mean()) if tcross.any() else None
    out['true10_found_intra'] = float(have[~tcross].mean()) if (~tcross).any() else None
    return out


def survival(prev, cur, names, S, knn10_cur, n):
    """edges of round r-1 (prev) on the sample rows: kept in round r (cur)? by label; true-10-NN (w.r.t. round r's live
    set) edges separately = 'good older edges'"""
    ip0, ix0, lab0 = prev
    ip1, ix1, lab1 = cur
    S = np.asarray(S, np.int64)
    nz = ip0[S + 1] > ip0[S]
    S, knn10_cur = S[nz], np.asarray(knn10_cur)[nz]
    sl0, u0 = slots_of(ip0, S)
    v0 = ix0[sl0].astype(np.int64)
    l0 = lab0[sl0]
    sl1, u1 = slots_of(ip1, S)
    v1 = ix1[sl1].astype(np.int64)
    l1 = lab1[sl1]
    k1 = np.sort(u1 * n + v1)
    kept = member(u0 * n + v0, k1)
    kn = knn10_cur
    kk = keys_sorted(np.repeat(S, kn.shape[1]), kn.ravel(), n)
    good0 = member(u0 * n + v0, kk)
    good1 = member(u1 * n + v1, kk)
    new1 = ~member(u1 * n + v1, np.sort(u0 * n + v0))
    out = {'sample_rows': int(len(S)), 'edges_prev': int(len(v0)), 'kept_frac': float(kept.mean()),
           'good_prev': int(good0.sum()), 'good_kept_frac': float(kept[good0].mean()) if good0.any() else None,
           'other_kept_frac': float(kept[~good0].mean()) if (~good0).any() else None,
           'good_lost_per_vertex': float((good0 & ~kept).sum() / len(S)),
           'good_new_per_vertex': float((good1 & new1).sum() / len(S)),
           'edge_recall_prev_wrt_cur': float(good0.sum() / (10 * len(S))), 'edge_recall_cur': float(good1.sum() / (10 * len(S))),
           'by_label_prev': {}, 'new_by_label': {}}
    for c in np.unique(l0):
        m = l0 == c
        out['by_label_prev'][names[int(c)]] = {'edges': int(m.sum()), 'kept_frac': float(kept[m].mean()),
                                               'good': int((m & good0).sum()),
                                               'good_kept_frac': float(kept[m & good0].mean()) if (m & good0).any() else None,
                                               'other_kept_frac': float(kept[m & ~good0].mean()) if (m & ~good0).any() else None}
    for c in np.unique(l1[new1]):
        m = new1 & (l1 == c)
        out['new_by_label'][names[int(c)]] = {'per_vertex': float(m.sum() / len(S)), 'precision': float(good1[m].mean())}
    return out


def trace_queries(g, Qs, ef, entries, radii, per_query_entries=None):
    """search_trace_batch on Qs; with per_query_entries (one layer-0 entry per query, e.g. from the hnswlib hierarchy
    descent) the queries are traced one by one and the ragged arrays concatenated"""
    if per_query_entries is None:
        return g.search_trace_batch(Qs, ef, 10, entries, radii.astype(np.float32))
    parts = [g.search_trace_batch(Qs[i:i + 1], ef, 10, np.array([per_query_entries[i]], np.int64),
                                  radii[i:i + 1].astype(np.float32)) for i in range(len(Qs))]
    tr = {}
    for k in parts[0]:
        if k == 'vis_off':
            continue
        tr[k] = np.concatenate([np.asarray(p[k]) for p in parts])
    offs = [0]
    for p in parts:
        offs.append(offs[-1] + int(p['vis_off'][-1]))
    tr['vis_off'] = np.asarray(offs, np.int64)
    return tr


def anatomy2(g, Q, gt, ef, entries, radii, qsel, seg, rnd, csr=None, lab=None, names=None, born=None,
             per_query_entries=None, upper_dcs=None):
    """diag.anatomy on one trace with generic slot labels (flat provenance or external origin classes); per_query_entries
    + upper_dcs: hierarchical search = upper-layer greedy descent (its dcs counted as navigation) + layer-0 trace"""
    tr = trace_queries(g, Q[qsel], ef, entries, radii[qsel], per_query_entries)
    nq = len(qsel)
    up = np.zeros(nq) if upper_dcs is None else np.asarray(upper_dcs, float)
    hops, dcs = tr['hops'].astype(float), tr['dcs'].astype(float) + up
    nav_h, nav_d = tr['nav_hops'], tr['nav_dcs'].astype(float) + up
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
                'dcs': float(dcs[m].mean()), 'upper_dcs': float(up[m].mean()),
                'dcs_per_hop': float((dcs - up)[m].sum() / max(hops[m].sum(), 1)),
                'nav_reached_frac': float(reached[m].mean()), 'nav_dcs': float(nav_d_eff[m].mean()),
                'local_dcs': float((dcs - nav_d_eff)[m].mean()),
                'nav_hops': float(np.where(reached, nav_h, hops)[m].mean()),
                'time_ns': float(tot[m].mean()), 'kernel_frac': float(ker[m].sum() / tot[m].sum()),
                'queue_frac': float(que[m].sum() / tot[m].sum()), 'visit_frac': float(vis[m].sum() / tot[m].sum()),
                'other_frac': float(1 - (ker[m].sum() + que[m].sum() + vis[m].sum()) / tot[m].sum()),
                'ns_per_dcs_traced': float(tot[m].sum() / (dcs - up)[m].sum())}
    out = {'ef': ef, 'all': agg(np.ones(nq, bool)), 'straddle': agg(straddle), 'single_leaf': agg(~straddle),
           'straddle_frac': float(straddle.mean()),
           'by_nn_round': {str(int(r)): agg(nn_round == r) for r in np.unique(nn_round)}}
    if csr is None:
        return out
    voff, vids, vpar = tr['vis_off'], tr['vis_ids'], tr['vis_parent']
    pu, pv_ = [], []
    for i in range(nq):
        a, b = voff[i], voff[i + 1]
        par = dict(zip(vids[a:b].tolist(), vpar[a:b].tolist()))
        seen = set()
        for x in set(found[i].tolist()) & set(gtq[i].tolist()):
            while x in par and par[x] >= 0 and x not in seen:
                seen.add(x)
                pu.append(par[x])
                pv_.append(x)
                x = par[x]
    out['path_edges'] = len(pu)
    if not pu:
        return out
    ip, ix = csr
    n = len(ip) - 1
    keys = csr_keys(ip, ix, n)
    order = np.argsort(keys, kind='stable')
    ks = keys[order]
    q = np.asarray(pu, np.int64) * n + np.asarray(pv_, np.int64)
    pos = np.searchsorted(ks, q)
    ok = (pos < len(ks)) & (ks[np.minimum(pos, len(ks) - 1)] == q)
    slot = order[np.minimum(pos, len(ks) - 1)][ok]
    codes = sorted(int(c) for c in np.unique(lab))
    g_sh = {names[c]: float((lab == c).mean()) for c in codes}
    p_sh = {names[c]: float((lab[slot] == c).mean()) if len(slot) else 0.0 for c in codes}
    rows = np.repeat(np.arange(n), np.diff(ip))
    cross_g = seg[rows] != seg[ix]
    pu_ok, pv_ok = np.asarray(pu)[ok], np.asarray(pv_)[ok]
    out['paths'] = {'edges_found_in_graph': int(ok.sum()), 'path_edges': len(pu), 'share_graph': g_sh, 'share_paths': p_sh,
                    'enrichment': {k: (p_sh[k] / g_sh[k] if g_sh[k] else None) for k in g_sh},
                    'cross_share_graph': float(cross_g.mean()),
                    'cross_share_paths': float((seg[pu_ok] != seg[pv_ok]).mean()) if len(pu_ok) else 0.0}
    if born is not None and len(slot):
        out['paths']['born_share_paths'] = {str(int(r)): float(c / len(slot)) for r, c in enumerate(np.bincount(born[slot].astype(np.int64))) if c}
        out['paths']['born_share_graph'] = {str(int(r)): float(c / len(born)) for r, c in enumerate(np.bincount(born.astype(np.int64))) if c}
    return out


def hnsw_upper(path):
    """upper layers of a stock hnswlib file: entry label, max level, {label: [neighbour labels per level 1..L]}"""
    raw = np.fromfile(path, dtype=np.uint8)
    h, off = hnsw_header(raw)
    cnt, sz, mM = h['cur_count'], h['size_per_el'], h['maxM']
    L0 = raw[off:off + cnt * sz].reshape(cnt, sz)
    lab = np.ascontiguousarray(L0[:, h['label_offset']:h['label_offset'] + 8]).view(np.uint64).ravel().astype(np.int64)
    p = off + cnt * sz
    spl = 4 * (mM + 1)
    up = {}
    for i in range(cnt):
        s_ = int(np.frombuffer(raw[p:p + 4].tobytes(), np.uint32)[0])
        p += 4
        if s_:
            arr = np.frombuffer(raw[p:p + s_].tobytes(), np.uint32).reshape(s_ // spl, mM + 1)
            up[int(lab[i])] = [lab[arr[l, 1:1 + (arr[l, 0] & 0xFFFF)].astype(np.int64)] for l in range(len(arr))]
            p += s_
    return {'entry': int(lab[h['ep']]), 'maxlevel': int(h['maxlevel']), 'up': up}


def hnsw_descend(X, q, U):
    """hnswlib's greedy descent through levels maxlevel..1 (searchKnn before the layer-0 beam); returns the layer-0 entry
    label and the distance computations spent"""
    cur = U['entry']
    d = float(((np.asarray(X[cur], np.float32) - q) ** 2).sum())
    dcs = 1
    for lev in range(U['maxlevel'], 0, -1):
        changed = True
        while changed:
            changed = False
            lists = U['up'].get(cur)
            if not lists or len(lists) < lev:
                break
            nb = lists[lev - 1]
            if len(nb) == 0:
                break
            dd = ((np.asarray(X[nb], np.float32) - q) ** 2).sum(1)
            dcs += len(nb)
            j = int(np.argmin(dd))
            if dd[j] < d:
                d, cur, changed = float(dd[j]), int(nb[j]), True
    return cur, dcs


def counters_with_control(g, Q, ef, entries, reps):
    """diag.perf_batch plus the same batch with the counters off (overhead = ns/dcs on vs off)"""
    r = D1.perf_batch(g, Q, ef, entries, reps)
    offs = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _, _, dcs, ns = g.search_batch(Q, ef, 10, entries, 1)
        offs.append({'ns_per_dcs': float(ns.sum()) / float(dcs.sum()), 'wall_s': time.perf_counter() - t0})
    r['counters_off'] = {'ns_per_dcs': float(np.median([o['ns_per_dcs'] for o in offs])),
                         'wall_s': float(np.median([o['wall_s'] for o in offs]))}
    r['overhead_ns_per_dcs'] = r['median']['ns_per_dcs'] / r['counters_off']['ns_per_dcs']
    return r


# ------------------------------------------------------------------------------------------- interventions (FlatGraph)
def cross_candidates(I, D, live, seg):
    cross = seg[np.maximum(I, 0)] != seg[live][:, None]
    cross &= I >= 0
    o = np.argsort(~cross, axis=1, kind='stable')
    Ic = np.take_along_axis(I, o, 1).copy()
    Dc = np.take_along_axis(D, o, 1).copy()
    cs = np.take_along_axis(cross, o, 1)
    Ic[~cs] = -1
    Dc[~cs] = BIGF
    return Ic, Dc, {'cross_cands_mean': float(cross.sum(1).mean()), 'rows_without_cross_cands': int((cross.sum(1) == 0).sum()),
                    'cross_cands_p10': float(np.percentile(cross.sum(1), 10))}


def iv_a_fromknn(g, live, seg, I, D, threads, preserve=False):
    """preserve=False: D.1's (a) (lists refilled up to R); preserve=True: degree-preserving (each vertex keeps its
    out-degree: removed cross slots are replaced one for one, as far as the alpha-RNG rule admits candidates)"""
    ip, ix = g.to_csr()
    n = len(ip) - 1
    rows = np.repeat(np.arange(n), np.diff(ip))
    keep = (seg[rows] == seg[ix]).astype(np.uint8)
    Ic, Dc, info = cross_candidates(I, D, live, seg)
    g2 = g.copy()
    t0 = time.time()
    tdeg = np.asarray(g.degrees())[live].astype(np.int32) if preserve else None
    dcs = int(mb.refill_lists(g2, live, keep, Ic, Dc, tdeg, True, PV_INTERVENTION, threads))
    ip3, ix3 = g2.to_csr()
    info.update({'K': int(I.shape[1]), 'dcs': dcs, 'wall_s': time.time() - t0, 'edges_before': int(len(ix)), 'edges_after': int(len(ix3)),
                 'cross_edges_before': int((keep == 0).sum()),
                 'cross_edges_after': int((seg[np.repeat(np.arange(n), np.diff(ip3))] != seg[ix3]).sum())})
    return g2, info


# E6 (bench/E5_E6.md): non-oracle control for a / a=. The replacement candidates are the REBUILD graph's own cross-segment
# neighbours of the same vertex (the fresh reference: flat build in mode flat, hnswlib seed-100 rebuild layer 0 in mode
# ext), not the exact kNN; everything else is as in a / a=.  spec -> (preserve degree, alpha-RNG prune)
RB_SPECS = {'arb': (False, True),       # as a: refill up to R
            'a=rb': (True, True),       # as a=: degree-preserving, alpha-RNG over the kept + new slots
            'a=rb_np': (True, False)}   # degree-preserving, rebuild cross edges appended nearest first, no prune


def rebuild_cross_candidates(fip, fix, X, live, seg, block=1 << 16):
    """(m, K) candidate ids / squared-L2 distances (ascending; -1 / BIGF padding) = the rebuild graph's cross-segment
    out-neighbours (CSR fip, fix over global ids) of every live vertex"""
    t0 = time.time()
    fip = np.asarray(fip, np.int64)
    deg = (fip[live + 1] - fip[live]).astype(np.int64)
    m = len(live)
    rows = np.repeat(np.arange(m), deg)
    slots = np.repeat(fip[live], deg) + (np.arange(int(deg.sum())) - np.repeat(np.cumsum(deg) - deg, deg))
    nb = np.asarray(fix, np.int64)[slots]
    cross = seg[nb] != seg[live[rows]]
    rows, nb = rows[cross], nb[cross]
    cnt = np.bincount(rows, minlength=m)
    K = int(max(1, cnt.max()))
    d = np.empty(len(nb), np.float32)
    for s0 in range(0, len(nb), block):
        a_ = np.asarray(X[live[rows[s0:s0 + block]]], np.float32)
        b_ = np.asarray(X[nb[s0:s0 + block]], np.float32)
        d[s0:s0 + block] = ((a_ - b_) ** 2).sum(1)
    within = np.arange(len(nb)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    Ic = np.full((m, K), -1, np.int32)
    Dc = np.full((m, K), BIGF, np.float32)
    Ic[rows, within] = nb
    Dc[rows, within] = d
    o = np.argsort(Dc, axis=1, kind='stable')
    Ic = np.ascontiguousarray(np.take_along_axis(Ic, o, 1))
    Dc = np.ascontiguousarray(np.take_along_axis(Dc, o, 1))
    info = {'source': 'rebuild graph cross-segment out-neighbours', 'rb_cross_cands_mean': float(cnt.mean()),
            'rb_rows_without_cross_cands': int((cnt == 0).sum()), 'rb_cross_cands_p10': float(np.percentile(cnt, 10)),
            'rb_K': K, 'rb_cand_wall_s': time.time() - t0}
    log(f'  rebuild cross candidates: mean {cnt.mean():.2f} per vertex, {int((cnt == 0).sum())} without ({time.time() - t0:.0f}s)')
    return Ic, Dc, info


def iv_a_rebuild(g, live, seg, cand, threads, preserve, prune):
    """a / a= with the rebuild graph's cross-segment edges as the only candidates (E6). preserve: each vertex's target is
    its merged out-degree (removed cross slots replaced one for one, as far as the candidates and the rule admit)"""
    Ic, Dc, cinfo = cand
    ip, ix = g.to_csr()
    n = len(ip) - 1
    rows = np.repeat(np.arange(n), np.diff(ip))
    keep = (seg[rows] == seg[ix]).astype(np.uint8)
    g2 = g.copy()
    t0 = time.time()
    deg_m = np.asarray(g.degrees())[live].astype(np.int32)
    tdeg = deg_m if preserve else None
    dcs = int(mb.refill_lists(g2, live, keep, Ic, Dc, tdeg, prune, PV_INTERVENTION, threads))
    ip3, ix3 = g2.to_csr()
    deg_a = np.diff(ip3)[live]
    info = dict(cinfo)
    info.update({'preserve_degree': bool(preserve), 'prune': bool(prune), 'dcs': dcs, 'wall_s': time.time() - t0,
                 'edges_before': int(len(ix)), 'edges_after': int(len(ix3)), 'cross_edges_before': int((keep == 0).sum()),
                 'cross_edges_after': int((seg[np.repeat(np.arange(n), np.diff(ip3))] != seg[ix3]).sum()),
                 'vertices_below_merged_degree': int((deg_a < deg_m).sum())})
    return g2, info


def iv_b(g, live, lab_cur, match, I, D, threads, desc, preserve=True):
    """replace the slots selected by match(labels) from the exact kNN (alpha-RNG); preserve=True keeps every vertex's
    out-degree (one-for-one replacement), so the effect is the quality of that class's edges, not extra edges; the
    'topup' control (match = nothing, preserve=False) measures what filling lists up to R does on its own"""
    keep = (~match(lab_cur)).astype(np.uint8)
    g2 = g.copy()
    t0 = time.time()
    tdeg = np.asarray(g.degrees())[live].astype(np.int32) if preserve else None
    dcs = int(mb.refill_lists(g2, live, keep, I, D, tdeg, True, PV_INTERVENTION, threads))
    return g2, {'class': desc, 'replaced_slots': int((keep == 0).sum()), 'replaced_share': float((keep == 0).mean()),
                'dcs': dcs, 'wall_s': time.time() - t0, 'edges_after': int(g2.n_edges())}


def iv_c(g, live, tdeg, seed, threads):
    ip, ix = g.to_csr()
    deg = np.asarray(g.degrees())[live]
    rng = np.random.default_rng(seed)
    K = int(max(1, (tdeg - deg).max())) + 8
    cand = live[rng.integers(0, len(live), (len(live), K))].astype(np.int32)
    g2 = g.copy()
    mb.refill_lists(g2, live, np.ones(len(ix), np.uint8), cand, None, tdeg.astype(np.int32), False, PV_RANDOM, threads)
    return g2, {'target': 'fresh per-vertex out-degree', 'deficit_vertices': int((deg < tdeg).sum()),
                'edges_before': int(len(ix)), 'edges_after': int(g2.n_edges())}


def iv_d(g, nodes, medoid, ef_c):
    g2 = g.copy()
    g2.entries = np.array([medoid], dtype=np.int64)
    if hasattr(g2, 'insert_class'):
        g2.insert_class = 1
    t0 = time.time()
    mb.stitch_by_search(g2, np.asarray(nodes, np.int64), g2, ef_c, True)
    return g2, {'n': int(len(nodes)), 'wall_s': time.time() - t0, 'edges_after': int(g2.n_edges())}


def b_specs(spec, lab_all, names, ext=False):
    """b:all -> one spec per label code present (and, for flat graphs, per base class over both survivor states and
    'surv' = every re-prune survivor); b:<name> -> that label name"""
    out = []
    codes = sorted(int(c) for c in np.unique(lab_all))
    if spec == 'b:all':
        for c in codes:
            out.append((f'b:{names[c]}', (lambda cc: (lambda L: L == cc))(c)))
        if not ext:
            bases = sorted({c & 7 for c in codes})
            for b in bases:
                if (b in codes) and (b + 8 in codes):
                    out.append((f'b:{names[b]}*', (lambda bb: (lambda L: (L & 7) == bb))(b)))
            if any(c >= 8 for c in codes):
                out.append(('b:surv', lambda L: L >= 8))
    else:
        nm = spec[2:]
        inv = {v: k for k, v in names.items()}
        if nm == 'surv':
            out.append(('b:surv', lambda L: L >= 8))
        elif nm.endswith('*'):
            bb = inv[nm[:-1]] & 7
            out.append((spec, lambda L: (L & 7) == bb))
        else:
            cc = inv[nm]
            out.append((spec, lambda L: L == cc))
    return out


# ------------------------------------------------------------------------------------------- hnswlib file rewrite
HFMT = '<QQQQQQiIQQQdQ'


def hnsw_header(raw):
    h = struct.unpack_from(HFMT, raw, 0)
    keys = ('offsetLevel0', 'max_elements', 'cur_count', 'size_per_el', 'label_offset', 'offsetData', 'maxlevel', 'ep',
            'maxM', 'maxM0', 'M', 'mult', 'efc')
    return dict(zip(keys, h)), struct.calcsize(HFMT)


def hnsw_write_layer0(src, dst, ip, ix):
    """copy the stock-hnswlib file src to dst with layer 0 replaced by the global-id CSR (ip, ix); lists are capped at maxM0
    (the cap is reported); the hierarchy (upper layers, entry point, vectors, labels) is untouched"""
    raw = np.fromfile(src, dtype=np.uint8)
    h, off = hnsw_header(raw)
    cnt, sz, m0 = h['cur_count'], h['size_per_el'], h['maxM0']
    L0 = raw[off:off + cnt * sz].reshape(cnt, sz)
    lab = np.ascontiguousarray(L0[:, h['label_offset']:h['label_offset'] + 8]).view(np.uint64).ravel().astype(np.int64)
    n = len(ip) - 1
    inv = np.full(n, -1, np.int64)
    inv[lab] = np.arange(cnt)
    deg = (ip[lab + 1] - ip[lab]).astype(np.int64)
    degc = np.minimum(deg, m0)
    lo = h['offsetLevel0']
    links = np.ascontiguousarray(L0[:, lo:lo + 4 * (m0 + 1)]).view(np.uint32).reshape(cnt, m0 + 1).copy()
    rows = np.repeat(np.arange(cnt), degc)
    within = np.arange(degc.sum()) - np.repeat(np.concatenate([[0], np.cumsum(degc)[:-1]]), degc)
    src_slot = np.repeat(ip[lab], degc) + within
    tgt = inv[ix[src_slot].astype(np.int64)]
    if (tgt < 0).any():
        raise RuntimeError('hnsw_write_layer0: neighbour label not in the index')
    links[:, 1:] = 0
    links[rows, 1 + within] = tgt.astype(np.uint32)
    links[:, 0] = (links[:, 0] & np.uint32(0xFFFF0000)) | degc.astype(np.uint32)
    L0[:, lo:lo + 4 * (m0 + 1)] = links.view(np.uint8).reshape(cnt, 4 * (m0 + 1))
    raw.tofile(dst)
    return {'capped_vertices': int((deg > m0).sum()), 'maxM0': int(m0)}


def l0csr_global(path, perm=None, n=None):
    """layer-0 CSR over global ids, padded to n rows (the export has max label + 1 rows)"""
    ip, ix, entry, lv = D1.read_l0csr(path)
    if perm is None:
        ip = ip.astype(np.int64)
        lv = np.asarray(lv, np.int32)
        if n is not None and len(ip) - 1 < n:
            ip = np.concatenate([ip, np.full(n - (len(ip) - 1), ip[-1], np.int64)])
            lv = np.concatenate([lv, np.full(n - len(lv), -1, np.int32)])
        return ip, ix.astype(np.int32), entry, lv
    # rows / labels are X_perm rows -> global ids
    n = len(perm)
    Nr = len(ip) - 1
    deg = np.zeros(n, np.int64)
    deg[perm[:Nr]] = np.diff(ip)
    gip = np.concatenate([[0], np.cumsum(deg)]).astype(np.int64)
    gix = np.empty(int(ip[-1]), np.int32)
    sl, rr = slots_of(ip, np.arange(Nr))
    within = sl - ip[rr]
    gix[gip[perm[rr]] + within] = perm[ix[sl].astype(np.int64)].astype(np.int32)
    glv = np.full(n, -1, np.int32)
    glv[perm[:Nr]] = lv
    return gip, gix, int(perm[entry]), glv


def chain_classify(prev, leaf, out, side, r, n):
    """origin labels of the output layer-0 edges: inherited from the input that holds the edge (prev = (ip, ix, lab,
    born), leaf = (ip, ix)), else new cross (side differs) / new intra, born r"""
    pk = csr_keys(prev[0], prev[1], n)
    po = np.argsort(pk, kind='stable')
    pks = pk[po]
    lk = np.sort(csr_keys(leaf[0], leaf[1], n))
    ok_ = csr_keys(out[0], out[1], n)
    pos = np.searchsorted(pks, ok_)
    inp = (pos < len(pks)) & (pks[np.minimum(pos, len(pks) - 1)] == ok_)
    inl = member(ok_, lk) & ~inp
    rows = np.repeat(np.arange(n), np.diff(out[0]))
    cross = side[rows] != side[out[1]]
    lab = np.where(cross, 1, 2).astype(np.int16)
    born = np.full(len(ok_), r, np.int16)
    src = po[np.minimum(pos, len(pks) - 1)]
    lab[inp] = prev[2][src[inp]]
    born[inp] = prev[3][src[inp]]
    lab[inl] = 0
    born[inl] = 0
    snap = {'kept_from_input': int((inp | inl).sum()), 'kept_from_acc': int(inp.sum()), 'kept_from_leaf': int(inl.sum()),
            'new_cross': int((~inp & ~inl & cross).sum()), 'new_intra': int((~inp & ~inl & ~cross).sum()),
            'edges_out': int(len(ok_)), 'acc_edges_survived_frac': float(member(pks, np.sort(ok_)).mean()),
            'leaf_edges_survived_frac': float(member(lk, np.sort(ok_)).mean())}
    return lab, born, snap


# ------------------------------------------------------------------------------------------- common setup
def setup(a):
    machine = a.machine or machine_name()
    res = {'mode': a.mode, 'args': vars(a), 'machine': machine, 'harness_version': harness_version(), 'platform': platform.platform(),
           'module': os.path.dirname(mb.__file__), 'started': time.strftime('%Y-%m-%d %H:%M:%S'),
           'perf_available': list(mb.perf_available()) if hasattr(mb, 'perf_available') else [False, 'old .so'],
           'targets': [str(t) for t in T], 'primary_target': str(a.target)}
    mb.set_num_threads(a.threads)
    X, Q, gt, _ = datasets.load(a.src, a.n, a.nq, data_root=a.data_root, dtype=a.dtype) if a.src in ('sift1m', 'siftsmall', 'sift') \
        else (lambda t: (t[0], t[1], t[2], None))(datasets.load_dataset(a.src, a.n, a.nq, a.data_root, dtype=a.dtype))
    Q = np.ascontiguousarray(Q[:a.nq], dtype=np.float32)
    gt = gt[:len(Q)]
    sp = mb.Space(X)
    return res, X, Q, gt, sp


def make_dump(a, res):
    def dump():
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    return dump


def rounds_list(spec, R):
    return list(range(1, R + 1)) if spec == 'all' else [int(x) for x in spec.split(',') if x]


def curve(g, Q, gt, efs, entries):
    return D1.curve_of(g, Q, gt, efs, entries)


def recov(H0, H):
    return {t: ((H0[t] - H[t]) / (H0[t] - 1.0)) if H0[t] - 1.0 > 1e-9 else float('nan') for t in H}


def fmt(d):
    return {k: round(v, 3) for k, v in d.items()}


# ------------------------------------------------------------------------------------------- mode flat
def run_flat(a):
    res, X, Q, gt_all, sp = setup(a)
    dump = make_dump(a, res)
    efs = tuple(int(x) for x in a.efs.split(','))
    R = a.R
    names = flat_names()
    rng = np.random.default_rng(a.seed)
    gpath = lambda r: os.path.join(a.graph_dir, f'{a.op}_r{r}.npz')  # noqa: E731
    fpath = lambda r: os.path.join(a.graph_dir, f'fresh_flat_r{r}.npz')  # noqa: E731
    rounds = [r for r in rounds_list(a.rounds, R) if os.path.exists(gpath(r))]
    ivr = [r for r in rounds_list(a.iv_rounds, R) if os.path.exists(gpath(r)) and os.path.exists(fpath(r))]
    cnt_r = {R} if a.counters == 'final' else (set() if a.counters == 'none' else set(rounds_list(a.counters, R)))
    z = np.load(gpath(max(rounds)))
    seg_all = z['node_segment'].astype(np.int64)
    rnd_all = z['node_round'].astype(np.int64)
    n = len(seg_all)
    final_live = np.where(z['present'].astype(bool))[0]
    S_all = np.sort(rng.choice(final_live, min(a.sample, len(final_live)), replace=False))
    res.update({'op': a.op, 'R': R, 'rounds_analysed': rounds, 'iv_rounds': ivr, 'sample': int(len(S_all)), 'per_round': {}})
    prev = None
    for r in rounds:
        t_r = time.time()
        g, meta = D1.load_graph(sp, gpath(r))
        live = np.where(np.asarray(g.present()).astype(bool))[0]
        ip, ix = g.to_csr()
        pv, bn = g.provenance_csr()
        lab = flat_labels(pv)
        medoid = int(meta['medoid'])
        S = S_all[np.isin(S_all, live)]
        row = {'round': r, 'live': int(len(live)), 'edges': int(len(ix)), 'avg_degree': float(len(ix) / len(live)), 'medoid': medoid}
        tag = live_tag(a.src, live)
        full = None
        if r in ivr:
            fr0, _ = D1.load_graph(sp, fpath(r))
            full = knn_full(X, live, a.K, a.threads, a.knn_cache, tag,
                            approx=fr0 if a.knn_approx_ef > 0 else None, approx_ef=a.knn_approx_ef,
                            entries=np.array([medoid], np.int64))
            pos = np.searchsorted(live, S)
            knn10 = full[0][pos, :10].astype(np.int64)
            if a.knn_approx_ef > 0:   # measure the approximation on the sample
                ex = knn10_sample(X, live, S[:min(len(S), 5000)], a.threads)
                ap_ = knn10[:len(ex)]
                row['knn_approx_recall10'] = float(np.mean([len(set(ap_[i]) & set(ex[i])) / 10 for i in range(len(ex))]))
                knn10[:len(ex)] = ex
                log(f'  approx kNN recall@10 on {len(ex)} sampled vertices: {row["knn_approx_recall10"]:.4f}')
            del fr0
        else:
            knn10 = knn10_sample(X, live, S, a.threads)
        row['composition'] = composition(ip, ix, lab, names, seg_all, bn)
        row['quality'] = quality(ip, ix, lab, names, seg_all, S, knn10, n)
        if prev is not None and prev[3] == r - 1:
            row['survival_from_prev'] = survival(prev[:3], (ip, ix, lab), names, S[np.isin(S, prev[4])], knn10[np.isin(S, prev[4])], n)
        q = row['quality']
        log(f'{a.op} r{r}: live={len(live)} deg={row["avg_degree"]:.1f} edge_recall10={q["edge_recall10"]:.3f} '
            f'by_label={ {k: (round(v["share"], 3), round(v["precision"], 3)) for k, v in q["by_label"].items()} }'
            + (f' kept={row["survival_from_prev"]["kept_frac"]:.3f} good_kept={row["survival_from_prev"]["good_kept_frac"]:.3f}'
               if 'survival_from_prev' in row else ''))
        if r in ivr:
            fr, _ = D1.load_graph(sp, fpath(r))
            gt = gt_all if len(live) == n else datasets.knn_blocked(X, Q, 10, ids=live)[0]
            ent = np.array([medoid], dtype=np.int64)
            ev_f = curve(fr, Q, gt, efs, ent)
            ev_g = curve(g, Q, gt, efs, ent)
            H0 = D1.h_of(ev_g, ev_f)
            fip_, fix_ = fr.to_csr()
            flab = flat_labels(fr.provenance_csr()[0]) if (hasattr(fr, 'has_provenance') and fr.has_provenance()) \
                else np.zeros(len(fix_), np.int16)
            fq = quality(fip_, fix_, flab, names, seg_all, S, knn10, n)
            row.update({'fresh': {**ev_f, 'edges': int(fr.n_edges()), 'edge_recall10': fq['edge_recall10'],
                                  'true10_found_cross': fq['true10_found_cross'], 'true10_found_intra': fq['true10_found_intra']},
                        'merged': {**ev_g, 'H': H0}})
            log(f'  r{r}: fresh dcs@{T}={[_ri(ev_f["cost"][str(t)]) for t in T]} H0={fmt(H0)} fresh edge_recall10={fq["edge_recall10"]:.3f}')
            # anatomy + successful paths
            tgt = a.target
            ef_f, ef_g = D1.ef_at(ev_f['curve'], tgt), D1.ef_at(ev_g['curve'], tgt)
            qsel = np.sort(rng.choice(len(Q), max(1, int(round(a.anatomy_frac * len(Q)))), replace=False))
            _, fd, _, _ = fr.search_batch(Q, ef_f, 10, ent, 1)
            radii = fd[:, 9].astype(np.float32)
            row['anatomy'] = {'nq_sampled': int(len(qsel)), 'target': tgt,
                              'fresh': anatomy2(fr, Q, gt, ef_f, ent, radii, qsel, seg_all, rnd_all),
                              'merged': anatomy2(g, Q, gt, ef_g, ent, radii, qsel, seg_all, rnd_all, (ip, ix), lab, names, bn),
                              'merged_at_fresh_ef': anatomy2(g, Q, gt, ef_f, ent, radii, qsel, seg_all, rnd_all)}
            for k in ('fresh', 'merged', 'merged_at_fresh_ef'):
                x = row['anatomy'][k]['all']
                log(f'  anatomy {k}: ef={row["anatomy"][k]["ef"]} dcs={x["dcs"]:.0f} nav={x["nav_dcs"]:.0f} local={x["local_dcs"]:.0f}')
            if 'paths' in row['anatomy']['merged']:
                log(f'  path enrichment: { {k: (round(v, 2) if v else v) for k, v in row["anatomy"]["merged"]["paths"]["enrichment"].items()} }')
            if r in cnt_r:
                row['counters'] = {'target': tgt,
                                   'fresh_matched': counters_with_control(fr, Q, ef_f, ent, a.perf_reps),
                                   'merged_matched': counters_with_control(g, Q, ef_g, ent, a.perf_reps),
                                   'fresh_common': counters_with_control(fr, Q, a.common_ef, ent, a.perf_reps),
                                   'merged_common': counters_with_control(g, Q, a.common_ef, ent, a.perf_reps)}
                for k, v in row['counters'].items():
                    if isinstance(v, dict):
                        log(f'  counters {k}: ef={v["ef"]} dcs/q={v["per_query"]["dcs"]:.0f} ns/dcs={v["median"]["ns_per_dcs"]:.1f} '
                            f'off={v["counters_off"]["ns_per_dcs"]:.1f} per_dcs={ {kk: round(vv, 2) for kk, vv in v["per_dcs"].items()} }')
            res['per_round'][str(r)] = row
            dump()
            # interventions
            row['interventions'] = {}
            I, Dd = full
            tdeg = np.asarray(fr.degrees())[live].astype(np.int32)
            rb_cand = None
            for spec in [s for s in a.interventions.split(',') if s]:
                t1 = time.time()
                mb.set_change_epoch(250)
                if spec == 'a':
                    if a.a_mode == 'exact':
                        outs = [('a', *D1.intervention_a(g, X, seg_all, a.K_exact_a, a.threads, log))]
                    else:
                        outs = [('a', *iv_a_fromknn(g, live, seg_all, I, Dd, a.threads))]
                elif spec == 'a=':
                    outs = [('a=', *iv_a_fromknn(g, live, seg_all, I, Dd, a.threads, preserve=True))]
                elif spec in RB_SPECS:   # E6: rebuild graph's cross edges instead of exact kNN
                    if rb_cand is None:
                        rb_cand = rebuild_cross_candidates(fip_, fix_, X, live, seg_all)
                    outs = [(spec, *iv_a_rebuild(g, live, seg_all, rb_cand, a.threads, *RB_SPECS[spec]))]
                elif spec == 'topup':
                    outs = [('topup', *iv_b(g, live, lab, lambda L: np.zeros(len(L), bool), I, Dd, a.threads, 'none (top-up to R)',
                                            preserve=False))]
                elif spec.startswith('b:'):
                    outs = []
                    for nm, match in b_specs(spec, lab, names):
                        outs.append((nm, *iv_b(g, live, lab, match, I, Dd, a.threads, nm)))
                        # evaluate one at a time (memory): handled below by generator semantics
                        name, g2, info = outs.pop()
                        ev = curve(g2, Q, gt, efs, ent)
                        H = D1.h_of(ev, ev_f)
                        rc = recov(H0, H)
                        row['interventions'][name] = {**info, **ev, 'H': H, 'recovery': rc, 'total_wall_s': time.time() - t1}
                        log(f'  iv {name}: replaced {info["replaced_share"]:.3f} of slots H={fmt(H)} recovery={fmt(rc)}')
                        del g2
                        dump()
                    continue
                elif spec == 'c':
                    outs = [('c', *iv_c(g, live, tdeg, a.seed, a.threads))]
                elif spec == 'd':
                    last = live[seg_all[live] == r]
                    old = live[seg_all[live] == 0]
                    oldest = rng.choice(old, min(len(last), len(old)), replace=False)
                    outs = [('d_last', *iv_d(g, last, medoid, a.ef_c)), ('d_oldest', *iv_d(g, oldest, medoid, a.ef_c))]
                else:
                    raise SystemExit(f'unknown intervention {spec}')
                for name, g2, info in outs:
                    ev = curve(g2, Q, gt, efs, ent)
                    H = D1.h_of(ev, ev_f)
                    rc = recov(H0, H)
                    row['interventions'][name] = {**info, **ev, 'H': H, 'recovery': rc, 'total_wall_s': time.time() - t1}
                    log(f'  iv {name}: H={fmt(H)} recovery={fmt(rc)} ({time.time() - t1:.0f}s)')
                    dump()
                del outs
            del fr
        res['per_round'][str(r)] = row
        row['wall_s'] = time.time() - t_r
        dump()
        prev = (ip, ix, lab, r, live)
        del g
    res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    dump()
    log(f'-> {a.out}')


# ------------------------------------------------------------------------------------------- mode ext
def run_ext(a):
    res, X, Q, gt_all, sp = setup(a)
    dump = make_dump(a, res)
    efs = tuple(int(x) for x in a.efs.split(','))
    R, n = a.R, len(X)
    rng = np.random.default_rng(a.seed)
    hist = histories.build_history(n, a.order, 'sequential', X=None if a.order == 'random' else X, n_merges=R)
    segs = hist['segments']
    seg_all = hist['node_segment'].astype(np.int64)
    rnd_all = hist['node_round'].astype(np.int64)
    perm = np.concatenate(segs).astype(np.int64)
    hm_dir = os.path.join(a.run_dir, f'hm_M{a.M}_efc{a.efc}')
    exp_dir = os.path.join(a.tmp, f'diag2_ext_{a.op}_{os.getpid()}')
    os.makedirs(exp_dir, exist_ok=True)
    rounds = rounds_list(a.rounds, R)
    ivr = rounds_list(a.iv_rounds, R)
    names = EXT_NAMES
    S_all = np.sort(rng.choice(n, min(a.sample, n), replace=False))
    res.update({'op': a.op, 'R': R, 'rounds_analysed': rounds, 'iv_rounds': ivr, 'sample': int(len(S_all)), 'per_round': {},
                'classes': 'origin of each layer-0 edge, chained through the rounds from adjacency snapshots: build = kept '
                           'from a leaf build; merge_cross = created by a merge between the accumulated index and the '
                           'incoming leaf; merge_intra = created by a merge between two vertices of the same side'})

    def leaf_csr(i):
        pre = os.path.join(exp_dir, f'leaf_{i}')
        if not os.path.exists(pre + '.l0csr'):
            out = subprocess.run([a.hm_export, os.path.join(hm_dir, f'leaf_{i}.hnsw'), str(X.shape[1]), pre],
                                 capture_output=True, text=True)
            if out.returncode != 0:
                raise RuntimeError(f'hm_export leaf {i}: {out.stderr[-500:]}')
            if os.path.exists(pre + '.hnswlib'):
                os.remove(pre + '.hnswlib')
        ip, ix, _, _ = l0csr_global(pre + '.l0csr', perm)
        return ip, ix

    acc = None   # (ip, ix, lab, born)
    prev = None
    for r in range(1, R + 1):
        t_r = time.time()
        pre = os.path.join(hm_dir, f'{a.op}_r{r}')
        ip, ix, entry, lv = l0csr_global(pre + '.l0csr', n=n)
        live = np.where(lv >= 0)[0]
        if acc is None:
            l0 = leaf_csr(0)
            acc = (l0[0], l0[1], np.zeros(len(l0[1]), np.int16), np.zeros(len(l0[1]), np.int16))
        lf = leaf_csr(r)
        side = (seg_all == r).astype(np.int8)
        lab, born, snap = chain_classify(acc, lf, (ip, ix), side, r, n)
        acc = (ip, ix, lab, born)
        if r not in rounds:
            continue
        S = S_all[np.isin(S_all, live)]
        row = {'round': r, 'live': int(len(live)), 'edges': int(len(ix)), 'avg_degree': float(len(ix) / len(live)),
               'max_degree': int(np.diff(ip).max()), 'snapshot': snap}
        medoid = datasets_medoid(X, live)
        row['medoid'] = medoid
        tag = live_tag(a.src, live)
        full = None
        if r in ivr:
            full = knn_full(X, live, a.K, a.threads, a.knn_cache, tag)
            knn10 = full[0][np.searchsorted(live, S), :10].astype(np.int64)
        else:
            knn10 = knn10_sample(X, live, S, a.threads)
        row['composition'] = composition(ip, ix, lab, names, seg_all, born)
        row['quality'] = quality(ip, ix, lab, names, seg_all, S, knn10, n)
        if prev is not None:
            m = np.isin(S, prev[3])
            row['survival_from_prev'] = survival(prev[:3], (ip, ix, lab), names, S[m], knn10[m], n)
        q = row['quality']
        log(f'{a.op} r{r}: live={len(live)} deg={row["avg_degree"]:.1f} snap={snap} edge_recall10={q["edge_recall10"]:.3f} '
            f'by_label={ {k: (round(v["share"], 3), round(v["precision"], 3)) for k, v in q["by_label"].items()} }'
            + (f' kept={row["survival_from_prev"]["kept_frac"]:.3f} good_kept={row["survival_from_prev"]["good_kept_frac"]:.3f}'
               if 'survival_from_prev' in row else ''))
        prev = (ip, ix, lab, live)
        if r in ivr:
            gt = gt_all if len(live) == n else datasets.knn_blocked(X, Q, 10, ids=live)[0]
            t0 = time.time()
            fr = mb.HnswIndex(sp, a.M, a.efc, len(live), 100, 'hnswlib', False)
            fr_dcs = int(fr.add_items(live, a.threads))
            row['fresh_build'] = {'wall_s': time.time() - t0, 'dcs': fr_dcs, 'threads': a.threads}
            ev_f = curve(fr, Q, gt, efs, None)
            gH = mb.HnswIndex.load(sp, pre + '.hnswlib', 'hnswlib')
            ev_g = curve(gH, Q, gt, efs, None)
            H0 = D1.h_of(ev_g, ev_f)
            fip, fix = fr.to_csr()
            fq = quality(fip, fix, np.zeros(len(fix), np.int16), names, seg_all, S, knn10, n)
            row.update({'fresh': {**ev_f, 'edges': int(len(fix)), 'avg_degree': float(len(fix) / len(live)),
                                  'edge_recall10': fq['edge_recall10'], 'true10_found_cross': fq['true10_found_cross'],
                                  'true10_found_intra': fq['true10_found_intra']},
                        'merged': {**ev_g, 'H': H0}})
            log(f'  r{r}: fresh hnsw dcs@{T}={[_ri(ev_f["cost"][str(t)]) for t in T]} H0={fmt(H0)} '
                f'fresh deg={len(fix) / len(live):.1f} edge_recall10={fq["edge_recall10"]:.3f}')
            # layer-0 flat views; anatomy through the hierarchy: hnswlib's greedy upper-layer descent (dcs counted as
            # navigation) gives each query's layer-0 entry, then the layer-0 beam is traced from it
            ent = np.array([medoid], np.int64)
            pres = np.zeros(n, np.uint8)
            pres[live] = 1
            Rcap = int(max(2 * a.M, np.diff(ip).max(), np.diff(fip).max()))
            gl = mb.FlatGraph.from_csr(sp, ip, ix, pres, ent, Rcap, 1.0)
            fl = mb.FlatGraph.from_csr(sp, fip, fix, pres, ent, Rcap, 1.0)
            tgt = a.target
            ef_fh, ef_gh = D1.ef_at(ev_f['curve'], tgt), D1.ef_at(ev_g['curve'], tgt)
            qsel = np.sort(rng.choice(len(Q), max(1, int(round(a.anatomy_frac * len(Q)))), replace=False))
            _, fd, _, _ = fr.search_batch(Q, ef_fh, 10, None, 1)
            radii = fd[:, 9].astype(np.float32)
            fpath_ = os.path.join(exp_dir, f'fresh_r{r}.hnswlib')
            fr.save(fpath_)
            Uf, Ug = hnsw_upper(fpath_), hnsw_upper(pre + '.hnswlib')
            os.remove(fpath_)
            desc_f = [hnsw_descend(X, Q[i], Uf) for i in qsel]
            desc_g = [hnsw_descend(X, Q[i], Ug) for i in qsel]
            ef_ = [x[0] for x in desc_f]
            eg_ = [x[0] for x in desc_g]
            uf_ = [x[1] for x in desc_f]
            ug_ = [x[1] for x in desc_g]
            row['anatomy'] = {'nq_sampled': int(len(qsel)), 'target': tgt,
                              'graph': 'hnswlib hierarchy: upper-layer greedy descent (navigation) + traced layer-0 beam',
                              'fresh': anatomy2(fl, Q, gt, ef_fh, None, radii, qsel, seg_all, rnd_all,
                                                per_query_entries=ef_, upper_dcs=uf_),
                              'merged': anatomy2(gl, Q, gt, ef_gh, None, radii, qsel, seg_all, rnd_all, (ip, ix), lab, names, born,
                                                 per_query_entries=eg_, upper_dcs=ug_),
                              'merged_at_fresh_ef': anatomy2(gl, Q, gt, ef_fh, None, radii, qsel, seg_all, rnd_all,
                                                             per_query_entries=eg_, upper_dcs=ug_)}
            _, _, chk_f, _ = fr.search_batch(Q[qsel], ef_fh, 10, None, 1)
            _, _, chk_g, _ = gH.search_batch(Q[qsel], ef_gh, 10, None, 1)
            row['anatomy']['check_hnswlib_dcs'] = {'fresh': float(chk_f.mean()), 'merged': float(chk_g.mean())}
            for k in ('fresh', 'merged', 'merged_at_fresh_ef'):
                x = row['anatomy'][k]['all']
                log(f'  anatomy(h) {k}: ef={row["anatomy"][k]["ef"]} dcs={x["dcs"]:.0f} (upper {x["upper_dcs"]:.0f}) '
                    f'nav={x["nav_dcs"]:.0f} local={x["local_dcs"]:.0f}')
            log(f'  hnswlib dcs on the same queries: fresh {chk_f.mean():.0f} merged {chk_g.mean():.0f}')
            if 'paths' in row['anatomy']['merged']:
                log(f'  path enrichment: {row["anatomy"]["merged"]["paths"]["enrichment"]}')
            if r == R and a.counters != 'none':
                row['counters'] = {'target': tgt, 'search': 'hnswlib hierarchy',
                                   'fresh_matched': counters_with_control(fr, Q, ef_fh, None, a.perf_reps),
                                   'merged_matched': counters_with_control(gH, Q, ef_gh, None, a.perf_reps),
                                   'fresh_common': counters_with_control(fr, Q, a.common_ef, None, a.perf_reps),
                                   'merged_common': counters_with_control(gH, Q, a.common_ef, None, a.perf_reps)}
                for k, v in row['counters'].items():
                    if isinstance(v, dict):
                        log(f'  counters {k}: ef={v["ef"]} dcs/q={v["per_query"]["dcs"]:.0f} ns/dcs={v["median"]["ns_per_dcs"]:.1f}')
            del gH
            res['per_round'][str(r)] = row
            dump()
            # interventions on the exported layer 0, evaluated through the hierarchy
            row['interventions'] = {}
            I, Dd = full
            tdeg = np.minimum(np.diff(fip)[live], 2 * a.M).astype(np.int32)
            rb_cand = None
            del fl
            for spec in [s for s in a.interventions.split(',') if s]:
                mb.set_change_epoch(250)
                if spec == 'a':
                    jobs = [('a', lambda: iv_a_fromknn(gl, live, seg_all, I, Dd, a.threads))]
                elif spec == 'a=':
                    jobs = [('a=', lambda: iv_a_fromknn(gl, live, seg_all, I, Dd, a.threads, preserve=True))]
                elif spec in RB_SPECS:   # E6: rebuild graph's cross edges instead of exact kNN
                    if rb_cand is None:
                        rb_cand = rebuild_cross_candidates(fip, fix, X, live, seg_all)
                    jobs = [(spec, (lambda sp_: (lambda: iv_a_rebuild(gl, live, seg_all, rb_cand, a.threads, *RB_SPECS[sp_])))(spec))]
                elif spec == 'topup':
                    jobs = [('topup', lambda: iv_b(gl, live, lab, lambda L: np.zeros(len(L), bool), I, Dd, a.threads,
                                                   'none (top-up to R)', preserve=False))]
                elif spec.startswith('b:'):
                    jobs = [(nm, (lambda mm, nn: (lambda: iv_b(gl, live, lab_now(gl, ip, ix, lab, n), mm, I, Dd, a.threads, nn)))(match, nm))
                            for nm, match in b_specs(spec, lab, names, ext=True)]
                elif spec == 'c':
                    jobs = [('c', lambda: iv_c(gl, live, tdeg, a.seed, a.threads))]
                elif spec == 'd':
                    last = live[seg_all[live] == r]
                    old = live[seg_all[live] == 0]
                    oldest = rng.choice(old, min(len(last), len(old)), replace=False)
                    jobs = [('d_last', lambda: iv_d(gl, last, medoid, a.ef_c)), ('d_oldest', lambda: iv_d(gl, oldest, medoid, a.ef_c))]
                else:
                    raise SystemExit(f'unknown intervention {spec}')
                for name, fn in jobs:
                    t1 = time.time()
                    g2, info = fn()
                    ip2, ix2 = g2.to_csr()
                    del g2
                    dst = os.path.join(exp_dir, f'iv_{name.replace(":", "_")}_r{r}.hnswlib')
                    info['rewrite'] = hnsw_write_layer0(pre + '.hnswlib', dst, ip2, ix2)
                    info['avg_degree_after'] = float(len(ix2) / len(live))
                    h2 = mb.HnswIndex.load(sp, dst, 'hnswlib')
                    ev = curve(h2, Q, gt, efs, None)
                    del h2
                    os.remove(dst)
                    H = D1.h_of(ev, ev_f)
                    rc = recov(H0, H)
                    row['interventions'][name] = {**info, **ev, 'H': H, 'recovery': rc, 'total_wall_s': time.time() - t1}
                    log(f'  iv {name}: H={fmt(H)} recovery={fmt(rc)} ({time.time() - t1:.0f}s) deg={info["avg_degree_after"]:.1f} '
                        f'capped={info["rewrite"]["capped_vertices"]}')
                    dump()
            # sanity: an identity rewrite must reproduce H0
            dst = os.path.join(exp_dir, f'iv_identity_r{r}.hnswlib')
            gip, gix = gl.to_csr()
            hnsw_write_layer0(pre + '.hnswlib', dst, gip, gix)
            h2 = mb.HnswIndex.load(sp, dst, 'hnswlib')
            evi = curve(h2, Q, gt, efs, None)
            del h2
            os.remove(dst)
            row['identity_rewrite_H'] = D1.h_of(evi, ev_f)
            log(f'  identity rewrite H={fmt(row["identity_rewrite_H"])} (must equal H0)')
            del gl, fr
        row['wall_s'] = time.time() - t_r
        res['per_round'][str(r)] = row
        dump()
    res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    dump()
    log(f'-> {a.out}')


def lab_now(g, ip, ix, lab, n):
    """labels aligned with g's current CSR (identical to (ip, ix) for an unmodified import)"""
    ip2, ix2 = g.to_csr()
    if len(ix2) == len(ix) and np.array_equal(ip2, ip) and np.array_equal(ix2, ix):
        return lab
    k = csr_keys(ip, ix, n)
    o = np.argsort(k, kind='stable')
    k2 = csr_keys(ip2, ix2, n)
    pos = np.minimum(np.searchsorted(k[o], k2), len(k) - 1)
    return lab[o[pos]]


def datasets_medoid(X, ids):
    from bench.driver.lifecycle import blocked_medoid
    return int(blocked_medoid(X, ids))


# ------------------------------------------------------------------------------------------- mode parclosure
def run_parclosure(a):
    res, X, Q, gt_all, sp = setup(a)
    dump = make_dump(a, res)
    R = a.R
    rng = np.random.default_rng(a.seed)
    g, meta = D1.load_graph(sp, os.path.join(a.graph_dir, f'closure_r{R - 1}.npz'))
    seg = meta['node_segment'].astype(np.int64)
    medoid = int(meta['medoid'])
    inc = np.where(seg == R)[0]
    acc = np.where(np.asarray(g.present()).astype(bool))[0]
    seeds = rng.choice(inc, max(1, int(0.05 * len(inc))), replace=False)
    Qs = np.ascontiguousarray(X[seeds], dtype=np.float32)
    ent = np.array([medoid], np.int64)
    out = {'seed_search': {}, 'prune': {}, 'n_seeds': int(len(seeds)), 'acc_size': int(len(acc))}
    for t in (1, 8, a.threads):
        mb.set_num_threads(t)
        t0 = time.perf_counter()
        ids, d, dcs, _ = g.search_batch(Qs, a.ef_c, 64, ent, t)
        out['seed_search'][str(t)] = {'wall_s': time.perf_counter() - t0, 'dcs': int(dcs.sum())}
        log(f'  seed search t={t}: {out["seed_search"][str(t)]}')
    # per-vertex alpha-RNG prune of 64 candidates (the seed-search results of accumulated vertices) from scratch
    nodes = rng.choice(acc, min(50000, len(acc)), replace=False)
    ids, d, _, _ = g.search_batch(np.ascontiguousarray(X[nodes], dtype=np.float32), a.ef_c, 65, ent, a.threads)
    I, Dd = strip_self(ids.astype(np.int32), d.astype(np.float32), nodes.astype(np.int32), 64)
    ip, ix = g.to_csr()
    keep = np.zeros(len(ix), np.uint8)
    for t in (1, 8, a.threads):
        g2 = g.copy()
        t0 = time.perf_counter()
        dcs = mb.refill_lists(g2, nodes, keep, I, Dd, None, True, PV_INTERVENTION, t)
        out['prune'][str(t)] = {'wall_s': time.perf_counter() - t0, 'dcs': int(dcs), 'vertices': int(len(nodes))}
        log(f'  prune t={t}: {out["prune"][str(t)]}')
        del g2
    mb.set_num_threads(a.threads)
    for k in ('seed_search', 'prune'):
        for t in out[k]:
            out[k][t]['speedup'] = out[k]['1']['wall_s'] / out[k][t]['wall_s']
    res['measured'] = out
    # apply to the instrumented phase tables (every round)
    if a.phase_json and os.path.exists(a.phase_json):
        J = json.load(open(a.phase_json))
        Ji = json.load(open(a.insert_json)) if a.insert_json and os.path.exists(a.insert_json) else None
        kind = {'cl_seed_search': 'seed_search', 'cl_fallback': 'seed_search', 'cl_seed_prune': 'prune', 'cl_prop_prune': 'prune',
                'cl_prop_collect': 'prune', 'cl_refine': 'prune'}
        est = []
        for row in J['rounds']:
            ph = row.get('phases') or {}
            tot = sum(v['ns'] for v in ph.values()) / 1e9
            e = {'round': row['round'], 'merge_wall_s': row['merge_wall_s'], 'phase_sum_s': tot}
            for t in ('8', str(a.threads)):
                par = sum(v['ns'] / 1e9 / out[kind[p]][t]['speedup'] for p, v in ph.items() if p in kind)
                ser = sum(v['ns'] / 1e9 for p, v in ph.items() if p not in kind)
                ser_par = sum(v['ns'] / 1e9 / out['prune'][t]['speedup'] for p, v in ph.items() if p not in kind)
                e[f'est_wall_t{t}_serial_rest'] = par + ser
                e[f'est_wall_t{t}_all_parallel'] = par + ser_par
                e[f'serial_rest_s_t{t}'] = ser
            if Ji:
                ri = next((x for x in Ji['rounds'] if x['round'] == row['round']), None)
                if ri:
                    e['insert_wall_s'] = ri['merge_wall_s']
            est.append(e)
            log(f'  est r{row["round"]}: {e}')
        res['estimate'] = est
        res['estimate_note'] = ('phase thread-seconds of the serial closure / measured speedup of the matching primitive; '
                                'serial_rest = reverse delivery, reverse-adjacency rebuild, union kept serial; all_parallel '
                                'assumes they scale like the prune (needs per-receiver locks or a two-pass bucket scheme)')
    res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    dump()
    log(f'-> {a.out}')


def main(argv=None):
    a = parse_args(argv)
    {'flat': run_flat, 'ext': run_ext, 'parclosure': run_parclosure}[a.mode](a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
