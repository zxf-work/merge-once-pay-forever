"""Trace files (trace_version 2) written by the lifecycle driver.

Layout under <dir>/:
  manifest.json              run description + `trace_version` + `fields` (the definitions below)
  region_of.npy              int32[n] k-means region of every point of the FULL point set (before
                             ingestion): faiss.Kmeans(d, K=max(10, n//1000), niter=20, seed=3) trained
                             on all n points, label = nearest centroid. For n > 2M (REGION_SAMPLE_N):
                             trained on a default_rng(3) sample of 1M points with K = max(10,
                             min(n//1000, 25000)) and every point assigned in blocks of 2^20 rows
                             (uint8/int8 bases converted block-wise, never as a whole)
  history.json               merge events with cost {dcs, cpu_s, wall_s, peak_rss_mb}, H_r, D_r so far
  <operator>/round_<r>/graph.npz        indptr int64[n+1], indices int32 (CSR over all n global ids,
                                        absent nodes empty), node_segment int16[n] (leaf segment, -1
                                        absent), node_round int16[n] (first merge round of the node's
                                        leaf, -1 absent), entries int64, present bool[n]
  <operator>/round_<r>/node_stats.npz   (all n nodes, or -- node_stats_sample N / n > 2M -- a fixed
                                        default_rng(3) sample of N node ids given in `sample_ids`
                                        int64[N], every array then has N entries in that order and
                                        `n` holds the full size; no CSR is built in that mode)
                                        present bool; degree int32; in_degree int32; cross_frac
                                        float32 (fraction of out-neighbours in another leaf segment,
                                        NaN if absent or degree 0); last_repair_round int16 (change
                                        epoch at the last write of the node's list: 0 = unchanged
                                        since its segment build, r = merge round r, -1 = absent or
                                        not tracked (hnswlib)); nbr_dist_mean / nbr_dist_max float32
                                        (squared L2 to out-neighbours, uncounted, NaN if empty);
                                        age_rounds int16 (r - node_round, -1 absent)
  <operator>/round_<r>/queries.npz      per query: qid, ef, and per entry policy (first policy under
                                        the plain names, others suffixed _<policy>): dcs, ns,
                                        recall10, result_ids (k=10), entry (entry node id),
                                        entry_policy ('own' | 'medoid')
  <operator>/round_<r>/metrics.json     the round's result row (curves excluded) + degree_stats,
                                        cross_frac_mean, in_degree_stats
The graph.npz snapshot is optional (`snapshot` = every | final | none); node_stats and queries are
always written. Memory at scale: `snapshot none` + sampled node_stats never materialise the CSR
(n x 8 + E x 4 bytes); the per-round cost is then degrees/in_degrees/present (9 n bytes) plus the
sample's neighbour lists. Per-query files are unchanged. This is a copy (not a move) of exp/eab_e5_lifecycle.py::Tracer, generalised to
any index exposing to_csr(), present(), degrees(), search_batch(Q, ef, k, entries) and either
`entries` (FlatGraph) or entry_point() (HnswIndex); stamps() is optional.
"""
import json
import os
import time

import numpy as np

TRACE_VERSION = 2
REGION_SAMPLE_N = 2_000_000      # above this, region_of trains on a sample and node_stats are sampled
NODE_STATS_SAMPLE_DEFAULT = 100_000

FIELDS = {
    'graph.npz': {
        'indptr': 'int64[n+1] CSR row pointers over all n global ids (absent nodes have empty rows)',
        'indices': 'int32 CSR out-neighbour ids (layer 0 for hnswlib)',
        'node_segment': 'int16[n] leaf segment index of the node in the ingestion order, -1 absent',
        'node_round': 'int16[n] first merge round in which the node\'s leaf segment was merged, -1 absent',
        'entries': 'int64 entry node ids of the index (hnswlib: its top-level entry point)',
        'present': 'bool[n] node is in the index',
    },
    'node_stats.npz': {
        'present': 'bool[n]',
        'degree': 'int32[n] out-degree, 0 absent',
        'in_degree': 'int32[n] in-degree over present nodes',
        'cross_frac': 'float32[n] fraction of out-neighbours in a different leaf segment; NaN absent/degree 0',
        'last_repair_round': 'int16[n] change epoch of the last neighbour-list write: 0 = segment build, '
                             'r = merge round r, -1 = absent or not tracked (hnswlib)',
        'nbr_dist_mean': 'float32[n] mean squared L2 to out-neighbours (uncounted), NaN if empty',
        'nbr_dist_max': 'float32[n] max squared L2 to out-neighbours (uncounted), NaN if empty',
        'age_rounds': 'int16[n] round - node_round, -1 absent',
        'sample_ids': 'int64[N] (sampled mode only) node ids the arrays refer to, ascending; n = full size',
    },
    'queries.npz': {
        'qid': 'int64[nq]', 'ef': 'int64[nq] ef used',
        'dcs': 'int64[nq] distance computations (first entry policy; others suffixed _<policy>)',
        'ns': 'int64[nq] wall nanoseconds', 'recall10': 'float32[nq] recall@10 vs exact GT on the live set',
        'result_ids': 'int64[nq,10]', 'entry': 'int64[nq] entry node id', 'entry_policy': "str 'own' | 'medoid'",
    },
    'region_of.npy': 'int32[n] faiss k-means region over the FULL point set (see manifest.region_of)',
    'history.json': 'list of merge events: round, inputs, output_id, input_sizes, output_size, cost '
                    '{dcs, cpu_s, wall_s, peak_rss_mb}, H_r (dcs) / H_r_us per entry policy, D_r so far',
}


def as_f32(X, sel, dequant=None):
    """float32 rows X[sel] (uint8 as is; int8 codes dequantised with dequant = (scale, offset))."""
    xb = np.ascontiguousarray(X[sel], dtype=np.float32)
    if dequant is not None and X.dtype == np.int8:
        xb = xb * dequant[0] + dequant[1]
    return xb


def region_of(X, seed=3, niter=20, K=None, sample_n=1_000_000, dequant=None, block=1 << 20):
    """faiss k-means regions over the full point set; returns (labels int32[n], info dict).
    n <= REGION_SAMPLE_N: trained on all points (K = max(10, n//1000)); above: trained on a
    default_rng(seed) sample of sample_n points, K = max(10, min(n//1000, 25000)), all points
    assigned to the nearest centroid in blocks (no full float32 copy of X)."""
    import faiss
    n, d = X.shape
    sampled = n > REGION_SAMPLE_N
    if sampled:
        K = int(K or max(10, min(n // 1000, 25000)))
        samp = np.sort(np.random.default_rng(seed).choice(n, min(sample_n, n), replace=False))
        Xt = as_f32(X, samp, dequant)
    else:
        K = int(K or max(10, n // 1000))
        Xt = as_f32(X, slice(None), dequant)
    km = faiss.Kmeans(d, K, niter=niter, seed=seed, verbose=False)
    km.train(Xt)
    lab = np.empty(n, dtype=np.int32)
    for s in range(0, n, block):
        xb = Xt[s:s + block] if not sampled else as_f32(X, slice(s, min(n, s + block)), dequant)
        _, I = km.index.search(xb, 1)
        lab[s:s + len(I)] = I[:, 0]
    return lab, {'K': K, 'seed': seed, 'niter': niter, 'method': 'faiss.Kmeans', 'assignment': 'nearest centroid',
                 'trained_on': f'default_rng({seed}) sample of {len(Xt)} points' if sampled else 'full point set'}


def _entries_of(g):
    if hasattr(g, 'entries'):
        return np.asarray(g.entries, dtype=np.int64)
    return np.array([g.entry_point()], dtype=np.int64)


def _stamps_of(g):
    return g.stamps() if hasattr(g, 'stamps') else None


class TraceWriter:
    def __init__(self, d, manifest, Q, ef, policies, snapshot='every', node_stats_sample=None, n=None, seed=3):
        """node_stats_sample: None = all nodes when n <= REGION_SAMPLE_N else NODE_STATS_SAMPLE_DEFAULT;
        0 = all nodes; N > 0 = a fixed default_rng(seed) sample of N ids (needs n)."""
        self.d = d
        self.Q = np.ascontiguousarray(Q, dtype=np.float32)
        self.ef = ef
        self.policies = list(policies)
        self.snapshot = snapshot
        os.makedirs(d, exist_ok=True)
        if node_stats_sample is None:
            node_stats_sample = NODE_STATS_SAMPLE_DEFAULT if (n is not None and n > REGION_SAMPLE_N) else 0
        self.sample = None
        if node_stats_sample and n is not None and node_stats_sample < n:
            self.sample = np.sort(np.random.default_rng(seed).choice(n, int(node_stats_sample), replace=False))
        self.manifest = dict(manifest)
        self.manifest.update({'trace_version': TRACE_VERSION, 'trace_ef': ef, 'snapshot': snapshot,
                              'node_stats_sample': int(len(self.sample)) if self.sample is not None else 0,
                              'node_stats_sample_seed': seed,
                              'fields': FIELDS, 'trace_started': time.strftime('%Y-%m-%d %H:%M:%S')})
        self.history = {}
        self.dump_manifest()

    def dump_manifest(self):
        json.dump(self.manifest, open(os.path.join(self.d, 'manifest.json'), 'w'), indent=1)

    def write_region_of(self, X, seed=3, niter=20, dequant=None):
        lab, info = region_of(X, seed, niter, dequant=dequant)
        np.save(os.path.join(self.d, 'region_of.npy'), lab)
        self.manifest['region_of'] = info
        self.dump_manifest()
        return lab

    def write_history(self, op, events):
        """events: list of dicts (round, inputs, ..., cost, H_r...); rewritten every round."""
        self.history[op] = events
        json.dump(self.history, open(os.path.join(self.d, 'history.json'), 'w'), indent=1)

    def write_round(self, op, r, g, node_segment, node_round, row, X, gt_live, medoid, space, final=False):
        """g: the index after round r; gt_live: exact 10-NN ids of Q within the live set;
        medoid: the live-set medoid (entry for the 'medoid' policy); space: mb.Space for nbr dists."""
        import mergebench as mb
        rd = os.path.join(self.d, op, f'round_{r}')
        os.makedirs(rd, exist_ok=True)
        present = np.asarray(g.present()).astype(bool)
        n = len(present)
        seg = np.where(present, node_segment, -1).astype(np.int16)
        nround = np.where(present, node_round, -1).astype(np.int16)
        entries = _entries_of(g)
        want_snap = self.snapshot == 'every' or (self.snapshot == 'final' and final)
        indptr = indices = None
        if self.sample is not None and not hasattr(g, 'in_degrees'):   # old mergebench .so: full stats
            self.sample = None
        if want_snap or self.sample is None:
            indptr, indices = g.to_csr()
        if want_snap:
            prov = {}
            if hasattr(g, 'has_provenance') and g.has_provenance():   # diagnosis family D: per-slot class + round
                prov['prov'], prov['born'] = g.provenance_csr()
            np.savez(os.path.join(rd, 'graph.npz'), indptr=indptr, indices=indices, node_segment=seg,
                     node_round=nround, entries=entries, present=present, **prov)
        deg = np.asarray(g.degrees(), dtype=np.int32)
        st = _stamps_of(g)
        if self.sample is None:
            in_deg = np.bincount(indices, minlength=n).astype(np.int32)
            cf = cross_frac(indptr, indices, seg)
            last_repair = np.full(n, -1, dtype=np.int16) if st is None else np.where(present, st, -1).astype(np.int16)
            nd_mean, nd_max = mb.nbr_dist_stats(space, indptr, indices)
            age = np.where(present, r - nround, -1).astype(np.int16)
            np.savez(os.path.join(rd, 'node_stats.npz'), present=present, degree=deg, in_degree=in_deg, cross_frac=cf,
                     last_repair_round=last_repair, nbr_dist_mean=nd_mean, nbr_dist_max=nd_max, age_rounds=age)
            del indptr, indices
        else:
            # fixed sample: neighbour lists of the sampled nodes only (small CSR over the sample rows)
            S = self.sample
            in_deg = np.asarray(g.in_degrees(), dtype=np.int32)
            lists = [np.asarray(g.neighbors(int(u)), dtype=np.int32) if present[u] else np.empty(0, np.int32) for u in S]
            sp_ptr = np.zeros(len(S) + 1, dtype=np.int64)
            np.cumsum([len(l) for l in lists], out=sp_ptr[1:])
            sp_idx = np.concatenate(lists) if lists else np.empty(0, np.int32)
            cf = cross_frac(sp_ptr, sp_idx, seg, rows=S)
            nd_mean, nd_max = mb.nbr_dist_stats(space, sp_ptr, sp_idx, S)
            last_repair = np.full(len(S), -1, dtype=np.int16) if st is None else np.where(present[S], np.asarray(st)[S], -1).astype(np.int16)
            age = np.where(present[S], r - nround[S], -1).astype(np.int16)
            np.savez(os.path.join(rd, 'node_stats.npz'), sample_ids=S, n=np.int64(n), present=present[S], degree=deg[S],
                     in_degree=in_deg[S], cross_frac=cf, last_repair_round=last_repair, nbr_dist_mean=nd_mean,
                     nbr_dist_max=nd_max, age_rounds=age)
        qf = {'qid': np.arange(len(self.Q)), 'ef': np.full(len(self.Q), self.ef)}
        pols = [p for p in self.policies if p == 'own' or getattr(g, 'supports_entries', True)]
        for j, pol in enumerate(pols):
            if pol == 'own':
                ent, entry_id = None, int(entries[0]) if len(entries) else -1
            else:
                entry_id = int(medoid)
                ent = np.array([entry_id], dtype=np.int64)
            found, _, dcs, ns = g.search_batch(self.Q, max(self.ef, 10), 10, ent)
            rec = np.array([len(set(f.tolist()) & set(t.tolist())) / 10.0 for f, t in zip(found, gt_live)],
                           dtype=np.float32)
            sfx = '' if j == 0 else '_' + pol
            qf.update({'dcs' + sfx: dcs, 'ns' + sfx: ns, 'recall10' + sfx: rec, 'result_ids' + sfx: found,
                       'entry' + sfx: np.full(len(self.Q), entry_id), 'entry_policy' + sfx: np.array(pol)})
        np.savez(os.path.join(rd, 'queries.npz'), **qf)
        m = {k: v for k, v in row.items() if not k.startswith('curve')}
        dp = deg[present]
        m['degree_stats'] = {'mean': float(dp.mean()), 'min': int(dp.min()), 'max': int(dp.max()),
                             'hist': np.bincount(dp).tolist()}
        ip = in_deg[present]
        m['in_degree_stats'] = {'mean': float(ip.mean()), 'min': int(ip.min()), 'max': int(ip.max())}
        m['cross_frac_mean'] = float(np.nanmean(cf)) if present.any() and not np.all(np.isnan(cf)) else float('nan')
        lr_present = last_repair[present] if self.sample is None else last_repair[present[self.sample]]
        m['last_repair_round_hist'] = {str(int(k)): int(v) for k, v in zip(*np.unique(lr_present, return_counts=True))}
        m['node_stats_sample'] = int(len(self.sample)) if self.sample is not None else 0
        json.dump(m, open(os.path.join(rd, 'metrics.json'), 'w'), indent=1)
        return rd


def cross_frac(indptr, indices, label, rows=None):
    """float32[m]: fraction of out-neighbours whose label differs; NaN for empty rows. CSR row i is
    node i (rows=None) or node rows[i]."""
    n = len(indptr) - 1
    deg = np.diff(indptr)
    src = np.repeat(np.arange(n), deg)
    src_label = label[src] if rows is None else label[np.asarray(rows)[src]]
    diff = (src_label != label[indices]).astype(np.float64)
    cnt = np.bincount(src, weights=diff, minlength=n)
    out = np.full(n, np.nan, dtype=np.float32)
    nz = deg > 0
    out[nz] = (cnt[nz] / deg[nz]).astype(np.float32)
    return out


def read_trace(d):
    """Read a trace directory back: (manifest, history, {op: {round: {graph, node_stats, queries, metrics}}})."""
    manifest = json.load(open(os.path.join(d, 'manifest.json')))
    hp = os.path.join(d, 'history.json')
    history = json.load(open(hp)) if os.path.exists(hp) else None
    out = {}
    for op in sorted(os.listdir(d)):
        od = os.path.join(d, op)
        if not os.path.isdir(od):
            continue
        out[op] = {}
        for rn in sorted(os.listdir(od)):
            if not rn.startswith('round_'):
                continue
            rd = os.path.join(od, rn)
            r = int(rn[len('round_'):])
            e = {'metrics': json.load(open(os.path.join(rd, 'metrics.json')))}
            for f in ('graph', 'node_stats', 'queries'):
                p = os.path.join(rd, f + '.npz')
                if os.path.exists(p):
                    with np.load(p) as z:
                        e[f] = {k: z[k] for k in z.files}
            out[op][r] = e
    return manifest, history, out
