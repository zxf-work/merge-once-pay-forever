"""E5 (stability under repeated compaction) on the mergebench harness.

Protocol (as in the Python prototype): S segments of n/S points (random split, rng seed 5), each with
its own graph (seeds 100+i); a fresh full build (seed 0); sequential closure merges
acc ⊕ seg_i with seeds = 5% of the accumulated side + 5% of the incoming segment (drawn from the
same rng stream as the prototype); per round the search-cost curve on the accumulated live set
(exact GT recomputed on the live subset) and H_r = cost / fresh-build-cost at the same live set;
then the sequential insertion-merge baseline with per-round curves.

Entry policy for evaluation (--eval_entries own|medoid|both, default both): 'own' searches from
the graph's native entries (segment medoids after a union, the build's medoid for a fresh graph);
'medoid' searches from one entry = the exact medoid (nearest to the mean, uncounted) of the live
set L_r, the same node for every graph over L_r including the fresh reference. Entry choice is a
confound as large as the merge effect (an insertion-merged graph at 20K costs 466 dcs@0.9 from
its own entries vs 324 from the live-set medoid; fresh 326), so both are recorded: existing keys
hold 'own', *_medoid keys hold 'medoid' (cost_medoid, curve_medoid, H_r_medoid, H_r_us_medoid),
medoid_by_round lists the entry node per round.

Output JSON has the prototype keys (n, S, seed_frac, refine, rounds, configs,
segment_build_dcs, fresh_build_dcs) plus wall_s, H_r, machine, threads, harness_version,
insert_rounds, fresh_refs, args.

Example (20K, as the prototype):
  python exp/eab_e5_lifecycle.py --src sift1m --n 20000 --S 8 --seed_frac 0.05 --refine 0 \
      --data_root data --nq 500 --threads 1
Fresh references per round are expensive at 1M: --fresh_every all|proto|none|<r1,r2,...>
(default: all for n <= 100K, else proto = rounds {S//2-1, S-1}).
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'bench', 'python'))

import mergebench as mb  # noqa: E402
from bench.driver import datasets, metrics  # noqa: E402
from bench.driver.version import harness_version, machine_name  # noqa: E402

T = metrics.TARGETS


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default='sift1m')
    ap.add_argument('--n', type=int, default=20000)
    ap.add_argument('--S', type=int, default=8)
    ap.add_argument('--seed_frac', type=float, default=0.05)
    ap.add_argument('--refine', type=int, default=0)
    ap.add_argument('--data_root', default='data')
    ap.add_argument('--out', default=None, help='results/A/<machine>/e5_<src>_n<n>_S<S>_s<frac>_r<refine>.json')
    ap.add_argument('--nq', type=int, default=500)
    ap.add_argument('--threads', type=int, default=1, help='OpenMP threads for build/merge (search is always 1)')
    ap.add_argument('--fresh_every', default='auto', help='all | proto | none | comma-separated rounds')
    ap.add_argument('--trace', default=None, help='directory for the trace files (per round)')
    ap.add_argument('--trace_ef', type=int, default=100, help='ef used for the per-query trace')
    ap.add_argument('--eval_entries', default='both', choices=['own', 'medoid', 'both'],
                    help="search entries for evaluation: the graph's own, the live-set medoid, or both")
    ap.add_argument('--R', type=int, default=32)
    ap.add_argument('--alpha', type=float, default=1.2)
    ap.add_argument('--ef_c', type=int, default=100)
    ap.add_argument('--efs', default='10,20,30,50,75,100,150,200,300,400')
    ap.add_argument('--repeats', type=int, default=1, help='timing repeats per ef (median of means)')
    ap.add_argument('--no_insert', action='store_true', help='skip the sequential insertion baseline')
    ap.add_argument('--machine', default=None)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    machine = a.machine or machine_name()
    out = a.out or os.path.join(ROOT, 'results', 'A', machine,
                                f'e5_{a.src}_n{a.n}_S{a.S}_s{a.seed_frac}_r{a.refine}.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    efs = tuple(int(x) for x in a.efs.split(','))
    n, S = a.n, a.S
    if a.fresh_every == 'auto':
        a.fresh_every = 'all' if n <= 100000 else 'proto'
    if a.fresh_every == 'all':
        fresh_rounds = set(range(1, S))
    elif a.fresh_every == 'proto':
        fresh_rounds = {S // 2 - 1, S - 1}
    elif a.fresh_every == 'none':
        fresh_rounds = set()
    else:
        fresh_rounds = {int(x) for x in a.fresh_every.split(',')}
    fresh_rounds.add(S - 1)   # free: it is the fresh full build
    mb.set_num_threads(a.threads)

    t_load = time.time()
    X, Q, gt_full, _ = datasets.load(a.src, n, a.nq, data_root=a.data_root)
    Q = np.ascontiguousarray(Q[:a.nq])
    gt_full = gt_full[:len(Q)]
    print(f'loaded {a.src} n={n} d={X.shape[1]} nq={len(Q)} in {time.time()-t_load:.1f}s; '
          f'machine={machine} threads={a.threads} openmp={mb.has_openmp} harness={harness_version()}', flush=True)

    rng = np.random.default_rng(5)
    perm = rng.permutation(n)
    segs = [np.sort(s) for s in np.array_split(perm, S)]
    node_segment = np.full(n, -1, dtype=np.int16)
    for i, s in enumerate(segs):
        node_segment[s] = i
    live_after = [np.sort(np.concatenate(segs[:i + 1])) for i in range(S)]   # live set after round i
    sp = mb.Space(X)

    res = {'n': n, 'S': S, 'seed_frac': a.seed_frac, 'refine': a.refine, 'src': a.src, 'nq': len(Q),
           'R': a.R, 'alpha': a.alpha, 'ef_c': a.ef_c, 'efs': list(efs), 'targets': [str(t) for t in T],
           'rounds': [], 'insert_rounds': [], 'configs': {}, 'fresh_refs': {}, 'wall_s': {},
           'eval_entries': a.eval_entries, 'medoid_by_round': {},
           'machine': machine, 'threads': a.threads, 'harness_version': harness_version(),
           'openmp': bool(mb.has_openmp), 'platform': platform.platform(), 'args': vars(a),
           'started': time.strftime('%Y-%m-%d %H:%M:%S')}

    def dump():
        json.dump(res, open(out, 'w'), indent=1)

    gt_cache = {}

    def gt_for(round_i):
        if round_i not in gt_cache:
            ids = live_after[round_i]
            if len(ids) == n:
                gt_cache[round_i] = gt_full
            else:
                gtp, _ = datasets.brute_force_knn(X[ids], Q, 10)
                gt_cache[round_i] = ids[gtp]
        return gt_cache[round_i]

    policies = ['own', 'medoid'] if a.eval_entries == 'both' else [a.eval_entries]
    medoid_cache = {}

    def medoid_for(round_i):
        """Exact medoid of the live set L_r: the live point nearest to the mean (not counted)."""
        if round_i not in medoid_cache:
            ids = live_after[round_i]
            mean = X[ids].astype(np.float64).mean(0).astype(np.float32)
            m = int(ids[np.argmin(((X[ids] - mean) ** 2).sum(1))])
            medoid_cache[round_i] = m
            res['medoid_by_round'][str(round_i)] = m
        return medoid_cache[round_i]

    def evaluate(g, round_i):
        """{policy: (curve, cost, cost_us)} for the requested entry policies."""
        ev = {}
        gt = gt_for(round_i)
        for pol in policies:
            entries = None if pol == 'own' else np.array([medoid_for(round_i)], dtype=np.int64)
            curve = metrics.eval_curve(g, Q, gt, 10, efs, entries=entries, repeats=a.repeats)
            cost, cost_us = metrics.costs_at(curve, T)
            ev[pol] = (curve, cost, cost_us)
        return ev

    KEYS = {'own': ('curve', 'cost', 'cost_us'), 'medoid': ('curve_medoid', 'cost_medoid', 'cost_us_medoid')}
    CFG_KEYS = {'own': ('curve', 'cost_at_recall', 'cost_at_recall_us'), 'medoid': KEYS['medoid']}
    HKEYS = {'own': ('H_r', 'H_r_us', 'fresh_cost'), 'medoid': ('H_r_medoid', 'H_r_us_medoid', 'fresh_cost_medoid')}

    def fields(ev, keys=KEYS):
        out = {}
        for pol, (curve, cost, cost_us) in ev.items():
            kc, kcost, kus = keys[pol]
            out[kc], out[kcost], out[kus] = curve, cost, cost_us
        return out

    def h_fields(ev, ref):
        """H_r per policy = cost / fresh cost at the same live set (same entry policy)."""
        out = {}
        for pol, (curve, cost, cost_us) in ev.items():
            kh, khus, kfc = HKEYS[pol]
            rc, rcu = ref['ev'][pol][1], ref['ev'][pol][2]
            out[kh], out[khus], out[kfc] = h_ratio(cost, rc), h_ratio(cost_us, rcu), rc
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

    def rec(name, g, dcs, wall, round_i):
        ev = evaluate(g, round_i)
        size = len(live_after[round_i])
        res['configs'][name] = {'merge_dcs': int(dcs), 'merge_wall_s': wall, **fields(ev, CFG_KEYS),
                                'edges': g.n_edges(), 'avg_degree': g.n_edges() / size, 'size': size,
                                'medoid': medoid_for(round_i) if 'medoid' in ev else None}
        print(f'{name:30s} dcs={dcs:>14,} wall={wall:8.1f}s edges={g.n_edges():>10,} '
              f'avgdeg={g.n_edges()/size:5.1f} {fmt_cost(ev)}', flush=True)
        dump()
        return ev

    # ---- segment graphs ----
    c0 = sp.dcs()
    t0 = time.time()
    segg = []
    seg_dcs, seg_wall = [], []
    for i, s in enumerate(segs):
        cs, ts = sp.dcs(), time.time()
        segg.append(mb.FlatGraph.build(sp, s, a.R, a.alpha, a.ef_c, 100 + i))
        seg_dcs.append(int(sp.dcs() - cs))
        seg_wall.append(time.time() - ts)
    res['segment_build_dcs'] = int(sp.dcs() - c0)
    res['segment_build_dcs_each'] = seg_dcs
    res['wall_s']['segment_builds'] = time.time() - t0
    res['wall_s']['segment_builds_each'] = seg_wall
    print(f'segment builds: {S} x {len(segs[0])} dcs={res["segment_build_dcs"]:,} wall={res["wall_s"]["segment_builds"]:.1f}s', flush=True)

    # ---- fresh full build ----
    c0, t0 = sp.dcs(), time.time()
    gF = mb.FlatGraph.build(sp, np.arange(n), a.R, a.alpha, a.ef_c, 0)
    res['fresh_build_dcs'] = int(sp.dcs() - c0)
    res['wall_s']['fresh_build'] = time.time() - t0
    fev = rec('fresh_full', gF, res['fresh_build_dcs'], res['wall_s']['fresh_build'], S - 1)

    # ---- fresh references per live set ----
    fresh_ref = {S - 1: {'dcs': res['fresh_build_dcs'], 'wall_s': res['wall_s']['fresh_build'], 'edges': gF.n_edges(),
                         **fields(fev), 'size': n, 'ev': fev}}
    del gF

    def get_fresh(round_i):
        if round_i not in fresh_ref:
            ids = live_after[round_i]
            c0, t0 = sp.dcs(), time.time()
            gf = mb.FlatGraph.build(sp, ids, a.R, a.alpha, a.ef_c, 0)
            d, w = int(sp.dcs() - c0), time.time() - t0
            ev = evaluate(gf, round_i)
            fresh_ref[round_i] = {'dcs': d, 'wall_s': w, 'edges': gf.n_edges(), **fields(ev), 'size': len(ids), 'ev': ev}
            print(f'  fresh@round{round_i}: size={len(ids)} build_dcs={d:,} wall={w:.1f}s {fmt_cost(ev)}', flush=True)
            res['fresh_refs'][str(round_i)] = {k: v for k, v in fresh_ref[round_i].items() if k != 'ev'}
            dump()
        return fresh_ref[round_i]

    def h_ratio(cost, ref):
        return {k: (cost[k] / ref[k] if ref.get(k) and ref[k] == ref[k] else float('nan')) for k in cost}

    tracer = Tracer(a.trace, node_segment, Q, a.trace_ef, res, policies, medoid_for) if a.trace else None

    # ---- sequential closure merges ----
    acc = segg[0].copy()
    acc_ids = segs[0]
    total, total_wall = 0, 0.0
    for i in range(1, S):
        g = mb.union_graphs(acc, segg[i])
        side = np.zeros(n, dtype=np.int8)
        side[segs[i]] = 1
        new_seeds = rng.choice(segs[i], max(1, int(a.seed_frac * len(segs[i]))), replace=False)
        seeds = np.concatenate([rng.choice(acc_ids, max(1, int(a.seed_frac * len(acc_ids))), replace=False), new_seeds])
        t0 = time.time()
        st = mb.closure_merge_batched_stats(g, side, seeds, acc, segg[i], a.ef_c, a.refine)
        wall = time.time() - t0
        d = int(st['dcs'])
        total += d
        total_wall += wall
        acc = g
        acc_ids = live_after[i]
        ev = evaluate(acc, i)
        row = {'round': i, 'size': len(acc_ids), 'merge_dcs': d, 'merge_wall_s': wall, 'cum_dcs': total,
               'cum_wall_s': total_wall, 'edges': acc.n_edges(), 'avg_degree': acc.n_edges() / len(acc_ids),
               **fields(ev), 'n_seeds': int(st['n_seeds']), 'closure_rounds': int(st['n_rounds']),
               'fallback_searches': int(st['n_fallback']), 'medoid': medoid_for(i) if 'medoid' in ev else None}
        if i in fresh_rounds:
            row.update(h_fields(ev, get_fresh(i)))
        res['rounds'].append(row)
        print(f'  round {i}: size={len(acc_ids)} merge_dcs={d:,} wall={wall:.1f}s avgdeg={row["avg_degree"]:.1f} '
              f'{fmt_cost(ev)}{fmt_h(row)}', flush=True)
        if tracer:
            tracer.write('closure', i, acc, node_segment, row, X)
        dump()
    rec('sequential_closure_final', acc, total, total_wall, S - 1)
    res['H_r'] = [{'round': r['round'], **r['H_r']} for r in res['rounds'] if 'H_r' in r]
    res['H_r_medoid'] = [{'round': r['round'], **r['H_r_medoid']} for r in res['rounds'] if 'H_r_medoid' in r]
    del acc

    # fresh at the prototype's intermediate round, under the prototype's config name
    i = S // 2 - 1
    if i >= 1:
        ref = get_fresh(i)
        res['configs'][f'fresh_at_round{i}'] = {'merge_dcs': ref['dcs'], 'merge_wall_s': ref['wall_s'],
                                                **fields(ref['ev'], CFG_KEYS), 'edges': ref['edges'],
                                                'avg_degree': ref['edges'] / ref['size'], 'size': ref['size'],
                                                'medoid': medoid_for(i) if 'medoid' in ref['ev'] else None}
        print(f'{"fresh_at_round" + str(i):30s} dcs={ref["dcs"]:>14,} wall={ref["wall_s"]:8.1f}s edges={ref["edges"]:>10,} '
              f'avgdeg={ref["edges"]/ref["size"]:5.1f} {fmt_cost(ref["ev"])}', flush=True)
        dump()

    # ---- sequential insertion baseline ----
    if not a.no_insert:
        acc = segg[0].copy()
        total, total_wall = 0, 0.0
        for i in range(1, S):
            c0, t0 = sp.dcs(), time.time()
            acc = mb.insert_merge(acc, segs[i], a.ef_c, 0)
            d, wall = int(sp.dcs() - c0), time.time() - t0
            total += d
            total_wall += wall
            ev = evaluate(acc, i)
            row = {'round': i, 'size': len(live_after[i]), 'merge_dcs': d, 'merge_wall_s': wall, 'cum_dcs': total,
                   'cum_wall_s': total_wall, 'edges': acc.n_edges(), 'avg_degree': acc.n_edges() / len(live_after[i]),
                   **fields(ev), 'medoid': medoid_for(i) if 'medoid' in ev else None}
            if i in fresh_ref:
                row.update(h_fields(ev, fresh_ref[i]))
            res['insert_rounds'].append(row)
            print(f'  insert round {i}: size={row["size"]} merge_dcs={d:,} wall={wall:.1f}s avgdeg={row["avg_degree"]:.1f} '
                  f'{fmt_cost(ev)}{fmt_h(row)}', flush=True)
            if tracer:
                tracer.write('insert', i, acc, node_segment, row, X)
            dump()
        rec('sequential_insert_final', acc, total, total_wall, S - 1)
    res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    dump()
    print('done ->', out, flush=True)
    return 0


class Tracer:
    """Writes the per-round trace files (simple version): graph.npz, node_stats.npz,
    queries.npz, metrics.json under <dir>/<operator>/round_<r>/, plus <dir>/manifest.json."""

    def __init__(self, d, node_segment, Q, ef, res, policies, medoid_for):
        self.d = d
        self.Q = Q
        self.ef = ef
        self.policies = policies
        self.medoid_for = medoid_for
        os.makedirs(d, exist_ok=True)
        manifest = {k: res[k] for k in ('src', 'n', 'S', 'seed_frac', 'refine', 'R', 'alpha', 'ef_c', 'nq',
                                        'machine', 'threads', 'harness_version', 'args', 'started')}
        manifest.update({'operator': ['closure_merge_batched (seed-and-propagate, proxy)', 'insert_merge'],
                         'history': 'sequential', 'metric': 'l2', 'trace_version': 1, 'trace_ef': ef})
        json.dump(manifest, open(os.path.join(d, 'manifest.json'), 'w'), indent=1)

    def write(self, op, r, g, node_segment, row, X):
        rd = os.path.join(self.d, op, f'round_{r}')
        os.makedirs(rd, exist_ok=True)
        indptr, indices = g.to_csr()
        present = g.present().astype(bool)
        node_round = np.where(present, np.maximum(node_segment, 0), -1).astype(np.int16)   # seg i ingested at round i
        np.savez(os.path.join(rd, 'graph.npz'), indptr=indptr, indices=indices,
                 node_segment=np.where(present, node_segment, -1).astype(np.int16), node_round=node_round,
                 entries=g.entries, present=present)
        np.savez(os.path.join(rd, 'node_stats.npz'), degree=g.degrees(), cross_frac=g.cross_frac(node_segment),
                 present=present)
        ids = np.where(present)[0]
        gtp, _ = datasets.brute_force_knn(X[ids], self.Q, 10)
        gtl = ids[gtp]
        # per-query trace for every evaluated entry policy: the first policy under the plain names
        # (with entry_policy saying which), the others suffixed _<policy>
        qf = {'qid': np.arange(len(self.Q)), 'ef': np.full(len(self.Q), self.ef)}
        for j, pol in enumerate(self.policies):
            if pol == 'own':
                entries, entry_id = None, int(g.entries[0])
            else:
                entry_id = int(self.medoid_for(r))
                entries = np.array([entry_id], dtype=np.int64)
            found, _, dcs, ns = g.search_batch(self.Q, max(self.ef, 10), 10, entries)
            rec = np.array([len(set(f.tolist()) & set(t.tolist())) / 10.0 for f, t in zip(found, gtl)], dtype=np.float32)
            sfx = '' if j == 0 else '_' + pol
            qf.update({'dcs' + sfx: dcs, 'ns' + sfx: ns, 'recall10' + sfx: rec, 'result_ids' + sfx: found,
                       'entry' + sfx: np.full(len(self.Q), entry_id), 'entry_policy' + sfx: np.array(pol)})
        np.savez(os.path.join(rd, 'queries.npz'), **qf)
        m = {k: v for k, v in row.items() if k != 'curve'}
        deg = g.degrees()[present]
        m['degree_stats'] = {'mean': float(deg.mean()), 'min': int(deg.min()), 'max': int(deg.max()),
                             'hist': np.bincount(deg, minlength=g.R + 1).tolist()}
        m['cross_frac_mean'] = float(np.nanmean(g.cross_frac(node_segment)))
        json.dump(m, open(os.path.join(rd, 'metrics.json'), 'w'), indent=1)


if __name__ == '__main__':
    sys.exit(main())
