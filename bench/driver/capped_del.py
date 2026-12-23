"""E8 path of lifecycle_del.py: the size-capped tiered history (histories.py tiered_capped) with no deletes.

Called by lifecycle_del.main when --schedule tiered_capped (the sequential delete study is untouched). Same data
loading, seeds and per-operator merge semantics as lifecycle_del.py at p = 0, generalised from "accumulated index +
leaf r" to "event r merges graph `base` with graph `inc`" (either may be a leaf or an earlier output):
  lucene_rule  HnswIndex.lucene_merge(base, no deletes, no reinsert, join=inc graph, --lucene_join_ef, seed 100+r):
               Lucene's merge with the base graph reused and the incoming segment's graph JOINED (the path lifecycle_del
               takes for a deletion-free incoming segment; here the incoming graph may itself be a merge output, as for
               a Lucene merge of two merged segments). --lucene_degree_floor is passed as in lifecycle_del.py.
  hnsw_insert  base.add_items(permutation(inc ids), seed 100+r) (hnswlib 0.8.0 insert-into-base).
Leaves: hnswlib over each leaf, seed 100+i (lifecycle_del's leaf seeds), built at the start and not charged.
Per round: the output graph is evaluated on exact GT over its own live set (hierarchy search); H_r against a fresh
hnswlib build on that set (seed 0, lifecycle_del's reference) at --fresh_every rounds (default all), except the rounds
that produce a final segment, whose references are built in the final stage (capped.run_final) and kept for the
k-segment search. Then the final stage evaluates the whole live set (capped.py: (a) merged k segments, (b) one fresh
graph, (c) fresh per segment; separate and shared-bound search).
"""
import json
import os
import platform
import sys
import time

import numpy as np

import mergebench as mb
from bench.driver import capped, datasets, histories, metrics
from bench.driver.version import harness_version

T = metrics.TARGETS
ALLOWED = ('lucene_rule', 'hnsw_insert')


def run(a, X, Q, machine, efs, seed_info, cpu_s, peak_rss_mb, root):
    ops = [o.strip() for o in a.operators.split(',') if o.strip()]
    capped.check(a, ops, ALLOWED)
    if a.del_frac != 0 or a.update != 'none':
        raise SystemExit('--schedule tiered_capped: no deletes or updates here (--del_frac 0 --update none)')
    if a.tomb_policy != 'none':
        raise SystemExit('--schedule tiered_capped: --tomb_policy needs deletes')
    if 'lucene_rule' in ops and not getattr(mb, 'has_lucene_join', False):
        raise SystemExit('lucene_rule needs the join path (rebuild bench/cpp: has_lucene_join)')
    n = len(X)

    def sd(base):
        return histories.derive_seed(base, a.seed_all)
    hist = histories.build_history(n, 'random', a.schedule, X, n_segments=a.n_segments, fanout=a.fanout,
                                   order_seed=a.order_seed, max_segment=a.max_segment)
    segs, events, L, R = hist['segments'], hist['events'], hist['L'], hist['R']
    cap_info = capped.info(a, hist)
    final_rounds = set(cap_info['final_rounds'])
    if a.fresh_every == 'all':
        fresh_rounds = set(range(1, R + 1))
    elif a.fresh_every == 'none':
        fresh_rounds = set()
    else:
        fresh_rounds = {int(x) for x in a.fresh_every.split(',')}
    fresh_rounds -= final_rounds
    out_ids = {e['output_id']: histories.ids_of(segs, e['output_leaves']) for e in events}
    for f in hist['final']:
        out_ids.setdefault(f['gid'], histories.ids_of(segs, f['leaves']))
    out_ids[-1] = histories.ids_of(segs, list(range(L)))
    sp = mb.Space(X)
    print(f'capped: {a.src} n={n} d={X.shape[1]} dtype={X.dtype} nq={len(Q)} L={L} max_segment={a.max_segment} R={R} '
          f'final k={cap_info["k_final"]} rounds={cap_info["final_rounds"]} in-loop fresh={sorted(fresh_rounds)} '
          f'order_seed={a.order_seed} threads={a.threads} machine={machine}', flush=True)
    print('history:', histories.describe(events), flush=True)

    os_tag = '' if a.order_seed == histories.DEFAULT_ORDER_SEED else f'_os{a.order_seed}'
    tag = f'{a.src}_n{n}_{a.schedule}_L{L}_cap{a.max_segment}{os_tag}{a.tag_suffix}'
    out = a.out or os.path.join(root, 'results', 'A', machine, 'del', f'del_{tag}.json')
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)

    gt_c = {}

    def gt_for(gid):
        if gid not in gt_c:
            gt_c[gid] = datasets.knn_blocked(X, Q, 10, ids=out_ids[gid])[0]
        return gt_c[gid]

    def pq_path(who, r, kind):
        return os.path.join(a.per_query, f'{tag}_s{a.order_seed}_{who}_r{r}_{kind}.npz') if a.per_query else None

    def evaluate(g, gid, npz=None):   # lifecycle_del.evaluate for hnswlib graphs (hierarchy), GT over out_ids[gid]
        pq = {} if (a.per_query and npz) else None
        curve = metrics.eval_curve(g, Q, gt_for(gid), 10, efs, entries=None, recall_ceiling=a.recall_ceiling,
                                   ef_max=a.ef_max, pq=pq)
        cost, cost_us = metrics.costs_at(curve, T)
        ev = {'curve': curve, 'cost': cost, 'cost_us': cost_us, 'entry': 'hierarchy'}
        ev.update(metrics.extended_eval(g, Q, gt_for(gid), curve, a, 10, None, pq, T))
        if pq is not None:
            metrics.save_per_query(npz, {'own': pq}, {'gid': int(gid), 'live': int(len(out_ids[gid])),
                                                      'order_seed': a.order_seed, 'efs': list(efs)})
            ev['per_query_npz'] = npz
        return ev

    def build_hnsw(ids, seed):   # lifecycle_del.build_hnsw (replace=False)
        h = mb.HnswIndex(sp, a.hnsw_M, a.hnsw_efc, max(len(ids), 1), seed, 'hnswlib', False)
        d = h.add_items(np.random.default_rng(seed).permutation(ids), a.threads)
        return h, int(d)

    def hratio(num, den):
        return {k: num[k] / den[k] if den[k] == den[k] and den[k] else float('nan') for k in num}

    def hfields(ev, ref):
        o = {'H_r': hratio(ev['cost'], ref['cost']), 'H_r_us': hratio(ev['cost_us'], ref['cost_us'])}
        if 'cost_time' in ev and 'cost_time' in ref:
            o['H_r_time'] = hratio(ev['cost_time'], ref['cost_time'])
        return o

    fresh_c = {}

    def fresh(gid, r, keep=False):
        """Fresh hnswlib reference over out_ids[gid] (seed sd(0)); (cache row, graph if keep)."""
        ids = out_ids[gid]
        c0, t0, u0 = sp.dcs(), time.time(), cpu_s()
        g, d = build_hnsw(ids, sd(0))
        wall, cpu = time.time() - t0, cpu_s() - u0
        ev = evaluate(g, gid, pq_path('ref', r, 'fresh_hnsw'))
        dg, pr_ = np.asarray(g.degrees()), np.asarray(g.present()).astype(bool)
        fresh_c[gid] = {'gid': gid, 'size': int(len(ids)), 'build_dcs': d, 'build_wall_s': wall, 'build_cpu_s': cpu,
                        'seed': sd(0), 'ev': ev, 'out_degree_mean': float(dg[pr_].mean())}
        print(f'  fresh[hnsw] gid={gid} r{r} live={len(ids)} build {wall:.1f}s dcs@0.9={ev["cost"]["0.9"]:.0f} '
              f'@0.95={ev["cost"]["0.95"]:.0f}', flush=True)
        return fresh_c[gid], (g if keep else None)

    res = {'tag': tag, 'src': a.src, 'n0': n, 'n_ext': n, 'd': int(X.shape[1]), 'dtype': str(X.dtype), 'nq': len(Q),
           'R_merges': R, 'order': 'random', 'order_seed': a.order_seed, 'seed_all': a.seed_all, 'seeds': seed_info,
           'schedule': a.schedule, 'capped': cap_info, 'history': events, 'segment_sizes': [len(s) for s in segs],
           'fresh_rounds_in_loop': sorted(fresh_rounds),
           'per_query_dir': a.per_query, 'time_curve': bool(a.time_curve), 'qps_threads': a.qps_threads,
           'numa': dict(metrics.NUMA_INFO), 'del_frac': 0.0,
           'hnsw': {'version': '0.8.0', 'M': a.hnsw_M, 'ef_construction': a.hnsw_efc},
           'lucene': {'keep': a.lucene_keep, 'floor': a.lucene_floor, 'join_ef': a.lucene_join_ef,
                      'degree_floor': getattr(a, 'lucene_degree_floor', 0.0)},
           'efs': list(efs), 'recall_ceiling': a.recall_ceiling, 'ef_max': a.ef_max, 'targets': [str(t) for t in T],
           'threads': a.threads, 'machine': machine, 'harness_version': harness_version(), 'platform': platform.platform(),
           'args': vars(a), 'command': ' '.join(sys.argv), 'started': time.strftime('%Y-%m-%d %H:%M:%S'),
           'operators': {}, 'fresh': {}}

    def dump():
        res['fresh'] = {str(k): v for k, v in fresh_c.items()}
        res['peak_rss_mb'] = peak_rss_mb()
        json.dump(res, open(out, 'w'), indent=1)

    for op in ops:
        rows = []
        res['operators'][op] = {'label': {'lucene_rule': 'reimplementation', 'hnsw_insert': 'faithful'}[op], 'rounds': rows,
                                'merge_rule': {'lucene_rule': 'Lucene base reuse + incoming graph joined (join set + seeded '
                                                              'insertion, beam --lucene_join_ef); no deletes',
                                               'hnsw_insert': 'hnswlib add_items of the incoming ids into the base index'}[op]}
        t_op = time.time()
        t0 = time.time()
        graphs = {i: build_hnsw(segs[i], sd(100 + i))[0] for i in range(L)}   # leaves, at flush time (not charged)
        res['operators'][op]['leaf_builds_wall_s'] = time.time() - t0
        print(f'{op}: {L} leaves built in {time.time() - t0:.1f}s', flush=True)
        cum = 0
        for e in events:
            r, (base, inc), gid = e['round'], e['inputs'], e['output_id']
            row = {'round': r, 'live': int(e['output_size']), 'inputs': [base, inc], 'output_id': gid,
                   'input_sizes': e['input_sizes']}
            c0, t0, u0 = sp.dcs(), time.time(), cpu_s()
            if op == 'lucene_rule':
                kw = {'degree_floor': a.lucene_degree_floor} if getattr(a, 'lucene_degree_floor', 0) > 0 else {}
                G, lst = mb.HnswIndex.lucene_merge(graphs[base], np.zeros(n, np.uint8), np.empty(0, np.int64),
                                                   a.lucene_threads or a.threads, sd(100 + r), a.lucene_keep, a.lucene_floor,
                                                   graphs[inc], a.lucene_join_ef, **kw)
                merge_dcs = int(lst['dcs_repair'] + lst['dcs_reinsert'] + lst.get('dcs_join_set', 0)
                                + lst.get('dcs_join_rest', 0) + lst.get('dcs_floor', 0))
                row.update({'lucene': lst, 'lucene_path': 'base_reuse+join'})
            else:
                G = graphs[base]
                merge_dcs = int(G.add_items(np.random.default_rng(sd(100 + r)).permutation(out_ids[inc] if inc >= L
                                                                                           else segs[inc]), a.threads))
            wall, cpu = time.time() - t0, cpu_s() - u0
            del graphs[base], graphs[inc]
            graphs[gid] = G
            cum += merge_dcs
            dg, pr_ = np.asarray(G.degrees()), np.asarray(G.present()).astype(bool)
            row.update({'merge_dcs': merge_dcs, 'merge_wall_s': wall, 'merge_cpu_s': cpu, 'cum_merge_dcs': cum,
                        'out_degree_mean': float(dg[pr_].mean()), 'final_segment': r in final_rounds})
            ev = evaluate(G, gid, pq_path(op, r, 'merged'))
            row['ev'] = ev
            if r in fresh_rounds:
                ref, _ = fresh(gid, r) if gid not in fresh_c else (fresh_c[gid], None)
                row.update({'merge_cpu_over_fresh': cpu / max(ref['build_cpu_s'], 1e-9),
                            'merge_dcs_over_fresh': merge_dcs / max(ref['build_dcs'], 1), **hfields(ev, ref['ev'])})
                if 'per_query_npz' in ref['ev']:
                    row['fresh_per_query_npz'] = ref['ev']['per_query_npz']
            rows.append(row)
            G = None
            print(f'{op} r{r}: {base}+{inc}->{gid} live={row["live"]} merge {wall:.1f}s dcs={merge_dcs:,} '
                  f'dcs@0.9={ev["cost"]["0.9"]:.0f}' + (f' H@0.9={row["H_r"]["0.9"]:.3f} H@0.95={row["H_r"]["0.95"]:.3f}'
                                                       if 'H_r' in row else '') + f' rss={peak_rss_mb():.0f}MB', flush=True)
            dump()
        by_r = {x['round']: x for x in rows}

        def build_fresh(f):
            gid_ = -1 if f is None else f['gid']
            ref_, g_ = fresh(gid_, 'final_all' if f is None else f['round'], keep=True)
            return g_, {k: v for k, v in ref_.items() if k != 'ev'}, ref_['ev']

        def row_cost(f):
            x = by_r.get(f['round'])
            return x['ev'] if x else None

        fe, per_seg = capped.run_final(
            a, hist['final'], evaluate=lambda g_, f, kind: evaluate(g_, -1 if f is None else f['gid'],
                                                                     pq_path(op, 'final', kind)),
            merged_of=lambda f: graphs[f['gid']], release_merged=graphs.clear, build_fresh=build_fresh, row_cost=row_cost)
        for f, mev, fev, inf in per_seg:
            x = by_r.get(f['round'])
            if x is not None:
                x.update({'merge_cpu_over_fresh': x['merge_cpu_s'] / max(inf['build_cpu_s'], 1e-9),
                          'merge_dcs_over_fresh': x['merge_dcs'] / max(inf['build_dcs'], 1), **hfields(mev, fev)})
                if 'per_query_npz' in fev:
                    x['fresh_per_query_npz'] = fev['per_query_npz']
        rows.sort(key=lambda x: x['round'])
        capped.d_r(rows, 'H_r')
        hs = [x['H_r']['0.9'] for x in rows if 'H_r' in x]
        res['operators'][op]['D_R_0.9'] = float(np.nanmean(np.array(hs) - 1)) if hs else float('nan')
        res['operators'][op]['final_live_set'] = fe
        res['operators'][op]['cum_merge_dcs'] = cum
        res['operators'][op]['wall_s'] = time.time() - t_op
        graphs = None
        dump()
        h = fe['H']
        print(f'{op} done: D_R@0.9={res["operators"][op]["D_R_0.9"]:.3f} final H_total@0.9={h["H_total"]["0.9"]:.3f} '
              f'H_segments={h["H_segments"]["0.9"]:.3f} H_erosion={h["H_erosion"]["0.9"]:.3f}', flush=True)
    res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    dump()
    print('wrote', out, flush=True)
    return 0
