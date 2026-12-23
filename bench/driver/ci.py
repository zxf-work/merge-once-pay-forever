"""Query-bootstrap intervals for H and D_R, and the order-seed spread across runs.

Input: run JSONs written with --per_query DIR by bench/driver/lifecycle.py (one operator per JSON), lifecycle_ext.py
(one operator per JSON) or lifecycle_del.py (several operators per JSON). Every round with an H_r carries
per_query_npz (the merged graph) and fresh_per_query_npz (its fresh reference), written by metrics.save_per_query.

Per run and operator:
  * point H_r at every target, recomputed from the per-query arrays (mean over all queries, metrics.interp_cost_at_recall,
    exactly the driver's interpolation) and checked against the JSON's H_r;
  * 95% percentile intervals from B (default 1,000) query-bootstrap resamples with a fixed RNG (--boot_seed, default 0):
    one resample of query indices is applied jointly to the merged graph and its reference and to every round (the
    queries are the same set throughout), so the intervals of H_r and of D_R = mean_r(H_r - 1) are paired;
  * with --time and per-query times in the npz (--time_curve runs): the same for time-based H (H_r_time).
Across runs that differ only in the order seed (same driver, dataset, n, R, schedule, order, operator, policy and build
parameters): mean / min / max over seeds of the final-round H and of D_R at every target.

Usage: python bench/driver/ci.py run1.json [run2.json ...] [--policy own|medoid] [--B 1000] [--boot_seed 0]
                                 [--time] [--json out.json]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.driver import metrics  # noqa: E402

T = tuple(str(t) for t in metrics.TARGETS)


PQ_DIRS = []   # --pq_dir: where per-query npz were copied when the JSON's paths are gone (cluster node-local /tmp)


def resolve_pq(path):
    if os.path.exists(path):
        return path
    for d in PQ_DIRS:
        q = os.path.join(d, os.path.basename(path))
        if os.path.exists(q):
            return q
    raise FileNotFoundError(f'{path} (also not in --pq_dir {PQ_DIRS})')


def load_pq(path, policy):
    """(ef, recall[nef, nq], dcs[nef, nq], us[nef, nq] or None, policy used) from a metrics.save_per_query npz."""
    z = np.load(resolve_pq(path))
    pols = [str(p) for p in z['policies']]
    pol = policy if policy in pols else pols[0]
    k = int(z['k'])
    ns = z[f'{pol}_ns_best'].astype(np.float64) / 1e3 if f'{pol}_ns_best' in z.files else None
    return (z[f'{pol}_ef'], z[f'{pol}_hits'].astype(np.float64) / k, z[f'{pol}_dcs'].astype(np.float64), ns, pol)


def units_of(path, policy):
    """[(operator, meta, rounds)] with rounds = [(r, merged_npz, ref_npz, H_json {t: H}, H_time_json or None)]."""
    d = json.load(open(path))
    out = []
    if isinstance(d.get('operators'), dict):   # lifecycle_del.py
        base = {'driver': 'lifecycle_del', 'src': d.get('src'), 'n': d.get('n0'), 'R': d.get('R_merges'),
                'schedule': 'sequential', 'order': d.get('order', 'random'), 'del_frac': d.get('del_frac'),
                'pattern': d.get('pattern'), 'update': d.get('update'), 'consolidate': d.get('consolidate'),
                'deg': d.get('deg'), 'ef_c': d.get('ef_c'), 'hnsw': json.dumps(d.get('hnsw'), sort_keys=True),
                'lucene_join_ef': d.get('args', {}).get('lucene_join_ef')}
        for op, o in d['operators'].items():
            rows = [(rw['round'], rw['ev'].get('per_query_npz'), rw.get('fresh_per_query_npz'), rw['H_r'], rw.get('H_r_time'))
                    for rw in o['rounds'] if 'H_r' in rw]
            out.append((op, {**base, 'operator': op, 'policy': 'driver', 'nanmean': True}, rows, d))
        return out
    hk = 'H_r' if policy == 'own' else 'H_r_medoid'
    tk = 'H_r_time' if policy == 'own' else 'H_r_time_medoid'
    drv = 'lifecycle_ext' if 'run_dir' in d else 'lifecycle'
    meta = {'driver': drv, 'src': d.get('src'), 'n': d.get('n'), 'R': d.get('n_merges'), 'schedule': d.get('schedule'),
            'order': d.get('order'), 'operator': d.get('operator'), 'policy': policy if drv == 'lifecycle' else 'own',
            'deg': d.get('R'), 'ef_c': d.get('ef_c'), 'hnsw': json.dumps(d.get('hnsw'), sort_keys=True),
            'seed_frac': d.get('seed_frac'), 'refine': d.get('refine'), 'stitch_p': d.get('stitch_p'),
            'hm_lambda': d.get('hm_lambda'), 'hm_lambda_schedule': d.get('hm_lambda_schedule'), 'nanmean': False}
    if drv == 'lifecycle_ext':
        hk, tk = 'H_r', 'H_r_time'
    rows = [(rw['round'], rw.get('per_query_npz'), rw.get('fresh_per_query_npz'), rw[hk], rw.get(tk))
            for rw in d['rounds'] if hk in rw]
    out.append((d.get('operator'), meta, rows, d))
    return out


def costs(ef, rec, cost, w, targets):
    """cost at each target for weight rows w [B, nq] (rows sum to 1): [B, len(targets)]"""
    R = w @ rec.T            # [B, nef]
    C = w @ cost.T
    out = np.empty((len(w), len(targets)))
    for b in range(len(w)):
        cur = list(zip(ef.tolist(), R[b].tolist(), C[b].tolist()))
        for j, t in enumerate(targets):
            out[b, j] = metrics.interp_cost_at_recall(cur, float(t), 2)
    return out


def bootstrap_unit(rows, policy, B, seed, use_time, nanmean):
    """point + bootstrap H per round and D_R; returns dict"""
    pols = 'medoid' if policy == 'medoid' else 'own'
    loaded = []
    for r, mp, rp, hj, htj in rows:
        if not mp or not rp:
            raise SystemExit(f'round {r}: no per_query npz (run the driver with --per_query DIR)')
        loaded.append((r, load_pq(mp, pols), load_pq(rp, pols), hj, htj))
    nq = loaded[0][1][1].shape[1]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nq, size=(B, nq))
    W = np.zeros((B, nq))
    for b in range(B):
        W[b] = np.bincount(idx[b], minlength=nq)
    W /= nq
    w0 = np.full((1, nq), 1.0 / nq)
    kinds = [('dcs', 2)] + ([('time', 3)] if use_time else [])
    res = {}
    for kind, ci_ in kinds:
        per_round, Hs_b, Hs_0 = [], [], []
        for r, m, f, hj, htj in loaded:
            mc = m[2] if kind == 'dcs' else m[3]
            fc = f[2] if kind == 'dcs' else f[3]
            if mc is None or fc is None:
                break
            h0 = costs(m[0], m[1], mc, w0, T)[0] / costs(f[0], f[1], fc, w0, T)[0]
            hb = costs(m[0], m[1], mc, W, T) / costs(f[0], f[1], fc, W, T)
            ref = hj if kind == 'dcs' else htj
            check = None
            if ref is not None:
                check = all((np.isnan(h0[j]) and not (ref[t] == ref[t])) or abs(h0[j] - ref[t]) <= 1e-9 * max(1, abs(ref[t]))
                            for j, t in enumerate(T))
            per_round.append({'round': r, 'H': {t: float(h0[j]) for j, t in enumerate(T)},
                              'ci95': {t: [float(np.nanpercentile(hb[:, j], 2.5)), float(np.nanpercentile(hb[:, j], 97.5))]
                                       for j, t in enumerate(T)},
                              'boot_nan': {t: int(np.isnan(hb[:, j]).sum()) for j, t in enumerate(T)},
                              'matches_json': check, 'policy': m[4]})
            Hs_b.append(hb)
            Hs_0.append(h0)
        else:
            mean = np.nanmean if nanmean else np.mean
            d0 = mean(np.stack(Hs_0) - 1, axis=0)
            db = mean(np.stack(Hs_b) - 1, axis=0)   # [B, T]
            res[kind] = {'rounds': per_round,
                         'D_R': {t: float(d0[j]) for j, t in enumerate(T)},
                         'D_R_ci95': {t: [float(np.nanpercentile(db[:, j], 2.5)), float(np.nanpercentile(db[:, j], 97.5))]
                                      for j, t in enumerate(T)},
                         'H_final': per_round[-1]['H'], 'H_final_ci95': per_round[-1]['ci95'], 'final_round': per_round[-1]['round']}
            continue
        res[kind] = {'missing': 'no per-query times (run with --time_curve)'}
    res['nq'] = nq
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--policy', default='own', choices=['own', 'medoid'], help='lifecycle.py entry policy (others: their own)')
    ap.add_argument('--B', type=int, default=1000, help='bootstrap resamples')
    ap.add_argument('--boot_seed', type=int, default=0, help='bootstrap RNG seed (fixed)')
    ap.add_argument('--time', action='store_true', help='also time-based H (needs --time_curve runs)')
    ap.add_argument('--json', default=None, help='write the results here')
    ap.add_argument('--pq_dir', action='append', default=[], help='fallback directory for per-query npz (basename lookup)')
    a = ap.parse_args(argv)
    PQ_DIRS[:] = a.pq_dir
    results, groups = [], {}
    for f in a.runs:
        for op, meta, rows, d in units_of(f, a.policy):
            if not rows:
                print(f'{f} [{op}]: no rounds with H')
                continue
            r = bootstrap_unit(rows, meta['policy'] if meta['policy'] != 'driver' else a.policy, a.B, a.boot_seed,
                               a.time, meta['nanmean'])
            seed = d.get('order_seed', 11)
            ent = {'file': os.path.abspath(f), 'operator': op, 'order_seed': seed, 'seed_all': d.get('seed_all'),
                   'meta': meta, **r}
            results.append(ent)
            key = json.dumps({k: v for k, v in meta.items()}, sort_keys=True, default=str)
            groups.setdefault(key, []).append(ent)
            print(f'\n{os.path.basename(f)} [{op}] order_seed={seed} nq={r["nq"]} B={a.B}')
            for kind in ('dcs', 'time'):
                x = r.get(kind)
                if not x:
                    continue
                if 'missing' in x:
                    print(f'  {kind}: {x["missing"]}')
                    continue
                for pr in x['rounds']:
                    ok = {True: 'ok', False: 'MISMATCH', None: '-'}[pr['matches_json']]
                    print(f'  {kind} r{pr["round"]:<3d} ' + '  '.join(
                        f'H@{t}={pr["H"][t]:.4f} [{pr["ci95"][t][0]:.4f}, {pr["ci95"][t][1]:.4f}]' for t in T) + f'  json:{ok}')
                print(f'  {kind} D_R  ' + '  '.join(
                    f'@{t}={x["D_R"][t]:+.4f} [{x["D_R_ci95"][t][0]:+.4f}, {x["D_R_ci95"][t][1]:+.4f}]' for t in T))
    spread = []
    for key, ents in groups.items():
        seeds = sorted({e['order_seed'] for e in ents})
        if len(seeds) < 2:
            continue
        meta = json.loads(key)
        row = {'meta': meta, 'order_seeds': seeds, 'n_runs': len(ents)}
        print(f'\nseed spread: {meta["driver"]} {meta["src"]} n={meta["n"]} R={meta["R"]} {meta["schedule"]} {meta["order"]} '
              f'[{meta["operator"]}] seeds={seeds}')
        for kind in ('dcs', 'time'):
            es = [e for e in ents if e.get(kind) and 'D_R' in e[kind]]
            if len(es) < 2:
                continue
            row[kind] = {}
            for name, get in (('H_final', lambda e, t: e[kind]['H_final'][t]), ('D_R', lambda e, t: e[kind]['D_R'][t])):
                row[kind][name] = {}
                for t in T:
                    v = np.array([get(e, t) for e in es], dtype=float)
                    row[kind][name][t] = {'mean': float(np.nanmean(v)), 'min': float(np.nanmin(v)), 'max': float(np.nanmax(v)),
                                          'per_seed': {str(e['order_seed']): float(get(e, t)) for e in es}}
                print(f'  {kind} {name:7s} ' + '  '.join(
                    f'@{t}: mean={row[kind][name][t]["mean"]:+.4f} min={row[kind][name][t]["min"]:+.4f} '
                    f'max={row[kind][name][t]["max"]:+.4f}' for t in T))
        spread.append(row)
    if a.json:
        json.dump({'B': a.B, 'boot_seed': a.boot_seed, 'policy': a.policy, 'targets': list(T), 'runs': results,
                   'seed_spread': spread}, open(a.json, 'w'), indent=1)
        print(f'\nwrote {a.json}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
