"""Tail erosion by per-query cost-to-reach (analysis only; no new runs). 2026-12-22, replaces tail_erosion.py's statistic.

Why: tail_erosion.py reads every query at the one ef mixture where MEAN recall = t. At a fixed ef a beam search's
distance count hardly depends on the query, so H(hardest decile) / H(all) is about 1 by construction.

Statistic here, per graph and query q: reach_q = distance computations at the smallest swept ef at which q itself
reaches recall@10 >= t. A query that never reaches t within the sweep (ef up to 3,000) is charged the cost at the largest
ef and counted as unreached (a lower bound on its cost). Then, for merged (m) and fresh rebuild (f) of the same round:
  H_all  = mean_q reach_m / mean_q reach_f
  H_hard = the same over the hardest decile D, where hardness = reach on the fresh rebuild of the OTHER order seed
           (same live set and queries; unreached = hardest), so the noise of the evaluated pair does not pick D
  ratio  = H_hard / H_all  (> 1: hard queries are eroded more than the average one)
  p90, p99 = quantile(reach_m) / quantile(reach_f)
  query-bootstrap 95% CI of the ratio (B resamples, D fixed).
Units: last round of every operator in seed-12 and seed-13 runs that have a counterpart seed.

Usage (repo root, PYTHONPATH=.): python3 bench/driver/tail_reach.py --pq_dir DIR ... --out OUT.json RUN_s1[23].json ...
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from bench.driver import ci  # noqa: E402
from bench.driver.tail_erosion import unit_rows  # noqa: E402  (unit listing only; statistic is new)


def cost_to_reach(g, t):
    """(reach cost per query, unreached mask). g = (ef[n_ef], recall[n_ef, nq], dcs[n_ef, nq])."""
    ef, rec, dcs = np.asarray(g[0]), np.asarray(g[1]), np.asarray(g[2])
    order = np.argsort(ef, kind='stable')
    rec, dcs = rec[order], dcs[order]
    nq = rec.shape[1]
    out = np.empty(nq)
    unreached = np.zeros(nq, bool)
    for q in range(nq):
        hit = np.nonzero(rec[:, q] >= t - 1e-12)[0]
        if hit.size:
            out[q] = dcs[hit[0], q]
        else:
            out[q] = dcs[-1, q]
            unreached[q] = True
    return out, unreached


def hard_decile(reach, unreached):
    key = np.where(unreached, np.inf, reach)
    return np.argsort(-key, kind='stable')[: len(key) // 10]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--pq_dir', action='append', default=[])
    ap.add_argument('--t', type=float, default=0.9)
    ap.add_argument('--B', type=int, default=1000)
    ap.add_argument('--out', required=True)
    a = ap.parse_intermixed_args(argv)
    ci.PQ_DIRS.extend(a.pq_dir)
    rng = np.random.default_rng(20261222)
    res = []
    for path in a.runs:
        seed = '_s12' if '_s12' in path else '_s13'
        other = path.replace(seed, '_s13' if seed == '_s12' else '_s12')
        if not os.path.exists(other):
            print('no counterpart for', path, file=sys.stderr)
            continue
        oth = {(u[0], u[1]): u for u in unit_rows(other)}
        for op, r, mp, rp, hj, pol in unit_rows(path):
            if (op, r) not in oth or not mp or not rp:
                continue
            try:
                M, F, X = ci.load_pq(mp, pol), ci.load_pq(rp, pol), ci.load_pq(oth[(op, r)][3], pol)
            except FileNotFoundError as e:
                print('missing', e, file=sys.stderr)
                continue
            m, um = cost_to_reach(M, a.t)
            f, uf = cost_to_reach(F, a.t)
            x, ux = cost_to_reach(X, a.t)
            D = hard_decile(x, ux)
            nq = len(m)
            H_all = m.mean() / f.mean()
            H_hard = m[D].mean() / f[D].mean()
            inD = np.zeros(nq, bool)
            inD[D] = True
            boot = np.empty(a.B)
            for b in range(a.B):
                s = rng.integers(0, nq, nq)
                sD = s[inD[s]]
                boot[b] = (m[sD].mean() / f[sD].mean()) / (m[s].mean() / f[s].mean())
            row = {'run': os.path.basename(path), 'operator': op, 'round': r, 'policy': pol,
                   'H_json': hj.get(str(a.t)), 'H_all': float(H_all), 'H_hard': float(H_hard),
                   'ratio': float(H_hard / H_all),
                   'ratio_ci95': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                   'p90': float(np.quantile(m, .9) / np.quantile(f, .9)),
                   'p99': float(np.quantile(m, .99) / np.quantile(f, .99)),
                   'unreached_merged': int(um.sum()), 'unreached_fresh': int(uf.sum()),
                   'unreached_in_D_merged': int(um[D].sum()), 'unreached_in_D_fresh': int(uf[D].sum())}
            res.append(row)
            print('%-46s %-13s r%-2d Hjson %5.2f | all %5.2f hard %5.2f ratio %.2f [%.2f,%.2f] p90 %.2f p99 %.2f | '
                  'unreached m/f %d/%d' % (row['run'][:46], op, r, row['H_json'] or float('nan'), H_all, H_hard,
                                           row['ratio'], *row['ratio_ci95'], row['p90'], row['p99'], um.sum(), uf.sum()))
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
