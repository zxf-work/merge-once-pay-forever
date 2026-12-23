"""Tail erosion at matched mean recall from per-query traces (analysis only; no new runs). 2026-12-22.

For each run JSON (seed 12 or 13) and operator, at the last round:
  * each graph (merged, fresh rebuild) is read at its own matched point: the ef interpolation that gives mean recall@10 = t
    (exactly metrics.interp_cost_at_recall on the mean curve, so the all-query ratio reproduces the JSON's H_r);
  * per query q: cost c_q = interpolated distance computations at that point, miss_q = interpolated indicator recall_q < t;
  * hardness is defined on a REBUILD graph: h_q = distance computations at the first ef where query q reaches recall t.
    Main variant 'xseed': the rebuild of the OTHER order seed at the same round (same final live set, same queries), so the
    noise of the evaluated pair does not select the decile. Variant 'own': the evaluated pair's own rebuild (biased toward
    H_hard < H_all by regression to the mean; not reported in the paper).
  * hardest decile D = the 10% of queries with the largest h_q (never reaching t = hardest).
Outputs per unit: H_all (checked against the JSON, 'json_ok'), H_hard = mean_D c(merged) / mean_D c(fresh), their ratio,
miss shares (all, D) for merged and fresh, and a query-bootstrap 95% CI of the ratio (B resamples, decile membership fixed).

Usage (from the code dir, PYTHONPATH=.): python bench/driver/tail_erosion.py --pq_dir DIR [--pq_dir DIR2] --out OUT.json RUN.json ...
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from bench.driver import ci  # noqa: E402


def matched_weights(ef, rec, dcs, t):
    """{ef index: weight} of the point where mean recall = t (same rule as metrics.interp_cost_at_recall)."""
    mr, md = rec.mean(1), dcs.mean(1)
    pts = sorted(range(len(ef)), key=lambda i: md[i])
    if mr[pts[0]] >= t:
        return {pts[0]: 1.0}, True
    for a, b in zip(pts, pts[1:]):
        if mr[a] < t <= mr[b]:
            w = (t - mr[a]) / (mr[b] - mr[a])
            return {a: 1 - w, b: w}, False
    if mr[pts[-1]] >= t:
        return {pts[-1]: 1.0}, True
    return None, None


def per_query(g, t):
    ef, rec, dcs = g[0], g[1], g[2]
    w, clamped = matched_weights(ef, rec, dcs, t)
    if w is None:
        return None
    c = sum(wi * dcs[i] for i, wi in w.items())
    miss = sum(wi * (rec[i] < t - 1e-12) for i, wi in w.items())
    return c, miss, clamped


def hardness(g, t):
    ef, rec, dcs = g[0], g[1], g[2]
    order = np.argsort(ef)
    ok = rec[order] >= t - 1e-12
    first = np.where(ok.any(0), ok.argmax(0), -1)
    h = np.where(first >= 0, dcs[order][np.maximum(first, 0), np.arange(dcs.shape[1])], np.inf)
    return h


def decile(h):
    n = len(h)
    return np.argsort(-h, kind='stable')[: n // 10]


def unit_rows(path):
    """[(op, last_round, merged_npz, ref_npz, H_json, policy)]"""
    out = []
    d = json.load(open(path))
    flat = {'insert', 'closure'}
    if isinstance(d.get('operators'), dict):
        for op, meta, rows, _ in ci.units_of(path, 'own'):
            if rows:
                r = rows[-1]
                out.append((op, r[0], r[1], r[2], r[3], 'medoid' if op in flat else 'own'))
        return out
    op = d.get('operator')
    pol = 'medoid' if (op in flat and 'run_dir' not in d) else 'own'
    for op_, meta, rows, _ in ci.units_of(path, pol):
        if rows:
            r = rows[-1]
            out.append((op_, r[0], r[1], r[2], r[3], pol))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--pq_dir', action='append', default=[])
    ap.add_argument('--t', type=float, default=0.9)
    ap.add_argument('--B', type=int, default=1000)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    ci.PQ_DIRS.extend(a.pq_dir)
    t, ts = a.t, str(a.t)
    rng = np.random.default_rng(20261222)
    res = []
    for path in a.runs:
        other = path.replace('_s12', '_sXX').replace('_s13', '_s12').replace('_sXX', '_s13')
        if not os.path.exists(other):
            print('no counterpart for', path, file=sys.stderr)
            continue
        oth = {(u[0], u[1]): u for u in unit_rows(other)}
        for op, r, mp, rp, hj, pol in unit_rows(path):
            if (op, r) not in oth or not mp or not rp:
                continue
            M = ci.load_pq(mp, pol)
            F = ci.load_pq(rp, pol)
            X = ci.load_pq(oth[(op, r)][3], pol)
            pm, pf = per_query(M, t), per_query(F, t)
            if pm is None or pf is None:
                continue
            (cm, mm, clm), (cf, mf, clf) = pm, pf
            H_all = cm.mean() / cf.mean()
            ref = hj.get(ts)
            json_ok = ref is not None and abs(H_all - ref) <= 1e-9 * max(1.0, abs(ref))
            row = {'run': os.path.basename(path), 'operator': op, 'round': r, 'policy': pol, 'H_all': float(H_all),
                   'H_json': ref, 'json_ok': bool(json_ok), 'clamped_merged': bool(clm), 'clamped_fresh': bool(clf),
                   'miss_all_merged': float(mm.mean()), 'miss_all_fresh': float(mf.mean())}
            for name, src in (('xseed', X), ('own', F)):
                D = decile(hardness(src, t))
                Hh = cm[D].mean() / cf[D].mean()
                nq = len(cm)
                inD = np.zeros(nq, bool)
                inD[D] = True
                ratios = np.empty(a.B)
                for b in range(a.B):
                    s = rng.integers(0, nq, nq)
                    sD = s[inD[s]]
                    ratios[b] = (cm[sD].mean() / cf[sD].mean()) / (cm[s].mean() / cf[s].mean())
                row[name] = {'H_hard': float(Hh), 'ratio': float(Hh / H_all),
                             'ratio_ci95': [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))],
                             'miss_hard_merged': float(mm[D].mean()), 'miss_hard_fresh': float(mf[D].mean()),
                             'n_unreached_hardness_graph': int(np.isinf(hardness(src, t)).sum())}
            res.append(row)
            x = row['xseed']
            print('%-48s %-12s r%-2d H %.3f json:%s  hard(xseed) %.3f ratio %.2f [%.2f,%.2f]  miss all m/f %.3f/%.3f  '
                  'miss hard m/f %.3f/%.3f  | own-ratio %.2f' % (
                      row['run'], op, r, H_all, 'ok' if json_ok else 'MISMATCH', x['H_hard'], x['ratio'], *x['ratio_ci95'],
                      row['miss_all_merged'], row['miss_all_fresh'], x['miss_hard_merged'], x['miss_hard_fresh'],
                      row['own']['ratio']))
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
