"""Parity test: mergebench vs the Python prototype (mvi/) on siftsmall 10K.

Checks (a) edges / mean degree, (b) build dcs, (c) dcs per ef and dcs@recall over the ef sweep,
(d) a 5K/5K union + closure merge (5% seeds), and determinism (same seed twice -> identical
adjacency). Build numbers are averaged over 3 seeds because the insertion order (a different
RNG stream in the harness) moves the build dcs of one seed by +-2.5% and recall@ef=10 by a few
tenths of a percent, which is as large as the tolerances; the merge check uses one seed pair.
The interpolated dcs@0.9/0.95/0.99 are informational only (flagged if > 10%): with 100 queries
the interpolation moves by ~5% while every raw curve point is within 1.5%, and when the cheapest
ef is already above the target interp_cost_at_recall returns that point (a discontinuity).
The seed-0 adjacency sha256 is printed so the same seed can be checked bit-identical across
machines (the permutation uses a portable Fisher-Yates over mt19937_64, see bench/cpp/rng.h).

The prototype numbers take a few minutes of pure Python, so they are cached the first time in
bench/tests/parity_ref_siftsmall.json (keyed by the parameters) and reused afterwards.
Run `python bench/tests/test_parity.py --regen` to rebuild the cache. Works under pytest too.

Run:  python bench/tests/test_parity.py [--data_root data] [--regen]
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'bench', 'python'))
if os.environ.get('MB_PYDIR'):   # e.g. MB_PYDIR=bench/python_phases: the -DMB_PHASES=ON build
    sys.path.insert(0, os.path.abspath(os.environ['MB_PYDIR']))

from bench.driver import datasets, metrics  # noqa: E402

PARAMS = dict(src='siftsmall', n=10000, R=32, alpha=1.2, ef_c=100, seeds=[0, 1, 2], nq=100,
              efs=[10, 20, 30, 50, 75, 100, 150, 200, 300], targets=[0.9, 0.95, 0.99],
              split_seed=1, seg_seeds=[100, 101], seed_frac=0.05, seed_rng=5, ef_s=100)
REF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'parity_ref_siftsmall.json')
TOL = dict(edges=0.02, mean_deg=0.5, build_dcs=0.03, ef_dcs=0.05, merge_dcs=0.10, cost_info=0.10)


def _merge_setup(P):
    A, B, side = datasets.split(P['n'], P['split_seed'])
    rng = np.random.default_rng(P['seed_rng'])
    seeds = np.concatenate([rng.choice(A, max(1, int(P['seed_frac'] * len(A))), replace=False),
                            rng.choice(B, max(1, int(P['seed_frac'] * len(B))), replace=False)])
    return A, B, side, seeds


def run_prototype(X, Q, gt, P):
    from mvi.graph import Space, Graph, eval_curve, interp_cost_at_recall
    from mvi.merge import union
    from mvi.batch import closure_merge_batched
    sp = Space(X)
    out = {'builds': []}
    for seed in P['seeds']:
        sp.counter.n = 0
        t0 = time.time()
        g = Graph.build(sp, np.arange(P['n']), P['R'], P['alpha'], P['ef_c'], seed=seed)
        b = dict(seed=seed, dcs=sp.counter.n, edges=g.n_edges(), wall_s=time.time() - t0)
        b['curve'] = eval_curve(g, Q, gt, 10, tuple(P['efs']))
        out['builds'].append(b)
    out['build'] = aggregate_builds(out['builds'], P)
    A, B, side, seeds = _merge_setup(P)
    gA = Graph.build(sp, A, P['R'], P['alpha'], P['ef_c'], seed=P['seg_seeds'][0])
    gB = Graph.build(sp, B, P['R'], P['alpha'], P['ef_c'], seed=P['seg_seeds'][1])
    gu = union(gA, gB)
    t0 = time.time()
    d = closure_merge_batched(gu, side, seeds, gA, gB, P['ef_s'], refine_passes=0, log=None)
    curve = eval_curve(gu, Q, gt, 10, tuple(P['efs']))
    out['merge'] = dict(dcs=int(d), edges=gu.n_edges(), mean_deg=gu.n_edges() / P['n'], wall_s=time.time() - t0,
                        edges_A=gA.n_edges(), edges_B=gB.n_edges(), curve=curve,
                        cost={str(t): interp_cost_at_recall(curve, t) for t in P['targets']})
    return out


def run_harness(X, Q, gt, P):
    import mergebench as mb
    sp = mb.Space(X)
    out = {'builds': []}
    for seed in P['seeds']:
        sp.reset()
        t0 = time.time()
        g = mb.FlatGraph.build(sp, np.arange(P['n']), P['R'], P['alpha'], P['ef_c'], seed)
        b = dict(seed=seed, dcs=sp.dcs(), edges=g.n_edges(), wall_s=time.time() - t0)
        b['curve'] = metrics.eval_curve(g, Q, gt, 10, tuple(P['efs']))
        out['builds'].append(b)
    out['build'] = aggregate_builds(out['builds'], P)
    # determinism
    g = mb.FlatGraph.build(sp, np.arange(P['n']), P['R'], P['alpha'], P['ef_c'], P['seeds'][0])
    g2 = mb.FlatGraph.build(sp, np.arange(P['n']), P['R'], P['alpha'], P['ef_c'], P['seeds'][0])
    a1, i1 = g.to_csr()
    a2, i2 = g2.to_csr()
    out['deterministic'] = bool(np.array_equal(a1, a2) and np.array_equal(i1, i2) and np.array_equal(g.entries, g2.entries))
    h = hashlib.sha256()
    h.update(a1.astype(np.int64).tobytes())
    h.update(i1.astype(np.int32).tobytes())
    h.update(np.asarray(g.entries, dtype=np.int64).tobytes())
    out['adjacency_sha256'] = h.hexdigest()
    A, B, side, seeds = _merge_setup(P)
    gA = mb.FlatGraph.build(sp, A, P['R'], P['alpha'], P['ef_c'], P['seg_seeds'][0])
    gB = mb.FlatGraph.build(sp, B, P['R'], P['alpha'], P['ef_c'], P['seg_seeds'][1])
    gu = mb.union_graphs(gA, gB)
    assert gu.n_edges() == gA.n_edges() + gB.n_edges()
    t0 = time.time()
    d = mb.closure_merge_batched(gu, side, seeds, gA, gB, P['ef_s'], 0)
    curve = metrics.eval_curve(gu, Q, gt, 10, tuple(P['efs']))
    out['merge'] = dict(dcs=int(d), edges=gu.n_edges(), mean_deg=gu.n_edges() / P['n'], wall_s=time.time() - t0,
                        edges_A=gA.n_edges(), edges_B=gB.n_edges(), curve=curve,
                        cost={str(t): metrics.interp_cost_at_recall(curve, t) for t in P['targets']})
    m1, m2 = gu.to_csr()
    hm = hashlib.sha256()
    hm.update(m1.astype(np.int64).tobytes())
    hm.update(m2.astype(np.int32).tobytes())
    out['merge_sha256'] = hm.hexdigest()
    # parallel closure (threads > 1) must reproduce the serial merge exactly: same adjacency, same dcs
    if getattr(mb, 'has_closure_threads', False):
        out['closure_threads'] = {}
        for T in (2, 4):
            gp = mb.union_graphs(gA, gB)
            dp = mb.closure_merge_batched(gp, side, seeds, gA, gB, P['ef_s'], 0, threads=T)
            p1, p2 = gp.to_csr()
            out['closure_threads'][T] = dict(dcs=int(dp), identical=bool(np.array_equal(p1, m1) and np.array_equal(p2, m2)),
                                             dcs_equal=int(dp) == int(d))
    return out


def aggregate_builds(builds, P):
    """Mean over seeds of edges, dcs, and the (recall, dcs) curve; cost interpolated on the mean curve."""
    curves = np.array([[c[:3] for c in b['curve']] for b in builds], dtype=float)   # seeds x efs x (ef, r, dcs)
    mean_curve = [(int(P['efs'][i]), float(curves[:, i, 1].mean()), float(curves[:, i, 2].mean())) for i in range(len(P['efs']))]
    return dict(dcs=float(np.mean([b['dcs'] for b in builds])), edges=float(np.mean([b['edges'] for b in builds])),
                mean_deg=float(np.mean([b['edges'] for b in builds])) / P['n'],
                wall_s=float(np.sum([b['wall_s'] for b in builds])), curve=mean_curve,
                cost={str(t): metrics.interp_cost_at_recall(mean_curve, t) for t in P['targets']},
                dcs_per_seed=[b['dcs'] for b in builds], edges_per_seed=[b['edges'] for b in builds])


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12)


def compare(ref, har, P):
    rows = []   # (name, proto, harness, rel diff, tol, ok)
    fails = []

    flagged = []

    def info(name, p, h):
        # informational: printed, flagged (not failed) when the relative difference exceeds cost_info
        d = rel(h, p)
        rows.append((name, p, h, d, float('nan'), d <= TOL['cost_info'], False))
        if d > TOL['cost_info']:
            flagged.append(name)

    def chk(name, p, h, tol, absolute=False):
        dlt = abs(h - p) if absolute else rel(h, p)
        ok = dlt <= tol
        rows.append((name, p, h, dlt, tol, ok, absolute))
        if not ok:
            fails.append(name)

    ns = len(P['seeds'])
    chk(f'build edges (mean/{ns})', ref['build']['edges'], har['build']['edges'], TOL['edges'])
    chk('build mean degree', ref['build']['mean_deg'], har['build']['mean_deg'], TOL['mean_deg'], absolute=True)
    chk(f'build dcs (mean/{ns})', ref['build']['dcs'], har['build']['dcs'], TOL['build_dcs'])
    for (e, rp, cp), (_, rh, ch) in zip(ref['build']['curve'], har['build']['curve']):
        chk(f'build dcs at ef={e}', cp, ch, TOL['ef_dcs'])
    for t in P['targets']:
        info(f'build dcs@{t} (info)', ref['build']['cost'][str(t)], har['build']['cost'][str(t)])
    chk('merge dcs', ref['merge']['dcs'], har['merge']['dcs'], TOL['merge_dcs'])
    chk('merge edges', ref['merge']['edges'], har['merge']['edges'], TOL['edges'])
    for (e, rp, cp, *_), (_, rh, ch, *_) in zip(ref['merge']['curve'], har['merge']['curve']):
        chk(f'merge dcs at ef={e}', cp, ch, TOL['ef_dcs'])
    for t in P['targets']:
        info(f'merge dcs@{t} (info)', ref['merge']['cost'][str(t)], har['merge']['cost'][str(t)])
    print(f"\n{'metric':24s} {'prototype':>14s} {'harness':>14s} {'diff':>9s} {'tol':>7s}  ok")
    for name, p, h, d, tol, ok, absolute in rows:
        ds = f'{d:9.3f}' if absolute else f'{100*d:8.2f}%'
        ts = ('%7.2f' % tol) if absolute else (f'{100*tol:6.0f}%' if tol == tol else '   -   ')
        flag = 'OK' if ok else ('FLAG' if '(info)' in name else 'FAIL')
        print(f'{name:24s} {p:14,.1f} {h:14,.1f} {ds} {ts}  {flag}')
    print(f"{'wall builds (s)':24s} {ref['build']['wall_s']:14.1f} {har['build']['wall_s']:14.2f}")
    print('build dcs per seed   proto', ', '.join(f'{d:,.0f}' for d in ref['build']['dcs_per_seed']),
          '| harness', ', '.join(f'{d:,.0f}' for d in har['build']['dcs_per_seed']))
    print(f"{'wall merge+eval (s)':24s} {ref['merge']['wall_s']:14.1f} {har['merge']['wall_s']:14.2f}")
    print(f'\nef sweep, mean over {ns} seeds (ef, recall, dcs):')
    for (e, rp, cp, *_), (_, rh, ch, *_) in zip(ref['build']['curve'], har['build']['curve']):
        print(f'  ef={e:4d}  proto r={rp:.4f} dcs={cp:8.1f}   harness r={rh:.4f} dcs={ch:8.1f}  ({100*rel(ch, cp):+.2f}%)')
    print('\ndeterminism (same seed twice -> identical adjacency):', 'OK' if har['deterministic'] else 'FAIL')
    print(f"seed-{P['seeds'][0]} adjacency sha256 (indptr+indices+entries): {har['adjacency_sha256']}")
    if not har['deterministic']:
        fails.append('determinism')
    print(f"closure merge adjacency sha256 (threads=1): {har.get('merge_sha256')}")
    for T, r in (har.get('closure_threads') or {}).items():
        ok = r['identical'] and r['dcs_equal']
        print(f"closure threads={T}: adjacency identical={r['identical']} dcs equal={r['dcs_equal']} -> {'OK' if ok else 'FAIL'}"
              f" (openmp={getattr(__import__('mergebench'), 'has_openmp', None)})")
        if not ok:
            fails.append(f'closure threads={T}')
    if flagged:
        print('informational differences > %d%%: %s' % (100 * TOL['cost_info'], ', '.join(flagged)))
    return fails


def load_reference(X, Q, gt, P, regen=False):
    if not regen and os.path.exists(REF_PATH):
        ref = json.load(open(REF_PATH))
        if ref.get('params') == P:
            print(f'using cached prototype reference {REF_PATH}')
            return ref['prototype']
        print('cached reference has different parameters; regenerating')
    print('running the Python prototype (a few minutes) ...', flush=True)
    t0 = time.time()
    ref = run_prototype(X, Q, gt, P)
    print(f'prototype done in {time.time() - t0:.0f}s; cached to {REF_PATH}')
    json.dump({'params': P, 'prototype': ref, 'generated': time.strftime('%Y-%m-%d %H:%M:%S')},
              open(REF_PATH, 'w'), indent=1)
    return ref


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default=os.path.join(ROOT, 'data'))
    ap.add_argument('--regen', action='store_true', help='recompute the prototype reference')
    a = ap.parse_args(argv)
    P = dict(PARAMS)
    X, Q, gt, _ = datasets.load(P['src'], P['n'], P['nq'], data_root=a.data_root)
    Q = Q[:P['nq']]
    gt = gt[:P['nq']]
    ref = load_reference(X, Q, gt, P, a.regen)
    t0 = time.time()
    har = run_harness(X, Q, gt, P)
    print(f'harness done in {time.time() - t0:.1f}s')
    fails = compare(ref, har, P)
    if fails:
        print('\nPARITY FAILED:', ', '.join(fails))
        return 1
    print('\nPARITY OK')
    return 0


def test_parity():
    assert main([]) == 0


if __name__ == '__main__':
    sys.exit(main())
