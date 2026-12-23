"""Entry-point confound check for E5. Builds the 20K fresh graph and the
E5 insertion-merged and closure-merged graphs (same segments/seeds as exp/eab_e5_lifecycle.py), then
evaluates every graph from several entry choices: its own entry, the exact medoid of the live set,
and sampled medoids (the prototype's 5000-sample rule, several sample seeds)."""
import sys, os, json, argparse, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'bench', 'python')); sys.path.insert(0, ROOT)
import mergebench as mb
from bench.driver import datasets, metrics
ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=20000); ap.add_argument('--S', type=int, default=8)
ap.add_argument('--data_root', default='data'); ap.add_argument('--nq', type=int, default=500); ap.add_argument('--out', default=None)
a = ap.parse_args()
X, Q, gt, _ = datasets.load('sift1m', a.n, nq=a.nq, data_root=a.data_root)
n = a.n; sp = mb.Space(X)
rng = np.random.default_rng(5); perm = rng.permutation(n); segs = [np.sort(s) for s in np.array_split(perm, a.S)]
segg = [mb.FlatGraph.build(sp, s, 32, 1.2, 100, 100 + i) for i, s in enumerate(segs)]
gF = mb.FlatGraph.build(sp, np.arange(n), 32, 1.2, 100, 0)
acc = segg[0].copy()
for i in range(1, a.S): acc = mb.insert_merge(acc, segs[i], 100, 0)
gI = acc
# closure merge (same seeds as eab_e5)
acc = segg[0].copy(); acc_ids = segs[0]
for i in range(1, a.S):
    g = mb.union_graphs(acc, segg[i]); side = np.zeros(n, dtype=np.int8); side[segs[i]] = 1
    new_seeds = rng.choice(segs[i], max(1, int(0.05 * len(segs[i]))), replace=False)
    seeds = np.concatenate([rng.choice(acc_ids, max(1, int(0.05 * len(acc_ids))), replace=False), new_seeds])
    mb.closure_merge_batched_stats(g, side, seeds, acc, segg[i], 100, 0)
    acc = g; acc_ids = np.sort(np.concatenate([acc_ids, segs[i]]))
gC = acc
mean = X.mean(0); exact = int(np.argmin(((X - mean) ** 2).sum(1)))
def sampled_medoid(seed):
    r = np.random.default_rng(seed); samp = r.choice(n, 5000, replace=False)
    m = X[samp].mean(0); return int(samp[np.argmin(((X[samp] - m) ** 2).sum(1))])
entries = {'own': None, 'exact_medoid': [exact]}
for s in range(5): entries[f'sampled_medoid_s{s}'] = [sampled_medoid(s)]
d_to_mean = lambda i: float(np.sqrt(((X[i] - mean) ** 2).sum()))
print(f'exact medoid {exact} d={d_to_mean(exact):.1f}; sampled: ' + ', '.join(f'{v[0]} d={d_to_mean(v[0]):.1f}' for k, v in entries.items() if k.startswith('sampled')))
print('graph entries: fresh', list(gF.entries), 'insert', list(gI.entries), 'closure', list(gC.entries), 'seg0 medoid d=%.1f' % d_to_mean(gI.entries[0]))
res = {}
for gname, g in (('fresh', gF), ('insert_merge', gI), ('closure_merge', gC)):
    for ename, e in entries.items():
        curve = metrics.eval_curve(g, Q, gt, 10, (10, 20, 30, 50, 75, 100, 150, 200, 300), entries=e)
        cost, _ = metrics.costs_at(curve); res[f'{gname}/{ename}'] = {'curve': curve, 'cost': cost}
        print(f'{gname:14s} {ename:20s} dcs@0.9/0.95/0.99 = {cost["0.9"]:6.0f} {cost["0.95"]:6.0f} {cost["0.99"]:6.0f}   ef10 recall={curve[0][1]:.3f} dcs={curve[0][2]:.0f}', flush=True)
if a.out: json.dump(res, open(a.out, 'w'), indent=1)
