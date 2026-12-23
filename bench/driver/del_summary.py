"""Summarise / validate lifecycle_del.py outputs: H_r recomputed from the raw curves (must equal the logged H_r), recall
reach, H@0.9 per round, D_R, merge CPU / fresh CPU, and per-operator delete bookkeeping. Usage: del_summary.py files..."""
import json
import sys
import os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.driver import metrics  # noqa: E402

OPS = ('insert', 'closure', 'closure_search', 'hnsw_insert', 'lucene_rule', 'lucene_reinsert', 'hnsw_separate')


def main(files, t='0.9'):
    tt = float(t)
    bad = 0
    for f in files:
        d = json.load(open(f))
        if 'finished' not in d:
            print(f'{os.path.basename(f)}: NOT FINISHED')
            continue
        print(f"\n## {d['tag']}  (p={d['del_frac']}, {d['pattern']}, update={d['update']}, consolidate={d['consolidate']}; "
              f"live per round {[w['live_after'] for w in d['workload']]})")
        for op in OPS:
            if op not in d['operators']:
                continue
            rows = d['operators'][op]['rounds']
            kind = 'flat' if op in ('insert', 'closure') else 'hnsw'
            hs, extra = [], []
            for rw in rows:
                ref = d['fresh'][f"{kind}_r{rw['round']}"]['ev']
                h = metrics.interp_cost_at_recall(rw['ev']['curve'], tt) / metrics.interp_cost_at_recall(ref['curve'], tt)
                if not (abs(h - rw['H_r'][t]) < 1e-9 or (np.isnan(h) and np.isnan(rw['H_r'][t]))):
                    bad += 1
                    print('  MISMATCH', op, rw['round'], h, rw['H_r'][t])
                if max(c[1] for c in rw['ev']['curve']) < 0.99 or max(c[1] for c in ref['curve']) < 0.99:
                    print('  low recall reach', op, rw['round'])
                hs.append(h)
            last = rows[-1]
            if op == 'insert':
                extra = f"consolidate dcs/merge dcs={last['consolidate']['dcs'] / max(last['merge_dcs'], 1):.2f} isolated={last['consolidate']['n_isolated']}"
            elif op == 'closure':
                extra = f"isolated A/B={last['consolidate_A']['n_isolated']}/{last['consolidate_B']['n_isolated']}"
            elif op == 'hnsw_insert':
                extra = f"tombstones left={last['n_deleted_after']} elements={last['n_elements']}"
            elif op in ('lucene_rule', 'lucene_reinsert'):
                L = last.get('lucene', {})
                extra = f"path={last['lucene_path']} joinset={L.get('join_set')} flagged L0={L.get('flagged_by_level', [0])[0]} isolated={L.get('isolated')} repair dcs/merge dcs={L.get('dcs_repair', 0) / max(last['merge_dcs'], 1):.2f}"
            elif op == 'hnsw_separate':
                extra = f"indexes={last['n_indexes']} tombstones={last['n_deleted_after']}"
            cpu = [rw['merge_cpu_over_fresh'] for rw in rows]
            print(f"  {op:14s} H@{t} " + ' '.join(f'{h:.3f}' for h in hs) + f"  D_R={np.nanmean(np.array(hs) - 1):+.3f}"
                  f"  cpu/fresh r1..: " + ' '.join(f'{c:.2f}' for c in cpu) + f"  | {extra}")
    print(f'\nvalidation mismatches: {bad}')


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--t=')]
    t = next((a[4:] for a in sys.argv[1:] if a.startswith('--t=')), '0.9')
    main(args, t)
