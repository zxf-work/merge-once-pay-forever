"""Summarise the cluster re-timing of the published codes (lifecycle_ext.py --timing_only JSONs in results/A/cluster/f2time/).

Per (dataset, operator, threads): min/median/max over repetitions of cumulative merge CPU-s and wall-s, peak RSS, and the
per-repetition ratios cumulative merge CPU (wall) / hnswlib rebuild CPU (wall) at the same thread count and repetition
(fgim_mgraph also / FGIM's own rebuild). Sanity check: recall@10 at ef=100 at the final round vs the earlier cpu JSONs.
usage: python -I f2time_summary.py <f2time dir> <cpu results dir> [--md]
"""
import glob
import json
import os
import re
import statistics
import sys

RUNS = (('sift1m', 10), ('gist1m', 5))
OPS = ('hm_merge', 'hm_es', 'fgim_mgraph', 'hnsw_insert')


def mmm(xs, f='{:.0f}'):
    xs = [x for x in xs if x is not None]
    if not xs:
        return '-'
    return '/'.join(f.format(v) for v in (min(xs), statistics.median(xs), max(xs)))


def load(d, ds, R):
    out = {}
    for p in glob.glob(os.path.join(d, f'f2time_{ds}_sequential_R{R}_t*_rep*_*.json')):
        m = re.search(r'_t(\d+)_rep(\d+)_(\w+)\.json$', p)
        j = json.load(open(p))
        out[(m.group(3), int(m.group(1)), int(m.group(2)))] = j
    return out


def old_recall(xd, ds, R, op):
    p = os.path.join(xd, f'f2ext_{ds}_sequential_R{R}_{op}.json')
    if not os.path.exists(p):
        return None, None
    j = json.load(open(p))
    last = j['rounds'][-1]
    rec = next((c[1] for c in last['curve'] if c[0] == 100), None)
    ref = j.get('fresh_refs', {}).get(str(R)) or {}
    rref = next((c[1] for c in ref.get('curve', []) if c[0] == 100), None)
    fref = j.get('fresh_refs_fgim', {}).get(str(R)) or {}
    fr = next((c[1] for c in fref.get('curve', []) if c[0] == 100), None)
    return rec, (rref, fr)


def main():
    d, xd = sys.argv[1], sys.argv[2]
    for ds, R in RUNS:
        J = load(d, ds, R)
        if not J:
            continue
        reps = sorted({k[2] for k in J})
        threads = sorted({k[1] for k in J}, reverse=True)
        print(f'\n## {ds} R={R}  reps={reps}  machines={sorted({j.get("machine") for j in J.values()})}')
        failed = [k for k, j in J.items() if j.get('failed')]
        if failed:
            print('FAILED:', failed)
        print('| operator | threads | cum merge CPU-s | cum merge wall-s | peak RSS GB | CPU / rebuild CPU | wall / rebuild wall | recall@ef100 (cpu) |')
        print('|---|---|---|---|---|---|---|---|')
        for op in OPS + ('rebuild_hnsw', 'rebuild_fgim'):
            for t in threads:
                rows = [(r, J.get((op, t, r))) for r in reps]
                rows = [(r, j) for r, j in rows if j and not j.get('failed')]
                if not rows:
                    continue
                if op.startswith('rebuild'):
                    cpu = [j['build_cpu_s'] for _, j in rows]
                    wall = [j['build_wall_s'] for _, j in rows]
                    rss = [j['peak_rss_mb'] / 1024 for _, j in rows]
                    rc = [j['recall_check'] for _, j in rows]
                    _, (rh, rf) = old_recall(xd, ds, R, 'fgim_mgraph' if op == 'rebuild_fgim' else 'hm_merge')
                    old = rf if op == 'rebuild_fgim' else rh
                    print(f'| {op} | {t} | {mmm(cpu)} | {mmm(wall, "{:.1f}")} | {mmm(rss, "{:.1f}")} | 1 | 1 | {mmm(rc, "{:.4f}")} ({old}) |')
                    continue
                cpu = [j['cum_merge_cpu_s'] for _, j in rows]
                wall = [j['cum_merge_wall_s'] for _, j in rows]
                rss = [j['max_peak_rss_mb'] / 1024 for _, j in rows]
                rq, rw, rqf = [], [], []
                for r, j in rows:
                    for ref, acc in (('rebuild_hnsw', (rq, rw)), ('rebuild_fgim', (rqf, None))):
                        b = J.get((ref, t, r))
                        if b and not b.get('failed'):
                            acc[0].append(j['cum_merge_cpu_s'] / b['build_cpu_s'])
                            if acc[1] is not None:
                                acc[1].append(j['cum_merge_wall_s'] / b['build_wall_s'])
                rc = [j.get('recall_check', {}).get('recall') for _, j in rows]
                old, _ = old_recall(xd, ds, R, op)
                extra = f' (FGIM rebuild: {mmm(rqf, "{:.2f}")})' if op == 'fgim_mgraph' else ''
                print(f'| {op} | {t} | {mmm(cpu)} | {mmm(wall, "{:.1f}")} | {mmm(rss, "{:.1f}")} | {mmm(rq, "{:.2f}")}{extra} | '
                      f'{mmm(rw, "{:.2f}")} | {mmm(rc, "{:.4f}")} ({old}) |')
        # per-round detail at the median rep is in the JSONs; print the per-round CPU of rep 1 for reference
        for op in OPS:
            for t in threads:
                j = J.get((op, t, reps[0]))
                if j and not j.get('failed'):
                    print(f'  {op} t{t} rep{reps[0]} per-round CPU-s:', ' '.join(f'{x["merge_cpu_s"]:.1f}' for x in j['rounds']),
                          '| wall-s:', ' '.join(f'{x["merge_wall_s"]:.1f}' for x in j['rounds']),
                          '| threads used:', j['rounds'][0].get('threads'))
        loads = [x.get('load_avg') for j in J.values() for x in j.get('rounds', []) if x.get('load_avg')]
        if loads:
            print(f'  1-min load at merge start: {min(l[0] for l in loads):.1f}–{max(l[0] for l in loads):.1f}')


if __name__ == '__main__':
    main()
