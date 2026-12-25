"""Check every plotted value of the paper figures against the result JSONs (python3 stdlib only).

Each figure script writes <out>/<figure>.values.json next to the PDF: a list of {label, value, spec}. This script
re-reads the result JSONs itself and evaluates each spec with its own code (it shares nothing with the plot scripts),
then asserts |value - recomputed| <= 1e-9 * max(1, |recomputed|). It prints one line per mismatch, a pass count, and
exits non-zero on any mismatch or missing sidecar.

Spec language (file paths are relative to the results root, recall target 0.9):
  ['get', file, [k1, k2, ...]]          json[k1][k2]...  (list indices are ints)
  ['ratio', specA, specB]               A / B
  ['min', [spec, ...]], ['max', [...]]  min / max over the specs (seed ranges)
  ['median', [spec, ...]]               median over the specs (mean of the two middle values for an even count)
  ['DR', file, [path to rounds], key]   mean over rounds of (round[key]['0.9'] - 1), rounds without a finite value skipped
  ['cumdcs_del', file, op, fam]         sum(op rounds merge_dcs) / sum(fresh['<fam>_r<round>'].build_dcs)
  ['cumdcs_del_final', file, op, fam]   sum(op rounds merge_dcs) / fresh['<fam>_r<last round>'].build_dcs
  ['c5', target, section, run, col]     column `col` of row `run` in section `section` of the output of
                                        bench/driver/c5_breakeven.py <target> <results root> (re-run here)
  ['rho', target, fileA, fileB, key]    break-even queries per inserted vector between the lifecycle records of a
                                        robust operator A and a cheaper one B, recomputed here without the driver:
                                        (sum A merge_dcs - sum B merge_dcs) / sum(B round[key] - A round[key]) /
                                        (n / (n_merges + 1)); every one of the n_merges events must have a finite
                                        cost on both sides; the unmerged baseline (hnsw_separate) has no merge cost;
                                        rounded to three significant digits, as the derived table prints it

Usage (from the package root): python3 repro/check_figures.py [results_root=results/A] [figures_dir=figures]"""
import json
import math
import os
import subprocess
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else 'results/A'
FIGS = sys.argv[2] if len(sys.argv) > 2 else 'figures'
NAMES = ['fig1_trajectories', 'fig2_cost_frontier', 'fig3_beam_coverage', 'fig4_param_grid', 'fig5_breakeven',
         'fig6_deletes']
T = '0.9'
_json, _c5 = {}, {}


def js(rel):
    if rel not in _json:
        with open(os.path.join(ROOT, rel)) as f:
            _json[rel] = json.load(f)
    return _json[rel]


def walk(x, path):
    for k in path:
        x = x[k]
    return x


def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def c5_table(target):
    if target not in _c5:
        pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        txt = subprocess.run([sys.executable, os.path.join(pkg, 'bench/driver/c5_breakeven.py'), target, ROOT],
                             check=True, capture_output=True, text=True).stdout
        secs, cur = {}, None
        for line in txt.splitlines():
            if line.startswith('###'):
                cur = line.strip(); secs[cur] = {}
            elif cur and line.startswith('| ') and not line.startswith('| run'):
                cells = [c.strip() for c in line.strip().strip('|').split('|')]
                secs[cur][cells[0]] = cells[1:]
        _c5[target] = secs
    return _c5[target]


def ev(spec):
    op = spec[0]
    if op == 'get':
        return float(walk(js(spec[1]), spec[2]))
    if op == 'ratio':
        return ev(spec[1]) / ev(spec[2])
    if op == 'min':
        return min(ev(s) for s in spec[1])
    if op == 'max':
        return max(ev(s) for s in spec[1])
    if op == 'mean':
        v = [ev(s) for s in spec[1]]
        return sum(v) / len(v)
    if op == 'median':
        v = sorted(ev(s) for s in spec[1]); n = len(v)
        return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0
    if op == 'DR':
        rounds = walk(js(spec[1]), spec[2]); key = spec[3]
        hs = [r[key][T] for r in rounds if isinstance(r.get(key), dict) and finite(r[key].get(T))]
        if not hs:
            raise ValueError('no rounds with a value')
        return sum(h - 1.0 for h in hs) / len(hs)
    if op == 'cumdcs_del':
        d = js(spec[1]); rs = d['operators'][spec[2]]['rounds']
        return sum(r['merge_dcs'] for r in rs) / sum(d['fresh'][f"{spec[3]}_r{r['round']}"]['build_dcs'] for r in rs)
    if op == 'cumdcs_del_final':
        d = js(spec[1]); rs = d['operators'][spec[2]]['rounds']
        last = max(r['round'] for r in rs)
        return sum(r['merge_dcs'] for r in rs) / d['fresh'][f"{spec[3]}_r{last}"]['build_dcs']
    if op == 'rho':
        t, A, B, key = spec[1], js(spec[2]), js(spec[3]), spec[4]
        events = A['n_merges']
        if B['n_merges'] != events or A['n_segments'] != events + 1 or A['n'] != B['n']:
            raise ValueError('records describe different histories')
        ra = {r['round']: r for r in A['rounds']}; rb = {r['round']: r for r in B['rounds']}
        saving = extra = 0.0
        for k in range(1, events + 1):
            qa, qb = ra[k][key][t], rb[k][key][t]
            if not (finite(qa) and finite(qb)):
                raise ValueError(f'event {k} has no cost at recall {t}')
            saving += ra[k]['merge_dcs'] - (0.0 if B['operator'] == 'hnsw_separate' else rb[k]['merge_dcs'])
            extra += qb - qa
        return float('%.3g' % (saving / extra / (A['n'] / (events + 1.0))))   # the derived table keeps 3 digits
    if op == 'c5':
        sec = [k for k in c5_table(spec[1]) if k.startswith(spec[2])]
        if len(sec) != 1:
            raise KeyError(f'section {spec[2]}')
        return float(c5_table(spec[1])[sec[0]][spec[3]][spec[4]])
    raise ValueError(f'unknown spec op {op}')


def main():
    npass = nfail = 0
    for name in NAMES:
        p = os.path.join(FIGS, f'{name}.values.json')
        if not os.path.exists(p):
            print(f'MISSING sidecar {p}'); nfail += 1; continue
        with open(p) as f:
            items = json.load(f)['items']
        fp = 0
        for it in items:
            try:
                ref = ev(it['spec'])
            except Exception as e:  # noqa: BLE001
                print(f'ERROR {name} | {it["label"]}: {type(e).__name__} {e}'); nfail += 1; continue
            v = it['value']
            if finite(v) and abs(v - ref) <= 1e-9 * max(1.0, abs(ref)):
                npass += 1; fp += 1
            else:
                print(f'MISMATCH {name} | {it["label"]}: plotted {v} vs JSON {ref}'); nfail += 1
        print(f'{name}: {fp}/{len(items)} values match')
    print(f'check_figures: {npass} passed, {nfail} failed')
    return 1 if nfail else 0


if __name__ == '__main__':
    sys.exit(main())
