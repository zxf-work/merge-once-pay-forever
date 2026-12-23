"""Aggregate lifecycle (f2_*.json) and E5 (e5_*.json) results into tidy CSVs.

    python -m bench.driver.collect [--root results/A] [--out results/A/summary] [--md]

Writes <out>/f2_rounds.csv (one row per run x round; column `family` = f2|e5) and <out>/f2_runs.csv (one row
per run). --md prints the per-run table as markdown. Stdlib only. Robust to missing keys: E5 files hold
two operators (`rounds` = closure, `insert_rounds` = insert); lifecycle files hold one (`operator`);
`*_medoid` keys, merge_cpu_s, D_r, H_r (rounds without a fresh reference) may be absent -> empty cells.
H_own = native entries (JSON H_r), H_med = common medoid entry (H_r_medoid). For hnsw_* operators H_med
compares layer-0 graphs only (see lifecycle docs); H_own is the production number there.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os

TARGETS = ('0.9', '0.95', '0.99')
ROUND_COLS = (['family', 'file', 'machine', 'dataset', 'n', 'schedule', 'order', 'R', 'operator', 'label', 'round', 'size']
              + [f'H_own@{t}' for t in TARGETS] + [f'H_med@{t}' for t in TARGETS]
              + ['H_us_own@0.95', 'H_us_med@0.95', 'recall_ef50_own', 'recall_ef50_med',
                 'merge_dcs', 'merge_cpu_s', 'merge_wall_s', 'cum_dcs', 'cum_cpu_s', 'cum_wall_s',
                 'avg_degree', 'D_r', 'D_r_med', 'peak_rss_mb'])
RUN_COLS = ['family', 'file', 'machine', 'dataset', 'n', 'schedule', 'order', 'R', 'operator', 'label', 'n_rounds',
            'n_H_rounds', 'final_H_own@0.95', 'final_H_med@0.95', 'D_R', 'D_R_med', 'slope_H_med@0.95',
            'slope_H_own@0.95', 'failure_round_own', 'failure_round_med', 'cum_merge_dcs', 'cum_merge_cpu_s',
            'cum_merge_wall_s', 'fresh_build_dcs', 'fresh_build_wall_s', 'merge_over_fresh_dcs',
            'merge_over_fresh_wall', 'final_avg_degree']


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _get(d, *path):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


def recall_at_ef(curve, ef=50):
    """curve rows are [ef, recall, dcs, us]."""
    for row in curve or []:
        if len(row) >= 2 and row[0] == ef:
            return _f(row[1])
    return None


def mean_or_none(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def slope(xs, ys):
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
    if len(pts) < 2:
        return None
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den else None


def split_runs(d, path):
    """Yield (operator, label, rounds list, extra dict) for one JSON, E5 or lifecycle format."""
    base = os.path.basename(path)
    if 'operator' in d:                      # lifecycle format
        yield d['operator'], d.get('label'), d.get('rounds') or [], d
    elif 'insert_rounds' in d or base.startswith('e5_'):   # E5 format
        yield 'closure', 'proxy', d.get('rounds') or [], d
        if d.get('insert_rounds'):
            yield 'insert', 'reimplementation', d['insert_rounds'], d


def run_meta(d, path, family, operator, label, rounds):
    if family == 'e5':
        R = len(rounds) or (d.get('S', 0) - 1)
        schedule, order = 'sequential', 'random'
    else:
        R = d.get('n_merges') or len(rounds)
        schedule, order = d.get('schedule'), d.get('order')
    return {'family': family, 'file': os.path.basename(path), 'machine': d.get('machine'),
            'dataset': d.get('src'), 'n': d.get('n'), 'schedule': schedule, 'order': order, 'R': R,
            'operator': operator, 'label': label}


def fresh_refs_wall(d):
    return _f(_get(d, 'wall_s', 'fresh_build')) or _f(_get(d, 'configs', 'fresh_full', 'merge_wall_s'))


def process_file(path):
    with open(path) as fh:
        d = json.load(fh)
    family = 'e5' if os.path.basename(path).startswith('e5_') else 'f2'
    round_rows, run_rows = [], []
    for op, label, rounds, top in split_runs(d, path):
        meta = run_meta(d, path, family, op, label, rounds)
        run_D, run_Dm = [], []
        for x in rounds:
            hown = x.get('H_r') if isinstance(x.get('H_r'), dict) else {}
            hmed = x.get('H_r_medoid') if isinstance(x.get('H_r_medoid'), dict) else {}
            hus = x.get('H_r_us') if isinstance(x.get('H_r_us'), dict) else {}
            husm = x.get('H_r_us_medoid') if isinstance(x.get('H_r_us_medoid'), dict) else {}
            row = dict(meta, round=x.get('round'), size=x.get('size'))
            for t in TARGETS:
                row[f'H_own@{t}'] = _f(hown.get(t))
                row[f'H_med@{t}'] = _f(hmed.get(t))
            row['H_us_own@0.95'] = _f(hus.get('0.95'))
            row['H_us_med@0.95'] = _f(husm.get('0.95'))
            row['recall_ef50_own'] = recall_at_ef(x.get('curve'))
            row['recall_ef50_med'] = recall_at_ef(x.get('curve_medoid'))
            for k in ('merge_dcs', 'merge_cpu_s', 'merge_wall_s', 'cum_dcs', 'cum_cpu_s', 'cum_wall_s',
                      'avg_degree', 'peak_rss_mb'):
                row[k] = _f(x.get(k))
            round_rows.append(row)
        # D_r: running mean of (H-1) at 0.95 over rounds that have a reference; prefer the JSON's value
        h_own = [r['H_own@0.95'] for r in round_rows[-len(rounds):]] if rounds else []
        h_med = [r['H_med@0.95'] for r in round_rows[-len(rounds):]] if rounds else []
        for i, x in enumerate(rounds):
            r = round_rows[len(round_rows) - len(rounds) + i]
            jd = _f(_get(x, 'D_r', '0.95'))
            jdm = _f(_get(x, 'D_r_medoid', '0.95'))
            r['D_r'] = jd if jd is not None else mean_or_none([h - 1 for h in h_own[:i + 1] if h is not None])
            r['D_r_med'] = jdm if jdm is not None else mean_or_none([h - 1 for h in h_med[:i + 1] if h is not None])
        mine = round_rows[len(round_rows) - len(rounds):] if rounds else []
        run_rows.append(summarise(meta, mine, d, op))
    return round_rows, run_rows


def summarise(meta, rows, d, op):
    out = dict(meta)
    rs = [r['round'] for r in rows]
    out['n_rounds'] = len(rows)
    out['n_H_rounds'] = sum(r['H_own@0.95'] is not None or r['H_med@0.95'] is not None for r in rows)
    last = rows[-1] if rows else {}
    out['final_H_own@0.95'] = last.get('H_own@0.95')
    out['final_H_med@0.95'] = last.get('H_med@0.95')
    out['D_R'] = last.get('D_r')
    out['D_R_med'] = last.get('D_r_med')
    out['final_avg_degree'] = last.get('avg_degree')
    for key, col in (('H_med@0.95', 'slope_H_med@0.95'), ('H_own@0.95', 'slope_H_own@0.95')):
        pts = [(r['round'], r[key]) for r in rows if r[key] is not None]
        half = pts[len(pts) // 2:] if len(pts) >= 4 else pts[-max(2, len(pts) // 2):]
        out[col] = slope([p[0] for p in half], [p[1] for p in half]) if len(half) >= 2 else None
    for key, col in (('recall_ef50_own', 'failure_round_own'), ('recall_ef50_med', 'failure_round_med')):
        out[col] = next((r['round'] for r in rows if r[key] is not None and r[key] < 0.9), None)
    # cumulative merge cost vs one fresh build of the final live set
    cum_dcs = last.get('cum_dcs')
    cum_cpu = last.get('cum_cpu_s')
    cum_wall = last.get('cum_wall_s')
    cfg = _get(d, 'configs', f'{op}_final') or {}
    cum_dcs = cum_dcs if cum_dcs is not None else _f(cfg.get('merge_dcs'))
    cum_cpu = cum_cpu if cum_cpu is not None else _f(cfg.get('merge_cpu_s'))
    cum_wall = cum_wall if cum_wall is not None else _f(cfg.get('merge_wall_s'))
    fd = _f(d.get('fresh_build_dcs')) or _f(_get(d, 'configs', 'fresh_full', 'merge_dcs'))
    fw = fresh_refs_wall(d)
    out['cum_merge_dcs'], out['cum_merge_cpu_s'], out['cum_merge_wall_s'] = cum_dcs, cum_cpu, cum_wall
    out['fresh_build_dcs'], out['fresh_build_wall_s'] = fd, fw
    out['merge_over_fresh_dcs'] = cum_dcs / fd if cum_dcs is not None and fd else None
    out['merge_over_fresh_wall'] = cum_wall / fw if cum_wall is not None and fw else None
    return out


def collect(root):
    paths = sorted(set(glob.glob(os.path.join(root, '**', 'f2_*.json'), recursive=True)
                       + glob.glob(os.path.join(root, '**', 'e5_*.json'), recursive=True)))
    rounds, runs = [], []
    for p in paths:
        if os.sep + 'summary' + os.sep in p:
            continue
        try:
            a, b = process_file(p)
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f'warning: skipped {p}: {e!r}')
            continue
        rounds += a
        runs += b
    return rounds, runs


def write_csv(path, cols, rows):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({c: ('' if r.get(c) is None else r.get(c)) for c in cols})


def _fmt(v):
    if v is None or v == '':
        return ''
    if isinstance(v, float):
        return f'{v:.3g}'
    return str(v)


def markdown(runs, cols=('dataset', 'n', 'schedule', 'R', 'operator', 'label', 'final_H_own@0.95',
                         'final_H_med@0.95', 'D_R', 'slope_H_med@0.95', 'failure_round_own',
                         'merge_over_fresh_dcs')):
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for r in sorted(runs, key=lambda r: (str(r['dataset']), r['n'] or 0, str(r['schedule']), r['R'] or 0, str(r['operator']))):
        lines.append('| ' + ' | '.join(_fmt(r.get(c)) for c in cols) + ' |')
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', default='results/A')
    ap.add_argument('--out', default=None, help='default <root>/summary')
    ap.add_argument('--md', action='store_true', help='print the per-run markdown table')
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.root, 'summary')
    rounds, runs = collect(a.root)
    write_csv(os.path.join(out, 'f2_rounds.csv'), ROUND_COLS, rounds)
    write_csv(os.path.join(out, 'f2_runs.csv'), RUN_COLS, runs)
    print(f'{len(runs)} runs, {len(rounds)} round rows -> {out}/f2_rounds.csv, f2_runs.csv')
    if a.md:
        print(markdown(runs))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
