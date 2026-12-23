"""Paper table tab:cost: per-operator cost of the fifth merge (16.7M vectors into 83.3M) at BigANN-100M, sequential
history of five merges, and H at recall 0.9 after five merges.
Every ratio divides by the 64-thread rebuild of the operator's OWN graph family built in the SAME job (flat:
fresh_refs['5']; HNSW: fresh_refs['5'] or fresh.hnsw_r5). The same build takes 864-1,903 s of wall-clock in different
jobs, so a rebuild from another job is not a usable time baseline.
Columns:
  threads  merge threads: lifecycle runs = args.threads (64), except Closure: rounds[4].closure_threads_used when the
           harness recorded it (64), else 1 (the serial Closure run; its merge CPU-s equals its wall-clock);
           HM / HM-port: rounds[4].threads; JoinPath: args.threads (concurrent join).
  wall     merge_wall_s of the fifth merge / wall-clock of the same job's own-family rebuild.
  dcs      merge_dcs / the same rebuild's distance computations (flat about 1,621 G; HNSW about 331 G).
  CPU      merge_cpu_s / the same rebuild's CPU-seconds.
  H        H at recall 0.9 after five merges (flat: shared entry vertex, H_r_medoid; HNSW family: H_r).
Usage: python3 tab_cost.py [results/A] [--latex]  (--latex prints the table as LaTeX)"""
import sys

from _common import fmt, load, print_table, results_root

B = 'cluster/'
ROWS = [  # (row label, file, format, family)
    ('JoinPath, width 48', B + 'big_bigann100m_sequential_R5_lucene_rule.json', 'del', 'hnsw'),
    ('JoinPath, width 96', B + 'big_bigann100m_sequential_R5_lucene_rule_b96.json', 'del', 'hnsw'),
    ('Ins-hnsw', B + 'big/big_bigann100m_sequential_R5_hnsw_insert.json', 'life', 'hnsw'),
    ('Ins-flat', B + 'big/big_bigann100m_sequential_R5_insert.json', 'life', 'flat'),
    ('Closure', B + 'pc64_bigann100m_sequential_R5_closure.json', 'life', 'flat'),
    ('Closure, serial', B + 'big/big_bigann100m_sequential_R5_closure.json', 'life', 'flat'),
    ('HM', B + 'f2ext/f2ext_bigann100m_sequential_R5_hm_merge.json', 'ext', 'hnsw'),
    ('HM-port (serial)', B + 'f2ext/f2ext_bigann100m_sequential_R5_hm_es.json', 'ext', 'hnsw'),
]
COLS = ['threads', 'wall', 'dcs', 'CPU', 'H']
T = '0.9'


def sig2(x):
    """Two significant digits, fixed-point (0.122 -> 0.12, 0.0598 -> 0.060)."""
    if x >= 0.1:
        return f'{x:.2f}'
    return f'{x:.3f}' if x >= 0.01 else f'{x:.4f}'


def raw(root):
    out = {}
    for name, f, kind, fam in ROWS:
        d = load(root, f)
        if kind == 'del':
            r = d['operators']['lucene_rule']['rounds'][4]; ref = d['fresh']['hnsw_r5']
            thr = d['args']['threads']
            dcs_ref, cpu_ref, wall_ref, h = ref['build_dcs'], ref['build_cpu_s'], ref['build_wall_s'], r['H_r'][T]
        else:
            r = d['rounds'][4]; ref = d['fresh_refs']['5']
            dcs_ref = ref.get('dcs', ref.get('build_dcs')); cpu_ref = ref.get('cpu_s', ref.get('build_cpu_s'))
            wall_ref = ref.get('wall_s', ref.get('build_wall_s'))
            if kind == 'ext':
                thr = r['threads']
            elif d['operator'] == 'closure':
                thr = r.get('closure_threads_used', 1)
            else:
                thr = d['args']['threads']
            h = r['H_r_medoid' if fam == 'flat' else 'H_r'][T]
        assert r['round'] == 5
        out[name] = dict(threads=thr, wall=r['merge_wall_s'] / wall_ref, dcs=r['merge_dcs'] / dcs_ref,
                         CPU=r['merge_cpu_s'] / cpu_ref, H=h, wall_ref=wall_ref)
    return out


def compute(root):
    out = {}
    for name, v in raw(root).items():
        out[(name, 'threads')] = str(v['threads'])
        out[(name, 'wall')] = fmt(v['wall'])
        out[(name, 'dcs')] = sig2(v['dcs'])
        out[(name, 'CPU')] = sig2(v['CPU'])
        out[(name, 'H')] = fmt(v['H'])
    return out


def latex(root):
    v = compute(root)
    L = [r'\begin{table}[t]', r'\centering', r'\small',
         r"\caption{One merge at BigANN-100M: the fifth merge (16.7M into 83.3M vectors) over the 64-thread rebuild of "
         r"the same job and graph family, in wall-clock, distance computations and CPU-seconds. $H$: at recall 0.9 "
         r"after five merges.}",
         r'\label{tab:cost}', r'\begin{tabular}{@{}lrrrrr@{}}', r'\toprule',
         r'Operator & Threads & Wall & Dist.\ comp. & CPU & $H$ \\', r'\midrule']
    for name, *_ in ROWS:
        L.append(f"{name} & {v[(name, 'threads')]} & {v[(name, 'wall')]} & {v[(name, 'dcs')]} & {v[(name, 'CPU')]} & "
                 f"{v[(name, 'H')]} \\\\")
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(L)


def main():
    args = [a for a in sys.argv if a != '--latex']
    root = results_root(args)
    if '--latex' in sys.argv:
        print(latex(root))
        return
    v = compute(root)
    rows = [[n] + [v[(n, c)] for c in COLS] for n, *_ in ROWS]
    print('Table tab:cost (BigANN-100M, fifth merge; wall, dcs and CPU / the same job\'s 64-thread rebuild of the '
          'operator\'s own graph family; H at recall 0.9 after five merges)')
    print_table(['Operator'] + COLS, rows)
    for n, w in sorted((n, x['wall_ref']) for n, x in raw(root).items()):
        print(f'  rebuild wall-clock in the job of {n}: {w:,.0f} s')


if __name__ == '__main__':
    main()
