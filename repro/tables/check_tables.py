"""Run the five table scripts and compare every cell with the value printed in the paper.
Expected values are copied by hand from the paper source (not shipped): datasets = paper Table 3, capped = Table 4,
gpu = Table 5, interventions = Table 6, cost = Table 8 (also printed by tab_cost.py --latex).
Usage (from the package root): python3 repro/tables/check_tables.py results/A"""
import sys

import tab_capped
import tab_cost
import tab_datasets_lid
import tab_gpu
import tab_interventions
from _common import results_root

EXPECTED = {}

# Table 3 (datasets): d and LID
for name, d, lid in [('SIFT1M', '128', '19.5'), ('GIST1M', '960', '39.2'), ('DEEP1M', '96', '19.5'),
                     ('GloVe-100', '100', '36.5'), ('BigANN-10M / 100M', '128', '18.8 / 18.9'),
                     ('DEEP-100M', '96', '19.5'), ('MS MARCO-10M / 100M', '1024', '26.7')]:
    EXPECTED[('datasets', name, 'd')] = d
    EXPECTED[('datasets', name, 'LID')] = lid

# Table 5 (GPU)
for name, row in {'SIFT1M': ('1.12', '1.18', '1.11', '0.14--0.17', '0.99', '0.79--0.99'),
                  'GIST1M': ('1.17', '1.40', '1.34', '0.26--0.34', '0.97', '0.89--1.02'),
                  'BigANN-5M': ('1.03', '1.18', '1.25', '0.11--0.14', '0.99', '0.99--1.14')}.items():
    for col, v in zip(tab_gpu.COLS, row):
        EXPECTED[('gpu', name, col)] = v

# Table 4 (capped): H_tot (H_tot@0.99), H_seg (H_seg@0.99), H_mrg (H_mrg@0.99)
for key, row in {'10M (10) Ins-hnsw': ('3.73', '2.56', '3.65', '2.57', '1.02', '1.00'),
                 '10M (10) JoinPath': ('4.00', '2.89', '3.67', '2.55', '1.09', '1.14'),
                 '10M (10) HM': ('5.55', '4.16', '3.51', '2.50', '1.58', '1.67'),
                 '20M (5) Ins-hnsw': ('2.33', '1.89', '2.37', '1.88', '0.98', '1.00'),
                 '20M (5) JoinPath': ('2.62', '2.06', '2.49', '1.89', '1.05', '1.09'),
                 '20M (5) HM': ('4.20', '3.63', '2.33', '1.89', '1.80', '1.92')}.items():
    for col, v in zip(tab_capped.COLS, row):
        EXPECTED[('capped', key, col)] = v

# Table 6 (repairs; columns: Closure SIFT1M, HM SIFT1M, HM GIST1M, HM-port SIFT1M, HM-port GIST1M)
for row, vals in {'H before': ('1.95', '1.64', '1.42', '1.40', '1.74'),
                  'Exact cross-segment neighbours': ('0.76', '0.60', '0.95', '0.70', '0.51'),
                  'Replace only merge-made cross edges': ('--', '0.61', '0.99', '0.78', '0.51'),
                  'Random edges up to fresh degree': ('-0.06', '-0.18', '-0.09', '-0.67', '-0.47'),
                  'Re-insert newest segment': ('0.49', '0.39', '0.29', '0.44', '0.33'),
                  'Re-insert oldest segment': ('0.44', '0.40', '0.28', '0.39', '0.19')}.items():
    for col, v in zip(tab_interventions.COLS, vals):
        EXPECTED[('interventions', row, col)] = v

# Table 8 (cost): threads; wall, dcs and CPU / the same job's own-family rebuild; H@0.9 after 5 merges
for row, vals in {'JoinPath, width 48': ('64', '0.20', '0.12', '0.12', '1.08'),
                  'JoinPath, width 96': ('64', '0.25', '0.17', '0.18', '0.97'),
                  'Ins-hnsw': ('64', '0.16', '0.18', '0.16', '1.00'),
                  'Ins-flat': ('64', '0.17', '0.17', '0.17', '1.03'),
                  'Closure': ('64', '0.16', '0.060', '0.15', '1.73'),
                  'Closure, serial': ('1', '2.77', '0.060', '0.044', '1.73'),
                  'HM': ('64', '0.21', '0.033', '0.16', '1.80'),
                  'HM-port (serial)': ('1', '1.40', '0.061', '0.022', '1.62')}.items():
    for col, v in zip(tab_cost.COLS, vals):
        EXPECTED[('cost', row, col)] = v


def main():
    root = results_root(sys.argv)
    got = {}
    for tab, mod in (('datasets', tab_datasets_lid), ('gpu', tab_gpu), ('capped', tab_capped),
                     ('interventions', tab_interventions), ('cost', tab_cost)):
        for (row, col), v in mod.compute(root).items():
            got[(tab, row, col)] = v
    n_ok, bad = 0, []
    for k, exp in EXPECTED.items():
        g = got.get(k, 'MISSING')
        status = 'OK' if g == exp else ('MISSING' if 'MISSING' in g else 'MISMATCH')
        print(f'{status:8s} {k[0]:13s} {k[1]} | {k[2]}: paper {exp}, computed {g}')
        n_ok += status == 'OK'
        if status != 'OK':
            bad.append(k)
    print(f'\n{n_ok}/{len(EXPECTED)} cells OK, {len(bad)} not OK')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
