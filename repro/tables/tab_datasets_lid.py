"""Paper Table 4 (tab:datasets; paper source tab2_datasets.tex, not shipped): the d and LID columns.
LID = `lid_mle_k20` (MLE, k=20, 10K sample) and d = `dim` (or `d`) of results/A/datasets/*.json.
n, Type and Metric are dataset facts (not stored in these JSONs) and are printed as text, not checked.
Usage: python3 tab_datasets_lid.py [results/A]"""
import sys

from _common import fmt, load, print_table, results_root

# (row label, n, type, metric, [LID JSON files; several = 'a / b' in the paper])
ROWS = [
    ('SIFT1M', '1M', 'fp32', 'L2', ['datasets/sift1m_n1000000.json']),
    ('GIST1M', '1M', 'fp32', 'L2', ['datasets/gist1m_n1000000.json']),
    ('DEEP1M', '1M', 'fp32', 'angular', ['datasets/deep1m_n1000000_lid.json']),
    ('GloVe-100', '1.18M', 'fp32', 'angular', ['datasets/glove100_n1183514_lid.json']),
    ('BigANN-10M / 100M', '10M / 100M', 'uint8', 'L2',
     ['datasets/bigann10m_n10000000_lid.json', 'datasets/bigann100m_n100000000_lid.json']),
    ('DEEP-100M', '100M', 'fp32', 'L2', ['datasets/deep100m_n100000000_lid.json']),
    # MS MARCO: one LID from a 200K-passage source sample, shown once for the 10M / 100M row
    ('MS MARCO-10M / 100M', '10M / 100M', 'fp16', 'cosine', ['datasets/msmarco21_cohere1024_n200000.json']),
]


def compute(root):
    """{(row, column): string} for the checked columns d and LID."""
    out = {}
    for name, _n, _t, _m, files in ROWS:
        js = [load(root, f) for f in files]
        lids = [fmt(j.get('lid_mle_k20'), 1) if j else 'MISSING' for j in js]       # LID column
        dims = {str(j.get('dim', j.get('d'))) if j else 'MISSING' for j in js}       # d column
        out[(name, 'd')] = ' / '.join(sorted(dims))
        out[(name, 'LID')] = ' / '.join(lids)
    return out


def main():
    root = results_root(sys.argv)
    v = compute(root)
    rows = [[name, n, v[(name, 'd')], t, m, v[(name, 'LID')]] for name, n, t, m, _ in ROWS]
    print('Table tab:datasets (n, Type, Metric: dataset facts, not from JSON)')
    print_table(['Dataset', 'n', 'd', 'Type', 'Metric', 'LID'], rows)


if __name__ == '__main__':
    main()
