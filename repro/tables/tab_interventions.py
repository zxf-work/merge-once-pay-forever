"""Paper Table 7 (tab:interventions; paper source tab4_interventions.tex, not shipped): fraction of the excess H-1 removed by repairs
after five sequential merges. recovery = (H0 - H_after) / (H0 - 1), H = dcs at matched recall vs a fresh graph.
Inputs (all under results/A/cluster/diag/):
  Closure SIFT1M : diag_sift1m_seqR5_closure_r5.json (diagnosis D.1).
                   H0 from ['merged']['curve'] vs ['fresh']['curve']; repairs from ['interventions'][k]['curve'].
  HM / HM-port   : diagD_sift1m_seqR5_ext_{hm_merge,hm_es}.json and
                   gist_rerun/diagD_gist1m_seqR5_ext_{hm_merge,hm_es}.json (the GIST1M rerun), round 5:
                   ['per_round']['5']['merged'|'fresh']['curve'], ['per_round']['5']['interventions'][k]['curve'].
                   Every column at recall 0.9, as the caption states (the SIFT1M runs' primary target was 0.95;
                   the curves cover 0.9).
Row -> intervention key: exact cross-segment neighbours = 'a' (closure) / 'a=' (HNSW, degree-preserving);
merge-made cross edges = 'b:merge_cross'; random edges = 'c'; newest segment = 'd_last'; oldest = 'd_oldest'.
Stored values ('H', 'recovery') are cross-checked against the recomputation (NOTE lines on stderr).
Usage: python3 tab_interventions.py [results/A]"""
import sys

from _common import H, crosscheck, fmt, load, print_table, results_root

D = 'cluster/diag/'
# column -> (file, operator-JSON layout, recall target)
COLS = {'Closure SIFT1M': (D + 'diag_sift1m_seqR5_closure_r5.json', 'flat', 0.9),
        'HM SIFT1M': (D + 'diagD_sift1m_seqR5_ext_hm_merge.json', 'ext', 0.9),
        'HM GIST1M': (D + 'gist_rerun/diagD_gist1m_seqR5_ext_hm_merge.json', 'ext', 0.9),
        'HM-port SIFT1M': (D + 'diagD_sift1m_seqR5_ext_hm_es.json', 'ext', 0.9),
        'HM-port GIST1M': (D + 'gist_rerun/diagD_gist1m_seqR5_ext_hm_es.json', 'ext', 0.9)}
# row -> intervention key for (flat closure, HNSW ext); None = not run ('--')
ROWS = [('Exact cross-segment neighbours', 'a', 'a='),
        ('Replace only merge-made cross edges', None, 'b:merge_cross'),
        ('Random edges up to fresh degree', 'c', 'c'),
        ('Re-insert newest segment', 'd_last', 'd_last'),
        ('Re-insert oldest segment', 'd_oldest', 'd_oldest')]


def column(root, col, target=None):
    f, kind, t = COLS[col]
    t = target or t
    j = load(root, f)
    if j is None:
        return None
    blk = j if kind == 'flat' else j['per_round']['5']
    h0 = H(blk['merged']['curve'], blk['fresh']['curve'], t)
    crosscheck(f'{col} H0@{t}', h0, blk['merged']['H'][str(t)])
    res = {'H before': fmt(h0)}
    for row, kflat, kext in ROWS:
        k = kflat if kind == 'flat' else kext
        iv = blk['interventions'].get(k) if k else None
        if k is None:
            res[row] = '--'
        elif iv is None:
            res[row] = 'MISSING'
        else:
            rec = (h0 - H(iv['curve'], blk['fresh']['curve'], t)) / (h0 - 1)
            crosscheck(f'{col} {k} recovery@{t}', rec, iv['recovery'][str(t)])
            res[row] = fmt(rec)
    return res


def compute(root):
    out = {}
    for col in COLS:
        c = column(root, col)
        for row in ['H before'] + [r[0] for r in ROWS]:
            out[(row, col)] = c[row] if c else 'MISSING'
    return out


def main():
    root = results_root(sys.argv)
    v = compute(root)
    names = ['H before'] + [r[0] for r in ROWS]
    print('Table tab:interventions (recall 0.9)')
    print_table(['Intervention'] + list(COLS), [[r] + [v[(r, c)] for c in COLS] for r in names])
    # Diagnostic: the SIFT1M runs' primary target was 0.95; show those columns at 0.95 for comparison.
    print('\nDiagnostic (not in the paper table): SIFT1M columns at recall 0.95')
    d = {c: column(root, c, 0.95) for c in ('Closure SIFT1M', 'HM SIFT1M', 'HM-port SIFT1M')}
    print_table(['Intervention'] + list(d), [[r] + [(d[c] or {}).get(r, 'MISSING') for c in d] for r in names])


if __name__ == '__main__':
    main()
