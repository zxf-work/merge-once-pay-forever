"""Paper Table 4 (tab:capped): capped tiered compaction on BigANN-100M (experiment E8).
Input: results/A/cluster/e8/e8_bigann100m_tc{10m,20m}_L40_{hnsw_insert,lucene_rule_b48}.json and
       results/A/cluster/e8/f2ext/e8_bigann100m_tc{10m,20m}_L40_hm_merge.json.
final_live_set is top-level, except in the lucene_rule files: ['operators']['lucene_rule']['final_live_set'].
All costs are dcs per query at matched recall, interpolated from curves under final_live_set:
  merged = ['merged']['separate']['curve']      (the k final merged segments, searched independently)
  segs   = ['fresh_segs']['separate']['curve']  (k fresh segments over the same partition)
  full   = ['fresh_full']['ev']['curve']        (one fresh graph over all 100M)
  H_tot = merged / full, H_seg = segs / full, H_ero = merged / segs   (stored: final_live_set.H.H_total etc. when present)
Columns: H_tot, H_seg and H_ero (the paper's H_mrg) at recall 0.9 and, in brackets, at 0.99.
Usage: python3 tab_capped.py [results/A]"""
import sys

from _common import H, crosscheck, fmt, load, print_table, results_root

ROWS = [('10M (10)', 'Ins-hnsw', 'cluster/e8/e8_bigann100m_tc10m_L40_hnsw_insert.json'),
        ('10M (10)', 'JoinPath', 'cluster/e8/e8_bigann100m_tc10m_L40_lucene_rule_b48.json'),
        ('10M (10)', 'HM', 'cluster/e8/f2ext/e8_bigann100m_tc10m_L40_hm_merge.json'),
        ('20M (5)', 'Ins-hnsw', 'cluster/e8/e8_bigann100m_tc20m_L40_hnsw_insert.json'),
        ('20M (5)', 'JoinPath', 'cluster/e8/e8_bigann100m_tc20m_L40_lucene_rule_b48.json'),
        ('20M (5)', 'HM', 'cluster/e8/f2ext/e8_bigann100m_tc20m_L40_hm_merge.json')]
COLS = ['H_tot', 'H_tot@0.99', 'H_seg', 'H_seg@0.99', 'H_ero', 'H_ero@0.99']


def compute(root):
    out = {}
    for cap, op, f in ROWS:
        key = f'{cap} {op}'
        j = load(root, f)
        # Ins-hnsw / HM files: top-level final_live_set; JoinPath (lucene_rule) files: operators.lucene_rule.final_live_set
        fl = (j.get('final_live_set') or j.get('operators', {}).get('lucene_rule', {}).get('final_live_set')) if j else None
        if not fl:
            out.update({(key, c): 'MISSING' for c in COLS})
            continue
        merged = fl['merged']['separate']['curve']
        segs = fl['fresh_segs']['separate']['curve']
        full = fl['fresh_full']['ev']['curve']
        stored = fl.get('H', {})
        for t, sfx in ((0.9, ''), (0.99, '@0.99')):
            tot, seg, ero = H(merged, full, t), H(segs, full, t), H(merged, segs, t)
            crosscheck(f'{key} H_total@{t}', tot, stored.get('H_total', {}).get(str(t)))
            crosscheck(f'{key} H_segments@{t}', seg, stored.get('H_segments', {}).get(str(t)))
            crosscheck(f'{key} H_erosion@{t}', ero, stored.get('H_erosion', {}).get(str(t)))
            out[(key, 'H_tot' + sfx)] = fmt(tot)
            out[(key, 'H_ero' + sfx)] = fmt(ero)
            out[(key, 'H_seg' + sfx)] = fmt(seg)
    return out


def main():
    v = compute(results_root(sys.argv))
    rows = []
    for cap, op, _ in ROWS:
        k = f'{cap} {op}'
        rows.append([cap, op, f"{v[(k, 'H_tot')]} ({v[(k, 'H_tot@0.99')]})",
                     f"{v[(k, 'H_seg')]} ({v[(k, 'H_seg@0.99')]})",
                     f"{v[(k, 'H_ero')]} ({v[(k, 'H_ero@0.99')]})"])
    print('Table tab:capped (BigANN-100M, recall 0.9; recall 0.99 in brackets)')
    print_table(['Cap (segments)', 'Operator', 'H_tot', 'H_seg', 'H_mrg'], rows)


if __name__ == '__main__':
    main()
