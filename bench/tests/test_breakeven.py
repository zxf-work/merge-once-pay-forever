"""Regression tests for bench/driver/c5_breakeven.py (python3 standard library only).

    python3 bench/tests/test_breakeven.py            # from the package root; about a second

The break-even per inserted vector must be normalised by the number of merge events of a history (`n_merges`),
never by the flat graph's degree limit (`R`): both are small integers in a lifecycle record and an earlier version
of the script read the wrong one. The synthetic tests pin that down and the classification of signs, zero
savings, incomplete histories and empty comparisons; the anchor tests recompute four values of the paper's
Figure 6 from the shipped BigANN-100M records with code that shares nothing with the driver."""
import importlib.util
import json
import os
import tempfile
import unittest

PKG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_spec = importlib.util.spec_from_file_location('c5_breakeven', os.path.join(PKG, 'bench', 'driver', 'c5_breakeven.py'))
c5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c5)
BIG = os.path.join(PKG, 'results', 'A', 'cluster', 'big')


def record(operator, merge_dcs, cost, degree=32, events=5, leaf=1000, target='0.9', drop=()):
    """A minimal lifecycle record: `events` sequential merges of equal leaves, flat graph of degree `degree`."""
    rounds = []
    for i in range(events):
        if i + 1 in drop:
            continue
        key = 'cost' if operator.startswith('hnsw') else 'cost_medoid'
        rounds.append({'round': i + 1, 'size': leaf * (i + 2), 'input_sizes': [leaf * (i + 1), leaf],
                       'merge_dcs': merge_dcs[i], 'merge_cpu_s': merge_dcs[i] * 1e-7,
                       key: {target: cost[i]}, key.replace('cost', 'cost_us'): {target: cost[i] * 0.1},
                       key.replace('cost', 'curve'): [[10, 0.5, 100.0, 10.0]]})
    return {'operator': operator, 'R': degree, 'n_merges': events, 'n_segments': events + 1,
            'segment_sizes': [leaf] * (events + 1), 'n': leaf * (events + 1), 'src': 'synthetic',
            'schedule': 'sequential', 'order': 'random', 'args': {'seed': 1}, 'rounds': rounds}


def rho(dir_, rec_a, rec_b, target='0.9'):
    pa, pb = os.path.join(dir_, 'a.json'), os.path.join(dir_, 'b.json')
    for p, r in ((pa, rec_a), (pb, rec_b)):
        with open(p, 'w') as f:
            json.dump(r, f)
    A, B = c5.load_lifecycle(pa, target), c5.load_lifecycle(pb, target)
    c5.check_same_history(A, B)
    res = c5.breakeven(A['rounds'], B['rounds'], range(1, A['events'] + 1), 'mdcs')
    return res, A['leaf']


class Synthetic(unittest.TestCase):
    MA = [900.0, 1000.0, 1100.0, 1200.0, 1300.0]      # robust merge A: merge cost per event
    MB = [300.0, 300.0, 300.0, 300.0, 300.0]          # cheap merge B
    QA = [50.0, 60.0, 70.0, 80.0, 90.0]               # per-query search cost after each event
    QB = [55.0, 70.0, 85.0, 100.0, 115.0]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_value_uses_merge_events_and_leaf_size(self):
        res, leaf = rho(self.tmp.name, record('insert', self.MA, self.QA), record('closure', self.MB, self.QB))
        saving = sum(self.MA) - sum(self.MB)              # 4000
        extra = sum(self.QB) - sum(self.QA)               # 75
        self.assertAlmostEqual(res['result'], saving / extra)
        self.assertEqual((res['valid'], res['expected']), (5, 5))
        self.assertEqual(leaf, 1000)                      # six leaves of 1000: n / (n_merges + 1), not n / (R + 1)
        self.assertAlmostEqual(res['result'] / leaf, saving / extra / 1000.0)

    def test_degree_metadata_does_not_change_result(self):
        base = rho(self.tmp.name, record('insert', self.MA, self.QA, degree=32),
                   record('closure', self.MB, self.QB, degree=32))
        for degree in (5, 16, 64):
            other = rho(self.tmp.name, record('insert', self.MA, self.QA, degree=degree),
                        record('closure', self.MB, self.QB, degree=degree))
            self.assertEqual(base[0]['result'], other[0]['result'])
            self.assertEqual(base[1], other[1])

    def test_incomplete_history_is_not_dominance(self):
        nan = float('nan')
        qa = list(self.QA); qa[3] = nan
        res, _ = rho(self.tmp.name, record('insert', self.MA, qa), record('closure', self.MB, self.QB))
        self.assertEqual(res['result'], 'incomplete 4/5')
        res, _ = rho(self.tmp.name, record('insert', self.MA, self.QA, drop=(4, 5)),
                     record('closure', self.MB, self.QB))
        self.assertEqual(res['result'], 'incomplete 3/5')

    def test_no_matched_event(self):
        nan = float('nan')
        res, _ = rho(self.tmp.name, record('insert', self.MA, [nan] * 5), record('closure', self.MB, self.QB))
        self.assertEqual(res['result'], 'incomplete 0/5')
        self.assertEqual(c5.breakeven({}, {}, [], 'mdcs')['result'], 'incomplete 0/0')

    def test_signs(self):
        self.assertEqual(c5.cls(10.0, 2.0), 5.0)
        self.assertEqual(c5.cls(10.0, -2.0), 'B-dominates')    # cheaper to merge and cheaper to query
        self.assertEqual(c5.cls(10.0, 0.0), 'B-dominates')
        self.assertEqual(c5.cls(-10.0, 2.0), 'A-dominates')    # dearer to merge and dearer to query
        self.assertEqual(c5.cls(0.0, 2.0), 'A-dominates')      # zero savings, extra query cost
        self.assertEqual(c5.cls(0.0, 0.0), 'equal')
        self.assertTrue(c5.cls(-10.0, -2.0).startswith('reversed'))

    def test_zero_savings_history(self):
        res, _ = rho(self.tmp.name, record('insert', self.MB, self.QA), record('closure', self.MB, self.QB))
        self.assertEqual(res['result'], 'A-dominates')

    def test_schedule_mismatch_is_an_error(self):
        a = record('insert', self.MA, self.QA)
        b = record('closure', self.MB, self.QB)
        b['n_segments'] = 8                               # not n_merges + 1
        with self.assertRaises(ValueError):
            rho(self.tmp.name, a, b)
        b = record('closure', self.MB, self.QB, leaf=2000)   # a different history
        with self.assertRaises(ValueError):
            rho(self.tmp.name, a, b)


def independent_rho(file_a, file_b, cost_key, target, b_merges=True):
    """rho* recomputed directly from two records, without the driver."""
    with open(file_a) as f:
        a = json.load(f)
    with open(file_b) as f:
        b = json.load(f)
    saving = sum(r['merge_dcs'] for r in a['rounds']) - (sum(r['merge_dcs'] for r in b['rounds']) if b_merges else 0)
    extra = sum(rb[cost_key][target] - ra[cost_key][target] for ra, rb in zip(a['rounds'], b['rounds']))
    return saving / extra / (a['n'] / float(a['n_merges'] + 1))


@unittest.skipUnless(os.path.exists(os.path.join(BIG, 'big_bigann100m_sequential_R5_insert.json')),
                     'result files not present')
class Anchors(unittest.TestCase):
    """BigANN-100M, sequential, recall 0.9: Closure vs Ins-flat and unmerged vs Ins-hnsw after 5 and 10 merges."""
    EXPECT = {(5, 'closure'): 9.8916, (5, 'unmerged'): 1.3964, (10, 'closure'): 6.0675, (10, 'unmerged'): 0.8539}

    def driver_rho(self, events, pair):
        a, b = (('insert', 'closure') if pair == 'closure' else ('hnsw_insert', 'hnsw_separate'))
        base = os.path.join(BIG, 'big_bigann100m_sequential_R%d_%%s.json' % events)
        A, B = c5.load_lifecycle(base % a, '0.9'), c5.load_lifecycle(base % b, '0.9')
        c5.check_same_history(A, B)
        self.assertEqual(A['events'], events)
        res = c5.breakeven(A['rounds'], B['rounds'], range(1, events + 1), 'mdcs')
        return res['result'] / A['leaf'], base % a, base % b

    def test_anchors(self):
        for (events, pair), want in self.EXPECT.items():
            got, fa, fb = self.driver_rho(events, pair)
            self.assertAlmostEqual(got, want, places=4, msg='%d merges, %s' % (events, pair))
            ind = independent_rho(fa, fb, 'cost_medoid' if pair == 'closure' else 'cost', '0.9',
                                  b_merges=pair == 'closure')
            self.assertAlmostEqual(got, ind, places=9)


if __name__ == '__main__':
    unittest.main()
