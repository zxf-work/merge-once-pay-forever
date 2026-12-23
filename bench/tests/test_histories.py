"""Unit test for bench/driver/histories.py: for R in {2,5,10,20,40} and every schedule the
history has exactly R events, every graph id is consumed exactly once (except the final
output), the final output contains every leaf, the final live set is identical across
schedules for the same order, sizes add up, and the construction is deterministic.
Run: python bench/tests/test_histories.py   (works under pytest too)"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from bench.driver import histories as H  # noqa: E402

RS = (2, 5, 10, 20, 40)
N = 4321


def _check_events(events, L, R):
    assert len(events) == R, (len(events), R)
    used = {}
    for e in events:
        assert e['round'] == len(used) // 2 + 1
        a, b = e['inputs']
        assert a != b and a not in used and b not in used, ('input reused', e)
        used[a] = used[b] = e['round']
        assert e['output_id'] == L + e['round'] - 1
        assert e['output_size'] == sum(e['input_sizes'])
        assert set(e['live_leaves']) >= set(e['output_leaves'])
        assert e['output_leaves'] == sorted(e['output_leaves'])
    assert set(used) == set(range(L + R - 1)), 'every leaf and every intermediate consumed once'
    assert events[-1]['output_leaves'] == list(range(L))
    assert events[-1]['live_leaves'] == list(range(L))


def test_histories():
    order = np.random.default_rng(0).permutation(N)
    for R in RS:
        L = H.n_segments_for(N, n_merges=R)
        assert L == R + 1
        segs = H.make_segments(order, L)
        assert sum(len(s) for s in segs) == N and max(map(len, segs)) - min(map(len, segs)) <= 1
        finals = []
        for sched in H.SCHEDULES:
            ev = H.make_history([len(s) for s in segs], sched)
            _check_events(ev, L, R)
            assert ev == H.make_history([len(s) for s in segs], sched), 'deterministic'
            assert ev[-1]['output_size'] == N
            finals.append(H.ids_of(segs, ev[-1]['output_leaves']))
            # per-round output ids are a subset of the live ids; live ids are a prefix of the order
            for e in ev:
                live = H.ids_of(segs, e['live_leaves'])
                assert np.array_equal(live, np.sort(order[:len(live)]))
                assert np.isin(H.ids_of(segs, e['output_leaves']), live).all()
        for f in finals[1:]:
            assert np.array_equal(f, finals[0]), 'final live set identical across schedules'
        assert np.array_equal(finals[0], np.arange(N))
    # schedule shapes
    seq = H.make_history([10] * 5, 'sequential')
    assert [e['input_sizes'] for e in seq] == [[10, 10], [20, 10], [30, 10], [40, 10]]
    tier = H.make_history([10] * 4, 'tiered')
    assert [e['input_sizes'] for e in tier] == [[10, 10], [10, 10], [20, 20]]
    tier6 = H.make_history([10] * 6, 'tiered')   # tiers 40,20 after the carries -> final cascade
    assert [e['input_sizes'] for e in tier6] == [[10, 10], [10, 10], [20, 20], [10, 10], [40, 20]]
    lev = H.make_history([1] * 21, 'leveled', ratio=10)
    assert len(lev) == 20 and lev[-2]['input_sizes'] == [10, 10] and lev[-1]['input_sizes'] == [20, 1]
    assert H.make_history([1] * 10, 'leveled', ratio=10) == H.make_history([1] * 10, 'sequential')
    # build_history with the random order (no X needed) and node_round bookkeeping
    bh = H.build_history(N, 'random', 'tiered', n_merges=5)
    assert bh['R'] == 5 and bh['L'] == 6 and (bh['node_segment'] >= 0).all() and (bh['node_round'] >= 1).all()
    assert np.array_equal(bh['order'], np.random.default_rng(11).permutation(N))
    print('test_histories: ok for R in', RS, 'schedules', H.SCHEDULES)



def test_tiered_capped():
    """E8 size-capped tiered schedule: merges never exceed the cap, every leaf ends in exactly one final graph,
    uncapped (cap >= n) equals tiered, and the 100M job shapes (40 leaves, caps 4 and 8 leaves)."""
    for L in (2, 3, 7, 8, 13, 40, 41):
        sizes = [10] * L
        for cap in (10, 15, 20, 40, 80, 10 * L):
            ev = H.make_history(sizes, 'tiered_capped', max_segment=cap)
            assert ev == H.make_history(sizes, 'tiered_capped', max_segment=cap), 'deterministic'
            fin = H.final_graphs(ev, L)
            assert sorted(x for f in fin for x in f['leaves']) == list(range(L)), 'leaves partitioned'
            assert all(e['output_size'] <= cap for e in ev)
            assert len(ev) == L - len(fin)
            used = [g for e in ev for g in e['inputs']]
            assert len(used) == len(set(used)), 'graph consumed twice'
            if cap >= 10 * L:
                assert ev == H.make_history(sizes, 'tiered'), 'no cap reached: identical to tiered'
                assert len(fin) == 1
    for cap_leaves, k, R in ((4, 10, 30), (8, 5, 35)):
        ev = H.make_history([2_500_000] * 40, 'tiered_capped', max_segment=cap_leaves * 2_500_000)
        fin = H.final_graphs(ev, 40)
        assert len(ev) == R and len(fin) == k and all(len(f['leaves']) == cap_leaves for f in fin)
    assert H.make_history([10] * 4, 'tiered_capped', max_segment=9) == []   # leaf larger than the cap: never merged
    bh = H.build_history(1000, 'random', 'tiered_capped', n_segments=8, max_segment=250)
    assert bh['R'] == 4 and len(bh['final']) == 4 and sum(f['size'] for f in bh['final']) == 1000
    assert all(len(H.final_graphs(H.make_history([10] * L, s), L)) == 1 for L in (2, 9) for s in H.SCHEDULES)
    print('test_tiered_capped: ok')


if __name__ == '__main__':
    test_histories()
    test_tiered_capped()
