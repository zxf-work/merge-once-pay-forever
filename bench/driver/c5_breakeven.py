# Break-even query volumes (desk analysis of existing lifecycle JSONs; paper Figure 6).
#   python3 bench/driver/c5_breakeven.py [TARGET_RECALL=0.9] [RESULTS_ROOT=results/A] > results/derived/A_c5_breakeven_0.9.md
# RESULTS_ROOT defaults to results/A relative to the working directory; pass it to run from elsewhere.
"""Break-even between a robust merge A and a cheaper merge B over one compaction history.

Model. Both operators run the same history: the same segments, merged in the same events. After event r the
store answers Q queries before the next event (the same Q after every event, including the last one). Over the
history B saves  dM = sum_r (mergeA_r - mergeB_r)  and each query pays  dq = sum_r (qB_r - qA_r)  more, where q_r is
the per-query search cost of the event's output at the target recall. B is the cheaper lifecycle while
Q < Q* = dM / dq  queries per interval. rho* = Q* / S, with S the mean leaf-segment size (the vectors that arrive
per interval in a sequential history), is the break-even in queries per inserted vector. Leaf builds and the first
segment are common to A and B and cancel; queries that arrive while a merge runs are not modelled.

Units. "dcs": merge and search cost both in distance computations (operators of one code base only).
"time": merge CPU-seconds against search distance computations x ns per computation, where ns is the median over
events of the single-thread time per computation on A's own search curve at the target (differencing the measured
search times directly is too noisy). Merge CPU-seconds of multi-threaded merges include thread waiting, so the two
models can differ in either direction.

Completeness. Every event 1..n_merges must have a finite cost for both operators at the target; otherwise the row
is reported as `incomplete k/n` and no break-even is given (a missing event is not evidence of dominance). With all
events present: `A-dominates` (B saves no merge work, or saves some but is no dearer to query: see cls()),
`B-dominates`, `reversed x` (B costs more to merge but less to query: B pays off above x queries), or the value.

Tiered histories: an intermediate event's output holds only part of the arrived vectors, so their rows are an
equal-queries-per-event-output comparison normalised by the mean leaf size, not a whole-store workload threshold.
The notes column marks them, and the events whose cost is taken at the smallest tested search width (the graph
already exceeds the target there, so the cost is an upper limit)."""
import glob
import json
import math
import os
import statistics as st
import sys


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def at_floor(curve, target):
    """True if the first (smallest-width) point of a recall curve already reaches the target."""
    try:
        return float(curve[0][1]) >= float(target)
    except (TypeError, IndexError, ValueError):
        return False


def load_lifecycle(path, target):
    """One operator's history from a lifecycle.py record.

    Returns a dict with the history's identity (used to check that two records describe the same history), the
    number of merge events `n_merges` (NOT the field `R`, which is the flat graph's degree limit), the mean leaf
    size, and per-event costs keyed by event id."""
    with open(path) as f:
        d = json.load(f)
    events = int(d['n_merges'])
    if int(d['n_segments']) != events + 1:
        raise ValueError('%s: n_segments=%s, expected n_merges+1=%d (not an uncapped binary history)'
                         % (path, d['n_segments'], events + 1))
    sizes = d['segment_sizes']
    if len(sizes) != events + 1:
        raise ValueError('%s: %d segment sizes for %d segments' % (path, len(sizes), events + 1))
    op = d.get('operator', '')
    flat = not op.startswith(('hnsw', 'lucene'))      # flat graphs: cost from the shared entry vertex
    unmerged = op == 'hnsw_separate'                  # no merge: zero merge cost
    rounds = {}
    for r in d['rounds']:
        k = int(r['round'])
        if k in rounds or not 1 <= k <= events:
            raise ValueError('%s: duplicate or out-of-range event %s' % (path, k))
        c = (r.get('cost_medoid') if flat else r.get('cost')) or {}
        u = (r.get('cost_us_medoid') if flat else r.get('cost_us')) or {}
        rounds[k] = dict(n=r['size'], inputs=tuple(sorted(r.get('input_sizes') or ())),
                         mdcs=0.0 if unmerged else r.get('merge_dcs'),
                         mcpu=0.0 if unmerged else r.get('merge_cpu_s'),
                         q=c.get(target), qus=u.get(target),
                         floor=at_floor(r.get('curve_medoid') if flat else r.get('curve'), target))
    return dict(path=path, operator=op, events=events, leaf=sum(sizes) / float(len(sizes)), rounds=rounds,
                threads=d.get('threads'),
                ident=dict(src=d.get('src'), n=d.get('n'), n_segments=d.get('n_segments'), n_merges=events,
                           schedule=d.get('schedule'), order=d.get('order'),
                           seed=(d.get('args') or {}).get('seed'), segment_sizes=tuple(sizes)))


def check_same_history(A, B):
    """Two records can be compared only if they describe the same history, event by event."""
    if A['ident'] != B['ident']:
        diff = [k for k in A['ident'] if A['ident'][k] != B['ident'][k]]
        raise ValueError('%s and %s describe different histories (%s)' % (A['path'], B['path'], ', '.join(diff)))
    for k in set(A['rounds']) & set(B['rounds']):
        a, b = A['rounds'][k], B['rounds'][k]
        if a['n'] != b['n'] or (a['inputs'] and b['inputs'] and a['inputs'] != b['inputs']):
            raise ValueError('%s and %s differ at event %d' % (A['path'], B['path'], k))


def ns_per_dcs(rounds):
    v = [a['qus'] * 1e3 / a['q'] for a in rounds.values() if finite(a['q']) and finite(a['qus']) and a['q'] > 0]
    return st.median(v) if v else None


def cls(saving, extra):
    """Classify one (merge saving of B, extra query cost of B) pair. Returns a float Q* or a status string."""
    if saving > 0 and extra > 0:
        return saving / extra
    if saving == 0 and extra == 0:
        return 'equal'
    if saving >= 0 and extra <= 0:
        return 'B-dominates'          # B is no dearer to merge and no dearer to query
    if saving <= 0 and extra >= 0:
        return 'A-dominates'          # B saves nothing and is no cheaper to query
    return 'reversed %.3g' % (saving / extra)   # B dearer to merge, cheaper to query: B pays off above this


def breakeven(A, B, expected, merge_key, ns=None):
    """Cumulative break-even over the events `expected` (iterable of event ids).

    A, B: {event: dict(q=..., <merge_key>=...)}. Returns dict(result, valid, expected, per_event, saving, extra);
    `result` is a float Q* (queries per interval), a dominance status, or 'incomplete k/n' when any expected event
    lacks a finite cost on either side."""
    expected = list(expected)
    saving = extra = 0.0
    per, valid = {}, 0
    for r in expected:
        a, b = A.get(r), B.get(r)
        if a is None or b is None or not all(finite(x) for x in (a[merge_key], b[merge_key], a['q'], b['q'])):
            per[r] = 'na'
            continue
        s = a[merge_key] - b[merge_key]
        e = (b['q'] - a['q']) * (1.0 if ns is None else ns * 1e-9)
        saving += s; extra += e; valid += 1
        per[r] = cls(s, e)
    if not expected or valid < len(expected):
        result = 'incomplete %d/%d' % (valid, len(expected))
    else:
        result = cls(saving, extra)
    return dict(result=result, valid=valid, expected=len(expected), per_event=per, saving=saving, extra=extra)


def fmt(x):
    return '%.3g' % x if isinstance(x, float) else str(x)


def per_unit(q, leaf):
    return fmt(q / leaf) if isinstance(q, float) else '-'


def floors(A, B, expected):
    a = [r for r in expected if r in A and A[r].get('floor')]
    b = [r for r in expected if r in B and B[r].get('floor')]
    out = []
    if a:
        out.append('A at floor: %d' % len(a))
    if b:
        out.append('B at floor: %d' % len(b))
    return out


def row_cells(A, B, expected, leaf, notes=()):
    """Cells after the run label: Q* dcs, rho* dcs, Q*_last dcs, Q* time, rho* time, ns/dcs, events, notes."""
    expected = list(expected)
    d = breakeven(A, B, expected, 'mdcs')
    last = d['per_event'].get(expected[-1], 'na') if expected else 'na'
    cells = [fmt(d['result']), per_unit(d['result'], leaf), fmt(last)]
    ns = ns_per_dcs(A)
    if ns:
        t = breakeven(A, B, expected, 'mcpu', ns)
        cells += [fmt(t['result']), per_unit(t['result'], leaf), '%.0f' % ns]
    else:
        cells += ['-', '-', '-']
    cells.append('%d/%d' % (d['valid'], d['expected']))
    cells.append('; '.join(list(notes) + floors(A, B, expected)) or '-')
    return cells


HEAD = ('| run | Q* dcs | rho* dcs | Q*_last dcs | Q* time | rho* time | ns/dcs | events | notes |\n'
        '|---|---|---|---|---|---|---|---|---|')


def lifecycle_section(title, files, suffix_a, suffix_b, target):
    print('\n### %s\n%s' % (title, HEAD))
    for fa in files:
        fb = fa.replace(suffix_a, suffix_b)
        if not os.path.exists(fb):
            continue
        A, B = load_lifecycle(fa, target), load_lifecycle(fb, target)
        check_same_history(A, B)
        notes = []
        if A['ident']['schedule'] != 'sequential':
            notes.append('%s: per-event-output comparison' % A['ident']['schedule'])
        label = os.path.basename(fa).replace(suffix_a, '').replace('f2_', '').replace('big_', '')
        cells = row_cells(A['rounds'], B['rounds'], range(1, A['events'] + 1), A['leaf'], notes)
        print('| %s | %s |' % (label, ' | '.join(cells)))


def load_delete_run(path, target):
    """Operators of one lifecycle_del.py record: {operator: {event: costs}}, merge events, initial corpus size."""
    with open(path) as f:
        d = json.load(f)
    ops = {}
    for name, o in d['operators'].items():
        unmerged = name == 'hnsw_separate'
        ops[name] = {int(r['round']): dict(n=r['live'], mdcs=0.0 if unmerged else r.get('merge_dcs'),
                                           mcpu=0.0 if unmerged else r.get('merge_cpu_s'),
                                           q=r['ev']['cost'].get(target), qus=r['ev']['cost_us'].get(target),
                                           floor=at_floor(r['ev'].get('curve'), target))
                     for r in o['rounds']}
    return ops, int(d['R_merges']), d['n0']


def cagra_row(path, target):
    """FASTENER (B) against cuVS's REBUILD merge mode (A) in GPU seconds; query cost = GPU s per query in a batch."""
    with open(path) as f:
        d = json.load(f)
    if 'eval' not in d:
        return None
    ch = {m: {l['round']: l for l in d['chains'][m]['lines'] if 'round' in l and 'verify' not in l}
          for m in d['chains']}
    nq = d.get('nq_gpu', 10000)
    events = int(d['R_merges'])
    A, B = {}, {}
    for key, e in d['eval'].items():
        r = int(key)
        ra, rb = ch['rebuild'].get(r, {}), ch['fastener'].get(r, {})
        ta, tb = e['rebuild']['gpu_s'].get(target), e['fastener']['gpu_s'].get(target)
        A[r] = dict(m=ra.get('merge_s', ra.get('build_s')), q=ta / nq if finite(ta) else None,
                    floor=at_floor(e['rebuild'].get('gpu_curve'), target))
        B[r] = dict(m=rb.get('merge_s'), q=tb / nq if finite(tb) else None,
                    floor=at_floor(e['fastener'].get('gpu_curve'), target))
    expected = list(range(1, events + 1))
    res = breakeven(A, B, expected, 'm')
    per = ' '.join('r%d:%s' % (r, fmt(v)) for r, v in sorted(res['per_event'].items()))
    notes = '; '.join(floors(A, B, expected)) or '-'
    leaf = d['n'] / float(events + 1)
    return [fmt(res['result']), per_unit(res['result'], leaf), per, '%d/%d' % (res['valid'], res['expected']), notes]


def main(target='0.9', root='results/A'):
    print('target recall', target)
    files = sorted(glob.glob(root + '/cpu/f2_sift1m_*_insert.json') + glob.glob(root + '/cluster/f2_*_insert.json'))
    files = [f for f in files if 'leveled' not in f and not f.endswith('_hnsw_insert.json')]
    files += sorted(f for f in glob.glob(root + '/cluster/big/big_*_insert.json')
                    + glob.glob(root + '/cluster/msmarco100m/big_*_insert.json') if not f.endswith('_hnsw_insert.json'))
    lifecycle_section('closure vs insert (flat)', files, '_insert.json', '_closure.json', target)

    files = sorted(glob.glob(root + '/cpu/f2_sift1m_*_hnsw_insert.json')
                   + glob.glob(root + '/cluster/f2_*_hnsw_insert.json'))
    files = [f for f in files if 'leveled' not in f]
    files += sorted(glob.glob(root + '/cluster/big/big_*_hnsw_insert.json')
                    + glob.glob(root + '/cluster/msmarco100m/big_*_hnsw_insert.json'))
    lifecycle_section('hnsw_separate (no merge) vs hnsw_insert', files, '_hnsw_insert.json', '_hnsw_separate.json',
                      target)

    print('\n### deletes (C6)\n| run | pair (A -> B) ' + HEAD.split('\n')[0][6:] + '\n|---' + HEAD.split('\n')[1])
    for f in sorted(glob.glob(root + '/cpu/del/del_sift1m_R5_*.json') + glob.glob(root + '/cpu/del10m/del_*.json')
                    + glob.glob(root + '/gpu/del/del_gist1m_R5_*.json')):
        if '_hi_' in f or '_drop' in f:
            continue
        ops, events, n0 = load_delete_run(f, target)
        name = os.path.basename(f)[4:-5]
        for a, b in (('insert', 'closure'), ('hnsw_insert', 'lucene_rule'), ('hnsw_insert', 'hnsw_separate')):
            if a in ops and b in ops:
                cells = row_cells(ops[a], ops[b], range(1, events + 1), n0 / float(events + 1))
                if not (a == 'insert' or b == 'hnsw_separate'):   # distance counters of two code bases
                    cells[0:3] = ['n/a (cross-code dcs)'] * 3
                print('| %s | %s -> %s | %s |' % (name, a, b, ' | '.join(cells)))

    print('\n### CAGRA FASTENER (B) vs REBUILD (A), GPU seconds; query = GPU s per query at %s in 10K-query batches'
          % target)
    print('| run | Q* | rho* | per round | events | notes |\n|---|---|---|---|---|---|')
    for f in sorted(glob.glob(root + '/gpu/cagra/cagra_*.json')):
        cells = cagra_row(f, target)
        if cells:
            print('| %s | %s |' % (os.path.basename(f)[6:-5], ' | '.join(cells)))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '0.9', sys.argv[2] if len(sys.argv) > 2 else 'results/A')
