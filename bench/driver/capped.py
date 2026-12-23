"""E8: size-capped tiered histories and the final multi-segment evaluation (bench/E8_capped_tiered.md).

Production LSM-style vector stores cap the merged segment size (Lucene TieredMergePolicy maxMergedSegmentMB), so the
index ends as several segments that are searched one by one. histories.py defines the schedule (tiered_capped, cap
--max_segment vectors); this module holds what the three drivers share for it:

  * the arguments (--schedule/--n_segments/--fanout where a driver lacks them, --max_segment, --final_shared);
  * Multi: k hnswlib indexes searched as one index, either independently (mergebench.search_separate: each segment
    searched with the full ef, top-k merged, dcs summed; the hnsw_separate search) or with one shared global top-K
    bound (mergebench.search_separate_shared, the hnsw_separate_shared search of E4; K = ef, segments largest first,
    greediness g from --final_shared);
  * run_final: the final evaluation over the whole live set (every vector of the history; exact GT on all of it):
      (a) merged     the operator's k final graphs, searched across segments (separate, and shared for every g);
      (b) fresh_full one fresh graph over the whole live set (the driver's usual reference builder and seed);
      (c) fresh_segs one fresh graph per final segment (same builder and seed), searched across segments the same way;
    and per final segment: its merged graph against its fresh graph on the segment's own live set (H of the round
    that produced the segment; a segment that is a never-merged leaf gets its leaf graph evaluated here).
  * summarize: H ratios at matched recall (dcs; µs alongside) from the three costs:
      H_total    = cost(a) / cost(b)   capped multi-segment index vs one fresh graph (what the store pays)
      H_segments = cost(c) / cost(b)   cost of having k segments at all (no merge erosion)
      H_erosion  = cost(a) / cost(c)   merge erosion with the segmentation held fixed;  H_total = H_segments * H_erosion
    for the separate search (keys without suffix) and for each shared-bound g (suffix _shared_g<g>).

Memory: run_final evaluates (a), drops the merged graphs (release_merged), then builds the k fresh segment graphs
(kept together for (c)), drops them, then builds (b). Peak = about one whole-live-set index plus the data.
"""
import time

import numpy as np

import mergebench as mb
from bench.driver import histories, metrics

T = metrics.TARGETS


def add_args(ap, history_args=False, fresh_every=False):
    """--max_segment / --final_shared; with history_args also --schedule (sequential | tiered_capped), --n_segments and
    --fanout for the drivers that are sequential-only (lifecycle_del.py, lifecycle_ext.py); with fresh_every also
    --fresh_every (lifecycle_del.py, capped path only). Defaults = today's run."""
    if fresh_every:
        ap.add_argument('--fresh_every', default='all',
                        help='tiered_capped only: rounds with an in-loop fresh reference: all | none | comma list (the '
                             'rounds that produce a final segment always get theirs in the final stage)')
    if history_args:
        ap.add_argument('--schedule', default='sequential', choices=('sequential',) + histories.CAPPED_SCHEDULES,
                        help='sequential (default, today\'s history) or tiered_capped (E8: tiered merges up to --max_segment '
                             'vectors; give --n_segments instead of --R)')
        ap.add_argument('--n_segments', type=int, default=None, help='tiered_capped: number of leaf segments L')
        ap.add_argument('--fanout', type=int, default=2, help='tiered_capped: tier fanout')
    ap.add_argument('--max_segment', type=int, default=None,
                    help='tiered_capped: largest merge output in vectors (a merge whose output would exceed it is not done)')
    ap.add_argument('--final_shared', default='0.9',
                    help='tiered_capped final evaluation: comma list of shared-bound greediness values g for the shared '
                         'global top-K search across segments (K = ef, largest segment first; g < 0 = plain bound, '
                         '0.9 = our reading of Lucene MultiLeafKnnCollector, bench/E4_shared_bound.md; "plain" = g < 0, the '
                         'plain bound); "none" = separate only')


def is_capped(a):
    return getattr(a, 'schedule', 'sequential') in histories.CAPPED_SCHEDULES


def check(a, ops, allowed):
    """Argument checks for a capped run (no-op for the other schedules)."""
    if not is_capped(a):
        if getattr(a, 'max_segment', None) is not None:
            raise SystemExit('--max_segment needs --schedule tiered_capped')
        return
    if a.max_segment is None:
        raise SystemExit(f'--schedule {a.schedule} needs --max_segment')
    if a.n_segments is None:
        raise SystemExit(f'--schedule {a.schedule} needs --n_segments (R follows from the cap)')
    bad = [o for o in ops if o not in allowed]
    if bad:
        raise SystemExit(f'--schedule {a.schedule}: operators {bad} not supported here (allowed: {allowed})')
    if shared_gs(a) and not getattr(mb, 'has_shared_bound', False):
        raise SystemExit('--final_shared needs search_separate_shared (rebuild bench/cpp: has_shared_bound)')


def shared_gs(a):
    s = str(getattr(a, 'final_shared', 'none') or 'none').strip()
    return [] if s.lower() == 'none' else [-1.0 if x.strip() == 'plain' else float(x) for x in s.split(',') if x.strip()]


def gkey(g):
    return f'g{g:g}' if g >= 0 else 'plain'


def info(a, hist):
    """JSON record of the capped history (key 'capped')."""
    fin = hist['final']
    return {'schedule': a.schedule, 'max_segment': int(a.max_segment), 'fanout': int(a.fanout), 'n_segments': hist['L'],
            'leaf_sizes': sorted({int(len(s)) for s in hist['segments']}), 'n_merges': hist['R'], 'k_final': len(fin),
            'final_segments': fin, 'final_rounds': sorted(f['round'] for f in fin if f['round'] > 0),
            'final_shared': [gkey(g) for g in shared_gs(a)],
            'shared_bound': {'K': 'ef', 'order': 'size_desc', 'greediness': shared_gs(a)},
            'definitions': {'H_total': 'cost(merged k segments) / cost(one fresh graph over the live set)',
                            'H_segments': 'cost(fresh graph per final segment, k segments) / cost(one fresh graph)',
                            'H_erosion': 'cost(merged k segments) / cost(fresh k segments)',
                            'cost': 'dcs per query at matched recall@10 (interpolated), whole live set, exact GT'}}


class Multi:
    """k hnswlib indexes over disjoint id sets, searched as one index (separate, or with a shared top-K bound)."""
    supports_entries = False

    def __init__(self, indexes, g=None):
        self.indexes, self.g = list(indexes), g

    def search_batch(self, Q, ef, k, entries=None, threads=1):
        if self.g is None:
            return mb.search_separate(Q, ef, k, self.indexes, threads)
        return mb.search_separate_shared(Q, ef, k, self.indexes, threads, 0, float(self.g), True)

    def n_edges(self):
        return int(sum(h.n_edges() for h in self.indexes))


def ratio(num, den):
    return {k: (num[k] / den[k] if den.get(k) and den[k] == den[k] and num.get(k) == num.get(k) else float('nan'))
            for k in num}


def summarize(fe, gs):
    """H_total / H_segments / H_erosion from fe['merged'|'fresh_segs'|'fresh_full'] evaluations (see module doc)."""
    out = {}
    b = fe['fresh_full']['ev']
    for sfx, ka, kc in [('', 'separate', 'separate')] + [(f'_shared_{gkey(g)}', f'shared_{gkey(g)}', f'shared_{gkey(g)}')
                                                        for g in gs]:
        A, C = fe['merged'][ka], fe['fresh_segs'][kc]
        for unit, key in (('', 'cost'), ('_us', 'cost_us')):
            out['H_total' + sfx + unit] = ratio(A[key], b[key])
            out['H_segments' + sfx + unit] = ratio(C[key], b[key])
            out['H_erosion' + sfx + unit] = ratio(A[key], C[key])
    return out


def run_final(a, final, *, evaluate, merged_of, release_merged, build_fresh, row_cost, log=print):
    """Final evaluation over the whole live set (module doc). Driver callbacks:
      evaluate(g, f, kind) -> ev dict {'curve', 'cost', 'cost_us', ...}; f = a final-segment dict or None (whole live
                         set); kind = a short name for the per-query file
      merged_of(f)       -> the operator's in-memory hnswlib graph of final segment f
      release_merged()   -> drop every merged graph (called once (a) is done)
      build_fresh(f)     -> (graph, {'build_dcs', 'build_wall_s', 'build_cpu_s', ...}, ev or None); f None = whole live
                         set; ev = the evaluation the driver's reference builder already made (else evaluate() is called)
      row_cost(f)        -> the merged graph's evaluation of the round that produced f (ev dict), or None
    Returns (fe, per_segment): fe = the JSON block; per_segment = [(f, merged ev, fresh ev, fresh info)]."""
    gs = shared_gs(a)
    t0 = time.time()
    fe = {'k': len(final), 'segment_sizes': [f['size'] for f in final], 'merged': {}, 'fresh_segs': {}, 'per_segment': []}
    parts = [merged_of(f) for f in final]
    merged_seg = {}
    for f, g in zip(final, parts):   # never-merged leaves: their own evaluation (merged rounds were evaluated in the loop)
        if row_cost(f) is None:
            merged_seg[f['gid']] = evaluate(g, f, f'final_leaf{f["gid"]}')
    fe['merged']['separate'] = evaluate(Multi(parts), None, 'final_merged_separate')
    for g in gs:
        fe['merged'][f'shared_{gkey(g)}'] = evaluate(Multi(parts, g), None, f'final_merged_shared_{gkey(g)}')
    fe['merged']['edges'] = int(sum(h.n_edges() for h in parts))
    log(f'  final (a) merged k={len(final)}: ' + ' '.join(f'{nm}: dcs@0.9={ev["cost"]["0.9"]:.0f}'
                                                         for nm, ev in fe['merged'].items() if isinstance(ev, dict)))
    parts = None
    release_merged()
    fresh, per_segment, tot = [], [], {'build_dcs': 0, 'build_wall_s': 0.0, 'build_cpu_s': 0.0}
    for f in final:
        g, inf, ev = build_fresh(f)
        if ev is None:
            ev = evaluate(g, f, f'final_fresh_seg{f["gid"]}')
        fresh.append(g)
        for k_ in tot:
            tot[k_] += inf.get(k_) or 0
        mev = row_cost(f) or merged_seg.get(f['gid'])
        seg = {'gid': f['gid'], 'round': f['round'], 'size': f['size'], 'leaves': f['leaves'], 'fresh_build': inf,
               'fresh_cost': ev['cost'], 'fresh_cost_us': ev['cost_us'], 'merged_cost': mev['cost'],
               'H': ratio(mev['cost'], ev['cost']), 'H_us': ratio(mev['cost_us'], ev['cost_us'])}
        if f['gid'] in merged_seg:
            seg['merged_ev'] = merged_seg[f['gid']]
        if 'per_query_npz' in ev:
            seg['fresh_per_query_npz'] = ev['per_query_npz']
        fe['per_segment'].append(seg)
        per_segment.append((f, mev, ev, inf))
        log(f'  final segment gid={f["gid"]} r{f["round"]} size={f["size"]}: H@0.9={seg["H"]["0.9"]:.3f} '
            f'H@0.95={seg["H"]["0.95"]:.3f}')
    fe['fresh_segs']['build'] = tot
    fe['fresh_segs']['separate'] = evaluate(Multi(fresh), None, 'final_fresh_separate')
    for g in gs:
        fe['fresh_segs'][f'shared_{gkey(g)}'] = evaluate(Multi(fresh, g), None, f'final_fresh_shared_{gkey(g)}')
    fresh = None
    g, inf, ev = build_fresh(None)
    fe['fresh_full'] = {'build': inf, 'ev': ev if ev is not None else evaluate(g, None, 'final_fresh_full')}
    g = None
    fe['H'] = summarize(fe, gs)
    fe['wall_s'] = time.time() - t0
    h = fe['H']
    log(f'  final: H_total@0.9={h["H_total"]["0.9"]:.3f} H_segments@0.9={h["H_segments"]["0.9"]:.3f} '
        f'H_erosion@0.9={h["H_erosion"]["0.9"]:.3f}' + ''.join(
            f' | {gkey(x)}: total {h["H_total_shared_" + gkey(x)]["0.9"]:.3f} seg {h["H_segments_shared_" + gkey(x)]["0.9"]:.3f}'
            f' ero {h["H_erosion_shared_" + gkey(x)]["0.9"]:.3f}' for x in gs))
    return fe, per_segment


def d_r(rows, key='H_r'):
    """D_r per row (mean over rows so far that carry `key` of H - 1), recomputed after the final stage filled the
    final rounds' H. Returns the last value (D_R) or None."""
    hs, last = [], None
    for row in rows:
        if key in row:
            hs.append(row[key])
        if hs:
            row['D_r' + key[3:]] = {str(t): float(np.mean([x[str(t)] - 1 for x in hs])) for t in T}
            last = row['D_r' + key[3:]]
    return last
