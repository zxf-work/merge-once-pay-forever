"""Read-back timing probe.

Question: on cluster, with the NUMA fix (MPOL_INTERLEAVE), HM graphs (written by the merge tool, then read back with
HnswIndex.load) cost ~121-136 ns per distance computation while fresh in-memory builds cost ~151-159 ns. Is the
read-back itself what makes a graph cheaper to search (e.g. transparent huge pages on one large sequential read)?

Test (SIFT1M, hnswlib M16/ef_c 100, ef 100, 1000 queries, best of 3, same Space for all):
  mem       built in memory with all allowed threads
  load      mem saved to disk and read back (HnswIndex.load)
  then PR_SET_THP_DISABLE for the process, and:
  load_nothp   read back again
  mem_nothp    built again in memory
Each graph is timed from the driver's timing core (second allowed core of node 0) and from a node-1 core,
twice in alternating order. Prints ns per dc, dcs per query (must match across graphs built the same way),
and AnonHugePages from /proc/self/smaps_rollup after each step. Graph files go to --tmp and are removed.
Usage: python bench/driver/readback_probe.py --data_root DIR --tmp DIR [--n 1000000]"""
import argparse
import ctypes
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'python'))
from bench.driver import datasets  # noqa: E402
from bench.driver.numa_probe import node_cpus, set_policy, MPOL_INTERLEAVE  # noqa: E402
import mergebench as mb  # noqa: E402

PR_SET_THP_DISABLE = 41


def anon_huge_mb():
    try:
        for line in open('/proc/self/smaps_rollup'):
            if line.startswith('AnonHugePages:'):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return float('nan')


def time_on(g, Q, cpu, ef=100, k=10, reps=3):
    old = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {cpu})
    best = None
    for _ in range(reps):
        _, _, dcs, ns = g.search_batch(Q, ef, k, None, 1)
        ns = np.asarray(ns, dtype=np.int64)
        best = ns if best is None else np.minimum(best, ns)
    os.sched_setaffinity(0, old)
    return float(best.sum()) / float(np.asarray(dcs).sum()), float(np.mean(dcs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--tmp', required=True)
    ap.add_argument('--n', type=int, default=1000000)
    a = ap.parse_args()
    try:
        print('THP enabled:', open('/sys/kernel/mm/transparent_hugepage/enabled').read().strip(),
              '| defrag:', open('/sys/kernel/mm/transparent_hugepage/defrag').read().strip())
    except OSError:
        print('THP sysfs not readable')
    allowed = os.sched_getaffinity(0)
    nc = {k: [c for c in v if c in allowed] for k, v in node_cpus().items()}
    nc = {k: v for k, v in nc.items() if len(v) >= 2}
    allc = sorted(c for v in nc.values() for c in v)
    nodes = sorted(nc)
    if len(nodes) >= 2:
        set_policy(MPOL_INTERLEAVE, nodes)
        cores = {f'node{nodes[0]}': nc[nodes[0]][1], f'node{nodes[1]}': nc[nodes[1]][1]}
        print('policy interleave over nodes', nodes)
    else:
        cores = {f'node{nodes[0]}': nc[nodes[0]][1]}
        print('single NUMA node: policy default')
    print('threads', len(allc), 'timing cores', cores, flush=True)

    X, Q, _, _ = datasets.load('sift1m', a.n, 1000, a.data_root, with_gt=False)
    Q = np.ascontiguousarray(Q, dtype=np.float32)
    sp = mb.Space(np.ascontiguousarray(X, dtype=np.float32))
    os.makedirs(a.tmp, exist_ok=True)
    path = os.path.join(a.tmp, f'readback_{os.getpid()}.hnswlib')
    G = {}

    def build(name):
        t = time.time()
        h = mb.HnswIndex(sp, 16, 100, a.n, 100, 'hnswlib', False)
        h.add_items(np.arange(a.n, dtype=np.int64), len(allc))
        G[name] = h
        print(f'{name:11s} built in {time.time()-t:.0f}s  AnonHugePages {anon_huge_mb():.0f} MB', flush=True)

    def load(name):
        t = time.time()
        G[name] = mb.HnswIndex.load(sp, path, 'hnswlib')
        print(f'{name:11s} loaded in {time.time()-t:.1f}s  AnonHugePages {anon_huge_mb():.0f} MB', flush=True)

    build('mem')
    G['mem'].save(path)
    print(f'saved {os.path.getsize(path)/2**20:.0f} MB', flush=True)
    load('load')
    r = ctypes.CDLL(None, use_errno=True).prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0)
    print('PR_SET_THP_DISABLE ->', r, flush=True)
    load('load_nothp')
    build('mem_nothp')
    os.remove(path)

    names = list(G)
    res = {n: {c: [] for c in cores} for n in names}
    dq = {}
    for rnd in range(2):
        order = names if rnd == 0 else names[::-1]
        for n in order:
            for c, cpu in cores.items():
                v, d = time_on(G[n], Q, cpu)
                res[n][c].append(v); dq[n] = d
    print('\nns per dc at ef=100 (two passes, alternating order)')
    for n in names:
        cols = '  '.join(f'{c} {res[n][c][0]:6.1f} {res[n][c][1]:6.1f}' for c in cores)
        print(f'{n:11s} {cols}   dcs/q {dq[n]:.0f}', flush=True)


if __name__ == '__main__':
    main()
