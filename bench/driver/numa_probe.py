"""NUMA probe for the time-H mismatch on the cluster.

Hypothesis: on 2-socket nodes, single-thread search time per distance computation depends on where the graph's pages
were first touched (64-thread build -> spread over both sockets; single-thread build or file load -> one socket) and on
which socket the timing thread runs. Distance computations are unaffected.

Test (SIFT1M, hnswlib M16/ef_c 100, ef 100, 1000 queries, best of 3):
  G64  built with 64 threads (default policy)          timed from a core on node 0 and on node 1
  G1n0 built with 1 thread pinned to node 0             timed from node 0 and node 1
  then the same two builds under set_mempolicy(MPOL_INTERLEAVE) (the candidate fix), timed the same way.
Prints ns per distance computation for each (graph, timing node). No output files.
Usage: python bench/driver/numa_probe.py --data_root $DATA_ROOT [--n 1000000]"""
import argparse
import ctypes
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'python'))
from bench.driver import datasets  # noqa: E402
import mergebench as mb  # noqa: E402

MPOL_DEFAULT, MPOL_INTERLEAVE = 0, 3
SYS_set_mempolicy = 238  # x86_64


def node_cpus():
    out = {}
    for p in sorted(glob.glob('/sys/devices/system/node/node[0-9]*/cpulist')):
        nid = int(p.split('/node')[-1].split('/')[0])
        cpus = []
        for part in open(p).read().strip().split(','):
            a, _, b = part.partition('-')
            cpus += list(range(int(a), int(b or a) + 1))
        out[nid] = cpus
    return out


def set_policy(mode, nodes):
    libc = ctypes.CDLL(None, use_errno=True)
    mask = ctypes.c_ulong(sum(1 << n for n in nodes)) if mode == MPOL_INTERLEAVE else ctypes.c_ulong(0)
    r = libc.syscall(SYS_set_mempolicy, mode, ctypes.byref(mask) if mode else None, 64 if mode else 0)
    if r != 0:
        raise OSError(ctypes.get_errno(), 'set_mempolicy failed')


def build(sp, n, threads):
    h = mb.HnswIndex(sp, 16, 100, n, 100, 'hnswlib', False)
    h.add_items(np.arange(n, dtype=np.int64), threads)
    return h


def time_on(g, Q, cpus, ef=100, k=10, reps=3):
    os.sched_setaffinity(0, {cpus[1]})
    best = None
    for _ in range(reps):
        _, _, dcs, ns = g.search_batch(Q, ef, k, None, 1)
        ns = np.asarray(ns, dtype=np.int64)
        best = ns if best is None else np.minimum(best, ns)
    return float(best.sum()) / float(np.asarray(dcs).sum()), float(np.mean(dcs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--n', type=int, default=1000000)
    a = ap.parse_args()
    allowed = os.sched_getaffinity(0)                 # a shared (non-exclusive) job only owns some cores
    nc = {k: [c for c in v if c in allowed] for k, v in node_cpus().items()}
    nc = {k: v for k, v in nc.items() if len(v) >= 2}
    allc = sorted(c for v in nc.values() for c in v)
    nthr = len(allc)
    print('threads for the parallel build:', nthr)
    print('nodes:', {k: f'{v[0]}-{v[-1]} ({len(v)})' for k, v in nc.items()}, flush=True)
    if len(nc) < 2:
        print('single NUMA node: nothing to test'); return
    n0, n1 = sorted(nc)[:2]
    X, Q, _, _ = datasets.load('sift1m', a.n, 1000, a.data_root, with_gt=False)
    Q = np.ascontiguousarray(Q, dtype=np.float32)
    for pol in ('default', 'interleave'):
        set_policy(MPOL_INTERLEAVE if pol == 'interleave' else MPOL_DEFAULT, list(nc))
        os.sched_setaffinity(0, set(nc[n0]))          # load the vectors from node 0 (as a single-threaded loader would)
        Xc = np.array(X, dtype=np.float32, copy=True)  # fresh pages under this policy
        sp = mb.Space(Xc)
        os.sched_setaffinity(0, set(allc))
        t = time.time(); g64 = build(sp, a.n, nthr); b64 = time.time() - t
        os.sched_setaffinity(0, {nc[n0][1]})
        t = time.time(); g1 = build(sp, a.n, 1); b1 = time.time() - t
        for name, g in (('G64', g64), ('G1n0', g1)):
            r0 = time_on(g, Q, nc[n0]); r1 = time_on(g, Q, nc[n1])
            print(f'{pol:10s} {name:5s} ns/dc timed on node{n0} {r0[0]:6.1f}  node{n1} {r1[0]:6.1f}   dcs/q {r0[1]:.0f}'
                  f'   (build {b64 if name == "G64" else b1:.0f}s)', flush=True)
        del g64, g1, sp, Xc
        os.sched_setaffinity(0, set(allc))


if __name__ == '__main__':
    main()
