"""Streamwise float32 .fbin -> float16 .f16bin (same header: int32 n, int32 d, then float16 rows;
numpy round-to-nearest-even). One block of --block rows at a time (a 100M x 768-d base needs ~3 GB).
Use with `python -m bench.driver.lifecycle --src raw --base OUT.f16bin ...` (--dtype auto -> float16).

  python -m bench.driver.tofp16 base.fbin base.f16bin [--n N] [--block 1000000]
"""
import argparse
import sys

import numpy as np

from bench.driver.quantize import fbin_shape, read_rows


def convert_file(src, dst, n=None, block=1_000_000, verbose=True):
    avail, d = fbin_shape(src)
    n = avail if n is None else min(int(n), avail)
    with open(dst, 'wb') as f:
        np.array([n, d], dtype=np.int32).tofile(f)
        for s in range(0, n, block):
            c = min(block, n - s)
            read_rows(src, d, s, c).astype(np.float16).tofile(f)
            if verbose:
                print(f'  {s + c:,}/{n:,}', flush=True)
    return n, d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--block', type=int, default=1_000_000)
    a = ap.parse_args(argv)
    n, d = convert_file(a.src, a.dst, a.n, a.block)
    print(f'wrote {a.dst}: {n} x {d} float16')
    return 0


if __name__ == '__main__':
    sys.exit(main())
