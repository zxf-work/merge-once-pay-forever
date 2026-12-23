"""Streamwise int8 affine quantisation of a float32 big-ann .fbin base (int32 n, int32 d, rows).

Writes OUT.i8bin (same header, int8 rows) and OUT.i8bin.tab.npz (scale float32[d], offset
float32[d]): x_j ~= code_j * scale_j + offset_j, table fitted on a random sample of --sample rows
(mb.Space.quantize_int8_table: offset = mid-range, scale = range / 254, codes in [-127, 127]).
Memory: one block of --block rows (float32) at a time, so a 100M x 768-d file (307 GB) needs
~3 GB. Use the output with `python -m bench.driver.lifecycle --src raw --base OUT.i8bin ...`.

  python -m bench.driver.quantize base.fbin base.i8bin [--n N] [--sample 1000000] [--block 1000000] [--seed 3]
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (ROOT, os.path.join(ROOT, 'bench', 'python')):
    if p not in sys.path:
        sys.path.insert(0, p)


def fbin_shape(path):
    hdr = np.fromfile(path, dtype=np.int32, count=2)
    d = int(hdr[1])
    avail = (os.path.getsize(path) - 8) // (d * 4)
    return avail, d


def read_rows(path, d, start, count):
    return np.fromfile(path, dtype=np.float32, count=count * d, offset=8 + start * d * 4).reshape(count, d)


def fit_table(path, n, d, sample_n, seed, block=1 << 16):
    """Table from a random row sample read in contiguous chunks (sorted offsets)."""
    import mergebench as mb
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(n, min(sample_n, n), replace=False))
    parts, i = [], 0
    while i < len(rows):   # read runs of nearby rows as one contiguous chunk
        j = i
        while j + 1 < len(rows) and rows[j + 1] - rows[i] < block:
            j += 1
        chunk = read_rows(path, d, int(rows[i]), int(rows[j] - rows[i] + 1))
        parts.append(chunk[rows[i:j + 1] - rows[i]])
        i = j + 1
    samp = np.ascontiguousarray(np.concatenate(parts))
    return mb.Space.quantize_int8_table(samp)


def quantize_file(src, dst, n=None, sample_n=1_000_000, block=1_000_000, seed=3, verbose=True):
    import mergebench as mb
    avail, d = fbin_shape(src)
    n = avail if n is None else min(int(n), avail)
    scale, offset = fit_table(src, n, d, sample_n, seed)
    np.savez(dst + '.tab.npz', scale=scale, offset=offset, n=n, d=d, sample=min(sample_n, n), seed=seed, src=src)
    with open(dst, 'wb') as f:
        np.array([n, d], dtype=np.int32).tofile(f)
        for s in range(0, n, block):
            c = min(block, n - s)
            mb.Space.encode_int8(read_rows(src, d, s, c), scale, offset).tofile(f)
            if verbose:
                print(f'  {s + c:,}/{n:,}', flush=True)
    return scale, offset


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--sample', type=int, default=1_000_000)
    ap.add_argument('--block', type=int, default=1_000_000)
    ap.add_argument('--seed', type=int, default=3)
    a = ap.parse_args(argv)
    scale, offset = quantize_file(a.src, a.dst, a.n, a.sample, a.block, a.seed)
    print(f'wrote {a.dst} (+ .tab.npz); scale mean {scale.mean():.4g} min {scale.min():.4g} max {scale.max():.4g}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
