"""Shared helpers for the table scripts (stdlib only)."""
import json
import math
import os
import sys

# Package root = two levels above this folder (artifact/repro/tables -> artifact).
PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def results_root(argv):
    """Results root from argv[1], else <package root>/results/A."""
    return argv[1] if len(argv) > 1 else os.path.join(PKG_ROOT, 'results', 'A')


def load(root, rel):
    """JSON at root/rel, or None if the file is missing (reported as MISSING by the caller)."""
    p = os.path.join(root, rel)
    if not os.path.exists(p):
        print(f'MISSING file: {rel}', file=sys.stderr)
        return None
    with open(p) as fh:
        return json.load(fh)


def interp(curve, target, idx=2):
    """Cost to reach `target` recall: linear interpolation between the two measured points that bracket it
    (same rule as bench/driver/metrics.py::interp_cost_at_recall). Curve rows are [ef, recall, cost...];
    idx selects the cost column (2 = distance computations, or seconds for CAGRA GPU curves)."""
    pts = sorted(curve, key=lambda t: t[idx])
    if pts and pts[0][1] >= target:
        return pts[0][idx]
    for p0, p1 in zip(pts, pts[1:]):
        r0, c0, r1, c1 = p0[1], p0[idx], p1[1], p1[idx]
        if r0 < target <= r1:
            return c0 + (c1 - c0) * (target - r0) / (r1 - r0)
    if pts and pts[-1][1] >= target:
        return pts[-1][idx]
    return float('nan')


def H(curve, ref_curve, target, idx=2):
    """Cost ratio at matched recall: cost(curve) / cost(ref_curve)."""
    return interp(curve, target, idx) / interp(ref_curve, target, idx)


def crosscheck(label, recomputed, stored, tol=5e-4):
    """Warn (stderr) if a value recomputed from the curves differs from the value stored in the JSON."""
    if stored is None or recomputed is None:
        return
    if not (abs(recomputed - stored) <= tol or (math.isnan(recomputed) and math.isnan(stored))):
        print(f'NOTE {label}: recomputed {recomputed:.4f} != stored {stored:.4f}', file=sys.stderr)


def fmt(x, n=2):
    """Fixed-point rounding as printed in the paper; None -> 'MISSING'."""
    if x is None:
        return 'MISSING'
    if isinstance(x, str):
        return x
    if math.isnan(x):
        return 'nan'
    s = f'{x:.{n}f}'
    return '0.00' if s == '-0.00' else s


def print_table(header, rows):
    """rows: list of lists of strings; prints aligned columns."""
    w = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    line = lambda r: '  '.join(str(c).ljust(w[i]) if i == 0 else str(c).rjust(w[i]) for i, c in enumerate(r))
    print(line(header))
    print('  '.join('-' * x for x in w))
    for r in rows:
        print(line(r))
