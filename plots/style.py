"""Shared figure style: one place for operator -> colour, marker, line style, display name, the rcParams, the print sizes,
and the values sidecar that repro/check_figures.py re-checks against the result JSONs.

Palette: eight categorical colours in a fixed order, checked for colour-vision-deficiency contrast between adjacent
pairs (not between all pairs for more than three hues), so every operator also has its own marker and line
style, and panels with up to four series are labelled directly. Unmerged segments and rebuilds are neutral grey;
reference lines are black dotted.

Every figure script calls `args()` (results root, output dir), draws, records each plotted value with `V.rec(...)` (which
also prints it) and calls `save(fig, out, name)`, which writes <name>.pdf, <name>.png (dpi 200) and
<name>.values.json (label, value, and a derivation spec that check_figures.py evaluates on its own)."""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

COL_W, FULL_W = 3.33, 7.0          # print sizes (in): PVLDB column, full text width
T = '0.9'                          # target recall of every H / D_R in the figures

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 7, 'axes.labelsize': 7,
    'axes.titlesize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
    'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.minor.width': 0.4,
    'ytick.minor.width': 0.4, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5,
    'ytick.minor.size': 1.5, 'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5, 'axes.labelpad': 2,
    'axes.edgecolor': '#555555', 'xtick.color': '#555555', 'ytick.color': '#555555',
    'xtick.labelcolor': '#222222', 'ytick.labelcolor': '#222222', 'axes.labelcolor': '#222222', 'text.color': '#222222',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False,
    'lines.linewidth': 1.0, 'lines.markersize': 3.5, 'lines.markeredgewidth': 0.8,
    'legend.frameon': False, 'legend.handlelength': 2.0, 'legend.handletextpad': 0.4, 'legend.columnspacing': 1.0,
    'legend.borderaxespad': 0.2, 'legend.labelspacing': 0.25,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 200, 'figure.dpi': 200,
})

GREY, GREY_LIGHT = '#6b6b6b', '#a8a8a8'   # unmerged segments / rebuild; secondary grey
REF = dict(color='k', lw=0.5, ls=':')     # reference lines (H = 1, D_R = 0, knee threshold, one rebuild)

# operator -> (display name, colour, marker, line style); defined once, used by every figure
OPS = {
    'insert':        ('Ins-flat',          '#257de0', 'o', '-'),
    'closure':       ('Closure',           '#f47230', 's', '-'),
    'hnsw_insert':   ('Ins-hnsw',          '#00b894', '^', '--'),
    'fastener':      ('FASTENER',          '#f2a600', 'h', '-'),
    'hm_es':         ('HM-port',           '#ee7fac', 'v', '--'),
    'lucene_rule':   ('JoinPath',          '#008a17', 'P', '-.'),
    'fgim':          ('FGIM',              '#6a4ce2', '*', '-'),
    'hm_merge':      ('HM',                '#ec4647', 'D', '-'),
    'hnsw_separate': ('unmerged segments', GREY,      'X', '-'),
    'rebuild':       ('rebuild',           GREY,      'X', ':'),
}
NAME = {k: v[0] for k, v in OPS.items()}
COL = {k: v[1] for k, v in OPS.items()}
MK = {k: v[2] for k, v in OPS.items()}
LS = {k: v[3] for k, v in OPS.items()}

# shades within one operator family (Figure 2c Closure variants, Figure 3b HM per dataset); darkest = most searching
CLOSURE_SHADES = ['#f9a77c', '#f47230', '#c4521b', '#8a3409']
HM_SHADES = ['#f59a9b', '#ec4647', '#b92b2c', '#7d1718', '#c86f70']


def style(op, filled=True, **kw):
    """Keyword arguments for ax.plot of operator `op`; filled=False gives the hollow marker used for single runs."""
    d = dict(color=COL[op], marker=MK[op], ls=LS[op], mfc=COL[op] if filled else 'white', mec=COL[op])
    d.update(kw)
    return d


def args():
    root = sys.argv[1] if len(sys.argv) > 1 else 'results/A'
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures'
    os.makedirs(out, exist_ok=True)
    return root, out


def load(path):
    with open(path) as f:
        return json.load(f)


def seed_files(base, s12, s13):
    """[seed-11 file, seed-12 file, seed-13 file] when all three exist, else [base]."""
    fs = [base, s12, s13]
    return fs if all(os.path.exists(f) for f in fs) else [base]


class Values:
    """Collects every plotted value with a derivation spec (see repro/check_figures.py for the spec language)."""

    def __init__(self, fig, root):
        self.fig, self.root, self.items = fig, root, []

    def rel(self, path):
        return os.path.relpath(path, self.root)

    def rec(self, label, value, spec):
        self.items.append({'label': label, 'value': value, 'spec': spec})
        print(f'{self.fig} | {label} = {value:.6g}' if isinstance(value, float) else f'{self.fig} | {label} = {value}')
        return value

    def write(self, out, name):
        p = os.path.join(out, f'{name}.values.json')
        with open(p, 'w') as f:
            json.dump({'figure': name, 'n': len(self.items), 'items': self.items}, f, indent=1)
        print('wrote', p, f'({len(self.items)} values)')


def save(fig, out, name, V=None):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out, f'{name}.{ext}'))   # exact figsize (no tight bbox), so print size is known
    print('wrote', os.path.join(out, name + '.{pdf,png}'), 'size %.2f x %.2f in' % tuple(fig.get_size_inches()))
    if V is not None:
        V.write(out, name)


def panel_label(ax, text, x=0.0, y=1.0, **kw):
    ax.text(x, y, text, transform=ax.transAxes, ha='left', va='bottom', fontsize=7, fontweight='bold', **kw)
