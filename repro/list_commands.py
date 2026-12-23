"""Print the exact driver command recorded in every result JSON (field `command`, or `cmd` / `args`), normalised so it
runs from the package root: interpreter paths and per-machine prefixes are cut back to `bench/...` / `exp/...`, the data
directory becomes $DATA_ROOT and scratch output directories become $OUT. Usage: python3 repro/list_commands.py
[results/A] > runs/COMMANDS.tsv   (columns: result file, command). Stdlib only."""
import json, os, re, shlex, sys

root = sys.argv[1] if len(sys.argv) > 1 else 'results/A'


def norm(cmd):
    if isinstance(cmd, list):
        cmd = ' '.join(shlex.quote(str(c)) for c in cmd)
    cmd = re.sub(r'\$\{HOME\}/mvi_ext/tools/(lifecycle_ext|oneshot)\.py', r'bench/driver/\1.py', cmd)  # deployed copies
    cmd = re.sub(r'\S*/(bench|exp)/', r'\1/', cmd)                      # .../bench/driver/x.py -> bench/driver/x.py
    cmd = re.sub(r'(--data_root[ =])\S+', r'\1$DATA_ROOT', cmd)
    cmd = re.sub(r'(--(?:out|work|per_query|trace_dir|save_graph)[ =])/tmp/\S*?/((?:out|work)/)?', r'\1$OUT/', cmd)
    cmd = re.sub(r'/tmp/mvi_[A-Za-z0-9]+', '$WORK', cmd)
    cmd = re.sub(r'\$WORK_[A-Za-z0-9_]+', '$WORK', cmd)
    cmd = re.sub(r"\$\{HOME\}/mvi[A-Za-z0-9_]*/(?:ext_)?build/", "third_party/build/", cmd)   # HM / FGIM binaries
    cmd = re.sub(r"\$\{?HOME\}?/mvi[A-Za-z0-9_]*/", "$WORK/", cmd)                         # per-run work dirs
    return 'python ' + cmd if cmd.split()[0].endswith('.py') else cmd


def guess_driver(d):
    a = d['args']
    if 'mode' in a:
        return 'bench/driver/diag2.py'          # diagnosis family D (runs/diagD_cluster.sbatch)
    if 'graph' in a and 'fresh' in a:
        return 'bench/driver/diag.py'           # diagnosis D.1 (runs/diag_cluster.sbatch)
    if 'S' in a:
        return 'exp/eab_e5_lifecycle.py'        # E5 protocol (runs/cpu_e5_sift1m.sh)
    return '<driver>'


def from_args(d):
    a = d.get('args')
    if not isinstance(a, dict):
        return None
    drv = d.get('driver') or d.get('script') or guess_driver(d)
    parts = [drv] + [f'--{k} {shlex.quote(str(v))}' for k, v in a.items() if v not in (None, False)]
    return ' '.join(parts) + '   # rebuilt from args'


rows = 0
for dp, _, fs in sorted(os.walk(root)):
    for n in sorted(fs):
        if not n.endswith('.json'):
            continue
        p = os.path.join(dp, n)
        try:
            d = json.load(open(p))
        except ValueError:
            continue
        if not isinstance(d, dict):
            continue
        c = d.get('command') or d.get('cmd') or from_args(d)
        if c:
            print(f'{p}\t{norm(c)}'); rows += 1
print(f'# {rows} result files with a recorded command', file=sys.stderr)
