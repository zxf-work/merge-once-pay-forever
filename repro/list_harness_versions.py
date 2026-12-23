"""List the harness builds behind the result files. Python 3 stdlib only. Run from the package root:

    python3 repro/list_harness_versions.py [RESULTS_ROOT=results/A] [--files]

Every result JSON written by the harness drivers records `harness_version` (bench/driver/version.py: the first 16 hex
digits of sha256 over bench/cpp/* in sorted order), at the top level and in some nested records. For each distinct
value this prints the number of files and, per directory, how many files carry it. --files also prints every file
path (tab-separated: version, path). Files that record no harness_version (e.g. the cuVS CAGRA runs, whose C++ is
bench/gpu/cagra_chain.cpp, and summaries written by analysis scripts) are counted under "(none)". A file whose records
carry more than one version is listed under each and counted in the "mixed" line.
The shipped bench/cpp hashes to the value printed as "shipped".
"""
import collections
import hashlib
import json
import os
import sys


def shipped_version(cpp_dir):
    h = hashlib.sha256()
    for name in sorted(os.listdir(cpp_dir)):
        p = os.path.join(cpp_dir, name)
        if os.path.isfile(p):
            h.update(name.encode())
            with open(p, 'rb') as f:
                h.update(f.read())
    return h.hexdigest()[:16]


def versions_in(obj, acc):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == 'harness_version' and isinstance(v, str):
                acc.add(v)
            else:
                versions_in(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            versions_in(v, acc)
    return acc


def main(argv):
    args = [a for a in argv if not a.startswith('--')]
    root = args[0] if args else 'results/A'
    show_files = '--files' in argv
    per_ver = collections.defaultdict(list)
    mixed, unreadable = [], []
    for d, _, files in os.walk(root):
        for f in files:
            if not f.endswith('.json'):
                continue
            p = os.path.join(d, f)
            try:
                with open(p) as fh:
                    obj = json.load(fh)
            except (ValueError, UnicodeDecodeError):
                unreadable.append(p)
                continue
            vs = versions_in(obj, set())
            rel = os.path.relpath(p, root)
            if not vs:
                per_ver['(none)'].append(rel)
            for v in vs:
                per_ver[v].append(rel)
            if len(vs) > 1:
                mixed.append((rel, sorted(vs)))
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ship = shipped_version(os.path.join(pkg, 'bench', 'cpp'))
    print(f'results root: {root}; shipped bench/cpp harness_version: {ship}')
    order = sorted(per_ver, key=lambda v: (v == '(none)', -len(per_ver[v]), v))
    print('\n| harness_version | files | directories (files) |\n|---|---|---|')
    for v in order:
        dirs = collections.Counter(os.path.dirname(p) or '.' for p in per_ver[v])
        ds = ', '.join(f'`{k}/` ({n})' for k, n in sorted(dirs.items()))
        tag = ' (shipped)' if v == ship else ''
        print(f'| `{v}`{tag} | {len(per_ver[v])} | {ds} |')
    print(f'\nmixed (more than one version in one file): {len(mixed)}')
    for rel, vs in mixed:
        print(f'  {rel}: {", ".join(vs)}')
    if unreadable:
        print(f'unreadable JSON: {len(unreadable)}')
        for p in unreadable:
            print('  ' + p)
    if show_files:
        print('\nversion\tpath')
        for v in order:
            for p in sorted(per_ver[v]):
                print(f'{v}\t{p}')


if __name__ == '__main__':
    main(sys.argv[1:])
