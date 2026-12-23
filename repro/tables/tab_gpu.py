"""Paper Table 6 (tab:gpu; paper source tab5_gpu.tex, not shipped): cuVS CAGRA, five sequential merges, degree 64.
Input: results/A/gpu/cagra/cagra_<set>_R5_deg64.json.
  H      = cost(chain) / cost(fresh CAGRA build of the same live set) at recall 0.9, cost = CPU distance
           computations, from eval[<round>][<chain>]['cpu_curve'] vs eval[<round>]['fresh']['cpu_curve']
           (rows [ef, recall, dcs, us]); stored value: eval[r][chain]['H_r']['0.9'].
  H_gpu  = same ratio at recall 0.95 on 'gpu_curve' (rows [itopk, recall, seconds per 10K-query batch]);
           stored: ['H_r_gpu']['0.95'].
  cost   = merge_s (chains[<chain>]['lines'], round r) / build_s (chains['fresh']['lines'], round r),
           shown as min--max over rounds 1..5.
Usage: python3 tab_gpu.py [results/A]"""
import sys

from _common import H, crosscheck, fmt, load, print_table, results_root

ROWS = [('SIFT1M', 'gpu/cagra/cagra_sift1m_n1000000_R5_deg64.json'),
        ('GIST1M', 'gpu/cagra/cagra_gist1m_n1000000_R5_deg64.json'),
        ('BigANN-5M', 'gpu/cagra/cagra_bigann10m_n5000000_R5_deg64.json')]
COLS = ['FASTENER H r1', 'FASTENER H r5', 'FASTENER Hgpu r5', 'FASTENER cost', 'REBUILD H r5', 'REBUILD cost']


def h_cpu(j, r, chain, label):
    e = j['eval'][str(r)]
    v = H(e[chain]['cpu_curve'], e['fresh']['cpu_curve'], 0.9)
    crosscheck(label, v, e[chain].get('H_r', {}).get('0.9'))
    return v


def h_gpu(j, r, chain, label):
    e = j['eval'][str(r)]
    v = H(e[chain]['gpu_curve'], e['fresh']['gpu_curve'], 0.95)
    crosscheck(label, v, e[chain].get('H_r_gpu', {}).get('0.95'))
    return v


def cost_range(j, chain):
    """'min--max' over rounds of merge_s / fresh build_s of the same round."""
    merge = {l['round']: l['merge_s'] for l in j['chains'][chain]['lines'] if 'merge_s' in l}
    build = {l['round']: l['build_s'] for l in j['chains']['fresh']['lines'] if 'round' in l and 'build_s' in l}
    ratios = [merge[r] / build[r] for r in sorted(merge) if r in build]
    if len(ratios) != j['R_merges']:
        return 'MISSING'
    return f'{fmt(min(ratios))}--{fmt(max(ratios))}'


def compute(root):
    out = {}
    for name, f in ROWS:
        j = load(root, f)
        if j is None:
            out.update({(name, c): 'MISSING' for c in COLS})
            continue
        R = j['R_merges']
        out[(name, 'FASTENER H r1')] = fmt(h_cpu(j, 1, 'fastener', f'{name} FASTENER H r1'))
        out[(name, 'FASTENER H r5')] = fmt(h_cpu(j, R, 'fastener', f'{name} FASTENER H r{R}'))
        out[(name, 'FASTENER Hgpu r5')] = fmt(h_gpu(j, R, 'fastener', f'{name} FASTENER Hgpu r{R}'))
        out[(name, 'FASTENER cost')] = cost_range(j, 'fastener')
        out[(name, 'REBUILD H r5')] = fmt(h_cpu(j, R, 'rebuild', f'{name} REBUILD H r{R}'))
        out[(name, 'REBUILD cost')] = cost_range(j, 'rebuild')
    return out


def main():
    v = compute(results_root(sys.argv))
    rows = [[n, f"{v[(n, 'FASTENER H r1')]} -> {v[(n, 'FASTENER H r5')]}", v[(n, 'FASTENER Hgpu r5')],
             v[(n, 'FASTENER cost')], v[(n, 'REBUILD H r5')], v[(n, 'REBUILD cost')]] for n, _ in ROWS]
    print('Table tab:gpu (H at recall 0.9 in CPU dcs; Hgpu at recall 0.95; cost = merge / fresh-build GPU time, min--max over rounds)')
    print_table(['Dataset', 'FASTENER H r1 -> r5', 'Hgpu r5', 'cost', 'REBUILD H r5', 'cost'], rows)


if __name__ == '__main__':
    main()
