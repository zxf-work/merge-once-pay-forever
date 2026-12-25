# CPU time on the CPU workstation: how much it varies between identical runs

## What and why
Merge and rebuild costs are reported in distance computations (dcs) and in CPU seconds. dcs are deterministic for a
given input; CPU seconds also depend on what else the machine is doing. Two SIFT1M R=5 runs of RNSM (seeds 11 and 12)
overlapped a short unrelated run on the same machine, so we reran both with the same command, to measure how far CPU
time moves when the work does not.

## How
`runs/rnsm_rerun_cpu.sh` repeats the two runs of `runs/rnsm_cpu.sh` (both operators, same seeds, same run directory,
8 threads). Originals: `cpu/rnsm/f2ext_sift1m_sequential_R5{,_s12}_{rnsm,rnsm_ngm}.json`; reruns: the same names
under `cpu/rnsm_rerun/`.

| Run | Operator | Cumulative merge CPU (s) | Rebuild CPU (s) | Merge / rebuild CPU | Cumulative merge dcs, rerun vs original |
|---|---|---|---|---|---|
| seed 11 | RGTM (`rnsm`) | 164.8 → 189.4 | 242.2 → 243.0 | 0.680 → 0.780 | +0.002% |
| seed 11 | CM (`rnsm_ngm`) | 290.6 → 323.3 | 242.2 → 243.0 | 1.200 → 1.331 | 0.000% |
| seed 12 | RGTM (`rnsm`) | 167.4 → 187.3 | 242.5 → 292.3 | 0.690 → 0.641 | 0.000% |
| seed 12 | CM (`rnsm_ngm`) | 278.8 → 279.2 | 242.5 → 292.3 | 1.150 → 0.955 | 0.000% |

## What we learned
- The graphs are the same: cumulative merge dcs agree to 2e-5 and the final layer-0 degree to 1e-5.
- CPU time is not: the merge CPU of identical work moved by up to 15%, and the rebuild CPU of one reference by 20%
  (242.5 → 292.3 s). The ratio of the two moved by 0.05–0.20.
- D_R at recall 0.9 moved by about 0.01 (0.147 → 0.135 at most), because the reference is rebuilt with 8 threads and
  hnswlib's multi-threaded build is not deterministic.
- Consequences for every CPU-time number from this machine: dcs are the primary cost; CPU ratios are given as a
  min–max range over runs; ratios that differ by less than about 20% are not distinguished. The original runs stay
  primary (`cpu/rnsm/`); the reruns are the control.
