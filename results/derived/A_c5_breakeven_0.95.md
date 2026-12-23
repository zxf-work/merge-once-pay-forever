target recall 0.95

### closure vs insert (flat)
| run | Q* dcs | rho* dcs | Q*_last dcs | Q* time | rho* time | ns/dcs | events | notes |
|---|---|---|---|---|---|---|---|---|
| deep1m_sequential_R10 | 8.96e+05 | 9.86 | 3.22e+05 | 2.46e+05 | 2.7 | 104 | 10/10 | - |
| deep1m_sequential_R20 | 1.79e+05 | 3.77 | A-dominates | 5.1e+04 | 1.07 | 105 | 20/20 | - |
| deep1m_sequential_R2 | 8.91e+06 | 26.7 | 6.12e+06 | 2.4e+06 | 7.19 | 105 | 2/2 | - |
| deep1m_sequential_R40 | A-dominates | - | A-dominates | A-dominates | - | 104 | 40/40 | - |
| deep1m_sequential_R5 | 2.73e+06 | 16.4 | 1.48e+06 | 7.38e+05 | 4.43 | 106 | 5/5 | - |
| deep1m_tiered_R10 | 3.27e+06 | 36 | 1.75e+06 | 9.15e+05 | 10.1 | 100 | 10/10 | tiered: per-event-output comparison |
| deep1m_tiered_R20 | 2.03e+06 | 42.5 | 1.14e+06 | 5.26e+05 | 11.1 | 96 | 20/20 | tiered: per-event-output comparison |
| deep1m_tiered_R2 | 8.91e+06 | 26.7 | 6.12e+06 | 2.16e+06 | 6.49 | 110 | 2/2 | tiered: per-event-output comparison |
| deep1m_tiered_R40 | 1.3e+06 | 53.2 | 7.5e+05 | 3.96e+05 | 16.2 | 87 | 40/40 | tiered: per-event-output comparison |
| deep1m_tiered_R5 | 5.87e+06 | 35.2 | 3.78e+06 | 1.39e+06 | 8.33 | 117 | 5/5 | tiered: per-event-output comparison |
| gist1m_sequential_R10 | B-dominates | - | B-dominates | B-dominates | - | 308 | 10/10 | - |
| gist1m_sequential_R20 | B-dominates | - | reversed 4.58e+04 | B-dominates | - | 317 | 20/20 | - |
| gist1m_sequential_R2 | B-dominates | - | B-dominates | B-dominates | - | 331 | 2/2 | - |
| gist1m_sequential_R40 | reversed 9.38e+04 | - | reversed 8.67e+04 | reversed 3.93e+04 | - | 310 | 40/40 | - |
| gist1m_sequential_R5 | B-dominates | - | B-dominates | B-dominates | - | 313 | 5/5 | - |
| gist1m_tiered_R10 | B-dominates | - | B-dominates | B-dominates | - | 297 | 10/10 | tiered: per-event-output comparison |
| gist1m_tiered_R20 | B-dominates | - | B-dominates | B-dominates | - | 291 | 20/20 | tiered: per-event-output comparison |
| gist1m_tiered_R2 | B-dominates | - | B-dominates | B-dominates | - | 323 | 2/2 | tiered: per-event-output comparison |
| gist1m_tiered_R40 | 1.57e+06 | 64.5 | B-dominates | 7.96e+05 | 32.6 | 273 | 40/40 | tiered: per-event-output comparison |
| gist1m_tiered_R5 | B-dominates | - | B-dominates | B-dominates | - | 305 | 5/5 | tiered: per-event-output comparison |
| glove100_sequential_R10 | incomplete 5/10 | - | na | incomplete 5/10 | - | 127 | 5/10 | - |
| glove100_sequential_R20 | incomplete 11/20 | - | na | incomplete 11/20 | - | 123 | 11/20 | - |
| glove100_sequential_R2 | incomplete 0/2 | - | na | - | - | - | 0/2 | - |
| glove100_sequential_R40 | incomplete 22/40 | - | na | incomplete 22/40 | - | 124 | 22/40 | - |
| glove100_sequential_R5 | incomplete 2/5 | - | na | incomplete 2/5 | - | 126 | 2/5 | - |
| glove100_tiered_R10 | incomplete 8/10 | - | na | incomplete 8/10 | - | 123 | 8/10 | tiered: per-event-output comparison |
| glove100_tiered_R20 | incomplete 18/20 | - | na | incomplete 18/20 | - | 117 | 18/20 | tiered: per-event-output comparison |
| glove100_tiered_R2 | incomplete 0/2 | - | na | - | - | - | 0/2 | tiered: per-event-output comparison |
| glove100_tiered_R40 | incomplete 38/40 | - | na | incomplete 38/40 | - | 97 | 38/40 | tiered: per-event-output comparison |
| glove100_tiered_R5 | incomplete 3/5 | - | na | incomplete 3/5 | - | 126 | 3/5 | tiered: per-event-output comparison |
| sift1m_sequential_R10 | 6.45e+05 | 7.09 | 1.91e+05 | 2.32e+05 | 2.55 | 185 | 10/10 | - |
| sift1m_sequential_R5 | 2.02e+06 | 12.1 | 1.09e+06 | 5.8e+05 | 3.48 | 151 | 5/5 | - |
| sift1m_tiered_R10 | 2.52e+06 | 27.7 | 1.42e+06 | 7.1e+05 | 7.81 | 151 | 10/10 | tiered: per-event-output comparison |
| sift1m_tiered_R5 | 4.4e+06 | 26.4 | 2.74e+06 | 1.09e+06 | 6.54 | 147 | 5/5 | tiered: per-event-output comparison |
| bigann100m_sequential_R10 | 3.23e+07 | 3.56 | 1.4e+07 | 1.25e+07 | 1.37 | 203 | 10/10 | - |
| bigann100m_sequential_R5 | 1e+08 | 6.02 | 5.35e+07 | 3.66e+07 | 2.19 | 206 | 5/5 | - |
| bigann100m_tiered_R5 | 1.75e+08 | 10.5 | 1.01e+08 | 5.4e+07 | 3.24 | 182 | 5/5 | tiered: per-event-output comparison |
| deep100m_sequential_R5 | 7.19e+07 | 4.32 | 4.44e+07 | 3.5e+07 | 2.1 | 207 | 5/5 | - |
| deep100m_tiered_R5 | 1.38e+08 | 8.26 | 8.03e+07 | 7.38e+07 | 4.43 | 166 | 5/5 | tiered: per-event-output comparison |
| msmarco100m_sequential_R5 | 1.53e+08 | 9.21 | 2.75e+07 | 8.95e+07 | 5.37 | 600 | 5/5 | - |

### hnsw_separate (no merge) vs hnsw_insert
| run | Q* dcs | rho* dcs | Q*_last dcs | Q* time | rho* time | ns/dcs | events | notes |
|---|---|---|---|---|---|---|---|---|
| deep1m_sequential_R10 | 1.04e+05 | 1.15 | 6.07e+04 | 1.5e+05 | 1.65 | 101 | 10/10 | - |
| deep1m_sequential_R20 | 3.03e+04 | 0.636 | 1.72e+04 | 4.32e+04 | 0.907 | 100 | 20/20 | - |
| deep1m_sequential_R2 | 9.88e+05 | 2.96 | 7.5e+05 | 1.45e+06 | 4.36 | 100 | 2/2 | - |
| deep1m_sequential_R40 | 1.02e+04 | 0.417 | 5.75e+03 | 1.44e+04 | 0.589 | 100 | 40/40 | B at floor: 15 |
| deep1m_sequential_R5 | 3.19e+05 | 1.91 | 2.01e+05 | 4.57e+05 | 2.74 | 102 | 5/5 | - |
| deep1m_tiered_R10 | 3.14e+05 | 3.45 | 1.78e+05 | 4.43e+05 | 4.87 | 99 | 10/10 | tiered: per-event-output comparison |
| deep1m_tiered_R20 | 1.66e+05 | 3.48 | 8.55e+04 | 1.96e+05 | 4.12 | 82 | 20/20 | tiered: per-event-output comparison |
| deep1m_tiered_R2 | 1.06e+06 | 3.19 | 8e+05 | 1.19e+06 | 3.56 | 95 | 2/2 | tiered: per-event-output comparison |
| deep1m_tiered_R40 | 9.87e+04 | 4.05 | 5.17e+04 | 1.89e+05 | 7.76 | 62 | 40/40 | tiered: per-event-output comparison; B at floor: 2 |
| deep1m_tiered_R5 | 5.78e+05 | 3.47 | 3.89e+05 | 8.48e+05 | 5.09 | 111 | 5/5 | tiered: per-event-output comparison |
| gist1m_sequential_R10 | 6.3e+04 | 0.693 | 3.56e+04 | 1.69e+05 | 1.86 | 331 | 10/10 | - |
| gist1m_sequential_R20 | 1.95e+04 | 0.41 | 1.07e+04 | 5.16e+04 | 1.08 | 338 | 20/20 | - |
| gist1m_sequential_R2 | 4.5e+05 | 1.35 | 3.36e+05 | 1.16e+06 | 3.47 | 357 | 2/2 | - |
| gist1m_sequential_R40 | 6.16e+03 | 0.253 | 3.28e+03 | 1.38e+04 | 0.566 | 368 | 40/40 | - |
| gist1m_sequential_R5 | 1.74e+05 | 1.04 | 1.09e+05 | 5.52e+05 | 3.31 | 395 | 5/5 | - |
| gist1m_tiered_R10 | 1.75e+05 | 1.92 | 9.51e+04 | 4.81e+05 | 5.29 | 316 | 10/10 | tiered: per-event-output comparison |
| gist1m_tiered_R20 | 1.06e+05 | 2.24 | 5.05e+04 | 3e+05 | 6.31 | 312 | 20/20 | tiered: per-event-output comparison |
| gist1m_tiered_R2 | 4.82e+05 | 1.45 | 3.69e+05 | 1.29e+06 | 3.88 | 335 | 2/2 | tiered: per-event-output comparison |
| gist1m_tiered_R40 | 6.25e+04 | 2.56 | 2.84e+04 | 1.8e+05 | 7.38 | 291 | 40/40 | tiered: per-event-output comparison |
| gist1m_tiered_R5 | 3.22e+05 | 1.93 | 2.13e+05 | 8.83e+05 | 5.3 | 321 | 5/5 | tiered: per-event-output comparison |
| glove100_sequential_R10 | 4.47e+04 | 0.416 | 2.37e+04 | 4.3e+04 | 0.4 | 147 | 10/10 | - |
| glove100_sequential_R20 | 1.44e+04 | 0.255 | 7.26e+03 | 1.41e+04 | 0.25 | 142 | 20/20 | - |
| glove100_sequential_R2 | 5.04e+05 | 1.28 | 3.25e+05 | 5.05e+05 | 1.28 | 144 | 2/2 | - |
| glove100_sequential_R40 | 5.02e+03 | 0.174 | 2.66e+03 | 4.8e+03 | 0.166 | 146 | 40/40 | - |
| glove100_sequential_R5 | 1.26e+05 | 0.639 | 6.94e+04 | 1.34e+05 | 0.677 | 143 | 5/5 | - |
| glove100_tiered_R10 | 1.31e+05 | 1.22 | 6.86e+04 | 1.51e+05 | 1.4 | 168 | 10/10 | tiered: per-event-output comparison |
| glove100_tiered_R20 | 8.01e+04 | 1.42 | 3.47e+04 | 7.64e+04 | 1.36 | 128 | 20/20 | tiered: per-event-output comparison |
| glove100_tiered_R2 | 4.59e+05 | 1.16 | 3.27e+05 | 4.51e+05 | 1.14 | 148 | 2/2 | tiered: per-event-output comparison |
| glove100_tiered_R40 | 5.56e+04 | 1.93 | 2.39e+04 | 7.57e+04 | 2.62 | 80 | 40/40 | tiered: per-event-output comparison |
| glove100_tiered_R5 | 2.34e+05 | 1.18 | 1.37e+05 | 2.37e+05 | 1.2 | 140 | 5/5 | tiered: per-event-output comparison |
| sift1m_sequential_R10 | 9.18e+04 | 1.01 | 5.44e+04 | 1.2e+05 | 1.32 | 136 | 10/10 | - |
| sift1m_sequential_R5 | 2.73e+05 | 1.64 | 1.68e+05 | 3.9e+05 | 2.34 | 130 | 5/5 | - |
| sift1m_tiered_R10 | 2.89e+05 | 3.18 | 1.66e+05 | 3.56e+05 | 3.92 | 118 | 10/10 | tiered: per-event-output comparison |
| sift1m_tiered_R5 | 5.07e+05 | 3.04 | 3.37e+05 | 4.53e+05 | 2.72 | 226 | 5/5 | tiered: per-event-output comparison |
| bigann100m_sequential_R10 | 5.28e+06 | 0.581 | 3.17e+06 | 5.08e+06 | 0.558 | 264 | 10/10 | - |
| bigann100m_sequential_R5 | 1.69e+07 | 1.01 | 1.01e+07 | 1.97e+07 | 1.18 | 232 | 5/5 | - |
| bigann100m_tiered_R5 | 3.17e+07 | 1.9 | 2.07e+07 | 3.46e+07 | 2.08 | 149 | 5/5 | tiered: per-event-output comparison |
| deep100m_sequential_R5 | 1.35e+07 | 0.809 | 8.37e+06 | 2.05e+07 | 1.23 | 227 | 5/5 | - |
| deep100m_tiered_R5 | 2.51e+07 | 1.5 | 1.68e+07 | 3.56e+07 | 2.13 | 226 | 5/5 | tiered: per-event-output comparison |
| msmarco100m_sequential_R5 | 1.06e+07 | 0.637 | 6.14e+06 | 1.01e+07 | 0.608 | 1166 | 5/5 | - |

### deletes (C6)
| run | pair (A -> B) | Q* dcs | rho* dcs | Q*_last dcs | Q* time | rho* time | ns/dcs | events | notes |
|---|---|---|---|---|---|---|---|---|---|
| sift1m_R5_p0_control | insert -> closure | 1.99e+06 | 12 | 1.08e+06 | 9.14e+05 | 5.48 | 140 | 5/5 | - |
| sift1m_R5_p0_control | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | A-dominates | - | 121 | 5/5 | - |
| sift1m_R5_p10_clustered | insert -> closure | 2.37e+06 | 14.2 | 1.44e+06 | 1.06e+06 | 6.38 | 141 | 5/5 | - |
| sift1m_R5_p10_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 118 | 5/5 | - |
| sift1m_R5_p10_clustered | hnsw_insert -> hnsw_separate | 2.12e+05 | 1.27 | 1.32e+05 | 2.25e+05 | 1.35 | 118 | 5/5 | - |
| sift1m_R5_p10_uniform | insert -> closure | 1.98e+06 | 11.9 | 1.23e+06 | 9.4e+05 | 5.64 | 139 | 5/5 | - |
| sift1m_R5_p10_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | reversed 2.84e+06 | - | 120 | 5/5 | - |
| sift1m_R5_p10_uniform | hnsw_insert -> hnsw_separate | 6.17e+05 | 3.7 | 5.19e+05 | 6.58e+05 | 3.95 | 120 | 5/5 | - |
| sift1m_R5_p20_clustered | insert -> closure | 2.88e+06 | 17.3 | 2e+06 | 1.34e+06 | 8.06 | 137 | 5/5 | - |
| sift1m_R5_p20_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 117 | 5/5 | - |
| sift1m_R5_p20_clustered | hnsw_insert -> hnsw_separate | 8.88e+04 | 0.533 | 5.68e+04 | 8.46e+04 | 0.507 | 117 | 5/5 | - |
| sift1m_R5_p20_clustered_upd_perturbed | insert -> closure | 4.9e+06 | 29.4 | 4.18e+06 | 2.17e+06 | 13 | 141 | 5/5 | - |
| sift1m_R5_p20_clustered_upd_perturbed | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | 1.03e+08 | 621 | 120 | 5/5 | - |
| sift1m_R5_p20_clustered_upd_perturbed | hnsw_insert -> hnsw_separate | 2.36e+05 | 1.41 | 1.86e+05 | 2.2e+05 | 1.32 | 120 | 5/5 | - |
| sift1m_R5_p20_clustered_upd_same | insert -> closure | 5.52e+06 | 33.1 | 4.33e+06 | 2.55e+06 | 15.3 | 141 | 5/5 | - |
| sift1m_R5_p20_clustered_upd_same | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 123 | 5/5 | - |
| sift1m_R5_p20_clustered_upd_same | hnsw_insert -> hnsw_separate | 1.88e+05 | 1.13 | 1.32e+05 | 1.87e+05 | 1.12 | 123 | 5/5 | - |
| sift1m_R5_p20_uniform | insert -> closure | 2.1e+06 | 12.6 | 1.45e+06 | 1e+06 | 6.02 | 139 | 5/5 | - |
| sift1m_R5_p20_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 119 | 5/5 | - |
| sift1m_R5_p20_uniform | hnsw_insert -> hnsw_separate | 6.75e+05 | 4.05 | 4.91e+05 | 6.39e+05 | 3.83 | 119 | 5/5 | - |
| sift1m_R5_p20_uniform_upd_perturbed | insert -> closure | 4.41e+06 | 26.5 | 3.37e+06 | 2.03e+06 | 12.2 | 141 | 5/5 | - |
| sift1m_R5_p20_uniform_upd_perturbed | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 119 | 5/5 | - |
| sift1m_R5_p20_uniform_upd_perturbed | hnsw_insert -> hnsw_separate | 9.69e+05 | 5.81 | 7.87e+05 | 9.05e+05 | 5.43 | 119 | 5/5 | - |
| sift1m_R5_p20_uniform_upd_same | insert -> closure | 4.61e+06 | 27.6 | 3.81e+06 | 2.16e+06 | 13 | 141 | 5/5 | - |
| sift1m_R5_p20_uniform_upd_same | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 122 | 5/5 | - |
| sift1m_R5_p20_uniform_upd_same | hnsw_insert -> hnsw_separate | 9.7e+05 | 5.82 | 7.96e+05 | 9.58e+05 | 5.75 | 122 | 5/5 | - |
| sift1m_R5_p30_clustered | insert -> closure | 3.42e+06 | 20.5 | 2.33e+06 | 1.65e+06 | 9.9 | 135 | 5/5 | - |
| sift1m_R5_p30_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 114 | 5/5 | - |
| sift1m_R5_p30_clustered | hnsw_insert -> hnsw_separate | 4.37e+04 | 0.262 | 3.21e+04 | 4.21e+04 | 0.253 | 114 | 5/5 | - |
| sift1m_R5_p30_uniform | insert -> closure | 1.97e+06 | 11.8 | 1.49e+06 | 9.52e+05 | 5.71 | 136 | 5/5 | - |
| sift1m_R5_p30_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 116 | 5/5 | - |
| sift1m_R5_p30_uniform | hnsw_insert -> hnsw_separate | 5.13e+05 | 3.08 | 3.15e+05 | 4.72e+05 | 2.83 | 116 | 5/5 | - |
| bigann10m_R10_p20_uniform | insert -> closure | 7.35e+06 | 8.08 | 5.4e+06 | 2.93e+06 | 3.23 | 127 | 10/10 | - |
| bigann10m_R10_p20_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 104 | 10/10 | - |
| bigann10m_R10_p20_uniform | hnsw_insert -> hnsw_separate | 2.13e+06 | 2.35 | 1.24e+06 | 1.7e+06 | 1.87 | 104 | 10/10 | - |
| bigann10m_R5_p10_uniform | insert -> closure | 1.56e+07 | 9.37 | 9.66e+06 | 6.25e+06 | 3.75 | 130 | 5/5 | - |
| bigann10m_R5_p10_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 108 | 5/5 | - |
| bigann10m_R5_p10_uniform | hnsw_insert -> hnsw_separate | 5.81e+06 | 3.48 | 4.9e+06 | 5.14e+06 | 3.08 | 108 | 5/5 | - |
| bigann10m_R5_p20_clustered | insert -> closure | 2.09e+07 | 12.5 | 1.32e+07 | 8.12e+06 | 4.87 | 129 | 5/5 | - |
| bigann10m_R5_p20_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 109 | 5/5 | - |
| bigann10m_R5_p20_clustered | hnsw_insert -> hnsw_separate | 9.56e+05 | 0.574 | 5.34e+05 | 7.72e+05 | 0.463 | 109 | 5/5 | - |
| bigann10m_R5_p20_uniform | insert -> closure | 1.5e+07 | 8.98 | 1.08e+07 | 6.09e+06 | 3.65 | 131 | 5/5 | - |
| bigann10m_R5_p20_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 108 | 5/5 | - |
| bigann10m_R5_p20_uniform | hnsw_insert -> hnsw_separate | 6.54e+06 | 3.92 | 4.99e+06 | 5.28e+06 | 3.17 | 108 | 5/5 | - |
| bigann10m_R5_p20_uniform_upd_perturbed | insert -> closure | 3.03e+07 | 18.2 | 2.41e+07 | 1.17e+07 | 7.05 | 131 | 5/5 | - |
| bigann10m_R5_p20_uniform_upd_perturbed | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | 1.56e+08 | 93.3 | 112 | 5/5 | - |
| bigann10m_R5_p20_uniform_upd_perturbed | hnsw_insert -> hnsw_separate | 9.02e+06 | 5.41 | 7.48e+06 | 6.68e+06 | 4.01 | 112 | 5/5 | - |
| bigann10m_R5_p30_uniform | insert -> closure | 1.54e+07 | 9.26 | 1.14e+07 | 6.44e+06 | 3.86 | 129 | 5/5 | - |
| bigann10m_R5_p30_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 106 | 5/5 | - |
| bigann10m_R5_p30_uniform | hnsw_insert -> hnsw_separate | 5.33e+06 | 3.2 | 3.28e+06 | 4.19e+06 | 2.52 | 106 | 5/5 | - |
| gist1m_R5_p10_uniform | insert -> closure | B-dominates | - | B-dominates | B-dominates | - | 777 | 5/5 | - |
| gist1m_R5_p10_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | reversed 3.19e+05 | - | 743 | 5/5 | - |
| gist1m_R5_p10_uniform | hnsw_insert -> hnsw_separate | 3.06e+05 | 1.83 | 2.8e+05 | 5.3e+05 | 3.18 | 743 | 5/5 | - |
| gist1m_R5_p20_clustered | insert -> closure | 1.04e+06 | 6.22 | 7.15e+05 | 8.38e+05 | 5.03 | 670 | 5/5 | - |
| gist1m_R5_p20_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 732 | 5/5 | - |
| gist1m_R5_p20_clustered | hnsw_insert -> hnsw_separate | 1.48e+04 | 0.0886 | 8.16e+03 | 2.44e+04 | 0.146 | 732 | 5/5 | - |
| gist1m_R5_p20_uniform | insert -> closure | B-dominates | - | B-dominates | B-dominates | - | 695 | 5/5 | - |
| gist1m_R5_p20_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | reversed 3.4e+05 | - | 654 | 5/5 | - |
| gist1m_R5_p20_uniform | hnsw_insert -> hnsw_separate | 2.03e+05 | 1.22 | 1.23e+05 | 3.09e+05 | 1.85 | 654 | 5/5 | - |
| gist1m_R5_p20_uniform_upd_perturbed | insert -> closure | B-dominates | - | B-dominates | B-dominates | - | 656 | 5/5 | - |
| gist1m_R5_p20_uniform_upd_perturbed | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | reversed 1.44e+05 | - | 639 | 5/5 | - |
| gist1m_R5_p20_uniform_upd_perturbed | hnsw_insert -> hnsw_separate | 4.38e+05 | 2.63 | 2.8e+05 | 7.07e+05 | 4.24 | 639 | 5/5 | - |
| gist1m_R5_p30_uniform | insert -> closure | 1.97e+07 | 118 | B-dominates | 2.34e+07 | 140 | 644 | 5/5 | - |
| gist1m_R5_p30_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | reversed 1.16e+05 | - | 650 | 5/5 | - |
| gist1m_R5_p30_uniform | hnsw_insert -> hnsw_separate | 1.26e+05 | 0.755 | 6.31e+04 | 1.61e+05 | 0.968 | 650 | 5/5 | - |

### CAGRA FASTENER (B) vs REBUILD (A), GPU seconds; query = GPU s per query at 0.95 in 10K-query batches
| run | Q* | rho* | per round | events | notes |
|---|---|---|---|---|---|
| bigann10m_n5000000_R5_deg64 | 3.8e+07 | 45.6 | r1:9.61e+07 r2:2.68e+07 r3:3.08e+07 r4:3.57e+07 r5:4.43e+07 | 5/5 | - |
| gist1m_n1000000_R10_deg64 | 3.02e+05 | 3.32 | r1:5.3e+05 r2:3.29e+05 r3:3.55e+05 r4:2.65e+05 r5:3.11e+05 r6:3.19e+05 r7:2.9e+05 r8:2.76e+05 r9:2.86e+05 r10:2.82e+05 | 10/10 | - |
| gist1m_n1000000_R5_deg64 | 3.27e+05 | 1.96 | r1:3.47e+05 r2:3.32e+05 r3:2.87e+05 r4:4.03e+05 r5:2.98e+05 | 5/5 | - |
| sift1m_n1000000_R10_deg64 | 6.03e+06 | 66.3 | r1:3.17e+06 r2:3.14e+06 r3:3.05e+06 r4:4.88e+06 r5:6.58e+06 r6:6.4e+06 r7:8.47e+06 r8:8.37e+06 r9:7.76e+06 r10:7.21e+06 | 10/10 | A at floor: 1 |
| sift1m_n1000000_R5_deg64 | 1.06e+07 | 63.5 | r1:5.94e+06 r2:6.75e+06 r3:1.12e+07 r4:1.25e+07 r5:1.64e+07 | 5/5 | - |
| sift1m_n1000000_R5_deg64_verify | 1.05e+07 | 62.8 | r1:6.79e+06 r2:6.91e+06 r3:1.02e+07 r4:1.35e+07 r5:1.46e+07 | 5/5 | - |
