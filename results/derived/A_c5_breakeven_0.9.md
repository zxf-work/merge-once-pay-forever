target recall 0.9

### closure vs insert (flat)
| run | Q* dcs | rho* dcs | Q*_last dcs | Q* time | rho* time | ns/dcs | events | notes |
|---|---|---|---|---|---|---|---|---|
| deep1m_sequential_R10 | 1.3e+06 | 14.4 | 4.9e+05 | 3.91e+05 | 4.3 | 96 | 10/10 | - |
| deep1m_sequential_R20 | 2.64e+05 | 5.55 | A-dominates | 8.28e+04 | 1.74 | 95 | 20/20 | - |
| deep1m_sequential_R2 | 1.32e+07 | 39.5 | 8.75e+06 | 3.84e+06 | 11.5 | 97 | 2/2 | - |
| deep1m_sequential_R40 | A-dominates | - | A-dominates | A-dominates | - | 95 | 40/40 | - |
| deep1m_sequential_R5 | 3.99e+06 | 23.9 | 2.27e+06 | 1.16e+06 | 6.98 | 98 | 5/5 | - |
| deep1m_tiered_R10 | 4.83e+06 | 53.1 | 2.78e+06 | 1.5e+06 | 16.5 | 90 | 10/10 | tiered: per-event-output comparison |
| deep1m_tiered_R20 | 3e+06 | 63.1 | 1.73e+06 | 8.73e+05 | 18.3 | 86 | 20/20 | tiered: per-event-output comparison |
| deep1m_tiered_R2 | 1.32e+07 | 39.5 | 8.75e+06 | 3.48e+06 | 10.5 | 101 | 2/2 | tiered: per-event-output comparison |
| deep1m_tiered_R40 | 1.8e+06 | 73.9 | 1.13e+06 | 6.12e+05 | 25.1 | 78 | 40/40 | tiered: per-event-output comparison |
| deep1m_tiered_R5 | 8.01e+06 | 48 | 5.4e+06 | 2.08e+06 | 12.5 | 107 | 5/5 | tiered: per-event-output comparison |
| gist1m_sequential_R10 | 1.11e+06 | 12.2 | 9.81e+05 | 5.45e+05 | 6 | 295 | 10/10 | - |
| gist1m_sequential_R20 | 1.73e+05 | 3.64 | reversed 2.05e+06 | 1.05e+05 | 2.2 | 301 | 20/20 | - |
| gist1m_sequential_R2 | 8.09e+06 | 24.3 | 8.38e+06 | 3.78e+06 | 11.4 | 312 | 2/2 | - |
| gist1m_sequential_R40 | A-dominates | - | reversed 4.17e+06 | A-dominates | - | 296 | 40/40 | - |
| gist1m_sequential_R5 | 1.4e+07 | 84.1 | 3.12e+06 | 6.76e+06 | 40.6 | 299 | 5/5 | - |
| gist1m_tiered_R10 | 2.68e+06 | 29.4 | 1.67e+06 | 1.34e+06 | 14.8 | 285 | 10/10 | tiered: per-event-output comparison |
| gist1m_tiered_R20 | 1.86e+06 | 39 | 8.77e+05 | 9.24e+05 | 19.4 | 279 | 20/20 | tiered: per-event-output comparison |
| gist1m_tiered_R2 | 8.09e+06 | 24.3 | 8.38e+06 | 3.83e+06 | 11.5 | 306 | 2/2 | tiered: per-event-output comparison |
| gist1m_tiered_R40 | 1.05e+06 | 43 | 4.38e+05 | 5.59e+05 | 22.9 | 259 | 40/40 | tiered: per-event-output comparison |
| gist1m_tiered_R5 | 3.43e+07 | 206 | B-dominates | 1.71e+07 | 103 | 293 | 5/5 | tiered: per-event-output comparison |
| glove100_sequential_R10 | 9.14e+05 | 8.5 | 2.89e+05 | 2.18e+05 | 2.03 | 120 | 10/10 | - |
| glove100_sequential_R20 | 1.7e+05 | 3.01 | A-dominates | 3.64e+04 | 0.647 | 116 | 20/20 | - |
| glove100_sequential_R2 | 9.65e+06 | 24.5 | 5.03e+06 | 2.61e+06 | 6.62 | 117 | 2/2 | - |
| glove100_sequential_R40 | 3.46e+03 | 0.12 | A-dominates | A-dominates | - | 116 | 40/40 | - |
| glove100_sequential_R5 | 2.3e+06 | 11.7 | 9.87e+05 | 5.88e+05 | 2.98 | 117 | 5/5 | - |
| glove100_tiered_R10 | 2.4e+06 | 22.3 | 1.2e+06 | 6.25e+05 | 5.81 | 113 | 10/10 | tiered: per-event-output comparison |
| glove100_tiered_R20 | 1.35e+06 | 23.9 | 5.06e+05 | 3.67e+05 | 6.52 | 108 | 20/20 | tiered: per-event-output comparison |
| glove100_tiered_R2 | 9.65e+06 | 24.5 | 5.03e+06 | 2.55e+06 | 6.45 | 118 | 2/2 | tiered: per-event-output comparison |
| glove100_tiered_R40 | 8.44e+05 | 29.2 | 3.43e+05 | 2.53e+05 | 8.75 | 95 | 40/40 | tiered: per-event-output comparison |
| glove100_tiered_R5 | 4.04e+06 | 20.5 | 2.21e+06 | 1.08e+06 | 5.5 | 116 | 5/5 | tiered: per-event-output comparison |
| sift1m_sequential_R10 | 9.14e+05 | 10.1 | 2.91e+05 | 3.88e+05 | 4.27 | 157 | 10/10 | - |
| sift1m_sequential_R5 | 2.79e+06 | 16.7 | 1.48e+06 | 8.15e+05 | 4.89 | 148 | 5/5 | - |
| sift1m_tiered_R10 | 3.59e+06 | 39.5 | 2.17e+06 | 1.05e+06 | 11.6 | 145 | 10/10 | tiered: per-event-output comparison |
| sift1m_tiered_R5 | 5.85e+06 | 35.1 | 3.77e+06 | 1.52e+06 | 9.11 | 141 | 5/5 | tiered: per-event-output comparison |
| bigann100m_sequential_R10 | 5.52e+07 | 6.07 | 2.26e+07 | 2.15e+07 | 2.37 | 201 | 10/10 | - |
| bigann100m_sequential_R5 | 1.65e+08 | 9.89 | 9.19e+07 | 6.06e+07 | 3.64 | 204 | 5/5 | - |
| bigann100m_tiered_R5 | 3.05e+08 | 18.3 | 1.86e+08 | 9.52e+07 | 5.71 | 181 | 5/5 | tiered: per-event-output comparison |
| deep100m_sequential_R5 | 1.38e+08 | 8.3 | 7.22e+07 | 6.76e+07 | 4.06 | 206 | 5/5 | - |
| deep100m_tiered_R5 | 2.62e+08 | 15.7 | 1.63e+08 | 1.45e+08 | 8.71 | 161 | 5/5 | tiered: per-event-output comparison |
| msmarco100m_sequential_R5 | 5.06e+08 | 30.4 | 8.57e+07 | 2.94e+08 | 17.6 | 603 | 5/5 | - |

### hnsw_separate (no merge) vs hnsw_insert
| run | Q* dcs | rho* dcs | Q*_last dcs | Q* time | rho* time | ns/dcs | events | notes |
|---|---|---|---|---|---|---|---|---|
| deep1m_sequential_R10 | 1.3e+05 | 1.43 | 8.08e+04 | 2.03e+05 | 2.23 | 92 | 10/10 | B at floor: 1 |
| deep1m_sequential_R20 | 3.65e+04 | 0.767 | 2.04e+04 | 5.62e+04 | 1.18 | 92 | 20/20 | B at floor: 15 |
| deep1m_sequential_R2 | 1.51e+06 | 4.54 | 1.19e+06 | 2.35e+06 | 7.06 | 95 | 2/2 | - |
| deep1m_sequential_R40 | 9.99e+03 | 0.409 | 5.52e+03 | 1.52e+04 | 0.624 | 93 | 40/40 | B at floor: 39 |
| deep1m_sequential_R5 | 3.94e+05 | 2.36 | 2.51e+05 | 6.1e+05 | 3.66 | 94 | 5/5 | - |
| deep1m_tiered_R10 | 3.79e+05 | 4.17 | 2.29e+05 | 5.87e+05 | 6.45 | 90 | 10/10 | tiered: per-event-output comparison |
| deep1m_tiered_R20 | 1.97e+05 | 4.13 | 1.01e+05 | 2.51e+05 | 5.28 | 76 | 20/20 | tiered: per-event-output comparison; B at floor: 5 |
| deep1m_tiered_R2 | 1.58e+06 | 4.74 | 1.21e+06 | 1.85e+06 | 5.55 | 90 | 2/2 | tiered: per-event-output comparison |
| deep1m_tiered_R40 | 1.05e+05 | 4.29 | 4.94e+04 | 2.14e+05 | 8.79 | 58 | 40/40 | tiered: per-event-output comparison; B at floor: 20 |
| deep1m_tiered_R5 | 7.36e+05 | 4.42 | 4.89e+05 | 1.14e+06 | 6.86 | 105 | 5/5 | tiered: per-event-output comparison |
| gist1m_sequential_R10 | 7.33e+04 | 0.807 | 4.32e+04 | 2.04e+05 | 2.24 | 320 | 10/10 | - |
| gist1m_sequential_R20 | 2.5e+04 | 0.526 | 1.44e+04 | 6.85e+04 | 1.44 | 326 | 20/20 | - |
| gist1m_sequential_R2 | 6.08e+05 | 1.82 | 4.64e+05 | 1.61e+06 | 4.83 | 346 | 2/2 | - |
| gist1m_sequential_R40 | 8.6e+03 | 0.353 | 4.79e+03 | 1.98e+04 | 0.81 | 359 | 40/40 | - |
| gist1m_sequential_R5 | 2.16e+05 | 1.3 | 1.35e+05 | 7.07e+05 | 4.24 | 384 | 5/5 | - |
| gist1m_tiered_R10 | 2.22e+05 | 2.44 | 1.28e+05 | 6.29e+05 | 6.92 | 307 | 10/10 | tiered: per-event-output comparison |
| gist1m_tiered_R20 | 1.35e+05 | 2.84 | 7.09e+04 | 3.9e+05 | 8.18 | 306 | 20/20 | tiered: per-event-output comparison |
| gist1m_tiered_R2 | 6.05e+05 | 1.81 | 4.63e+05 | 1.68e+06 | 5.03 | 324 | 2/2 | tiered: per-event-output comparison |
| gist1m_tiered_R40 | 8.38e+04 | 3.44 | 4.13e+04 | 2.48e+05 | 10.2 | 283 | 40/40 | tiered: per-event-output comparison |
| gist1m_tiered_R5 | 4.16e+05 | 2.49 | 2.72e+05 | 1.18e+06 | 7.05 | 312 | 5/5 | tiered: per-event-output comparison |
| glove100_sequential_R10 | 6.6e+04 | 0.614 | 3.72e+04 | 6.52e+04 | 0.606 | 144 | 10/10 | - |
| glove100_sequential_R20 | 2.13e+04 | 0.378 | 1.09e+04 | 2.15e+04 | 0.382 | 139 | 20/20 | - |
| glove100_sequential_R2 | 6.89e+05 | 1.75 | 5.01e+05 | 7.11e+05 | 1.8 | 140 | 2/2 | - |
| glove100_sequential_R40 | 6.87e+03 | 0.238 | 3.6e+03 | 6.72e+03 | 0.233 | 142 | 40/40 | - |
| glove100_sequential_R5 | 1.9e+05 | 0.964 | 1.15e+05 | 2.04e+05 | 1.03 | 142 | 5/5 | - |
| glove100_tiered_R10 | 1.94e+05 | 1.8 | 1.03e+05 | 2.01e+05 | 1.87 | 186 | 10/10 | tiered: per-event-output comparison |
| glove100_tiered_R20 | 1.22e+05 | 2.17 | 5.54e+04 | 1.2e+05 | 2.14 | 124 | 20/20 | tiered: per-event-output comparison |
| glove100_tiered_R2 | 5.56e+05 | 1.41 | 4.28e+05 | 5.53e+05 | 1.4 | 146 | 2/2 | tiered: per-event-output comparison |
| glove100_tiered_R40 | 7.66e+04 | 2.65 | 3.27e+04 | 1.08e+05 | 3.75 | 78 | 40/40 | tiered: per-event-output comparison |
| glove100_tiered_R5 | 3.72e+05 | 1.89 | 2.27e+05 | 3.88e+05 | 1.97 | 136 | 5/5 | tiered: per-event-output comparison |
| sift1m_sequential_R10 | 1.12e+05 | 1.23 | 6.7e+04 | 1.52e+05 | 1.68 | 130 | 10/10 | - |
| sift1m_sequential_R5 | 3.45e+05 | 2.07 | 2.14e+05 | 5.14e+05 | 3.09 | 125 | 5/5 | - |
| sift1m_tiered_R10 | 3.53e+05 | 3.88 | 2.1e+05 | 4.59e+05 | 5.05 | 112 | 10/10 | tiered: per-event-output comparison |
| sift1m_tiered_R5 | 6.64e+05 | 3.98 | 4.26e+05 | 5.72e+05 | 3.43 | 235 | 5/5 | tiered: per-event-output comparison |
| bigann100m_sequential_R10 | 7.76e+06 | 0.854 | 4.63e+06 | 7.3e+06 | 0.803 | 270 | 10/10 | - |
| bigann100m_sequential_R5 | 2.33e+07 | 1.4 | 1.42e+07 | 2.71e+07 | 1.63 | 233 | 5/5 | - |
| bigann100m_tiered_R5 | 4.33e+07 | 2.6 | 2.82e+07 | 4.87e+07 | 2.92 | 145 | 5/5 | tiered: per-event-output comparison |
| deep100m_sequential_R5 | 2.13e+07 | 1.28 | 1.32e+07 | 3.43e+07 | 2.06 | 213 | 5/5 | - |
| deep100m_tiered_R5 | 3.86e+07 | 2.31 | 2.55e+07 | 5.37e+07 | 3.22 | 230 | 5/5 | tiered: per-event-output comparison |
| msmarco100m_sequential_R5 | 1.79e+07 | 1.08 | 1.03e+07 | 1.9e+07 | 1.14 | 1051 | 5/5 | - |

### deletes (C6)
| run | pair (A -> B) | Q* dcs | rho* dcs | Q*_last dcs | Q* time | rho* time | ns/dcs | events | notes |
|---|---|---|---|---|---|---|---|---|---|
| sift1m_R5_p0_control | insert -> closure | 2.85e+06 | 17.1 | 1.53e+06 | 1.35e+06 | 8.1 | 136 | 5/5 | - |
| sift1m_R5_p0_control | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | reversed 1.51e+06 | - | 115 | 5/5 | - |
| sift1m_R5_p10_clustered | insert -> closure | 3.38e+06 | 20.3 | 2.28e+06 | 1.59e+06 | 9.52 | 135 | 5/5 | - |
| sift1m_R5_p10_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 113 | 5/5 | - |
| sift1m_R5_p10_clustered | hnsw_insert -> hnsw_separate | 2.68e+05 | 1.61 | 1.65e+05 | 2.97e+05 | 1.78 | 113 | 5/5 | - |
| sift1m_R5_p10_uniform | insert -> closure | 2.88e+06 | 17.3 | 1.92e+06 | 1.41e+06 | 8.49 | 135 | 5/5 | - |
| sift1m_R5_p10_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | reversed 4.43e+06 | - | 114 | 5/5 | - |
| sift1m_R5_p10_uniform | hnsw_insert -> hnsw_separate | 7.7e+05 | 4.62 | 6.35e+05 | 8.6e+05 | 5.16 | 114 | 5/5 | - |
| sift1m_R5_p20_clustered | insert -> closure | 3.91e+06 | 23.4 | 2.8e+06 | 1.91e+06 | 11.5 | 131 | 5/5 | - |
| sift1m_R5_p20_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 112 | 5/5 | - |
| sift1m_R5_p20_clustered | hnsw_insert -> hnsw_separate | 1.09e+05 | 0.652 | 6.94e+04 | 1.08e+05 | 0.648 | 112 | 5/5 | - |
| sift1m_R5_p20_clustered_upd_perturbed | insert -> closure | 7.08e+06 | 42.5 | 6.39e+06 | 3.23e+06 | 19.4 | 137 | 5/5 | - |
| sift1m_R5_p20_clustered_upd_perturbed | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | 2.35e+08 | 1.41e+03 | 116 | 5/5 | - |
| sift1m_R5_p20_clustered_upd_perturbed | hnsw_insert -> hnsw_separate | 3.09e+05 | 1.86 | 2.44e+05 | 3e+05 | 1.8 | 116 | 5/5 | - |
| sift1m_R5_p20_clustered_upd_same | insert -> closure | 7.98e+06 | 47.9 | 6.92e+06 | 3.78e+06 | 22.7 | 137 | 5/5 | - |
| sift1m_R5_p20_clustered_upd_same | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 119 | 5/5 | - |
| sift1m_R5_p20_clustered_upd_same | hnsw_insert -> hnsw_separate | 2.34e+05 | 1.41 | 1.63e+05 | 2.41e+05 | 1.45 | 119 | 5/5 | - |
| sift1m_R5_p20_uniform | insert -> closure | 2.97e+06 | 17.8 | 2.14e+06 | 1.47e+06 | 8.8 | 134 | 5/5 | - |
| sift1m_R5_p20_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 115 | 5/5 | - |
| sift1m_R5_p20_uniform | hnsw_insert -> hnsw_separate | 8.95e+05 | 5.37 | 7.05e+05 | 8.83e+05 | 5.3 | 115 | 5/5 | - |
| sift1m_R5_p20_uniform_upd_perturbed | insert -> closure | 6.43e+06 | 38.6 | 5.55e+06 | 3.05e+06 | 18.3 | 137 | 5/5 | - |
| sift1m_R5_p20_uniform_upd_perturbed | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 115 | 5/5 | - |
| sift1m_R5_p20_uniform_upd_perturbed | hnsw_insert -> hnsw_separate | 1.31e+06 | 7.85 | 1.09e+06 | 1.27e+06 | 7.61 | 115 | 5/5 | - |
| sift1m_R5_p20_uniform_upd_same | insert -> closure | 6.69e+06 | 40.1 | 5.59e+06 | 3.24e+06 | 19.5 | 136 | 5/5 | - |
| sift1m_R5_p20_uniform_upd_same | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 118 | 5/5 | - |
| sift1m_R5_p20_uniform_upd_same | hnsw_insert -> hnsw_separate | 1.33e+06 | 7.96 | 1.12e+06 | 1.36e+06 | 8.13 | 118 | 5/5 | - |
| sift1m_R5_p30_clustered | insert -> closure | 4.59e+06 | 27.5 | 3.24e+06 | 2.35e+06 | 14.1 | 128 | 5/5 | - |
| sift1m_R5_p30_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 109 | 5/5 | - |
| sift1m_R5_p30_clustered | hnsw_insert -> hnsw_separate | 5.11e+04 | 0.306 | 3.83e+04 | 5.15e+04 | 0.309 | 109 | 5/5 | - |
| sift1m_R5_p30_uniform | insert -> closure | 2.73e+06 | 16.4 | 2.21e+06 | 1.39e+06 | 8.37 | 129 | 5/5 | - |
| sift1m_R5_p30_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 112 | 5/5 | - |
| sift1m_R5_p30_uniform | hnsw_insert -> hnsw_separate | 7.45e+05 | 4.47 | 4.68e+05 | 7.14e+05 | 4.28 | 112 | 5/5 | B at floor: 2 |
| bigann10m_R10_p20_uniform | insert -> closure | 1.23e+07 | 13.5 | 9.52e+06 | 5.07e+06 | 5.58 | 123 | 10/10 | - |
| bigann10m_R10_p20_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 100 | 10/10 | - |
| bigann10m_R10_p20_uniform | hnsw_insert -> hnsw_separate | 3.01e+06 | 3.31 | 1.76e+06 | 2.5e+06 | 2.75 | 100 | 10/10 | - |
| bigann10m_R5_p10_uniform | insert -> closure | 2.45e+07 | 14.7 | 1.54e+07 | 9.99e+06 | 5.99 | 127 | 5/5 | - |
| bigann10m_R5_p10_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 104 | 5/5 | - |
| bigann10m_R5_p10_uniform | hnsw_insert -> hnsw_separate | 8.44e+06 | 5.06 | 7.05e+06 | 7.71e+06 | 4.63 | 104 | 5/5 | - |
| bigann10m_R5_p20_clustered | insert -> closure | 3.21e+07 | 19.3 | 2.26e+07 | 1.27e+07 | 7.63 | 127 | 5/5 | - |
| bigann10m_R5_p20_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 105 | 5/5 | - |
| bigann10m_R5_p20_clustered | hnsw_insert -> hnsw_separate | 1.25e+06 | 0.75 | 6.93e+05 | 1.05e+06 | 0.63 | 105 | 5/5 | - |
| bigann10m_R5_p20_uniform | insert -> closure | 2.56e+07 | 15.4 | 1.94e+07 | 1.08e+07 | 6.45 | 127 | 5/5 | - |
| bigann10m_R5_p20_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 104 | 5/5 | - |
| bigann10m_R5_p20_uniform | hnsw_insert -> hnsw_separate | 9.65e+06 | 5.79 | 7.19e+06 | 8.06e+06 | 4.84 | 104 | 5/5 | - |
| bigann10m_R5_p20_uniform_upd_perturbed | insert -> closure | 4.92e+07 | 29.5 | 4.08e+07 | 1.95e+07 | 11.7 | 128 | 5/5 | - |
| bigann10m_R5_p20_uniform_upd_perturbed | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | 7.78e+08 | 467 | 108 | 5/5 | - |
| bigann10m_R5_p20_uniform_upd_perturbed | hnsw_insert -> hnsw_separate | 1.4e+07 | 8.39 | 1.22e+07 | 1.08e+07 | 6.45 | 108 | 5/5 | - |
| bigann10m_R5_p30_uniform | insert -> closure | 2.54e+07 | 15.2 | 2.05e+07 | 1.11e+07 | 6.65 | 124 | 5/5 | - |
| bigann10m_R5_p30_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 102 | 5/5 | - |
| bigann10m_R5_p30_uniform | hnsw_insert -> hnsw_separate | 7.91e+06 | 4.75 | 4.88e+06 | 6.44e+06 | 3.86 | 102 | 5/5 | - |
| gist1m_R5_p10_uniform | insert -> closure | 1.66e+06 | 9.98 | 8.34e+05 | 1.22e+06 | 7.34 | 863 | 5/5 | - |
| gist1m_R5_p10_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | reversed 1.78e+06 | - | 628 | 5/5 | - |
| gist1m_R5_p10_uniform | hnsw_insert -> hnsw_separate | 2.63e+05 | 1.58 | 1.84e+05 | 5.4e+05 | 3.24 | 628 | 5/5 | - |
| gist1m_R5_p20_clustered | insert -> closure | 1.61e+06 | 9.68 | 1.35e+06 | 1.44e+06 | 8.64 | 607 | 5/5 | - |
| gist1m_R5_p20_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | B-dominates | - | 827 | 5/5 | - |
| gist1m_R5_p20_clustered | hnsw_insert -> hnsw_separate | 1.8e+04 | 0.108 | 9.88e+03 | 2.64e+04 | 0.158 | 827 | 5/5 | - |
| gist1m_R5_p20_uniform | insert -> closure | 1.79e+06 | 10.7 | 1.19e+06 | 1.84e+06 | 11.1 | 722 | 5/5 | - |
| gist1m_R5_p20_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | reversed 1.44e+06 | - | 646 | 5/5 | - |
| gist1m_R5_p20_uniform | hnsw_insert -> hnsw_separate | 2.03e+05 | 1.22 | 1.22e+05 | 3.14e+05 | 1.88 | 646 | 5/5 | - |
| gist1m_R5_p20_uniform_upd_perturbed | insert -> closure | 5.15e+06 | 30.9 | 8.31e+06 | 4.76e+06 | 28.6 | 620 | 5/5 | - |
| gist1m_R5_p20_uniform_upd_perturbed | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | reversed 1.07e+06 | - | 608 | 5/5 | - |
| gist1m_R5_p20_uniform_upd_perturbed | hnsw_insert -> hnsw_separate | 3.32e+05 | 1.99 | 2.36e+05 | 5.64e+05 | 3.38 | 608 | 5/5 | - |
| gist1m_R5_p30_uniform | insert -> closure | 1.24e+06 | 7.47 | 1.41e+06 | 1.31e+06 | 7.83 | 729 | 5/5 | - |
| gist1m_R5_p30_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | reversed 6.35e+05 | - | 594 | 5/5 | - |
| gist1m_R5_p30_uniform | hnsw_insert -> hnsw_separate | 1.35e+05 | 0.811 | 7.35e+04 | 1.9e+05 | 1.14 | 594 | 5/5 | - |

### CAGRA FASTENER (B) vs REBUILD (A), GPU seconds; query = GPU s per query at 0.9 in 10K-query batches
| run | Q* | rho* | per round | events | notes |
|---|---|---|---|---|---|
| bigann10m_n5000000_R5_deg64 | 5.55e+07 | 66.6 | r1:6.03e+07 r2:3.88e+07 r3:4.59e+07 r4:5.46e+07 r5:7.36e+07 | 5/5 | - |
| gist1m_n1000000_R10_deg64 | 4.76e+05 | 5.24 | r1:9.94e+05 r2:6.68e+05 r3:5.26e+05 r4:3.88e+05 r5:4.22e+05 r6:4.49e+05 r7:4.44e+05 r8:4.5e+05 r9:4.68e+05 r10:4.85e+05 | 10/10 | - |
| gist1m_n1000000_R5_deg64 | 4.83e+05 | 2.9 | r1:6.71e+05 r2:4.51e+05 r3:4.13e+05 r4:5.04e+05 r5:4.85e+05 | 5/5 | - |
| sift1m_n1000000_R10_deg64 | 8.4e+06 | 92.4 | r1:7.24e+06 r2:7.51e+07 r3:1.82e+07 r4:2.64e+07 r5:1.08e+07 r6:7.8e+06 r7:7.26e+06 r8:6.68e+06 r9:6.64e+06 r10:6.78e+06 | 10/10 | A at floor: 9; B at floor: 3 |
| sift1m_n1000000_R5_deg64 | 1.44e+07 | 86.5 | r1:7.92e+07 r2:8.49e+07 r3:1.58e+07 r4:9.16e+06 r5:1.17e+07 | 5/5 | A at floor: 4; B at floor: 2 |
| sift1m_n1000000_R5_deg64_verify | 1.34e+07 | 80.1 | r1:6.02e+07 r2:4.9e+07 r3:1.52e+07 r4:9.62e+06 r5:9.56e+06 | 5/5 | A at floor: 4; B at floor: 2 |
