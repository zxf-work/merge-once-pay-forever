target recall 0.9

### closure vs insert (flat)
| run | Q* dcs | rho* dcs | Q*_last dcs | Q* time | rho* time | ns/dcs |
|---|---|---|---|---|---|---|
| deep1m_sequential_R10 | 1.3e+06 | 43.1 | 4.9e+05 | 3.91e+05 | 12.9 | 96 |
| deep1m_sequential_R20 | 2.64e+05 | 8.72 | Adom | 8.28e+04 | 2.73 | 95 |
| deep1m_sequential_R2 | 1.32e+07 | 434 | 8.75e+06 | 3.84e+06 | 127 | 97 |
| deep1m_sequential_R40 | Adom | - | Adom | Adom | - | 95 |
| deep1m_sequential_R5 | 3.99e+06 | 132 | 2.27e+06 | 1.16e+06 | 38.4 | 98 |
| deep1m_tiered_R10 | 4.83e+06 | 159 | 2.78e+06 | 1.5e+06 | 49.6 | 90 |
| deep1m_tiered_R20 | 3e+06 | 99.1 | 1.73e+06 | 8.73e+05 | 28.8 | 86 |
| deep1m_tiered_R2 | 1.32e+07 | 434 | 8.75e+06 | 3.48e+06 | 115 | 101 |
| deep1m_tiered_R40 | 1.8e+06 | 59.5 | 1.13e+06 | 6.12e+05 | 20.2 | 78 |
| deep1m_tiered_R5 | 8.01e+06 | 264 | 5.4e+06 | 2.08e+06 | 68.5 | 107 |
| gist1m_sequential_R10 | 1.11e+06 | 36.6 | 9.81e+05 | 5.45e+05 | 18 | 295 |
| gist1m_sequential_R20 | 1.73e+05 | 5.72 | rev 2.05e+06 | 1.05e+05 | 3.46 | 301 |
| gist1m_sequential_R2 | 8.09e+06 | 267 | 8.38e+06 | 3.78e+06 | 125 | 312 |
| gist1m_sequential_R40 | Adom | - | rev 4.17e+06 | Adom | - | 296 |
| gist1m_sequential_R5 | 1.4e+07 | 463 | 3.12e+06 | 6.76e+06 | 223 | 299 |
| gist1m_tiered_R10 | 2.68e+06 | 88.3 | 1.67e+06 | 1.34e+06 | 44.3 | 285 |
| gist1m_tiered_R20 | 1.86e+06 | 61.2 | 8.77e+05 | 9.24e+05 | 30.5 | 279 |
| gist1m_tiered_R2 | 8.09e+06 | 267 | 8.38e+06 | 3.83e+06 | 127 | 306 |
| gist1m_tiered_R40 | 1.05e+06 | 34.6 | 4.38e+05 | 5.59e+05 | 18.5 | 259 |
| gist1m_tiered_R5 | 3.43e+07 | 1.13e+03 | Bdom | 1.71e+07 | 565 | 293 |
| glove100_sequential_R10 | 9.14e+05 | 25.5 | 2.89e+05 | 2.18e+05 | 6.08 | 120 |
| glove100_sequential_R20 | 1.7e+05 | 4.73 | Adom | 3.64e+04 | 1.02 | 116 |
| glove100_sequential_R2 | 9.65e+06 | 269 | 5.03e+06 | 2.61e+06 | 72.8 | 117 |
| glove100_sequential_R40 | 3.46e+03 | 0.0964 | Adom | Adom | - | 116 |
| glove100_sequential_R5 | 2.3e+06 | 64.1 | 9.87e+05 | 5.88e+05 | 16.4 | 117 |
| glove100_tiered_R10 | 2.4e+06 | 66.9 | 1.2e+06 | 6.25e+05 | 17.4 | 113 |
| glove100_tiered_R20 | 1.35e+06 | 37.6 | 5.06e+05 | 3.67e+05 | 10.2 | 108 |
| glove100_tiered_R2 | 9.65e+06 | 269 | 5.03e+06 | 2.55e+06 | 71 | 118 |
| glove100_tiered_R40 | 8.44e+05 | 23.5 | 3.43e+05 | 2.53e+05 | 7.05 | 95 |
| glove100_tiered_R5 | 4.04e+06 | 113 | 2.21e+06 | 1.08e+06 | 30.2 | 116 |
| sift1m_sequential_R10 | 9.14e+05 | 30.2 | 2.91e+05 | 3.88e+05 | 12.8 | 157 |
| sift1m_sequential_R5 | 2.79e+06 | 91.9 | 1.48e+06 | 8.15e+05 | 26.9 | 148 |
| sift1m_tiered_R10 | 3.59e+06 | 119 | 2.17e+06 | 1.05e+06 | 34.8 | 145 |
| sift1m_tiered_R5 | 5.85e+06 | 193 | 3.77e+06 | 1.52e+06 | 50.1 | 141 |
| bigann100m_sequential_R10 | 5.52e+07 | 18.2 | 2.26e+07 | 2.15e+07 | 7.1 | 201 |
| bigann100m_sequential_R5 | 1.65e+08 | 54.4 | 9.19e+07 | 6.06e+07 | 20 | 204 |
| bigann100m_tiered_R5 | 3.05e+08 | 101 | 1.86e+08 | 9.52e+07 | 31.4 | 181 |
| deep100m_sequential_R5 | 1.38e+08 | 45.7 | 7.22e+07 | 6.76e+07 | 22.3 | 206 |
| deep100m_tiered_R5 | 2.62e+08 | 86.6 | 1.63e+08 | 1.45e+08 | 47.9 | 161 |
| msmarco100m_sequential_R5 | 5.06e+08 | 167 | 8.57e+07 | 2.94e+08 | 97 | 603 |

### hnsw_separate (no merge) vs hnsw_insert
| run | Q* dcs | rho* dcs | Q*_last dcs | Q* time | rho* time | ns/dcs |
|---|---|---|---|---|---|---|
| deep1m_sequential_R10 | 1.3e+05 | 4.28 | 8.08e+04 | 2.03e+05 | 6.7 | 92 |
| deep1m_sequential_R20 | 3.65e+04 | 1.2 | 2.04e+04 | 5.62e+04 | 1.86 | 92 |
| deep1m_sequential_R2 | 1.51e+06 | 49.9 | 1.19e+06 | 2.35e+06 | 77.6 | 95 |
| deep1m_sequential_R40 | 9.99e+03 | 0.33 | 5.52e+03 | 1.52e+04 | 0.502 | 93 |
| deep1m_sequential_R5 | 3.94e+05 | 13 | 2.51e+05 | 6.1e+05 | 20.1 | 94 |
| deep1m_tiered_R10 | 3.79e+05 | 12.5 | 2.29e+05 | 5.87e+05 | 19.4 | 90 |
| deep1m_tiered_R20 | 1.97e+05 | 6.5 | 1.01e+05 | 2.51e+05 | 8.29 | 76 |
| deep1m_tiered_R2 | 1.58e+06 | 52.1 | 1.21e+06 | 1.85e+06 | 61.1 | 90 |
| deep1m_tiered_R40 | 1.05e+05 | 3.45 | 4.94e+04 | 2.14e+05 | 7.08 | 58 |
| deep1m_tiered_R5 | 7.36e+05 | 24.3 | 4.89e+05 | 1.14e+06 | 37.7 | 105 |
| gist1m_sequential_R10 | 7.33e+04 | 2.42 | 4.32e+04 | 2.04e+05 | 6.73 | 320 |
| gist1m_sequential_R20 | 2.5e+04 | 0.826 | 1.44e+04 | 6.85e+04 | 2.26 | 326 |
| gist1m_sequential_R2 | 6.08e+05 | 20.1 | 4.64e+05 | 1.61e+06 | 53.1 | 346 |
| gist1m_sequential_R40 | 8.6e+03 | 0.284 | 4.79e+03 | 1.98e+04 | 0.652 | 359 |
| gist1m_sequential_R5 | 2.16e+05 | 7.13 | 1.35e+05 | 7.07e+05 | 23.3 | 384 |
| gist1m_tiered_R10 | 2.22e+05 | 7.32 | 1.28e+05 | 6.29e+05 | 20.8 | 307 |
| gist1m_tiered_R20 | 1.35e+05 | 4.46 | 7.09e+04 | 3.9e+05 | 12.9 | 306 |
| gist1m_tiered_R2 | 6.05e+05 | 20 | 4.63e+05 | 1.68e+06 | 55.3 | 324 |
| gist1m_tiered_R40 | 8.38e+04 | 2.77 | 4.13e+04 | 2.48e+05 | 8.18 | 283 |
| gist1m_tiered_R5 | 4.16e+05 | 13.7 | 2.72e+05 | 1.18e+06 | 38.8 | 312 |
| glove100_sequential_R10 | 6.6e+04 | 1.84 | 3.72e+04 | 6.52e+04 | 1.82 | 144 |
| glove100_sequential_R20 | 2.13e+04 | 0.594 | 1.09e+04 | 2.15e+04 | 0.6 | 139 |
| glove100_sequential_R2 | 6.89e+05 | 19.2 | 5.01e+05 | 7.11e+05 | 19.8 | 140 |
| glove100_sequential_R40 | 6.87e+03 | 0.191 | 3.6e+03 | 6.72e+03 | 0.187 | 142 |
| glove100_sequential_R5 | 1.9e+05 | 5.3 | 1.15e+05 | 2.04e+05 | 5.68 | 142 |
| glove100_tiered_R10 | 1.94e+05 | 5.4 | 1.03e+05 | 2.01e+05 | 5.61 | 186 |
| glove100_tiered_R20 | 1.22e+05 | 3.41 | 5.54e+04 | 1.2e+05 | 3.36 | 124 |
| glove100_tiered_R2 | 5.56e+05 | 15.5 | 4.28e+05 | 5.53e+05 | 15.4 | 146 |
| glove100_tiered_R40 | 7.66e+04 | 2.14 | 3.27e+04 | 1.08e+05 | 3.02 | 78 |
| glove100_tiered_R5 | 3.72e+05 | 10.4 | 2.27e+05 | 3.88e+05 | 10.8 | 136 |
| sift1m_sequential_R10 | 1.12e+05 | 3.69 | 6.7e+04 | 1.52e+05 | 5.03 | 130 |
| sift1m_sequential_R5 | 3.45e+05 | 11.4 | 2.14e+05 | 5.14e+05 | 17 | 125 |
| sift1m_tiered_R10 | 3.53e+05 | 11.7 | 2.1e+05 | 4.59e+05 | 15.2 | 112 |
| sift1m_tiered_R5 | 6.64e+05 | 21.9 | 4.26e+05 | 5.72e+05 | 18.9 | 235 |
| bigann100m_sequential_R10 | 7.76e+06 | 2.56 | 4.63e+06 | 7.3e+06 | 2.41 | 270 |
| bigann100m_sequential_R5 | 2.33e+07 | 7.68 | 1.42e+07 | 2.71e+07 | 8.95 | 233 |
| bigann100m_tiered_R5 | 4.33e+07 | 14.3 | 2.82e+07 | 4.87e+07 | 16.1 | 145 |
| deep100m_sequential_R5 | 2.13e+07 | 7.02 | 1.32e+07 | 3.43e+07 | 11.3 | 213 |
| deep100m_tiered_R5 | 3.86e+07 | 12.7 | 2.55e+07 | 5.37e+07 | 17.7 | 230 |
| msmarco100m_sequential_R5 | 1.79e+07 | 5.92 | 1.03e+07 | 1.9e+07 | 6.27 | 1051 |

### deletes (C6)
| run | pair (A -> B) | Q* dcs | rho* dcs | Q*_last dcs | Q* time | rho* time | ns/dcs |
|---|---|---|---|---|---|---|---|
| sift1m_R5_p0_control | insert -> closure | 2.85e+06 | 17.1 | 1.53e+06 | 1.35e+06 | 8.1 | 136 |
| sift1m_R5_p0_control | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | rev 1.51e+06 | - | 115 |
| sift1m_R5_p10_clustered | insert -> closure | 3.38e+06 | 20.3 | 2.28e+06 | 1.59e+06 | 9.52 | 135 |
| sift1m_R5_p10_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 113 |
| sift1m_R5_p10_clustered | hnsw_insert -> hnsw_separate | 2.68e+05 | 1.61 | 1.65e+05 | 2.97e+05 | 1.78 | 113 |
| sift1m_R5_p10_uniform | insert -> closure | 2.88e+06 | 17.3 | 1.92e+06 | 1.41e+06 | 8.49 | 135 |
| sift1m_R5_p10_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | rev 4.43e+06 | - | 114 |
| sift1m_R5_p10_uniform | hnsw_insert -> hnsw_separate | 7.7e+05 | 4.62 | 6.35e+05 | 8.6e+05 | 5.16 | 114 |
| sift1m_R5_p20_clustered | insert -> closure | 3.91e+06 | 23.4 | 2.8e+06 | 1.91e+06 | 11.5 | 131 |
| sift1m_R5_p20_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 112 |
| sift1m_R5_p20_clustered | hnsw_insert -> hnsw_separate | 1.09e+05 | 0.652 | 6.94e+04 | 1.08e+05 | 0.648 | 112 |
| sift1m_R5_p20_clustered_upd_perturbed | insert -> closure | 7.08e+06 | 42.5 | 6.39e+06 | 3.23e+06 | 19.4 | 137 |
| sift1m_R5_p20_clustered_upd_perturbed | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | 2.35e+08 | 1.41e+03 | 116 |
| sift1m_R5_p20_clustered_upd_perturbed | hnsw_insert -> hnsw_separate | 3.09e+05 | 1.86 | 2.44e+05 | 3e+05 | 1.8 | 116 |
| sift1m_R5_p20_clustered_upd_same | insert -> closure | 7.98e+06 | 47.9 | 6.92e+06 | 3.78e+06 | 22.7 | 137 |
| sift1m_R5_p20_clustered_upd_same | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 119 |
| sift1m_R5_p20_clustered_upd_same | hnsw_insert -> hnsw_separate | 2.34e+05 | 1.41 | 1.63e+05 | 2.41e+05 | 1.45 | 119 |
| sift1m_R5_p20_uniform | insert -> closure | 2.97e+06 | 17.8 | 2.14e+06 | 1.47e+06 | 8.8 | 134 |
| sift1m_R5_p20_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 115 |
| sift1m_R5_p20_uniform | hnsw_insert -> hnsw_separate | 8.95e+05 | 5.37 | 7.05e+05 | 8.83e+05 | 5.3 | 115 |
| sift1m_R5_p20_uniform_upd_perturbed | insert -> closure | 6.43e+06 | 38.6 | 5.55e+06 | 3.05e+06 | 18.3 | 137 |
| sift1m_R5_p20_uniform_upd_perturbed | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 115 |
| sift1m_R5_p20_uniform_upd_perturbed | hnsw_insert -> hnsw_separate | 1.31e+06 | 7.85 | 1.09e+06 | 1.27e+06 | 7.61 | 115 |
| sift1m_R5_p20_uniform_upd_same | insert -> closure | 6.69e+06 | 40.1 | 5.59e+06 | 3.24e+06 | 19.5 | 136 |
| sift1m_R5_p20_uniform_upd_same | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 118 |
| sift1m_R5_p20_uniform_upd_same | hnsw_insert -> hnsw_separate | 1.33e+06 | 7.96 | 1.12e+06 | 1.36e+06 | 8.13 | 118 |
| sift1m_R5_p30_clustered | insert -> closure | 4.59e+06 | 27.5 | 3.24e+06 | 2.35e+06 | 14.1 | 128 |
| sift1m_R5_p30_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 109 |
| sift1m_R5_p30_clustered | hnsw_insert -> hnsw_separate | 5.11e+04 | 0.306 | 3.83e+04 | 5.15e+04 | 0.309 | 109 |
| sift1m_R5_p30_uniform | insert -> closure | 2.73e+06 | 16.4 | 2.21e+06 | 1.39e+06 | 8.37 | 129 |
| sift1m_R5_p30_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 112 |
| sift1m_R5_p30_uniform | hnsw_insert -> hnsw_separate | 7.45e+05 | 4.47 | 4.68e+05 | 7.14e+05 | 4.28 | 112 |
| bigann10m_R10_p20_uniform | insert -> closure | 1.23e+07 | 13.5 | 9.52e+06 | 5.07e+06 | 5.58 | 123 |
| bigann10m_R10_p20_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 100 |
| bigann10m_R10_p20_uniform | hnsw_insert -> hnsw_separate | 3.01e+06 | 3.31 | 1.76e+06 | 2.5e+06 | 2.75 | 100 |
| bigann10m_R5_p10_uniform | insert -> closure | 2.45e+07 | 14.7 | 1.54e+07 | 9.99e+06 | 5.99 | 127 |
| bigann10m_R5_p10_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 104 |
| bigann10m_R5_p10_uniform | hnsw_insert -> hnsw_separate | 8.44e+06 | 5.06 | 7.05e+06 | 7.71e+06 | 4.63 | 104 |
| bigann10m_R5_p20_clustered | insert -> closure | 3.21e+07 | 19.3 | 2.26e+07 | 1.27e+07 | 7.63 | 127 |
| bigann10m_R5_p20_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 105 |
| bigann10m_R5_p20_clustered | hnsw_insert -> hnsw_separate | 1.25e+06 | 0.75 | 6.93e+05 | 1.05e+06 | 0.63 | 105 |
| bigann10m_R5_p20_uniform | insert -> closure | 2.56e+07 | 15.4 | 1.94e+07 | 1.08e+07 | 6.45 | 127 |
| bigann10m_R5_p20_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 104 |
| bigann10m_R5_p20_uniform | hnsw_insert -> hnsw_separate | 9.65e+06 | 5.79 | 7.19e+06 | 8.06e+06 | 4.84 | 104 |
| bigann10m_R5_p20_uniform_upd_perturbed | insert -> closure | 4.92e+07 | 29.5 | 4.08e+07 | 1.95e+07 | 11.7 | 128 |
| bigann10m_R5_p20_uniform_upd_perturbed | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | 7.78e+08 | 467 | 108 |
| bigann10m_R5_p20_uniform_upd_perturbed | hnsw_insert -> hnsw_separate | 1.4e+07 | 8.39 | 1.22e+07 | 1.08e+07 | 6.45 | 108 |
| bigann10m_R5_p30_uniform | insert -> closure | 2.54e+07 | 15.2 | 2.05e+07 | 1.11e+07 | 6.65 | 124 |
| bigann10m_R5_p30_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 102 |
| bigann10m_R5_p30_uniform | hnsw_insert -> hnsw_separate | 7.91e+06 | 4.75 | 4.88e+06 | 6.44e+06 | 3.86 | 102 |
| gist1m_R5_p10_uniform | insert -> closure | 1.66e+06 | 9.98 | 8.34e+05 | 1.22e+06 | 7.34 | 863 |
| gist1m_R5_p10_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | rev 1.78e+06 | - | 628 |
| gist1m_R5_p10_uniform | hnsw_insert -> hnsw_separate | 2.63e+05 | 1.58 | 1.84e+05 | 5.4e+05 | 3.24 | 628 |
| gist1m_R5_p20_clustered | insert -> closure | 1.61e+06 | 9.68 | 1.35e+06 | 1.44e+06 | 8.64 | 607 |
| gist1m_R5_p20_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 827 |
| gist1m_R5_p20_clustered | hnsw_insert -> hnsw_separate | 1.8e+04 | 0.108 | 9.88e+03 | 2.64e+04 | 0.158 | 827 |
| gist1m_R5_p20_uniform | insert -> closure | 1.79e+06 | 10.7 | 1.19e+06 | 1.84e+06 | 11.1 | 722 |
| gist1m_R5_p20_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | rev 1.44e+06 | - | 646 |
| gist1m_R5_p20_uniform | hnsw_insert -> hnsw_separate | 2.03e+05 | 1.22 | 1.22e+05 | 3.14e+05 | 1.88 | 646 |
| gist1m_R5_p20_uniform_upd_perturbed | insert -> closure | 5.15e+06 | 30.9 | 8.31e+06 | 4.76e+06 | 28.6 | 620 |
| gist1m_R5_p20_uniform_upd_perturbed | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | rev 1.07e+06 | - | 608 |
| gist1m_R5_p20_uniform_upd_perturbed | hnsw_insert -> hnsw_separate | 3.32e+05 | 1.99 | 2.36e+05 | 5.64e+05 | 3.38 | 608 |
| gist1m_R5_p30_uniform | insert -> closure | 1.24e+06 | 7.47 | 1.41e+06 | 1.31e+06 | 7.83 | 729 |
| gist1m_R5_p30_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | rev 6.35e+05 | - | 594 |
| gist1m_R5_p30_uniform | hnsw_insert -> hnsw_separate | 1.35e+05 | 0.811 | 7.35e+04 | 1.9e+05 | 1.14 | 594 |

### CAGRA FASTENER (B) vs REBUILD (A), GPU seconds; query = GPU s per query at 0.9 in 10K-query batches
| run | Q* | rho* | per round |
|---|---|---|---|
| bigann10m_n5000000_R5_deg64 | 5.55e+07 | 66.6 | r1:6.03e+07 r2:3.88e+07 r3:4.59e+07 r4:5.46e+07 r5:7.36e+07 |
| gist1m_n1000000_R10_deg64 | 4.76e+05 | 5.24 | r1:9.94e+05 r2:6.68e+05 r3:5.26e+05 r4:3.88e+05 r5:4.22e+05 r6:4.49e+05 r7:4.44e+05 r8:4.5e+05 r9:4.68e+05 r10:4.85e+05 |
| gist1m_n1000000_R5_deg64 | 4.83e+05 | 2.9 | r1:6.71e+05 r2:4.51e+05 r3:4.13e+05 r4:5.04e+05 r5:4.85e+05 |
| sift1m_n1000000_R10_deg64 | 8.4e+06 | 92.4 | r1:7.24e+06 r2:7.51e+07 r3:1.82e+07 r4:2.64e+07 r5:1.08e+07 r6:7.8e+06 r7:7.26e+06 r8:6.68e+06 r9:6.64e+06 r10:6.78e+06 |
| sift1m_n1000000_R5_deg64 | 1.44e+07 | 86.5 | r1:7.92e+07 r2:8.49e+07 r3:1.58e+07 r4:9.16e+06 r5:1.17e+07 |
| sift1m_n1000000_R5_deg64_verify | 1.34e+07 | 80.1 | r1:6.02e+07 r2:4.9e+07 r3:1.52e+07 r4:9.62e+06 r5:9.56e+06 |
