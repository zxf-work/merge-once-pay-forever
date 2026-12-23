target recall 0.95

### closure vs insert (flat)
| run | Q* dcs | rho* dcs | Q*_last dcs | Q* time | rho* time | ns/dcs |
|---|---|---|---|---|---|---|
| deep1m_sequential_R10 | 8.96e+05 | 29.6 | 3.22e+05 | 2.46e+05 | 8.11 | 104 |
| deep1m_sequential_R20 | 1.79e+05 | 5.92 | Adom | 5.1e+04 | 1.68 | 105 |
| deep1m_sequential_R2 | 8.91e+06 | 294 | 6.12e+06 | 2.4e+06 | 79.1 | 105 |
| deep1m_sequential_R40 | Adom | - | Adom | Adom | - | 104 |
| deep1m_sequential_R5 | 2.73e+06 | 90.2 | 1.48e+06 | 7.38e+05 | 24.4 | 106 |
| deep1m_tiered_R10 | 3.27e+06 | 108 | 1.75e+06 | 9.15e+05 | 30.2 | 100 |
| deep1m_tiered_R20 | 2.03e+06 | 66.8 | 1.14e+06 | 5.26e+05 | 17.4 | 96 |
| deep1m_tiered_R2 | 8.91e+06 | 294 | 6.12e+06 | 2.16e+06 | 71.4 | 110 |
| deep1m_tiered_R40 | 1.3e+06 | 42.8 | 7.5e+05 | 3.96e+05 | 13.1 | 87 |
| deep1m_tiered_R5 | 5.87e+06 | 194 | 3.78e+06 | 1.39e+06 | 45.8 | 117 |
| gist1m_sequential_R10 | Bdom | - | Bdom | Bdom | - | 308 |
| gist1m_sequential_R20 | Bdom | - | rev 4.58e+04 | Bdom | - | 317 |
| gist1m_sequential_R2 | Bdom | - | Bdom | Bdom | - | 331 |
| gist1m_sequential_R40 | rev 9.38e+04 | - | rev 8.67e+04 | rev 3.93e+04 | - | 310 |
| gist1m_sequential_R5 | Bdom | - | Bdom | Bdom | - | 313 |
| gist1m_tiered_R10 | Bdom | - | Bdom | Bdom | - | 297 |
| gist1m_tiered_R20 | Bdom | - | Bdom | Bdom | - | 291 |
| gist1m_tiered_R2 | Bdom | - | Bdom | Bdom | - | 323 |
| gist1m_tiered_R40 | 1.57e+06 | 51.9 | Bdom | 7.96e+05 | 26.3 | 273 |
| gist1m_tiered_R5 | Bdom | - | Bdom | Bdom | - | 305 |
| glove100_sequential_R10 | Bdom | - | na | Bdom | - | 127 |
| glove100_sequential_R20 | 1.61e+06 | 45 | na | 3.65e+05 | 10.2 | 123 |
| glove100_sequential_R2 | Bdom | - | na | - | - | - |
| glove100_sequential_R40 | 2.58e+05 | 7.2 | na | 5.14e+04 | 1.43 | 124 |
| glove100_sequential_R5 | Bdom | - | na | Bdom | - | 126 |
| glove100_tiered_R10 | 1.36e+07 | 378 | na | 3.16e+06 | 88 | 123 |
| glove100_tiered_R20 | 2.15e+06 | 59.9 | na | 5.21e+05 | 14.5 | 117 |
| glove100_tiered_R2 | Bdom | - | na | - | - | - |
| glove100_tiered_R40 | 8.99e+05 | 25.1 | na | 2.56e+05 | 7.13 | 97 |
| glove100_tiered_R5 | Bdom | - | na | Bdom | - | 126 |
| sift1m_sequential_R10 | 6.45e+05 | 21.3 | 1.91e+05 | 2.32e+05 | 7.66 | 185 |
| sift1m_sequential_R5 | 2.02e+06 | 66.7 | 1.09e+06 | 5.8e+05 | 19.1 | 151 |
| sift1m_tiered_R10 | 2.52e+06 | 83.1 | 1.42e+06 | 7.1e+05 | 23.4 | 151 |
| sift1m_tiered_R5 | 4.4e+06 | 145 | 2.74e+06 | 1.09e+06 | 36 | 147 |
| bigann100m_sequential_R10 | 3.23e+07 | 10.7 | 1.4e+07 | 1.25e+07 | 4.12 | 203 |
| bigann100m_sequential_R5 | 1e+08 | 33.1 | 5.35e+07 | 3.66e+07 | 12.1 | 206 |
| bigann100m_tiered_R5 | 1.75e+08 | 57.6 | 1.01e+08 | 5.4e+07 | 17.8 | 182 |
| deep100m_sequential_R5 | 7.19e+07 | 23.7 | 4.44e+07 | 3.5e+07 | 11.5 | 207 |
| deep100m_tiered_R5 | 1.38e+08 | 45.4 | 8.03e+07 | 7.38e+07 | 24.3 | 166 |
| msmarco100m_sequential_R5 | 1.53e+08 | 50.6 | 2.75e+07 | 8.95e+07 | 29.5 | 600 |

### hnsw_separate (no merge) vs hnsw_insert
| run | Q* dcs | rho* dcs | Q*_last dcs | Q* time | rho* time | ns/dcs |
|---|---|---|---|---|---|---|
| deep1m_sequential_R10 | 1.04e+05 | 3.44 | 6.07e+04 | 1.5e+05 | 4.95 | 101 |
| deep1m_sequential_R20 | 3.03e+04 | 0.999 | 1.72e+04 | 4.32e+04 | 1.42 | 100 |
| deep1m_sequential_R2 | 9.88e+05 | 32.6 | 7.5e+05 | 1.45e+06 | 48 | 100 |
| deep1m_sequential_R40 | 1.02e+04 | 0.336 | 5.75e+03 | 1.44e+04 | 0.474 | 100 |
| deep1m_sequential_R5 | 3.19e+05 | 10.5 | 2.01e+05 | 4.57e+05 | 15.1 | 102 |
| deep1m_tiered_R10 | 3.14e+05 | 10.3 | 1.78e+05 | 4.43e+05 | 14.6 | 99 |
| deep1m_tiered_R20 | 1.66e+05 | 5.48 | 8.55e+04 | 1.96e+05 | 6.48 | 82 |
| deep1m_tiered_R2 | 1.06e+06 | 35 | 8e+05 | 1.19e+06 | 39.1 | 95 |
| deep1m_tiered_R40 | 9.87e+04 | 3.26 | 5.17e+04 | 1.89e+05 | 6.25 | 62 |
| deep1m_tiered_R5 | 5.78e+05 | 19.1 | 3.89e+05 | 8.48e+05 | 28 | 111 |
| gist1m_sequential_R10 | 6.3e+04 | 2.08 | 3.56e+04 | 1.69e+05 | 5.58 | 331 |
| gist1m_sequential_R20 | 1.95e+04 | 0.644 | 1.07e+04 | 5.16e+04 | 1.7 | 338 |
| gist1m_sequential_R2 | 4.5e+05 | 14.9 | 3.36e+05 | 1.16e+06 | 38.2 | 357 |
| gist1m_sequential_R40 | 6.16e+03 | 0.203 | 3.28e+03 | 1.38e+04 | 0.456 | 368 |
| gist1m_sequential_R5 | 1.74e+05 | 5.73 | 1.09e+05 | 5.52e+05 | 18.2 | 395 |
| gist1m_tiered_R10 | 1.75e+05 | 5.76 | 9.51e+04 | 4.81e+05 | 15.9 | 316 |
| gist1m_tiered_R20 | 1.06e+05 | 3.51 | 5.05e+04 | 3e+05 | 9.92 | 312 |
| gist1m_tiered_R2 | 4.82e+05 | 15.9 | 3.69e+05 | 1.29e+06 | 42.7 | 335 |
| gist1m_tiered_R40 | 6.25e+04 | 2.06 | 2.84e+04 | 1.8e+05 | 5.94 | 291 |
| gist1m_tiered_R5 | 3.22e+05 | 10.6 | 2.13e+05 | 8.83e+05 | 29.1 | 321 |
| glove100_sequential_R10 | 4.47e+04 | 1.25 | 2.37e+04 | 4.3e+04 | 1.2 | 147 |
| glove100_sequential_R20 | 1.44e+04 | 0.4 | 7.26e+03 | 1.41e+04 | 0.393 | 142 |
| glove100_sequential_R2 | 5.04e+05 | 14 | 3.25e+05 | 5.05e+05 | 14.1 | 144 |
| glove100_sequential_R40 | 5.02e+03 | 0.14 | 2.66e+03 | 4.8e+03 | 0.134 | 146 |
| glove100_sequential_R5 | 1.26e+05 | 3.51 | 6.94e+04 | 1.34e+05 | 3.73 | 143 |
| glove100_tiered_R10 | 1.31e+05 | 3.66 | 6.86e+04 | 1.51e+05 | 4.2 | 168 |
| glove100_tiered_R20 | 8.01e+04 | 2.23 | 3.47e+04 | 7.64e+04 | 2.13 | 128 |
| glove100_tiered_R2 | 4.59e+05 | 12.8 | 3.27e+05 | 4.51e+05 | 12.6 | 148 |
| glove100_tiered_R40 | 5.56e+04 | 1.55 | 2.39e+04 | 7.57e+04 | 2.11 | 80 |
| glove100_tiered_R5 | 2.34e+05 | 6.52 | 1.37e+05 | 2.37e+05 | 6.6 | 140 |
| sift1m_sequential_R10 | 9.18e+04 | 3.03 | 5.44e+04 | 1.2e+05 | 3.96 | 136 |
| sift1m_sequential_R5 | 2.73e+05 | 9 | 1.68e+05 | 3.9e+05 | 12.9 | 130 |
| sift1m_tiered_R10 | 2.89e+05 | 9.54 | 1.66e+05 | 3.56e+05 | 11.7 | 118 |
| sift1m_tiered_R5 | 5.07e+05 | 16.7 | 3.37e+05 | 4.53e+05 | 15 | 226 |
| bigann100m_sequential_R10 | 5.28e+06 | 1.74 | 3.17e+06 | 5.08e+06 | 1.68 | 264 |
| bigann100m_sequential_R5 | 1.69e+07 | 5.57 | 1.01e+07 | 1.97e+07 | 6.51 | 232 |
| bigann100m_tiered_R5 | 3.17e+07 | 10.5 | 2.07e+07 | 3.46e+07 | 11.4 | 149 |
| deep100m_sequential_R5 | 1.35e+07 | 4.45 | 8.37e+06 | 2.05e+07 | 6.75 | 227 |
| deep100m_tiered_R5 | 2.51e+07 | 8.27 | 1.68e+07 | 3.56e+07 | 11.7 | 226 |
| msmarco100m_sequential_R5 | 1.06e+07 | 3.5 | 6.14e+06 | 1.01e+07 | 3.34 | 1166 |

### deletes (C6)
| run | pair (A -> B) | Q* dcs | rho* dcs | Q*_last dcs | Q* time | rho* time | ns/dcs |
|---|---|---|---|---|---|---|---|
| sift1m_R5_p0_control | insert -> closure | 1.99e+06 | 12 | 1.08e+06 | 9.14e+05 | 5.48 | 140 |
| sift1m_R5_p0_control | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Adom | - | 121 |
| sift1m_R5_p10_clustered | insert -> closure | 2.37e+06 | 14.2 | 1.44e+06 | 1.06e+06 | 6.38 | 141 |
| sift1m_R5_p10_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 118 |
| sift1m_R5_p10_clustered | hnsw_insert -> hnsw_separate | 2.12e+05 | 1.27 | 1.32e+05 | 2.25e+05 | 1.35 | 118 |
| sift1m_R5_p10_uniform | insert -> closure | 1.98e+06 | 11.9 | 1.23e+06 | 9.4e+05 | 5.64 | 139 |
| sift1m_R5_p10_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | rev 2.84e+06 | - | 120 |
| sift1m_R5_p10_uniform | hnsw_insert -> hnsw_separate | 6.17e+05 | 3.7 | 5.19e+05 | 6.58e+05 | 3.95 | 120 |
| sift1m_R5_p20_clustered | insert -> closure | 2.88e+06 | 17.3 | 2e+06 | 1.34e+06 | 8.06 | 137 |
| sift1m_R5_p20_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 117 |
| sift1m_R5_p20_clustered | hnsw_insert -> hnsw_separate | 8.88e+04 | 0.533 | 5.68e+04 | 8.46e+04 | 0.507 | 117 |
| sift1m_R5_p20_clustered_upd_perturbed | insert -> closure | 4.9e+06 | 29.4 | 4.18e+06 | 2.17e+06 | 13 | 141 |
| sift1m_R5_p20_clustered_upd_perturbed | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | 1.03e+08 | 621 | 120 |
| sift1m_R5_p20_clustered_upd_perturbed | hnsw_insert -> hnsw_separate | 2.36e+05 | 1.41 | 1.86e+05 | 2.2e+05 | 1.32 | 120 |
| sift1m_R5_p20_clustered_upd_same | insert -> closure | 5.52e+06 | 33.1 | 4.33e+06 | 2.55e+06 | 15.3 | 141 |
| sift1m_R5_p20_clustered_upd_same | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 123 |
| sift1m_R5_p20_clustered_upd_same | hnsw_insert -> hnsw_separate | 1.88e+05 | 1.13 | 1.32e+05 | 1.87e+05 | 1.12 | 123 |
| sift1m_R5_p20_uniform | insert -> closure | 2.1e+06 | 12.6 | 1.45e+06 | 1e+06 | 6.02 | 139 |
| sift1m_R5_p20_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 119 |
| sift1m_R5_p20_uniform | hnsw_insert -> hnsw_separate | 6.75e+05 | 4.05 | 4.91e+05 | 6.39e+05 | 3.83 | 119 |
| sift1m_R5_p20_uniform_upd_perturbed | insert -> closure | 4.41e+06 | 26.5 | 3.37e+06 | 2.03e+06 | 12.2 | 141 |
| sift1m_R5_p20_uniform_upd_perturbed | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 119 |
| sift1m_R5_p20_uniform_upd_perturbed | hnsw_insert -> hnsw_separate | 9.69e+05 | 5.81 | 7.87e+05 | 9.05e+05 | 5.43 | 119 |
| sift1m_R5_p20_uniform_upd_same | insert -> closure | 4.61e+06 | 27.6 | 3.81e+06 | 2.16e+06 | 13 | 141 |
| sift1m_R5_p20_uniform_upd_same | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 122 |
| sift1m_R5_p20_uniform_upd_same | hnsw_insert -> hnsw_separate | 9.7e+05 | 5.82 | 7.96e+05 | 9.58e+05 | 5.75 | 122 |
| sift1m_R5_p30_clustered | insert -> closure | 3.42e+06 | 20.5 | 2.33e+06 | 1.65e+06 | 9.9 | 135 |
| sift1m_R5_p30_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 114 |
| sift1m_R5_p30_clustered | hnsw_insert -> hnsw_separate | 4.37e+04 | 0.262 | 3.21e+04 | 4.21e+04 | 0.253 | 114 |
| sift1m_R5_p30_uniform | insert -> closure | 1.97e+06 | 11.8 | 1.49e+06 | 9.52e+05 | 5.71 | 136 |
| sift1m_R5_p30_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 116 |
| sift1m_R5_p30_uniform | hnsw_insert -> hnsw_separate | 5.13e+05 | 3.08 | 3.15e+05 | 4.72e+05 | 2.83 | 116 |
| bigann10m_R10_p20_uniform | insert -> closure | 7.35e+06 | 8.08 | 5.4e+06 | 2.93e+06 | 3.23 | 127 |
| bigann10m_R10_p20_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 104 |
| bigann10m_R10_p20_uniform | hnsw_insert -> hnsw_separate | 2.13e+06 | 2.35 | 1.24e+06 | 1.7e+06 | 1.87 | 104 |
| bigann10m_R5_p10_uniform | insert -> closure | 1.56e+07 | 9.37 | 9.66e+06 | 6.25e+06 | 3.75 | 130 |
| bigann10m_R5_p10_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 108 |
| bigann10m_R5_p10_uniform | hnsw_insert -> hnsw_separate | 5.81e+06 | 3.48 | 4.9e+06 | 5.14e+06 | 3.08 | 108 |
| bigann10m_R5_p20_clustered | insert -> closure | 2.09e+07 | 12.5 | 1.32e+07 | 8.12e+06 | 4.87 | 129 |
| bigann10m_R5_p20_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 109 |
| bigann10m_R5_p20_clustered | hnsw_insert -> hnsw_separate | 9.56e+05 | 0.574 | 5.34e+05 | 7.72e+05 | 0.463 | 109 |
| bigann10m_R5_p20_uniform | insert -> closure | 1.5e+07 | 8.98 | 1.08e+07 | 6.09e+06 | 3.65 | 131 |
| bigann10m_R5_p20_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 108 |
| bigann10m_R5_p20_uniform | hnsw_insert -> hnsw_separate | 6.54e+06 | 3.92 | 4.99e+06 | 5.28e+06 | 3.17 | 108 |
| bigann10m_R5_p20_uniform_upd_perturbed | insert -> closure | 3.03e+07 | 18.2 | 2.41e+07 | 1.17e+07 | 7.05 | 131 |
| bigann10m_R5_p20_uniform_upd_perturbed | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | 1.56e+08 | 93.3 | 112 |
| bigann10m_R5_p20_uniform_upd_perturbed | hnsw_insert -> hnsw_separate | 9.02e+06 | 5.41 | 7.48e+06 | 6.68e+06 | 4.01 | 112 |
| bigann10m_R5_p30_uniform | insert -> closure | 1.54e+07 | 9.26 | 1.14e+07 | 6.44e+06 | 3.86 | 129 |
| bigann10m_R5_p30_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 106 |
| bigann10m_R5_p30_uniform | hnsw_insert -> hnsw_separate | 5.33e+06 | 3.2 | 3.28e+06 | 4.19e+06 | 2.52 | 106 |
| gist1m_R5_p10_uniform | insert -> closure | Bdom | - | Bdom | Bdom | - | 777 |
| gist1m_R5_p10_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | rev 3.19e+05 | - | 743 |
| gist1m_R5_p10_uniform | hnsw_insert -> hnsw_separate | 3.06e+05 | 1.83 | 2.8e+05 | 5.3e+05 | 3.18 | 743 |
| gist1m_R5_p20_clustered | insert -> closure | 1.04e+06 | 6.22 | 7.15e+05 | 8.38e+05 | 5.03 | 670 |
| gist1m_R5_p20_clustered | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | Bdom | - | 732 |
| gist1m_R5_p20_clustered | hnsw_insert -> hnsw_separate | 1.48e+04 | 0.0886 | 8.16e+03 | 2.44e+04 | 0.146 | 732 |
| gist1m_R5_p20_uniform | insert -> closure | Bdom | - | Bdom | Bdom | - | 695 |
| gist1m_R5_p20_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | rev 3.4e+05 | - | 654 |
| gist1m_R5_p20_uniform | hnsw_insert -> hnsw_separate | 2.03e+05 | 1.22 | 1.23e+05 | 3.09e+05 | 1.85 | 654 |
| gist1m_R5_p20_uniform_upd_perturbed | insert -> closure | Bdom | - | Bdom | Bdom | - | 656 |
| gist1m_R5_p20_uniform_upd_perturbed | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | rev 1.44e+05 | - | 639 |
| gist1m_R5_p20_uniform_upd_perturbed | hnsw_insert -> hnsw_separate | 4.38e+05 | 2.63 | 2.8e+05 | 7.07e+05 | 4.24 | 639 |
| gist1m_R5_p30_uniform | insert -> closure | 1.97e+07 | 118 | Bdom | 2.34e+07 | 140 | 644 |
| gist1m_R5_p30_uniform | hnsw_insert -> lucene_rule | n/a (cross-code dcs) | n/a (cross-code dcs) | n/a (cross-code dcs) | rev 1.16e+05 | - | 650 |
| gist1m_R5_p30_uniform | hnsw_insert -> hnsw_separate | 1.26e+05 | 0.755 | 6.31e+04 | 1.61e+05 | 0.968 | 650 |

### CAGRA FASTENER (B) vs REBUILD (A), GPU seconds; query = GPU s per query at 0.95 in 10K-query batches
| run | Q* | rho* | per round |
|---|---|---|---|
| bigann10m_n5000000_R5_deg64 | 3.8e+07 | 45.6 | r1:9.61e+07 r2:2.68e+07 r3:3.08e+07 r4:3.57e+07 r5:4.43e+07 |
| gist1m_n1000000_R10_deg64 | 3.02e+05 | 3.32 | r1:5.3e+05 r2:3.29e+05 r3:3.55e+05 r4:2.65e+05 r5:3.11e+05 r6:3.19e+05 r7:2.9e+05 r8:2.76e+05 r9:2.86e+05 r10:2.82e+05 |
| gist1m_n1000000_R5_deg64 | 3.27e+05 | 1.96 | r1:3.47e+05 r2:3.32e+05 r3:2.87e+05 r4:4.03e+05 r5:2.98e+05 |
| sift1m_n1000000_R10_deg64 | 6.03e+06 | 66.3 | r1:3.17e+06 r2:3.14e+06 r3:3.05e+06 r4:4.88e+06 r5:6.58e+06 r6:6.4e+06 r7:8.47e+06 r8:8.37e+06 r9:7.76e+06 r10:7.21e+06 |
| sift1m_n1000000_R5_deg64 | 1.06e+07 | 63.5 | r1:5.94e+06 r2:6.75e+06 r3:1.12e+07 r4:1.25e+07 r5:1.64e+07 |
| sift1m_n1000000_R5_deg64_verify | 1.05e+07 | 62.8 | r1:6.79e+06 r2:6.91e+06 r3:1.02e+07 r4:1.35e+07 r5:1.46e+07 |
