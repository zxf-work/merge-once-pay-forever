"""Dataset structure statistics on a random sample.
usage: python dataset_stats.py <name> --n N --data_root ROOT --out results/A/datasets/<name>_n<N>.json
Needs only python + numpy + faiss. Exact neighbours of the sample within the sample (faiss).
Keys: lid_mle (Levina-Bickel, k=20, mean over points of the per-point MLE with the 1/mean form),
conc_10nn_over_mean_pair (mean 10-NN dist / mean pairwise dist), knn10_quantiles (distances, not
squared), norm_mean/std, relative_contrast_median (median over points of mean pair dist / nearest dist) and duplicate_nn_frac.
Distances are Euclidean on the vectors as loaded (cosine sets are unit-normalised)."""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets  # noqa: E402


def stats(X, k=20, seed=0):
    import faiss
    m = len(X)
    kk = min(k, m - 1)
    D, _ = faiss.knn(X, X, kk + 1)  # squared L2, column 0 is the point itself
    D = np.sqrt(np.maximum(D[:, 1:], 0)).astype(np.float64)
    eps = 1e-12
    # Levina-Bickel MLE per point: [ 1/(k-1) sum_{j<k} ln(T_k/T_j) ]^-1 ; average the inverse (MacKay-Ghahramani)
    Tk = D[:, kk - 1:kk]
    inv = np.log((Tk + eps) / (D[:, :kk - 1] + eps)).sum(1) / (kk - 1)
    ok = inv > 0
    lid_levina = float(np.mean(1.0 / inv[ok]))
    lid_mg = float(1.0 / np.mean(inv[ok]))
    # mean pairwise distance from random pairs
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, m, 200000), rng.integers(0, m, 200000)
    keep = a != b
    pd_ = np.linalg.norm(X[a[keep]] - X[b[keep]], axis=1)
    mean_pair = float(pd_.mean())
    kn10 = D[:, min(10, kk) - 1]
    nrm = np.linalg.norm(X, axis=1)
    # relative contrast (He et al. 2012): mean pairwise distance / nearest-neighbour distance, reported as the
    # MEDIAN over sample points of that ratio (the mean explodes on datasets with exact duplicate vectors,
    # e.g. SIFT1M, where the nearest distance is 0); duplicates are reported separately.
    rc = float(np.median(mean_pair / np.maximum(D[:, 0], eps)))
    dup_frac = float(np.mean(D[:, 0] <= 1e-6))
    qs = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
    return {
        'lid_mle_k20': lid_levina, 'lid_mle_k20_macKay': lid_mg,
        'mean_pairwise_dist': mean_pair, 'median_pairwise_dist': float(np.median(pd_)),
        'mean_10nn_dist': float(kn10.mean()),
        'conc_mean10nn_over_mean_pair': float(kn10.mean() / mean_pair),
        'conc_mean10nn_over_median_pair': float(kn10.mean() / np.median(pd_)),
        'knn10_quantiles': {str(q): float(np.quantile(kn10, q)) for q in qs},
        'norm_mean': float(nrm.mean()), 'norm_std': float(nrm.std()),
        'relative_contrast_median': rc, 'duplicate_nn_frac': dup_frac,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--data_root', default='data')
    ap.add_argument('--sample', type=int, default=10000)
    ap.add_argument('--k', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    t0 = time.time()
    nm = a.name
    if nm in ('siftsmall', 'sift1m'):
        bp = datasets.dataset_paths(nm, a.data_root)[0]
        X = datasets.read_fvecs(bp, a.n)
        metric = 'l2'
    else:
        X, _, _, metric = datasets.load_dataset(nm, a.n, 1, a.data_root, with_gt=False)
    n_total = len(X)
    rng = np.random.default_rng(a.seed)
    if len(X) > a.sample:
        X = np.ascontiguousarray(X[np.sort(rng.choice(len(X), a.sample, replace=False))])
    try:
        import faiss
        faiss.omp_set_num_threads(min(8, os.cpu_count() or 1))
    except ImportError:
        pass
    r = stats(X, a.k, a.seed)
    r.update(dataset=nm, n=int(n_total), dim=int(X.shape[1]), metric=metric, sample=int(len(X)),
             k=a.k, seed=a.seed, seconds=round(time.time() - t0, 2))
    print(f"{nm} n={n_total} d={X.shape[1]} sample={len(X)} LID={r['lid_mle_k20']:.1f} "
          f"conc(10nn/mean)={r['conc_mean10nn_over_mean_pair']:.3f} RC_med={r['relative_contrast_median']:.2f} dup={r['duplicate_nn_frac']:.4f} "
          f"norm={r['norm_mean']:.3g}+-{r['norm_std']:.3g} 10nn_med={r['knn10_quantiles']['0.5']:.3g}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(r, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
