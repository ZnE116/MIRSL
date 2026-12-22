import argparse
import os
import sys
import time

import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mirsl import multiple_imputation, MIRSL
from feature_selection import rank_features, select_features


def load_data(path):
    data = loadmat(path)
    X_cell = data["X"]
    V = X_cell.size
    y = np.asarray(data["Y"]).reshape(-1)
    X_list = [np.asarray(X_cell.flat[v], dtype=np.float64) for v in range(V)]
    if X_list[0].shape[0] != len(y):
        X_list = [x.T for x in X_list]
    if "mask" in data:
        mask = np.asarray(data["mask"], dtype=int)
        if mask.shape != (len(y), V):
            mask = mask.T
    else:
        mask = np.stack([~np.all(np.isnan(x), axis=1) for x in X_list], axis=1).astype(int)
    return X_list, y, mask


def cluster_acc(y_true, y_pred):
    y_true = np.unique(y_true, return_inverse=True)[1]
    y_pred = np.unique(y_pred, return_inverse=True)[1]
    k = max(y_true.max(), y_pred.max()) + 1
    C = np.zeros((k, k))
    np.add.at(C, (y_true, y_pred), 1)
    row, col = linear_sum_assignment(-C)
    return C[row, col].sum() / len(y_true)


def kmeans_evaluate(X, y, n_clusters, n_runs=20, seed=0):
    acc, nmi, ari = [], [], []
    for r in range(n_runs):
        pred = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed + r).fit_predict(X)
        acc.append(cluster_acc(y, pred))
        nmi.append(normalized_mutual_info_score(y, pred))
        ari.append(adjusted_rand_score(y, pred))
    return dict(acc=np.mean(acc), acc_std=np.std(acc), nmi=np.mean(nmi), nmi_std=np.std(nmi),
                ari=np.mean(ari), ari_std=np.std(ari))


def format_header():
    return f"{'ratio':>6} | {'ACC (%)':>14} | {'NMI (%)':>14} | {'ARI (%)':>14}"


def format_row(ratio, r):
    return (f"{ratio * 100:5.0f}% | {r['acc'] * 100:6.2f} +/- {r['acc_std'] * 100:5.2f} | "
            f"{r['nmi'] * 100:6.2f} +/- {r['nmi_std'] * 100:5.2f} | "
            f"{r['ari'] * 100:6.2f} +/- {r['ari_std'] * 100:5.2f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate MIRSL feature selection by k-means")
    parser.add_argument("--data", required=True, help="path to the .mat dataset")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--R", type=int, default=5, help="number of imputation runs")
    parser.add_argument("--T-imp", type=int, default=3, help="imputation rounds per run")
    parser.add_argument("--K", type=int, default=40, help="number of regression predictors")
    parser.add_argument("--B", type=int, default=10, help="number of base partitions")
    parser.add_argument("--NK", type=int, default=10, help="Hessian neighborhood size")
    parser.add_argument("--q", type=int, default=2, help="local tangent-space dimension")
    parser.add_argument("--sigma0", type=float, default=0.2)
    parser.add_argument("--sigma-max", type=float, default=0.8)
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--ratios", type=float, nargs="+",
                        default=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50])
    parser.add_argument("--kmeans-runs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-ranking", default=None, help="optional .npy path for the feature ranking")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--original", action="store_true",
                        help="use the original dense solvers instead of the accelerated ones")
    args = parser.parse_args()

    X_list, y, mask = load_data(args.data)
    c = len(np.unique(y))
    print(f"n = {len(y)}, V = {len(X_list)}, c = {c}, d = {[x.shape[1] for x in X_list]}, "
          f"missing views = {100 * (1 - mask.mean()):.1f}%")

    t_start = time.perf_counter()
    X_hat = multiple_imputation(X_list, mask, R=args.R, T_imp=args.T_imp, K=args.K, seed=args.seed)
    model = MIRSL(n_clusters=c, alpha=args.alpha, beta=args.beta, lam=args.lam, gamma=args.gamma,
                  B=args.B, n_neighbors=args.NK, q=args.q, sigma0=args.sigma0,
                  sigma_max=args.sigma_max, max_iter=args.max_iter,
                  random_state=args.seed, verbose=args.verbose,
                  fast=not args.original).fit(X_hat)
    print(f"[time] MIRSL (imputation + structure learning): {time.perf_counter() - t_start:.2f} s")

    ranking = rank_features(model.W_)
    if args.save_ranking:
        np.save(args.save_ranking, ranking)

    print(format_header())
    for ratio in args.ratios:
        X_sel, _ = select_features(X_hat, ranking, ratio)
        r = kmeans_evaluate(X_sel, y, c, n_runs=args.kmeans_runs, seed=args.seed)
        print(format_row(ratio, r))


if __name__ == "__main__":
    main()
