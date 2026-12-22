import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "evaluation"))

from mirsl import multiple_imputation, MIRSL
from feature_selection import rank_features, select_features
from evaluate import load_data, kmeans_evaluate, format_header, format_row

DATA_PATH = os.path.join(ROOT, "data", "handwritten_incomplete_mr50.mat")

PARAMS = dict(alpha=0.1, beta=0.1, lam=100.0, gamma=100.0)

IMPUTE = dict(R=5, T_imp=3, K=40)
MODEL = dict(B=10, n_neighbors=10, q=2, sigma0=0.2, sigma_max=0.8, max_iter=30)
RATIOS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
KMEANS_RUNS = 20
SEED = 0


def main():
    X_list, y, mask = load_data(DATA_PATH)
    c = len(np.unique(y))
    print(f"n = {len(y)}, V = {len(X_list)}, c = {c}, d = {[x.shape[1] for x in X_list]}, "
          f"missing views = {100 * (1 - mask.mean()):.1f}%")

    X_hat = multiple_imputation(X_list, mask, seed=SEED, **IMPUTE)
    model = MIRSL(n_clusters=c, random_state=SEED, **PARAMS, **MODEL).fit(X_hat)

    ranking = rank_features(model.W_)
    print("\n" + format_header())
    for ratio in RATIOS:
        X_sel, _ = select_features(X_hat, ranking, ratio)
        r = kmeans_evaluate(X_sel, y, c, n_runs=KMEANS_RUNS, seed=SEED)
        print(format_row(ratio, r))


if __name__ == "__main__":
    main()
