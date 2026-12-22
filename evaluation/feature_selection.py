import numpy as np


def feature_scores(W_list):
    return np.linalg.norm(np.vstack(W_list), axis=1)


def rank_features(W_list):
    return np.argsort(-feature_scores(W_list), kind="stable")


def select_features(X_list, ranking, ratio):
    X_all = np.hstack(X_list)
    m = max(1, int(X_all.shape[1] * ratio))
    idx = ranking[:m]
    return X_all[:, idx], idx
