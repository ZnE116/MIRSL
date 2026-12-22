import time
import warnings

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh, ArpackNoConvergence
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.linear_model import Ridge
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors

__all__ = ["multiple_imputation", "MIRSL"]


def multiple_imputation(X_list, mask, R=5, T_imp=3, K=40, ridge_alpha=1.0, seed=0,
                        print_time=True):
    t_start = time.perf_counter()
    V = len(X_list)
    dims = [x.shape[1] for x in X_list]
    bounds = np.cumsum([0] + dims)

    X = np.hstack([np.asarray(x, dtype=np.float64).copy() for x in X_list])
    for v in range(V):
        X[np.asarray(mask)[:, v] == 0, bounds[v]:bounds[v + 1]] = np.nan
    observed = ~np.isnan(X)

    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    mu[~np.isfinite(mu)] = 0.0
    Z = (X - mu) / sd

    rng = np.random.default_rng(seed)
    Z_sum = np.zeros_like(Z)
    for r in range(R):
        t_run = time.perf_counter()
        perm = np.concatenate([bounds[v] + rng.permutation(dims[v]) for v in range(V)])
        inv = np.argsort(perm)
        imputer = IterativeImputer(
            estimator=Ridge(alpha=ridge_alpha),
            initial_strategy="mean",
            n_nearest_features=K,
            imputation_order="ascending",
            max_iter=T_imp,
            tol=0.0,
            sample_posterior=False,
            random_state=seed + r,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Z_sum += imputer.fit_transform(Z[:, perm])[:, inv]
        if print_time:
            print(f"[time] imputation run {r + 1}/{R}: {time.perf_counter() - t_run:.2f} s")

    Z_star = Z_sum / R
    X_hat = Z_star * sd + mu
    X_hat[observed] = X[observed]
    if print_time:
        print(f"[time] multiple imputation total: {time.perf_counter() - t_start:.2f} s")
    return [X_hat[:, bounds[v]:bounds[v + 1]] for v in range(V)]


def _polar(N):
    U, _, Vt = np.linalg.svd(N, full_matrices=False)
    return U @ Vt


_STAGES = ("S", "W", "F", "Mv", "J", "M", "omega", "objective")


class MIRSL:

    def __init__(self, n_clusters, alpha=1.0, beta=1.0, lam=1.0, gamma=1.0,
                 B=10, n_neighbors=10, q=2, sigma0=0.2, sigma_max=0.8,
                 max_iter=30, tol=1e-6, p0=0.1, kappa=2.0, p_max=1e10,
                 eps=1e-8, ds_max_iter=100, ds_tol=1e-6,
                 minibatch_kmeans=True, random_state=0, verbose=False,
                 fast=True, print_time=True, lanczos_min_n=100,
                 tsvt_rank_ratio=0.2, tsvt_oversample=10, tsvt_power_iter=3):
        self.n_clusters = n_clusters
        self.alpha, self.beta, self.lam, self.gamma = alpha, beta, lam, gamma
        self.B, self.n_neighbors, self.q = B, n_neighbors, q
        self.sigma0, self.sigma_max = sigma0, sigma_max
        self.max_iter, self.tol = max_iter, tol
        self.p0, self.kappa, self.p_max = p0, kappa, p_max
        self.eps = eps
        self.ds_max_iter, self.ds_tol = ds_max_iter, ds_tol
        self.minibatch_kmeans = minibatch_kmeans
        self.random_state = random_state
        self.verbose = verbose
        self.fast = fast
        self.print_time = print_time
        self.lanczos_min_n = lanczos_min_n
        self.tsvt_rank_ratio = tsvt_rank_ratio
        self.tsvt_oversample = tsvt_oversample
        self.tsvt_power_iter = tsvt_power_iter

    def co_association(self, X_list, rng):
        n = X_list[0].shape[0]
        a_max = max(2, int(np.floor(np.sqrt(n))))
        M_list = []
        for Xv in X_list:
            M = np.zeros((n, n))
            for _ in range(self.B):
                a = int(rng.integers(2, a_max + 1))
                seed = int(rng.integers(2 ** 31 - 1))
                if self.minibatch_kmeans and n > 1000:
                    km = MiniBatchKMeans(n_clusters=a, init="random", n_init=1,
                                         batch_size=1000, random_state=seed)
                else:
                    km = KMeans(n_clusters=a, init="random", n_init=1, random_state=seed)
                labels = km.fit_predict(Xv)
                M += labels[:, None] == labels[None, :]
            M /= self.B
            M *= n / max(M.sum(), 1e-12)
            M_list.append(M)
        return M_list

    def hessian(self, Xv):
        n, d = Xv.shape
        q = min(self.q, d)
        n_quad = q * (q + 1) // 2
        n_cols = 1 + q + n_quad
        k = min(max(self.n_neighbors, n_cols + 1), n - 1)
        if k < n_cols + 1:
            raise ValueError(f"At least {n_cols + 2} samples are required.")

        neighbors = NearestNeighbors(n_neighbors=k + 1).fit(Xv).kneighbors(
            Xv, return_distance=False)
        pairs = [(j, l) for j in range(q) for l in range(j, q)]
        if self.fast:
            rows, cols, vals = [], [], []
        else:
            H = np.zeros((n, n))
        Y = np.empty((k, n_cols))
        Y[:, 0] = 1.0
        skipped = 0
        for i in range(n):
            nb = neighbors[i][neighbors[i] != i][:k]
            Xi = Xv[nb] - Xv[nb].mean(axis=0)
            _, _, Vt = np.linalg.svd(Xi, full_matrices=False)
            T = Xi @ Vt[:q].T
            Y[:, 1:q + 1] = T
            for col, (j, l) in enumerate(pairs, start=q + 1):
                Y[:, col] = T[:, j] * T[:, l] * (np.sqrt(2.0) if j != l else 1.0)
            if np.linalg.matrix_rank(Y) < n_cols:
                skipped += 1
                continue
            Qm, _ = np.linalg.qr(Y)
            E = Qm[:, q + 1:]
            if self.fast:
                rows.append(np.repeat(nb, len(nb)))
                cols.append(np.tile(nb, len(nb)))
                vals.append((E @ E.T).ravel())
            else:
                H[np.ix_(nb, nb)] += E @ E.T
        if skipped == n:
            raise ValueError("All local neighborhoods are rank deficient.")
        if skipped:
            warnings.warn(f"Skipped {skipped}/{n} rank-deficient neighborhoods.")
        if self.fast:
            return sp.csr_matrix((np.concatenate(vals),
                                  (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        return H

    @staticmethod
    def update_s(Xv, Wv, F, sigma):
        n = Xv.shape[0]
        loss = np.sum((Xv @ Wv - F) ** 2, axis=1)
        k = max(1, int(sigma * n))
        s = np.zeros(n)
        s[np.argpartition(loss, k - 1)[:k]] = 1.0
        return s

    def update_w(self, Xv, s, F, Wv):
        g = 1.0 / (2.0 * np.sqrt(np.sum(Wv ** 2, axis=1) + self.eps))
        idx = s > 0
        Xs, Fs = Xv[idx], F[idx]
        k_v, d = Xs.shape
        if self.alpha > 0 and d > k_v:
            Dinv = 1.0 / (self.alpha * g)
            K = (Xs * Dinv) @ Xs.T
            K[np.diag_indices(k_v)] += 1.0
            return Dinv[:, None] * (Xs.T @ np.linalg.solve(K, Fs))
        A = Xs.T @ Xs
        A[np.diag_indices(d)] += self.alpha * g
        try:
            return np.linalg.solve(A, Xs.T @ Fs)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(A, Xs.T @ Fs, rcond=None)[0]

    def _lambda_max(self, A):
        n = A.shape[0]
        if self.fast and n > self.lanczos_min_n:
            try:
                val, vec = eigsh(A, k=1, which="LA", v0=self._eta_v0, tol=1e-10)
                self._eta_v0 = vec[:, 0]
                return float(val[0])
            except ArpackNoConvergence:
                pass
        return float(eigh(A, eigvals_only=True, subset_by_index=[n - 1, n - 1])[0])

    def update_f(self, X_list, W, s_list, H, M, F):
        n = F.shape[0]
        if sp.issparse(H):
            A = -2.0 * self.beta * M
            A[self._H_row, self._H_col] += self.lam * self._H_val
        else:
            A = self.lam * H - 2.0 * self.beta * M
        A[np.diag_indices(n)] += np.sum(s_list, axis=0)
        Bm = sum(s[:, None] * (Xv @ Wv) for s, Xv, Wv in zip(s_list, X_list, W))
        eta = self._lambda_max(A)
        eta += 1e-6 * max(1.0, abs(eta))
        return _polar(eta * F - A @ F + Bm)

    @staticmethod
    def _spectral_norm_upper(R, rng, n_iter=8):
        x = rng.standard_normal(R.shape[1])
        if np.iscomplexobj(R):
            x = x + 1j * rng.standard_normal(R.shape[1])
        x /= np.linalg.norm(x)
        est = 0.0
        for _ in range(n_iter):
            y = R.conj().T @ (R @ x)
            ny = np.linalg.norm(y)
            if ny == 0.0:
                return 0.0
            est = np.sqrt(ny)
            x = y / ny
        return 1.5 * est

    def _svt_slice(self, Zk, tau, key):
        n = Zk.shape[0]
        r_max = int(self.tsvt_rank_ratio * n)
        r_prev = self._tsvt_rank.get(key, 0)
        l = r_prev + max(self.tsvt_oversample, r_prev // 2)
        if self.fast:
            rng = self._tsvt_rng
            cplx = np.iscomplexobj(Zk)
            while l <= r_max:
                Om = rng.standard_normal((n, l))
                if cplx:
                    Om = Om + 1j * rng.standard_normal((n, l))
                Qb, _ = np.linalg.qr(Zk @ Om)
                for _ in range(self.tsvt_power_iter):
                    Qb, _ = np.linalg.qr(Zk.conj().T @ Qb)
                    Qb, _ = np.linalg.qr(Zk @ Qb)
                Bs = Qb.conj().T @ Zk
                Ub, sv, Vh = np.linalg.svd(Bs, full_matrices=False)
                if sv[-1] < tau and self._spectral_norm_upper(Zk - Qb @ Bs, rng) < tau:
                    sv = np.maximum(sv - tau, 0.0)
                    r = int(np.count_nonzero(sv))
                    self._tsvt_rank[key] = r
                    return Qb @ Ub[:, :r], sv[:r], Vh[:r]
                l *= 2
            self._tsvt_full += 1
        U, sv, Vh = np.linalg.svd(Zk, full_matrices=False)
        sv = np.maximum(sv - tau, 0.0)
        r = int(np.count_nonzero(sv))
        self._tsvt_rank[key] = r
        return U[:, :r], sv[:r], Vh[:r]

    def tsvt(self, Z, tau):
        V = Z.shape[2]
        Zf = np.fft.rfft(Z, axis=2)
        Jf = np.zeros_like(Zf)
        tnn = 0.0
        for k in range(Zf.shape[2]):
            real_slice = (k == 0) or (V % 2 == 0 and k == V // 2)
            Zk = Zf[:, :, k].real if real_slice else Zf[:, :, k]
            Zk = np.ascontiguousarray(Zk)
            U, sv, Vh = self._svt_slice(Zk, tau, k)
            if sv.size > 0:
                Jf[:, :, k] = (U * sv) @ Vh
            tnn += (1.0 if real_slice else 2.0) * float(sv.sum())
        return np.fft.irfft(Jf, n=V, axis=2), tnn / V

    def ds_projection(self, C):
        n = C.shape[0]
        M = 0.5 * (C + C.T)
        if self.fast:
            for _ in range(self.ds_max_iter):
                M_old = M.copy()
                r = M.sum(axis=1)
                M += (1.0 / n + r.sum() / n ** 2 - r / n)[:, None]
                M -= (r / n)[None, :]
                np.maximum(M, 0.0, out=M)
                M_old -= M
                if np.linalg.norm(M_old) < self.ds_tol:
                    break
            return 0.5 * (M + M.T)
        for _ in range(self.ds_max_iter):
            M_old = M
            r = M.sum(axis=1)
            M = M + ((1.0 - r) / n + r.sum() / n ** 2)[:, None] - M.sum(axis=0)[None, :] / n
            M = np.maximum(0.5 * (M + M.T), 0.0)
            if np.linalg.norm(M - M_old) < self.ds_tol:
                break
        return 0.5 * (M + M.T)

    def objective(self, X_list, s_list, W, F, H, M, P, omega, tnn):
        obj = 0.0
        for v, (Xv, Wv) in enumerate(zip(X_list, W)):
            obj += np.sum(s_list[v][:, None] * (Xv @ Wv - F) ** 2)
            obj += self.alpha * np.sum(np.linalg.norm(Wv, axis=1))
            obj += omega[v] * np.sum((M - P[:, :, v]) ** 2)
        obj += self.beta * np.sum((M - F @ F.T) ** 2)
        obj += self.lam * np.sum(F * (H @ F))
        obj += self.gamma * tnn
        obj += np.sum(omega * np.log(np.maximum(omega, 1e-300)))
        return float(obj)

    def fit(self, X_list):
        clock = time.perf_counter
        t_fit = clock()
        X_list = [np.asarray(x, dtype=np.float64) for x in X_list]
        V = len(X_list)
        n = X_list[0].shape[0]
        c = self.n_clusters
        if not 1 <= c <= n:
            raise ValueError("n_clusters must be in [1, n].")
        rng = np.random.default_rng(self.random_state)
        seed = 0 if self.random_state is None else int(self.random_state)
        self._tsvt_rng = np.random.default_rng(seed + 7919)
        self._tsvt_rank = {}
        self._tsvt_full = 0
        self._eta_v0 = None

        t0 = clock()
        M_hat = self.co_association(X_list, rng)
        t_coassoc = clock() - t0
        t0 = clock()
        H = sum(self.hessian(Xv) for Xv in X_list)
        H = 0.5 * (H + H.T)
        if sp.issparse(H):
            H = sp.csr_matrix(H)
            H.sum_duplicates()
            Hc = H.tocoo()
            self._H_row, self._H_col, self._H_val = Hc.row, Hc.col, Hc.data
        t_hessian = clock() - t0

        t0 = clock()
        F = _polar(rng.standard_normal((n, c)))
        W = [rng.standard_normal((Xv.shape[1], c)) for Xv in X_list]
        omega = np.full(V, 1.0 / V)
        P = np.stack(M_hat, axis=2)
        M = self.ds_projection(P.mean(axis=2))
        J = P.copy()
        Q = np.zeros_like(P)
        p = self.p0
        t_init = clock() - t0

        tm = dict.fromkeys(_STAGES, 0.0)
        self.history_ = []
        prev_obj = None
        t_loop = clock()
        for t in range(self.max_iter):
            t_iter = clock()
            sigma = self.sigma0 + t / max(self.max_iter - 1, 1) * (self.sigma_max - self.sigma0)

            t0 = clock()
            s_list = [self.update_s(X_list[v], W[v], F, sigma) for v in range(V)]
            t1 = clock(); tm["S"] += t1 - t0
            W = [self.update_w(X_list[v], s_list[v], F, W[v]) for v in range(V)]
            t0 = clock(); tm["W"] += t0 - t1
            F = self.update_f(X_list, W, s_list, H, M, F)
            t1 = clock(); tm["F"] += t1 - t0

            for v in range(V):
                P[:, :, v] = (2.0 * omega[v] * M + p * J[:, :, v] - Q[:, :, v]) / (2.0 * omega[v] + p)
            t0 = clock(); tm["Mv"] += t0 - t1

            self._tsvt_full = 0
            J, tnn = self.tsvt(P + Q / p, self.gamma / p)
            ranks = [self._tsvt_rank[k] for k in sorted(self._tsvt_rank)]
            full_svd = self._tsvt_full

            residual = float(np.max(np.abs(P - J)))
            Q += p * (P - J)
            p = min(self.kappa * p, self.p_max)
            t1 = clock(); tm["J"] += t1 - t0

            C = (np.tensordot(P, omega, axes=([2], [0])) + self.beta * F @ F.T) \
                / (omega.sum() + self.beta)
            M = self.ds_projection(C)
            t0 = clock(); tm["M"] += t0 - t1

            delta = np.array([np.sum((M - P[:, :, v]) ** 2) for v in range(V)])
            omega = np.exp(-(delta - delta.min()))
            omega /= omega.sum()
            t1 = clock(); tm["omega"] += t1 - t0

            obj = self.objective(X_list, s_list, W, F, H, M, P, omega, tnn)
            tm["objective"] += clock() - t1
            it_time = clock() - t_iter
            self.history_.append(dict(iter=t + 1, objective=obj, residual=residual,
                                      sigma=sigma, time=it_time, tsvt_ranks=ranks,
                                      tsvt_full_svd=full_svd))
            if self.verbose:
                print(f"iter {t + 1:3d}  obj = {obj:.6e}  ||M-J||_inf = {residual:.2e}  "
                      f"time = {it_time:.2f} s  t-SVT ranks = {ranks} (full SVD: {full_svd})")
            if (prev_obj is not None and residual < self.tol
                    and abs(prev_obj - obj) <= self.tol * max(1.0, abs(prev_obj))):
                break
            prev_obj = obj
        t_loop = clock() - t_loop

        self.W_, self.F_, self.M_, self.omega_ = W, F, M, omega
        n_iter = len(self.history_)
        self.time_ = dict(co_association=t_coassoc, hessian=t_hessian, init=t_init,
                          iterations=t_loop, n_iter=n_iter,
                          per_iter=t_loop / max(n_iter, 1),
                          subproblems=tm, total=clock() - t_fit)
        if self.print_time:
            self.print_timing()
        return self

    def print_timing(self):
        T = self.time_
        names = dict(S="S^(v)", W="W^(v)", F="F", Mv="M^(v)", J="J,Q (t-SVT)",
                     M="M (DS proj.)", omega="omega", objective="objective")
        loop = max(T["iterations"], 1e-12)
        print(f"[time] MIRSL fit ({'fast' if self.fast else 'original'}): total {T['total']:.2f} s")
        print(f"[time]   co-association {T['co_association']:.2f} s | Hessian {T['hessian']:.2f} s"
              f" | init {T['init']:.2f} s")
        print(f"[time]   iterations {T['iterations']:.2f} s "
              f"({T['n_iter']} iters, {T['per_iter']:.3f} s/iter)")
        print("[time]   " + " | ".join(
            f"{names[k]} {v:.2f} s ({100 * v / loop:.0f}%)" for k, v in T["subproblems"].items()))
