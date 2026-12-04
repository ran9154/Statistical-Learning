"""
relational_features.py
======================
Transductive unsupervised representations + relational / observation-to-observation
feature engineering for the Netflix class competition.

Key design choices
------------------
1. Exact same 10-fold split as Tamir's benchmark:
   KFold(n_splits=10, shuffle=True, random_state=42)
   so every OOF RMSE is directly comparable to:
     - SessionKernel standalone : 0.746294
     - Ensemble 1 (test 0.74068): 0.744871
     - Ensemble 2 (test 0.74074): 0.744392

2. Transductive unsupervised learning (NO target leakage):
   Movie SVD factors, movie-movie covariance (99x99), movie date distributions,
   and movie clusters are fitted on ALL 12,931 users' auxiliary ratings & dates
   (X_train + X_test, D_train + D_test). Target ratings y_train are NEVER used here.

3. Relational / observation-to-observation features:
   - Exact per-user Conditional Gaussian inference: E[y | observed movies of user u]
     and Var(y | observed movies), both standard and time-weighted (higher precision
     for movies rated on or near the target date).
   - Multi-scale temporal session features (same-day, 7-day, 30-day, 180-day).
   - Within-occasion peer comparisons (movie vs other movies rated on the exact same day).
   - Personal ordinal rating scale (user-specific star cutpoints & normal scores).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.model_selection import KFold


def get_shared_folds(n: int = 10000, n_splits: int = 10, seed: int = 42):
    """Exact same 10-fold CV split as Tamir's repo (seed=42)."""
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.arange(n)))


# ---------------------------------------------------------------------------
# 1. Transductive Movie Factors (fitted on all 12,931 users, no y)
# ---------------------------------------------------------------------------
class TransductiveMovieFactors:
    """Iterative low-rank movie basis learned on all 12,931 users' X."""

    def __init__(self, rank: int = 12, n_iter: int = 16, shrink: float = 0.85, ridge: float = 0.14):
        self.rank = rank
        self.n_iter = n_iter
        self.shrink = shrink
        self.ridge = ridge

    def fit(self, R_all: np.ndarray) -> "TransductiveMovieFactors":
        self.means = np.nanmean(R_all, axis=0)
        centered = R_all - self.means
        missing = np.isnan(centered)
        completed = np.nan_to_num(centered)
        for _ in range(self.n_iter):
            _, vecs = np.linalg.eigh(completed.T @ completed)
            self.basis = vecs[:, -self.rank :]
            recon = (completed @ self.basis) @ self.basis.T
            completed[missing] = self.shrink * recon[missing]
        # Precompute movie-movie outer products for fast per-user ridge fold-in
        self._products = np.einsum("ji,jk->jik", self.basis, self.basis).reshape(len(self.means), -1)
        return self

    def transform(self, R: np.ndarray):
        obs = np.isfinite(R)
        centered = np.nan_to_num(R - self.means)
        gram = (obs.astype(np.float64) @ self._products).reshape(-1, self.rank, self.rank)
        gram += self.ridge * np.eye(self.rank)
        scores = np.linalg.solve(gram, (centered @ self.basis)[:, :, None])[:, :, 0]
        expected = self.means + scores @ self.basis.T
        filled = np.where(obs, R, expected)
        return filled, scores, expected


# ---------------------------------------------------------------------------
# 2. Exact Per-User Conditional Gaussian Inference (Item-Item Relational Model)
# ---------------------------------------------------------------------------
class ConditionalGaussianModel:
    """
    Exact per-user conditional Gaussian expectation E[y | r_{u, O_u}] and
    conditional variance Var(y | r_{u, O_u}), plus a time-weighted variant
    that gives higher precision (lower noise variance) to movies rated on or
    near the target date.

    - The 99x99 movie covariance Sigma_XX is estimated transductively on all
      12,931 users (pairwise complete observations + PSD shrinkage).
    - The 99x1 target covariance Sigma_Xy is estimated ONLY on the training fold!
    """

    def __init__(self, R_all: np.ndarray, shrinkage: float = 0.06):
        obs = np.isfinite(R_all)
        self.mu_x = np.nanmean(R_all, axis=0)
        C = np.where(obs, R_all - self.mu_x, 0.0)
        counts = obs.astype(np.float64).T @ obs.astype(np.float64)
        cov = (C.T @ C) / np.maximum(counts - 1.0, 1.0)
        # Ensure PSD and apply light shrinkage toward diagonal
        vals, vecs = np.linalg.eigh(cov)
        vals = np.maximum(vals, 1e-4)
        cov = (vecs * vals) @ vecs.T
        diag = np.diag(np.diag(cov))
        self.sigma_xx = (1.0 - shrinkage) * cov + shrinkage * diag

        # Also estimate residual covariance after removing per-user mean!
        u_mean = np.nanmean(R_all, axis=1, keepdims=True)
        Ru = R_all - u_mean
        self.mu_xu = np.nanmean(Ru, axis=0)
        Cu = np.where(obs, Ru - self.mu_xu, 0.0)
        cov_u = (Cu.T @ Cu) / np.maximum(counts - 1.0, 1.0)
        vals_u, vecs_u = np.linalg.eigh(cov_u)
        vals_u = np.maximum(vals_u, 1e-4)
        cov_u = (vecs_u * vals_u) @ vecs_u.T
        self.sigma_xx_u = (1.0 - shrinkage) * cov_u + shrinkage * np.diag(np.diag(cov_u))

    def fit_fold(self, R_tr: np.ndarray, lags_tr: np.ndarray, y_tr: np.ndarray):
        """Estimate target covariance Sigma_Xy strictly on training fold."""
        obs = np.isfinite(R_tr)
        self.mu_y = float(np.mean(y_tr))
        self.var_y = float(np.var(y_tr))
        yc = y_tr - self.mu_y
        C = np.where(obs, R_tr - self.mu_x, 0.0)
        cnt = np.maximum(obs.sum(axis=0) - 1.0, 1.0)
        self.sigma_xy = (C.T @ yc) / cnt

        # Same-day target covariance (blended with global via empirical Bayes)
        same = obs & (lags_tr == 0)
        cnt_s = same.sum(axis=0)
        C_s = np.where(same, R_tr - self.mu_x, 0.0)
        cov_s = (C_s.T @ yc) / np.maximum(cnt_s - 1.0, 1.0)
        # Shrink same-day covariance toward global covariance
        w_s = cnt_s / (cnt_s + 250.0)
        self.sigma_xy_same = w_s * cov_s + (1.0 - w_s) * self.sigma_xy

        # User-centered target covariance: predict (y - u_mean) from (R - u_mean)
        u_mean = np.nanmean(R_tr, axis=1)
        yu = y_tr - u_mean
        self.mu_yu = float(np.mean(yu))
        yuc = yu - self.mu_yu
        Cu = np.where(obs, (R_tr - u_mean[:, None]) - self.mu_xu, 0.0)
        self.sigma_xy_u = (Cu.T @ yuc) / cnt
        return self

    def predict_features(self, R: np.ndarray, lags: np.ndarray,
                         reg_std: float = 0.08, reg_time_base: float = 0.18,
                         time_boost: float = 0.14, tau: float = 30.0) -> np.ndarray:
        """
        Compute 6 exact per-user relational features:
          0: cond_pred_raw      E[y | observed movies]
          1: cond_std_raw       sqrt(Var(y | observed movies))
          2: cond_pred_time     time-precision-weighted E[y | observed movies, lags]
          3: cond_pred_same_cov using same-day boosted Sigma_Xy for same-day movies
          4: cond_pred_ucenter  u_mean + E[y - u_mean | R - u_mean]
          5: cond_time_shift    cond_pred_time - cond_pred_raw (session mood shift!)
        """
        n = len(R)
        out = np.zeros((n, 6), dtype=np.float64)
        obs = np.isfinite(R)
        C = np.where(obs, R - self.mu_x, 0.0)
        u_mean = np.nanmean(R, axis=1)
        Cu = np.where(obs, (R - u_mean[:, None]) - self.mu_xu, 0.0)

        for i in range(n):
            idx = np.flatnonzero(obs[i])
            m = len(idx)
            S_oo = self.sigma_xx[np.ix_(idx, idx)]
            s_oy = self.sigma_xy[idx]
            x_o = C[i, idx]

            # 1. Standard conditional Gaussian
            A = S_oo + reg_std * np.eye(m)
            w = np.linalg.solve(A, s_oy)
            pred_raw = self.mu_y + float(w @ x_o)
            cond_var = max(self.var_y - float(w @ s_oy), 1e-4)

            # 2. Time-weighted precision conditional Gaussian:
            #    Movies rated closer to y_date get LOWER observation noise variance!
            abs_lag = np.abs(lags[i, idx])
            prox = np.exp(-abs_lag / tau)
            noise_diag = reg_time_base - time_boost * prox  # range [0.04, 0.18]
            A_t = S_oo + np.diag(noise_diag)
            # Also blend s_oy toward same-day covariance when prox is high
            s_oy_t = (1.0 - 0.5 * prox) * s_oy + (0.5 * prox) * self.sigma_xy_same[idx]
            w_t = np.linalg.solve(A_t, s_oy_t)
            pred_time = self.mu_y + float(w_t @ x_o)

            # 3. Pure same-day covariance weighted
            w_s = np.linalg.solve(A, s_oy_t)
            pred_same = self.mu_y + float(w_s @ x_o)

            # 4. User-centered conditional Gaussian
            Su_oo = self.sigma_xx_u[np.ix_(idx, idx)] + reg_std * np.eye(m)
            wu = np.linalg.solve(Su_oo, self.sigma_xy_u[idx])
            pred_u = u_mean[i] + self.mu_yu + float(wu @ Cu[i, idx])

            out[i, 0] = pred_raw
            out[i, 1] = np.sqrt(cond_var)
            out[i, 2] = pred_time
            out[i, 3] = pred_same
            out[i, 4] = pred_u
            out[i, 5] = pred_time - pred_raw

        return out


# ---------------------------------------------------------------------------
# 3. Personal Ordinal Scale & Occasion Features (Transductive-friendly)
# ---------------------------------------------------------------------------
def personal_rating_scale(R: np.ndarray, lags: np.ndarray):
    """Estimate each user's 4 ordinal cutpoints & conditional normal means."""
    weights = 1.0 + np.where(np.isfinite(lags), np.exp(-np.abs(lags) / 45.0), 0.0)
    counts = np.column_stack([(weights * (R == v)).sum(axis=1) for v in range(1, 6)])
    probs = (counts + 1.5) / (counts.sum(axis=1, keepdims=True) + 7.5)
    thresholds = ndtri(np.cumsum(probs, axis=1)[:, :-1])
    density = np.exp(-0.5 * thresholds**2) / np.sqrt(2.0 * np.pi)
    edges = np.pad(density, ((0, 0), (1, 1)))
    centers = (edges[:, :-1] - edges[:, 1:]) / probs
    return thresholds, centers


def compute_occasion_blocks(R: np.ndarray, lags: np.ndarray,
                            expected: np.ndarray, relevance: np.ndarray):
    """Within-occasion peer comparisons & nearest earlier/later occasion stats."""
    visible = np.isfinite(R)
    innov = np.where(visible, R - expected, 0.0)
    ordinary = np.nanmean(R, axis=1)
    matrices = [np.zeros_like(R) for _ in range(5)]
    summaries = []
    for row, seen in enumerate(visible):
        r, gap = R[row, seen], lags[row, seen]
        delta = innov[row, seen]
        days, group, size = np.unique(gap, return_inverse=True, return_counts=True)
        total = np.bincount(group, weights=r)
        surprises = np.bincount(group, weights=delta)
        related = np.bincount(group, weights=relevance[seen])
        counts = np.vstack([np.bincount(group, weights=(r == v)) for v in range(1, 6)]).T
        peers = size[group] - 1
        level = (total[group] - r + 4.0 * ordinary[row]) / (peers + 4.0)
        other_delta = (surprises[group] - delta) / (peers + 4.0)
        rank = ((counts.cumsum(1) - 0.5 * counts)[group, r.astype(int) - 1] - 0.5) / np.maximum(peers, 1)
        matrices[0][row, seen] = r - level
        matrices[1][row, seen] = delta - other_delta
        matrices[2][row, seen] = other_delta
        matrices[3][row, seen] = (rank - 0.5) * peers / (peers + 4.0)
        matrices[4][row, seen] = (related[group] - relevance[seen] - peers) / (peers + 4.0)

        fields = [np.log1p(len(days)), np.log1p(size.max()), float(np.mean(size == 1))]
        for eligible in (days == 0, days < 0, days > 0):
            positions = np.flatnonzero(eligible)
            if not len(positions):
                fields.extend([0.0] * 11)
                continue
            g = positions[np.argmin(np.abs(days[positions]))]
            fields.extend([
                1.0,
                np.log1p(abs(days[g])),
                np.log1p(size[g]),
                (total[g] - ordinary[row] * size[g]) / (size[g] + 4.0),
                surprises[g] / (size[g] + 4.0),
                (related[g] - size[g]) / (size[g] + 4.0),
            ])
            fields.extend(counts[g] / (size[g] + 4.0))
        summaries.append(fields)
    return [*matrices, np.asarray(summaries, dtype=np.float64)]


# ---------------------------------------------------------------------------
# 4. Precomputed Transductive Cache (computed ONCE for all 12,931 users)
# ---------------------------------------------------------------------------
class TransductiveCache:
    """
    Holds all unsupervised representations fitted on ALL 12,931 users (train+test)
    so every fold and every model family (Kernels, GBDTs, MLP) can reuse them
    without recomputing. Zero target leakage.
    """

    def __init__(self, R_all: np.ndarray, D_all: np.ndarray, yd_all: np.ndarray):
        self.R_all = R_all
        self.D_all = D_all
        self.yd_all = yd_all
        self.lags_all = D_all - yd_all[:, None]
        self.obs_all = np.isfinite(R_all)

        # Multi-rank transductive SVD factors
        self.factors12 = TransductiveMovieFactors(rank=12).fit(R_all)
        self.factors20 = TransductiveMovieFactors(rank=20).fit(R_all)
        self.filled12, self.scores12, self.expected12 = self.factors12.transform(R_all)
        self.filled20, self.scores20, self.expected20 = self.factors20.transform(R_all)
        self.surprises12 = np.where(self.obs_all, R_all - self.expected12, 0.0)
        self.surprises20 = np.where(self.obs_all, R_all - self.expected20, 0.0)

        # Transductive 99x99 movie covariance for exact per-user Conditional Gaussian
        self.cond_gauss = ConditionalGaussianModel(R_all, shrinkage=0.06)

        # Transductive movie date percentiles (using all 12,931 users' dates)
        self.date_pct = np.zeros_like(R_all)
        for j in range(R_all.shape[1]):
            valid = self.obs_all[:, j]
            hist = np.sort(D_all[valid, j])
            self.date_pct[valid, j] = np.searchsorted(hist, D_all[valid, j]) / max(len(hist), 1) - 0.5

        # Within-user chronology & batch size
        self.chronology = np.zeros_like(R_all)
        self.batch = np.zeros_like(R_all)
        for i, valid in enumerate(self.obs_all):
            _, inv, cnts = np.unique(self.lags_all[i, valid], return_inverse=True, return_counts=True)
            midrank = (np.cumsum(cnts) - 0.5 * cnts) / cnts.sum() - 0.5
            self.chronology[i, valid] = midrank[inv]
            self.batch[i, valid] = np.log1p(cnts[inv])

        # Personal ordinal rating scale
        self.cuts, self.centers = personal_rating_scale(R_all, self.lags_all)
        levels = np.nan_to_num(R_all, nan=1.0).astype(int) - 1
        self.relative = np.take_along_axis(self.centers, levels, axis=1) * self.obs_all

        # Multi-scale temporal weights (NEW: 1d / 7d / 30d / 180d)
        abs_lag = np.where(self.obs_all, np.abs(self.lags_all), np.inf)
        self.same = (self.lags_all == 0) & self.obs_all
        self.near_7 = np.where(self.obs_all, np.exp(-abs_lag / 7.0), 0.0)
        self.near_30 = np.where(self.obs_all, np.exp(-abs_lag / 30.0), 0.0)
        self.near_180 = np.where(self.obs_all, np.exp(-abs_lag / 180.0), 0.0)
        self.before = self.obs_all & (self.lags_all < 0)
        self.after = self.obs_all & (self.lags_all > 0)

        # Rich user-level multi-scale temporal summary block (unsupervised)
        u_mean = np.nanmean(R_all, axis=1)
        u_std = np.nanstd(R_all, axis=1)
        u_obs = self.obs_all.mean(axis=1)
        u_mean14 = np.nanmean(R_all[:, :14], axis=1)
        u_min_lag = np.nanmin(self.lags_all, axis=1)
        u_max_lag = np.nanmax(self.lags_all, axis=1)
        summary = [yd_all, u_mean, u_mean14, u_std, u_obs, u_min_lag, u_max_lag]
        for w in (self.same, self.near_7, self.near_30, self.near_180, self.before, self.after):
            n_w = w.sum(axis=1)
            summary.extend([
                np.log1p(n_w),
                (w * self.surprises12).sum(axis=1) / (n_w + 3.0),
                (w * (self.filled12 - u_mean[:, None])).sum(axis=1) / (n_w + 3.0),
            ])
            summary.extend((w * (R_all == v)).sum(axis=1) / (n_w + 3.0) for v in range(1, 6))
        self.summary_block = np.column_stack([*summary, self.cuts])


def compute_fold_relevance(R_tr: np.ndarray, y_tr: np.ndarray, movie_means: np.ndarray):
    """Target affinity per movie, strictly on training fold."""
    personal = np.nanmean(R_tr - movie_means, axis=1)
    dev = R_tr - movie_means - personal[:, None]
    y_c = y_tr - y_tr.mean() - personal
    valid = np.isfinite(dev)
    prod = np.nansum(dev * y_c[:, None], axis=0)
    norm = np.sqrt(np.nansum(dev**2, axis=0) * ((y_c**2) @ valid))
    signed_aff = prod / np.maximum(norm, 1.0)
    abs_aff = np.abs(signed_aff)
    relevance = np.clip(abs_aff / max(abs_aff.mean(), 0.01), 0.35, 3.0)
    return relevance, signed_aff
