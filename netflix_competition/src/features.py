"""
features.py
===========
Missing-value imputation strategies + feature construction.

Missing data -- the strategies implemented
------------------------------------------
Movies 15-99 are missing for ~18% of (user, movie) pairs. We compare:

1. ``mean``        Fill with the movie's (column) mean.
                   Simple, but it ignores that some users rate high and some low.
2. ``user_mean``   Fill with the user's own mean rating (row mean).
3. ``baseline``    Fill with  mu + b_user + b_movie  (a two-way additive model,
                   fitted with shrinkage). This captures both "generous users"
                   and "popular movies".
4. ``softimpute``  Low-rank matrix completion (Mazumder, Hastie & Tibshirani 2010):
                   after removing the baseline, repeatedly fill the missing cells
                   with a rank-k SVD reconstruction until convergence. This
                   exploits *taste* similarity ("users who like rom-coms...").

In all cases we ALSO keep binary missing indicators (EDA: missingness itself
predicts the target), so the model can learn "did not rate Sister Act => lower".

Leakage note
------------
Imputation only uses the movie ratings X (never the target y), so it is fitted
on train+test X together (transductive / unsupervised). That is legitimate: it
uses only the data provided by the course, and it does not leak y into the CV.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

N_FULL = 14


# ---------------------------------------------------------------------------
# Imputation
# ---------------------------------------------------------------------------
def _baseline_fit(R: np.ndarray, reg_u: float = 5.0, reg_i: float = 5.0, n_iter: int = 10):
    """Fit R_ui ~ mu + b_u + b_i on observed cells, with ridge-style shrinkage."""
    obs = ~np.isnan(R)
    mu = np.nanmean(R)
    bu = np.zeros(R.shape[0])
    bi = np.zeros(R.shape[1])
    Rz = np.where(obs, R, 0.0)
    for _ in range(n_iter):
        resid = np.where(obs, Rz - mu - bu[:, None], 0.0)
        bi = resid.sum(0) / (obs.sum(0) + reg_i)
        resid = np.where(obs, Rz - mu - bi[None, :], 0.0)
        bu = resid.sum(1) / (obs.sum(1) + reg_u)
    return mu, bu, bi


def soft_impute(R: np.ndarray, rank: int = 10, shrink: float = 0.0,
                n_iter: int = 100, tol: float = 1e-5) -> np.ndarray:
    """
    Iterative SVD imputation on baseline residuals.
    rank   -- number of singular vectors kept
    shrink -- soft-threshold applied to singular values (0 = hard rank-k SVD)
    Returns the completed matrix (observed cells unchanged).
    """
    obs = ~np.isnan(R)
    mu, bu, bi = _baseline_fit(R)
    base = mu + bu[:, None] + bi[None, :]
    E = np.where(obs, R - base, 0.0)      # residuals, missing initialised at 0
    Z = E.copy()
    for _ in range(n_iter):
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        s = np.maximum(s[:rank] - shrink, 0.0)
        L = (U[:, :rank] * s) @ Vt[:rank]
        Z_new = np.where(obs, E, L)
        delta = np.sum((Z_new - Z) ** 2) / max(np.sum(Z ** 2), 1e-12)
        Z = Z_new
        if delta < tol:
            break
    return np.where(obs, R, np.clip(base + Z, 1, 5))


def impute(R: np.ndarray, method: str = "mean", **kw) -> np.ndarray:
    """Return a copy of R (NaN = missing) with missing cells filled."""
    R = np.asarray(R, dtype=float)
    obs = ~np.isnan(R)
    if method == "mean":
        fill = np.broadcast_to(np.nanmean(R, axis=0)[None, :], R.shape)
    elif method == "user_mean":
        fill = np.broadcast_to(np.nanmean(R, axis=1)[:, None], R.shape)
    elif method == "baseline":
        mu, bu, bi = _baseline_fit(R)
        fill = np.clip(mu + bu[:, None] + bi[None, :], 1, 5)
    elif method == "softimpute":
        return soft_impute(R, **kw)
    else:
        raise ValueError(method)
    return np.where(obs, R, fill)


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------
def build_features(X: pd.DataFrame, D: pd.DataFrame, y_date: pd.Series,
                   R_imputed: np.ndarray | None,
                   indicators: bool = True, user_stats: bool = True,
                   date_feats: bool = True) -> pd.DataFrame:
    """
    Build the design matrix for one set of users (train+test stacked is fine).

    X, D       raw ratings / dates (NaN = missing)
    y_date     date of the Miss Congeniality rating
    R_imputed  imputed ratings matrix (same shape as X), or None to keep NaNs
               (XGBoost handles NaN natively).
    """
    titles = list(X.columns)
    feats = {}

    R = X.values if R_imputed is None else R_imputed
    for j, t in enumerate(titles):
        feats[f"r_{j:02d}"] = R[:, j]

    if indicators:
        for j in range(N_FULL, len(titles)):
            feats[f"miss_{j:02d}"] = X.iloc[:, j].isna().astype(float).values

    if user_stats:
        feats["u_mean"] = X.mean(axis=1).values
        feats["u_mean14"] = X.iloc[:, :N_FULL].mean(axis=1).values
        feats["u_std"] = X.std(axis=1).values
        feats["u_n_rated"] = X.notna().sum(axis=1).values

    if date_feats:
        yd = y_date.values
        Dv = D.values
        feats["y_date"] = yd
        feats["days_since_first"] = yd - np.nanmin(Dv, axis=1)
        feats["days_until_last"] = np.nanmax(Dv, axis=1) - yd
        same_day = (Dv == yd[:, None])
        feats["n_same_day"] = same_day.sum(axis=1)
        # mean (user-centred) rating of the movies rated on the same day as the target
        Xc = X.values - np.nanmean(X.values, axis=1, keepdims=True)
        with np.errstate(invalid="ignore"):
            feats["same_day_mean_c"] = np.where(
                same_day.sum(1) > 0,
                np.nansum(np.where(same_day, Xc, 0), axis=1) / np.maximum(same_day.sum(1), 1),
                0.0)

    return pd.DataFrame(feats)
