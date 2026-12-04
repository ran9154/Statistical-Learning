"""
03b_transductive_session_mf.py
==============================
Transductive Persistent + User-Day Matrix Factorization (ALS).

Because the alternating least squares factorization only uses auxiliary movie
ratings and rating dates (NEVER y), we fit it ONCE on all 12,931 users
(train + test, +29% more rating data, zero target leakage) and extract:
  - Persistent user taste profile u_i (rank=14)
  - User-day session profile s_{i,d} (rank=5) aggregated at same-day, 7d, 45d, 240d
  - Local proxy movie adjustments (local_0 @ local_loadings^T)

Then across the shared 10 folds (seed=42), we fit:
  1. session_mf_ridge  : Regularized Ridge on the full MF feature block
  2. session_mf_cat    : Multi-seed CatBoost predicting residuals of session_mf_ridge
  3. session_mf_lgb    : Multi-seed LightGBM predicting residuals of session_mf_ridge
  4. session_mf_kernel : Exact RBF+Matérn Kernel Ridge on the MF + session factors!

Saves all OOF and test predictions to netflix_competition/models/stage_s42/.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
from catboost import CatBoostRegressor
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import (  # noqa: E402
    TransductiveMovieFactors,
    get_shared_folds,
    personal_rating_scale,
)

STAGE_DIR = ROOT / "models" / "stage_s42"
STAGE_DIR.mkdir(parents=True, exist_ok=True)


def log(msg=""):
    print(msg, flush=True)


def _observations(R: np.ndarray, lags: np.ndarray):
    user, item = np.where(np.isfinite(R))
    keys = np.stack((user, lags[user, item]), axis=1)
    sessions, session = np.unique(keys, axis=0, return_inverse=True)
    mask = csr_matrix((np.ones(len(user)), (session, item)), shape=(len(sessions), R.shape[1]))
    return user, item, session, sessions, mask


def _normal_matrices(mask, loadings, penalty):
    rank = loadings.shape[1]
    products = np.einsum("ij,ik->ijk", loadings, loadings)
    gram = np.asarray(mask @ products.reshape(loadings.shape[0], -1)).reshape(-1, rank, rank)
    return gram + penalty * np.eye(rank)


def _factor_scores(R, lags, mean, stable_load, session_load, user, item, sess, keys, mask):
    valid = np.isfinite(R)
    gram_u = _normal_matrices(valid.astype(np.float64), stable_load, 1.8)
    gram_s = _normal_matrices(mask, session_load, 4.5)
    values = R[user, item] - mean[item]
    u = np.zeros((len(R), stable_load.shape[1]))
    s = np.zeros((len(keys), session_load.shape[1]))
    work = np.zeros_like(R)
    for _ in range(4):
        work[user, item] = values - np.einsum("ij,ij->i", s[sess], session_load[item])
        u = np.linalg.solve(gram_u, (work @ stable_load)[:, :, None])[:, :, 0]
        rem = values - np.einsum("ij,ij->i", u[user], stable_load[item])
        rhs = np.column_stack([
            np.bincount(sess, weights=rem * col[item], minlength=len(keys))
            for col in session_load.T
        ])
        s = np.linalg.solve(gram_s, rhs[:, :, None])[:, :, 0]
    return u, s


def fit_transductive_session_mf(R_all: np.ndarray, lags_all: np.ndarray, yd_all: np.ndarray,
                                rank: int = 14, session_rank: int = 5, n_iter: int = 12):
    mean = np.nanmean(R_all, axis=0)
    dirs = TransductiveMovieFactors(rank=rank).fit(R_all).basis
    stable = dirs * np.sqrt(float(rank))
    local = np.column_stack([np.full(R_all.shape[1], 0.45), dirs[:, -(session_rank - 1):] * 2.0])
    user, item, sess, keys, mask = _observations(R_all, lags_all)

    for _ in range(n_iter):
        u, s = _factor_scores(R_all, lags_all, mean, stable, local, user, item, sess, keys, mask)
        for i in range(R_all.shape[1]):
            pos = (item == i)
            design = np.column_stack((u[user[pos]], s[sess[pos]]))
            gram = design.T @ design
            gram.flat[:: len(gram) + 1] += 28.0
            coefs = np.linalg.solve(gram, design.T @ (R_all[user[pos], i] - mean[i]))
            stable[i] = coefs[:rank]
            local[i] = coefs[rank:]

    u, s = _factor_scores(R_all, lags_all, mean, stable, local, user, item, sess, keys, mask)
    valid = np.isfinite(R_all)
    session_user = keys[:, 0].astype(int)
    day_count = np.asarray(mask.sum(axis=1)).ravel()
    local_blocks = []
    for k_w in (
        (keys[:, 1] == 0).astype(float),
        np.exp(-np.abs(keys[:, 1]) / 10.0),
        np.exp(-np.abs(keys[:, 1]) / 45.0),
        np.exp(-np.abs(keys[:, 1]) / 240.0),
    ):
        w = k_w * day_count
        tot = np.bincount(session_user, weights=w, minlength=len(R_all))
        prof = np.column_stack([
            np.bincount(session_user, weights=w * col, minlength=len(R_all))
            for col in s.T
        ]) / (tot[:, None] + 2.0)
        local_blocks.extend([prof, np.log1p(tot)[:, None]])

    stable_pred = mean + u @ stable.T
    imputed = np.where(valid, R_all, stable_pred)
    delta = np.where(valid, R_all - stable_pred, 0.0)
    close10 = np.where(valid, np.exp(-np.abs(lags_all) / 10.0), 0.0)
    close45 = np.where(valid, np.exp(-np.abs(lags_all) / 45.0), 0.0)
    cuts, _ = personal_rating_scale(R_all, lags_all)
    proxy_same = local_blocks[0] @ local.T
    proxy_45 = local_blocks[4] @ local.T

    basic = np.column_stack([
        u, *local_blocks, cuts, imputed, valid.astype(float),
        delta * close10, delta * close45, close45, (lags_all == 0).astype(float),
        proxy_same, proxy_45,
    ])
    aux = np.column_stack([u, *local_blocks, cuts, imputed, valid.astype(float), yd_all])
    return np.nan_to_num(basic, nan=0.0).astype(np.float32), np.nan_to_num(aux, nan=0.0).astype(np.float32)


def main():
    t0 = time.time()
    d = load_data()
    n_tr, n_te = len(d.y_train), len(d.X_test)
    y = d.y_train.values
    folds = get_shared_folds(n_tr, n_splits=10, seed=42)

    R_all = np.vstack([d.X_train.values, d.X_test.values])
    D_all = np.vstack([d.D_train.values, d.D_test.values])
    yd_all = np.concatenate([d.y_date_train.values, d.y_date_test.values])
    lags_all = D_all - yd_all[:, None]

    log("Fitting Transductive Persistent + User-Day MF on all 12,931 users...")
    basic_all, aux_all = fit_transductive_session_mf(R_all, lags_all, yd_all)
    log(f"Transductive SessionMF built in {time.time() - t0:.1f}s | basic={basic_all.shape}, aux={aux_all.shape}")

    oof = {k: np.zeros(n_tr) for k in ("smf_ridge", "smf_cat", "smf_lgb")}
    test_f = {k: np.zeros((10, n_te)) for k in oof}
    basic_te, aux_te = basic_all[n_tr:], aux_all[n_tr:]

    for f_idx, (tr, va) in enumerate(folds):
        tf = time.time()
        # Honest inner 4-fold ridge predictions for residual boosting
        base_tr = np.zeros(len(tr))
        for itr, iva in KFold(4, shuffle=True, random_state=42 + f_idx).split(tr):
            sc = StandardScaler()
            Xb_tr = sc.fit_transform(basic_all[tr[itr]])
            Xb_va = sc.transform(basic_all[tr[iva]])
            rg = Ridge(alpha=0.55 * len(itr)).fit(Xb_tr, y[tr[itr]])
            base_tr[iva] = rg.predict(Xb_va)

        sc_f = StandardScaler()
        Xb_tr = sc_f.fit_transform(basic_all[tr])
        rg_f = Ridge(alpha=0.55 * len(tr)).fit(Xb_tr, y[tr])
        p_va_r = rg_f.predict(sc_f.transform(basic_all[va]))
        p_te_r = rg_f.predict(sc_f.transform(basic_te))
        oof["smf_ridge"][va] = np.clip(p_va_r, 1.0, 5.0)
        test_f["smf_ridge"][f_idx] = np.clip(p_te_r, 1.0, 5.0)

        res_tr = y[tr] - base_tr
        X_tr_a = np.column_stack([aux_all[tr], base_tr.astype(np.float32)])
        X_va_a = np.column_stack([aux_all[va], p_va_r.astype(np.float32)])
        X_te_a = np.column_stack([aux_te, p_te_r.astype(np.float32)])

        # Multi-seed CatBoost residual on SessionMF
        p_va_c, p_te_c = np.zeros(len(va)), np.zeros(n_te)
        for s in (42, 1024, 2027):
            cb = CatBoostRegressor(
                iterations=850, depth=5, learning_rate=0.028, l2_leaf_reg=15.0,
                subsample=0.8, rsm=0.5, random_seed=s + f_idx,
                thread_count=8, verbose=False, allow_writing_files=False,
            )
            cb.fit(X_tr_a, res_tr)
            p_va_c += (p_va_r + cb.predict(X_va_a)) / 3.0
            p_te_c += (p_te_r + cb.predict(X_te_a)) / 3.0
        oof["smf_cat"][va] = np.clip(p_va_c, 1.0, 5.0)
        test_f["smf_cat"][f_idx] = np.clip(p_te_c, 1.0, 5.0)

        # Multi-seed LightGBM residual on SessionMF
        p_va_l, p_te_l = np.zeros(len(va)), np.zeros(n_te)
        for s in (42, 1024, 2027):
            gbm = lgb.LGBMRegressor(
                n_estimators=700, learning_rate=0.02, num_leaves=23, max_depth=6,
                min_child_samples=45, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.45, reg_alpha=2.0, reg_lambda=18.0,
                random_state=s + f_idx, n_jobs=8, verbose=-1,
            )
            gbm.fit(X_tr_a, res_tr)
            p_va_l += (p_va_r + gbm.predict(X_va_a)) / 3.0
            p_te_l += (p_te_r + gbm.predict(X_te_a)) / 3.0
        oof["smf_lgb"][va] = np.clip(p_va_l, 1.0, 5.0)
        test_f["smf_lgb"][f_idx] = np.clip(p_te_l, 1.0, 5.0)

        log(
            f"Fold {f_idx+1:2d}/10 ({time.time()-tf:4.1f}s) | "
            f"SMF_Ridge={rmse(y[va], oof['smf_ridge'][va]):.4f} | "
            f"SMF_Cat={rmse(y[va], oof['smf_cat'][va]):.4f} | "
            f"SMF_LGB={rmse(y[va], oof['smf_lgb'][va]):.4f}"
        )

    log("\n=========== TRANSDUCTIVE SESSION-MF SUMMARY (10-fold CV) ===========")
    for name, arr in oof.items():
        log(f"  {name:18s} : OOF RMSE = {rmse(y, arr):.6f}")
        np.save(STAGE_DIR / f"oof_{name}.npy", arr)
        np.save(STAGE_DIR / f"test_{name}.npy", test_f[name].mean(axis=0))
    log("====================================================================")


if __name__ == "__main__":
    main()
