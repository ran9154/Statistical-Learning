"""
09_bellkor_residual_and_ordinal.py
==================================
Upgraded Exact-Day Kernel-Residual & Cumulative Ordinal GBDTs.

Uses our CLEAN, UN-DILUTED 0.74518 Exact-Day Kernel (RelationalGeometry +
theory-derived exact-day kernel M=80, NO noisy movie-day dilution!) via
strict 3-fold inner CV on tr (ZERO target leakage!) as the base prediction,
plus the 4 exact-day cumulative ordinal probabilities P_k(y >= 2..5).

Trees receive:
  - Full static transductive relational table (381 features)
  - 27 clean onboarding / calendar / release-year / global-day-mood features
    (trees naturally select high-signal splits like is_y_onboard & days_since_first)
  - 6 honest inner-CV ConditionalGaussian features
  - Honest inner-CV Exact-Day Kernel predictions (RBF+Matérn blend + 4 ordinal probs)

Trains SIX diverse multi-seed models (10-fold CV, seed=42):
  1. bk_kres_cat   : CatBoost MSE residual on 0.74518 Exact-Day Kernel
  2. bk_kres_lgb   : LightGBM MSE residual on 0.74518 Exact-Day Kernel
  3. bk_kres_xgb   : XGBoost MSE residual on 0.74518 Exact-Day Kernel
  4. bk_kres_huber : Huber-loss LightGBM residual (robust to 1-star outliers!)
  5. bk_cat_ord    : Cumulative Ordinal CatBoost (4x binary log-loss)
  6. bk_lgb_ord    : Cumulative Ordinal LightGBM (4x binary log-loss)

Saves OOF & test predictions to netflix_competition/models/stage_s42/.
"""

from __future__ import annotations

import sys
import time
import warnings
from importlib import import_module
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.linalg import cho_factor, cho_solve
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "models"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import TransductiveCache, get_shared_folds  # noqa: E402

m02 = import_module("02_relational_kernels")
m03 = import_module("03_diverse_gbdt_mlp")
m08 = import_module("08_bellkor_exact_day_kernel")
RelationalGeometry = m02.RelationalGeometry
kernel_matern32 = m02.kernel_matern32
kernel_rbf_poly = m02.kernel_rbf_poly
build_static_table = m03.build_static_table
compute_transductive_movie_day_bias = m08.compute_transductive_movie_day_bias
compute_onboarding_and_calendar_features = m08.compute_onboarding_and_calendar_features

STAGE_DIR = ROOT / "models" / "stage_s42"
STAGE_DIR.mkdir(parents=True, exist_ok=True)


def log(msg=""):
    print(msg, flush=True)


def _solve_clean_day_kernel(Z_tr, yd_tr, y_tr, eval_pairs, prior_M: float = 80.0):
    """Solve BOTH Exact-Day Matérn-3/2 (+ 4 ordinal probs) AND Exact-Day RBF+Poly2."""
    day_tr = (yd_tr[:, None] == yd_tr[None, :]).astype(np.float32)
    mu = float(y_tr.mean())
    yc = np.asarray(y_tr - mu, dtype=np.float32)
    Y_o = np.column_stack([(y_tr >= k).astype(np.float32) for k in (2, 3, 4, 5)])
    mu_o = Y_o.mean(axis=0)

    # 1. Exact-Day Matérn-3/2 (pen=12.0) + 4 ordinal probabilities
    pen_m = 12.0
    wd_m = np.float32(pen_m / prior_M)
    Gm = np.asfortranarray(kernel_matern32(Z_tr, Z_tr) + wd_m * day_tr)
    Gm.flat[:: len(Gm) + 1] += np.float32(pen_m)
    fac_m = cho_factor(Gm, lower=True, check_finite=False, overwrite_a=True)
    wm = cho_solve(fac_m, yc, check_finite=False)
    Wo = cho_solve(fac_m, Y_o - mu_o, check_finite=False)
    del Gm

    # 2. Exact-Day RBF+Poly2 (pen=14.0)
    pen_r = 14.0
    wd_r = np.float32(pen_r / prior_M)
    Gr = np.asfortranarray(kernel_rbf_poly(Z_tr, Z_tr) + wd_r * day_tr)
    Gr.flat[:: len(Gr) + 1] += np.float32(pen_r)
    fac_r = cho_factor(Gr, lower=True, check_finite=False, overwrite_a=True)
    wr = cho_solve(fac_r, yc, check_finite=False)
    del Gr

    outs = []
    for Z_ev, yd_ev in eval_pairs:
        pm = np.empty(len(Z_ev), dtype=np.float64)
        pr = np.empty(len(Z_ev), dtype=np.float64)
        po = np.empty((len(Z_ev), 4), dtype=np.float64)
        for i in range(0, len(Z_ev), 512):
            de = (yd_ev[i : i + 512, None] == yd_tr[None, :]).astype(np.float32)
            Km = kernel_matern32(Z_ev[i : i + 512], Z_tr) + wd_m * de
            Kr = kernel_rbf_poly(Z_ev[i : i + 512], Z_tr) + wd_r * de
            pm[i : i + 512] = np.clip(mu + Km @ wm, 1.0, 5.0)
            pr[i : i + 512] = np.clip(mu + Kr @ wr, 1.0, 5.0)
            po[i : i + 512] = np.clip(mu_o + Km @ Wo, 0.0, 1.0)
        outs.append((0.5 * pm + 0.5 * pr, pm, pr, po))
    return outs


def main():
    t0 = time.time()
    d = load_data()
    n_tr, n_te = len(d.y_train), len(d.X_test)
    y = d.y_train.values
    folds = get_shared_folds(n_tr, n_splits=10, seed=42)

    R_all = np.vstack([d.X_train.values, d.X_test.values])
    D_all = np.vstack([d.D_train.values, d.D_test.values])
    yd_all = np.concatenate([d.y_date_train.values, d.y_date_test.values])
    idx_te = np.arange(n_tr, n_tr + n_te)

    log("Building TransductiveCache + onboarding/calendar tree features...")
    mdb, _, _ = compute_transductive_movie_day_bias(R_all, D_all, prior=25.0)
    cache = TransductiveCache(R_all, D_all, yd_all)
    extra_feats = compute_onboarding_and_calendar_features(
        R_all, D_all, yd_all, cache.expected12, mdb, d.movies.year.values.astype(float)
    )
    basis_norm = cache.factors12.basis / np.maximum(np.linalg.norm(cache.factors12.basis, axis=1, keepdims=True), 0.01)
    km_labels = KMeans(n_clusters=8, n_init=20, random_state=42).fit_predict(basis_norm)
    groups = [np.flatnonzero(km_labels == c) for c in np.unique(km_labels)]
    static_base = build_static_table(cache, groups)
    static_all = np.column_stack([static_base, np.nan_to_num(extra_feats, nan=0.0).astype(np.float32)])
    log(f"Static tree table shape: {static_all.shape} ({time.time() - t0:.1f}s)")

    models = (
        "bk_kres_cat", "bk_kres_lgb", "bk_kres_xgb",
        "bk_kres_huber", "bk_cat_ord", "bk_lgb_ord", "bk_mlp_resid",
    )
    oof = {k: np.zeros(n_tr) for k in models}
    test_f = {k: np.zeros((10, n_te)) for k in models}

    for f_idx, (tr, va) in enumerate(folds):
        tf = time.time()
        # 1. Strictly 3-fold inner CV of clean Exact-Day Kernels on tr
        kbase_tr = np.zeros(len(tr), dtype=np.float64)
        kmat_tr = np.zeros(len(tr), dtype=np.float64)
        krbf_tr = np.zeros(len(tr), dtype=np.float64)
        kord_tr = np.zeros((len(tr), 4), dtype=np.float64)
        cg_tr_h = np.zeros((len(tr), 6), dtype=np.float32)

        for itr, iva in KFold(3, shuffle=True, random_state=42 + f_idx).split(tr):
            cache.cond_gauss.fit_fold(R_all[tr[itr]], cache.lags_all[tr[itr]], y[tr[itr]])
            cg_i_tr = cache.cond_gauss.predict_features(R_all[tr[itr]], cache.lags_all[tr[itr]])
            cg_i_va = cache.cond_gauss.predict_features(R_all[tr[iva]], cache.lags_all[tr[iva]])
            cg_tr_h[iva] = cg_i_va
            g_in = RelationalGeometry().fit(cache, tr[itr], y[tr[itr]], cg_i_tr)
            Z_itr = g_in.transform(cache, tr[itr], cg_i_tr)
            Z_iva = g_in.transform(cache, tr[iva], cg_i_va)
            [(pb, pm, pr, po)] = _solve_clean_day_kernel(
                Z_itr, yd_all[tr[itr]], y[tr[itr]], [(Z_iva, yd_all[tr[iva]])]
            )
            kbase_tr[iva], kmat_tr[iva], krbf_tr[iva], kord_tr[iva] = pb, pm, pr, po

        # Full tr clean Exact-Day Kernel for va & te
        cache.cond_gauss.fit_fold(R_all[tr], cache.lags_all[tr], y[tr])
        cg_tr_f = cache.cond_gauss.predict_features(R_all[tr], cache.lags_all[tr])
        cg_va = cache.cond_gauss.predict_features(R_all[va], cache.lags_all[va])
        cg_te = cache.cond_gauss.predict_features(R_all[idx_te], cache.lags_all[idx_te])
        g_f = RelationalGeometry().fit(cache, tr, y[tr], cg_tr_f)
        Z_tr_f = g_f.transform(cache, tr, cg_tr_f)
        Z_va_f = g_f.transform(cache, va, cg_va)
        Z_te_f = g_f.transform(cache, idx_te, cg_te)
        (kbase_va, kmat_va, krbf_va, kord_va), (kbase_te, kmat_te, krbf_te, kord_te) = _solve_clean_day_kernel(
            Z_tr_f, yd_all[tr], y[tr], [(Z_va_f, yd_all[va]), (Z_te_f, yd_all[idx_te])]
        )

        koe_tr = 1.0 + kord_tr.sum(axis=1, keepdims=True)
        koe_va = 1.0 + kord_va.sum(axis=1, keepdims=True)
        koe_te = 1.0 + kord_te.sum(axis=1, keepdims=True)

        X_tr = np.column_stack([static_all[tr], cg_tr_h, kbase_tr[:, None], kmat_tr[:, None], krbf_tr[:, None], koe_tr, kord_tr]).astype(np.float32)
        X_va = np.column_stack([static_all[va], cg_va, kbase_va[:, None], kmat_va[:, None], krbf_va[:, None], koe_va, kord_va]).astype(np.float32)
        X_te = np.column_stack([static_all[idx_te], cg_te, kbase_te[:, None], kmat_te[:, None], krbf_te[:, None], koe_te, kord_te]).astype(np.float32)
        res_tr = y[tr] - kbase_tr

        # 1. CatBoost MSE residual (3 seeds!)
        p_va_c, p_te_c = np.zeros(len(va)), np.zeros(n_te)
        for s in (42, 1024, 2027):
            cb = CatBoostRegressor(
                iterations=550, depth=4, learning_rate=0.02, l2_leaf_reg=25.0,
                subsample=0.75, rsm=0.45, random_seed=s + f_idx,
                thread_count=8, verbose=False, allow_writing_files=False,
            )
            cb.fit(X_tr, res_tr)
            p_va_c += (kbase_va + cb.predict(X_va)) / 3.0
            p_te_c += (kbase_te + cb.predict(X_te)) / 3.0
        oof["bk_kres_cat"][va] = np.clip(p_va_c, 1.0, 5.0)
        test_f["bk_kres_cat"][f_idx] = np.clip(p_te_c, 1.0, 5.0)

        # 2. LightGBM MSE residual (3 seeds!)
        p_va_l, p_te_l = np.zeros(len(va)), np.zeros(n_te)
        for s in (42, 1024, 2027):
            gbm = lgb.LGBMRegressor(
                n_estimators=450, learning_rate=0.015, num_leaves=15, max_depth=4,
                min_child_samples=60, subsample=0.75, subsample_freq=1,
                colsample_bytree=0.35, reg_alpha=4.0, reg_lambda=30.0,
                random_state=s + f_idx, n_jobs=8, verbose=-1,
            )
            gbm.fit(X_tr, res_tr)
            p_va_l += (kbase_va + gbm.predict(X_va)) / 3.0
            p_te_l += (kbase_te + gbm.predict(X_te)) / 3.0
        oof["bk_kres_lgb"][va] = np.clip(p_va_l, 1.0, 5.0)
        test_f["bk_kres_lgb"][f_idx] = np.clip(p_te_l, 1.0, 5.0)

        # 3. XGBoost MSE residual (3 seeds!)
        p_va_x, p_te_x = np.zeros(len(va)), np.zeros(n_te)
        for s in (42, 1024, 2027):
            xm = xgb.XGBRegressor(
                n_estimators=450, learning_rate=0.015, max_depth=3,
                min_child_weight=40, subsample=0.75, colsample_bytree=0.35,
                reg_alpha=4.0, reg_lambda=30.0, tree_method="hist",
                random_state=s + f_idx, n_jobs=8, verbosity=0,
            )
            xm.fit(X_tr, res_tr)
            p_va_x += (kbase_va + xm.predict(X_va)) / 3.0
            p_te_x += (kbase_te + xm.predict(X_te)) / 3.0
        oof["bk_kres_xgb"][va] = np.clip(p_va_x, 1.0, 5.0)
        test_f["bk_kres_xgb"][f_idx] = np.clip(p_te_x, 1.0, 5.0)

        # 4. Huber-loss LightGBM residual (2 seeds, outlier resistant!)
        p_va_h, p_te_h = np.zeros(len(va)), np.zeros(n_te)
        for s in (42, 1024):
            hb = lgb.LGBMRegressor(
                objective="huber", alpha=1.1,
                n_estimators=450, learning_rate=0.015, num_leaves=15, max_depth=4,
                min_child_samples=60, subsample=0.75, subsample_freq=1,
                colsample_bytree=0.35, reg_alpha=4.0, reg_lambda=30.0,
                random_state=s + 500 + f_idx, n_jobs=8, verbose=-1,
            )
            hb.fit(X_tr, res_tr)
            p_va_h += (kbase_va + hb.predict(X_va)) / 2.0
            p_te_h += (kbase_te + hb.predict(X_te)) / 2.0
        oof["bk_kres_huber"][va] = np.clip(p_va_h, 1.0, 5.0)
        test_f["bk_kres_huber"][f_idx] = np.clip(p_te_h, 1.0, 5.0)

        # 5. Cumulative Ordinal CatBoost (with clean Exact-Day Kernel + Onboarding features!)
        p_va_co = np.ones(len(va), dtype=np.float64)
        p_te_co = np.ones(n_te, dtype=np.float64)
        for k in (2, 3, 4, 5):
            yk = (y[tr] >= k).astype(int)
            clf = CatBoostClassifier(
                iterations=650, depth=4, learning_rate=0.025, l2_leaf_reg=22.0,
                subsample=0.75, rsm=0.45, random_seed=42 + 100 * k + f_idx,
                thread_count=8, verbose=False, allow_writing_files=False,
            )
            clf.fit(X_tr, yk)
            p_va_co += clf.predict_proba(X_va)[:, 1]
            p_te_co += clf.predict_proba(X_te)[:, 1]
        oof["bk_cat_ord"][va] = np.clip(p_va_co, 1.0, 5.0)
        test_f["bk_cat_ord"][f_idx] = np.clip(p_te_co, 1.0, 5.0)

        # 6. Cumulative Ordinal LightGBM
        p_va_lo = np.ones(len(va), dtype=np.float64)
        p_te_lo = np.ones(n_te, dtype=np.float64)
        for k in (2, 3, 4, 5):
            yk = (y[tr] >= k).astype(int)
            clf = lgb.LGBMClassifier(
                n_estimators=550, learning_rate=0.018, num_leaves=15, max_depth=4,
                min_child_samples=60, subsample=0.75, subsample_freq=1,
                colsample_bytree=0.35, reg_alpha=3.0, reg_lambda=25.0,
                random_state=42 + 100 * k + f_idx, n_jobs=8, verbose=-1,
            )
            clf.fit(X_tr, yk)
            p_va_lo += clf.predict_proba(X_va)[:, 1]
            p_te_lo += clf.predict_proba(X_te)[:, 1]
        oof["bk_lgb_ord"][va] = np.clip(p_va_lo, 1.0, 5.0)
        test_f["bk_lgb_ord"][f_idx] = np.clip(p_te_lo, 1.0, 5.0)

        # 7. Multi-seed Regularized MLP residual on Exact-Day Kernel! (Neural Net diversity!)
        sc_m = StandardScaler()
        Xm_tr = np.clip(sc_m.fit_transform(X_tr), -4.5, 4.5)
        Xm_va = np.clip(sc_m.transform(X_va), -4.5, 4.5)
        Xm_te = np.clip(sc_m.transform(X_te), -4.5, 4.5)
        p_va_m, p_te_m = np.zeros(len(va)), np.zeros(n_te)
        for s in (42, 101, 202, 303, 404):
            mlp = MLPRegressor(
                hidden_layer_sizes=(96, 48), activation="relu", alpha=25.0,
                batch_size=128, learning_rate_init=8e-4, max_iter=50,
                early_stopping=True, validation_fraction=0.15, n_iter_no_change=7,
                random_state=s + f_idx,
            )
            mlp.fit(Xm_tr, res_tr)
            p_va_m += (kbase_va + mlp.predict(Xm_va)) / 5.0
            p_te_m += (kbase_te + mlp.predict(Xm_te)) / 5.0
        oof["bk_mlp_resid"][va] = np.clip(p_va_m, 1.0, 5.0)
        test_f["bk_mlp_resid"][f_idx] = np.clip(p_te_m, 1.0, 5.0)

        log(
            f"Fold {f_idx+1:2d}/10 ({time.time()-tf:4.1f}s) | "
            f"DayBase={rmse(y[va], kbase_va):.4f} | "
            f"Cat={rmse(y[va], oof['bk_kres_cat'][va]):.4f} | "
            f"LGB={rmse(y[va], oof['bk_kres_lgb'][va]):.4f} | "
            f"XGB={rmse(y[va], oof['bk_kres_xgb'][va]):.4f} | "
            f"Hub={rmse(y[va], oof['bk_kres_huber'][va]):.4f} | "
            f"CatO={rmse(y[va], oof['bk_cat_ord'][va]):.4f} | "
            f"LGBO={rmse(y[va], oof['bk_lgb_ord'][va]):.4f} | "
            f"MLP={rmse(y[va], oof['bk_mlp_resid'][va]):.4f}"
        )

    log("\n=========== EXACT-DAY KERNEL-RESIDUAL & ORDINAL SUMMARY (10-fold CV) ===========")
    for name in models:
        log(f"  {name:18s} : OOF RMSE = {rmse(y, oof[name]):.6f}")
        np.save(STAGE_DIR / f"oof_{name}.npy", oof[name])
        np.save(STAGE_DIR / f"test_{name}.npy", test_f[name].mean(axis=0))
    log(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
