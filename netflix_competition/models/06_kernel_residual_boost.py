"""
06_kernel_residual_boost.py
===========================
Kernel-Residual Boosting: boost the residuals of our STRONGEST base model
(Transductive Matérn-3/2 Kernel, ~0.7459 OOF) instead of linear Ridge (0.7517)!

Strict nested hygiene (ZERO leakage):
  - Inside each outer fold `tr` (9,000 users), we run a 3-fold INNER CV of
    `RelationalGeometry + kernel_matern32` (reusing Cholesky for both MSE &
    4 cumulative ordinal probabilities P_k(y >= 2..5)!) to produce honest
    out-of-fold kernel predictions for all 9,000 training users.
  - On `va` and `te`, we use the kernel fitted on all 9,000 users of `tr`.
  - Then we train multi-seed CatBoost + LightGBM + XGBoost to predict
    `y - kernel_base` using the rich relational features + kernel predictions
    + kernel ordinal probabilities!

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
from catboost import CatBoostRegressor
from scipy.linalg import cho_factor, cho_solve
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "models"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import TransductiveCache, get_shared_folds  # noqa: E402

m02 = import_module("02_relational_kernels")
m03 = import_module("03_diverse_gbdt_mlp")
RelationalGeometry = m02.RelationalGeometry
kernel_matern32 = m02.kernel_matern32
build_static_table = m03.build_static_table

STAGE_DIR = ROOT / "models" / "stage_s42"
STAGE_DIR.mkdir(parents=True, exist_ok=True)


def log(msg=""):
    print(msg, flush=True)


def _solve_kernel_and_ord(Z_tr: np.ndarray, y_tr: np.ndarray, Z_evals: list[np.ndarray], pen: float = 12.0):
    G = kernel_matern32(Z_tr, Z_tr)
    G = np.asfortranarray(G)
    G.flat[:: len(G) + 1] += np.float32(pen)
    fac = cho_factor(G, lower=True, check_finite=False, overwrite_a=True)
    mu = float(y_tr.mean())
    w = cho_solve(fac, np.asarray(y_tr - mu, dtype=np.float32), check_finite=False)
    Y_ord = np.column_stack([(y_tr >= k).astype(np.float32) for k in (2, 3, 4, 5)])
    mu_o = Y_ord.mean(axis=0)
    W_o = cho_solve(fac, Y_ord - mu_o, check_finite=False)
    del G

    outs = []
    for Z_ev in Z_evals:
        p = np.empty(len(Z_ev), dtype=np.float64)
        po = np.empty((len(Z_ev), 4), dtype=np.float64)
        for i in range(0, len(Z_ev), 512):
            K = kernel_matern32(Z_ev[i : i + 512], Z_tr)
            p[i : i + 512] = np.clip(mu + K @ w, 1.0, 5.0)
            po[i : i + 512] = np.clip(mu_o + K @ W_o, 0.0, 1.0)
        outs.append((p, po))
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

    log("Building TransductiveCache & static table...")
    cache = TransductiveCache(R_all, D_all, yd_all)
    basis_norm = cache.factors12.basis / np.maximum(np.linalg.norm(cache.factors12.basis, axis=1, keepdims=True), 0.01)
    km_labels = KMeans(n_clusters=8, n_init=20, random_state=42).fit_predict(basis_norm)
    groups = [np.flatnonzero(km_labels == c) for c in np.unique(km_labels)]
    static_all = build_static_table(cache, groups)
    log(f"Ready in {time.time() - t0:.1f}s")

    oof = {k: np.zeros(n_tr) for k in ("kres_cat", "kres_lgb", "kres_xgb")}
    test_f = {k: np.zeros((10, n_te)) for k in oof}

    for f_idx, (tr, va) in enumerate(folds):
        tf = time.time()
        # 1. Honest 3-fold inner CV of Matérn-3/2 Kernel on tr
        kbase_tr = np.zeros(len(tr), dtype=np.float64)
        kord_tr = np.zeros((len(tr), 4), dtype=np.float64)
        cg_tr_honest = np.zeros((len(tr), 6), dtype=np.float32)

        for itr, iva in KFold(3, shuffle=True, random_state=42 + f_idx).split(tr):
            cache.cond_gauss.fit_fold(R_all[tr[itr]], cache.lags_all[tr[itr]], y[tr[itr]])
            cg_i_tr = cache.cond_gauss.predict_features(R_all[tr[itr]], cache.lags_all[tr[itr]])
            cg_i_va = cache.cond_gauss.predict_features(R_all[tr[iva]], cache.lags_all[tr[iva]])
            cg_tr_honest[iva] = cg_i_va
            g_in = RelationalGeometry().fit(cache, tr[itr], y[tr[itr]], cg_i_tr)
            Z_itr = g_in.transform(cache, tr[itr], cg_i_tr)
            Z_iva = g_in.transform(cache, tr[iva], cg_i_va)
            [(p_iva, po_iva)] = _solve_kernel_and_ord(Z_itr, y[tr[itr]], [Z_iva], pen=12.0)
            kbase_tr[iva] = p_iva
            kord_tr[iva] = po_iva

        # Full tr kernel for va & te
        cache.cond_gauss.fit_fold(R_all[tr], cache.lags_all[tr], y[tr])
        cg_tr_f = cache.cond_gauss.predict_features(R_all[tr], cache.lags_all[tr])
        cg_va = cache.cond_gauss.predict_features(R_all[va], cache.lags_all[va])
        cg_te = cache.cond_gauss.predict_features(R_all[idx_te], cache.lags_all[idx_te])
        g_f = RelationalGeometry().fit(cache, tr, y[tr], cg_tr_f)
        Z_tr_f = g_f.transform(cache, tr, cg_tr_f)
        Z_va_f = g_f.transform(cache, va, cg_va)
        Z_te_f = g_f.transform(cache, idx_te, cg_te)
        (kbase_va, kord_va), (kbase_te, kord_te) = _solve_kernel_and_ord(Z_tr_f, y[tr], [Z_va_f, Z_te_f], pen=12.0)

        # Design matrices for residual boosting
        X_tr = np.column_stack([static_all[tr], cg_tr_honest, kbase_tr[:, None], kord_tr]).astype(np.float32)
        X_va = np.column_stack([static_all[va], cg_va, kbase_va[:, None], kord_va]).astype(np.float32)
        X_te = np.column_stack([static_all[idx_te], cg_te, kbase_te[:, None], kord_te]).astype(np.float32)
        res_tr = y[tr] - kbase_tr

        # Strong regularization since base is already ~0.746!
        # 1. CatBoost residual on Kernel
        p_va_c, p_te_c = np.zeros(len(va)), np.zeros(n_te)
        for s in (42, 1024):
            cb = CatBoostRegressor(
                iterations=550, depth=4, learning_rate=0.02, l2_leaf_reg=25.0,
                subsample=0.75, rsm=0.45, random_seed=s + f_idx,
                thread_count=8, verbose=False, allow_writing_files=False,
            )
            cb.fit(X_tr, res_tr)
            p_va_c += (kbase_va + cb.predict(X_va)) / 2.0
            p_te_c += (kbase_te + cb.predict(X_te)) / 2.0
        oof["kres_cat"][va] = np.clip(p_va_c, 1.0, 5.0)
        test_f["kres_cat"][f_idx] = np.clip(p_te_c, 1.0, 5.0)

        # 2. LightGBM residual on Kernel
        p_va_l, p_te_l = np.zeros(len(va)), np.zeros(n_te)
        for s in (42, 1024):
            gbm = lgb.LGBMRegressor(
                n_estimators=450, learning_rate=0.015, num_leaves=15, max_depth=4,
                min_child_samples=60, subsample=0.75, subsample_freq=1,
                colsample_bytree=0.35, reg_alpha=4.0, reg_lambda=30.0,
                random_state=s + f_idx, n_jobs=8, verbose=-1,
            )
            gbm.fit(X_tr, res_tr)
            p_va_l += (kbase_va + gbm.predict(X_va)) / 2.0
            p_te_l += (kbase_te + gbm.predict(X_te)) / 2.0
        oof["kres_lgb"][va] = np.clip(p_va_l, 1.0, 5.0)
        test_f["kres_lgb"][f_idx] = np.clip(p_te_l, 1.0, 5.0)

        # 3. XGBoost residual on Kernel
        p_va_x, p_te_x = np.zeros(len(va)), np.zeros(n_te)
        for s in (42, 1024):
            xm = xgb.XGBRegressor(
                n_estimators=450, learning_rate=0.015, max_depth=3,
                min_child_weight=40, subsample=0.75, colsample_bytree=0.35,
                reg_alpha=4.0, reg_lambda=30.0, tree_method="hist",
                random_state=s + f_idx, n_jobs=8, verbosity=0,
            )
            xm.fit(X_tr, res_tr)
            p_va_x += (kbase_va + xm.predict(X_va)) / 2.0
            p_te_x += (kbase_te + xm.predict(X_te)) / 2.0
        oof["kres_xgb"][va] = np.clip(p_va_x, 1.0, 5.0)
        test_f["kres_xgb"][f_idx] = np.clip(p_te_x, 1.0, 5.0)

        log(
            f"Fold {f_idx+1:2d}/10 ({time.time()-tf:4.1f}s) | "
            f"KBase={rmse(y[va], kbase_va):.4f} | "
            f"KResCat={rmse(y[va], oof['kres_cat'][va]):.4f} | "
            f"KResLGB={rmse(y[va], oof['kres_lgb'][va]):.4f} | "
            f"KResXGB={rmse(y[va], oof['kres_xgb'][va]):.4f}"
        )

    log("\n=========== KERNEL-RESIDUAL BOOST SUMMARY (10-fold CV) ===========")
    for name, arr in oof.items():
        log(f"  {name:18s} : OOF RMSE = {rmse(y, arr):.6f}")
        np.save(STAGE_DIR / f"oof_{name}.npy", arr)
        np.save(STAGE_DIR / f"test_{name}.npy", test_f[name].mean(axis=0))
    log(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
