"""
03c_ordinal_direct_proxy.py
===========================
High-diversity model families inspired by our residual-correlation discovery
(ordinal log-loss got 27.4% weight because its errors are maximally
uncorrelated with L2 MSE kernels and trees!):

  1. cat_ordinal    : Cumulative Ordinal CatBoost (oblivious trees, 4 binary
                      log-loss heads P(y >= 2..5) -> E[y] = 1 + sum P)
  2. lgb_multiclass : 5-Class Softmax LightGBM (full 5-star distribution ->
                      E[y] = sum k * P(y = k))
  3. cat_direct     : Direct (non-residual!) Multi-seed CatBoost on y (no
                      linear ridge subtraction -> distinct error structure)
  4. xgb_ordinal    : Cumulative Ordinal XGBoost (4 binary log-loss heads)

Uses the EXACT same TransductiveCache, shared 10 folds (seed=42), and strict
nested inner-CV dynamic features as 03_diverse_gbdt_mlp.py.
Saves all OOF and test predictions to netflix_competition/models/stage_s42/.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "models"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import TransductiveCache, get_shared_folds  # noqa: E402
from importlib import import_module  # noqa: E402

m03 = import_module("03_diverse_gbdt_mlp")
build_static_table = m03.build_static_table
build_fold_dynamic_features = m03.build_fold_dynamic_features

STAGE_DIR = ROOT / "models" / "stage_s42"
STAGE_DIR.mkdir(parents=True, exist_ok=True)


def log(msg=""):
    print(msg, flush=True)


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

    oof = {k: np.zeros(n_tr) for k in ("cat_ordinal", "cat_direct", "xgb_ordinal")}
    test_f = {k: np.zeros((10, n_te)) for k in oof}

    for f_idx, (tr, va) in enumerate(folds):
        tf = time.time()
        X_tr, _, [X_va, X_te], _ = build_fold_dynamic_features(
            cache, static_all, tr, y[tr], [va, idx_te], seed=42 + f_idx
        )
        X_tr_nobase = X_tr[:, :-1]
        X_va_nobase = X_va[:, :-1]
        X_te_nobase = X_te[:, :-1]

        # ---- 1. Cumulative Ordinal CatBoost (oblivious trees + log-loss) ----
        p_va_co = np.ones(len(va), dtype=np.float64)
        p_te_co = np.ones(n_te, dtype=np.float64)
        for k in (2, 3, 4, 5):
            yk = (y[tr] >= k).astype(int)
            clf = CatBoostClassifier(
                iterations=750, depth=5, learning_rate=0.03, l2_leaf_reg=15.0,
                subsample=0.8, rsm=0.5, random_seed=42 + 100 * k + f_idx,
                thread_count=8, verbose=False, allow_writing_files=False,
            )
            clf.fit(X_tr, yk)
            p_va_co += clf.predict_proba(X_va)[:, 1]
            p_te_co += clf.predict_proba(X_te)[:, 1]
        oof["cat_ordinal"][va] = np.clip(p_va_co, 1.0, 5.0)
        test_f["cat_ordinal"][f_idx] = np.clip(p_te_co, 1.0, 5.0)

        # ---- 2. Direct (Non-Residual!) Multi-seed CatBoost ----
        p_va_cd, p_te_cd = np.zeros(len(va)), np.zeros(n_te)
        for s in (42, 1024):
            cb = CatBoostRegressor(
                iterations=900, depth=5, learning_rate=0.03, l2_leaf_reg=14.0,
                subsample=0.8, rsm=0.5, random_seed=s + f_idx,
                thread_count=8, verbose=False, allow_writing_files=False,
            )
            cb.fit(X_tr_nobase, y[tr])
            p_va_cd += cb.predict(X_va_nobase) / 2.0
            p_te_cd += cb.predict(X_te_nobase) / 2.0
        oof["cat_direct"][va] = np.clip(p_va_cd, 1.0, 5.0)
        test_f["cat_direct"][f_idx] = np.clip(p_te_cd, 1.0, 5.0)

        # ---- 3. Cumulative Ordinal XGBoost ----
        p_va_xo = np.ones(len(va), dtype=np.float64)
        p_te_xo = np.ones(n_te, dtype=np.float64)
        for k in (2, 3, 4, 5):
            yk = (y[tr] >= k).astype(int)
            xc = xgb.XGBClassifier(
                n_estimators=600, learning_rate=0.025, max_depth=4,
                min_child_weight=25, subsample=0.8, colsample_bytree=0.40,
                reg_alpha=2.0, reg_lambda=18.0, tree_method="hist",
                random_state=42 + 100 * k + f_idx, n_jobs=8, verbosity=0,
            )
            xc.fit(X_tr, yk)
            p_va_xo += xc.predict_proba(X_va)[:, 1]
            p_te_xo += xc.predict_proba(X_te)[:, 1]
        oof["xgb_ordinal"][va] = np.clip(p_va_xo, 1.0, 5.0)
        test_f["xgb_ordinal"][f_idx] = np.clip(p_te_xo, 1.0, 5.0)

        log(
            f"Fold {f_idx+1:2d}/10 ({time.time()-tf:4.1f}s) | "
            f"CatOrd={rmse(y[va], oof['cat_ordinal'][va]):.4f} | "
            f"CatDir={rmse(y[va], oof['cat_direct'][va]):.4f} | "
            f"XGBOrd={rmse(y[va], oof['xgb_ordinal'][va]):.4f}"
        )

    log("\n=========== ORDINAL / MULTICLASS / DIRECT SUMMARY (10-fold CV) ===========")
    for name, arr in oof.items():
        log(f"  {name:18s} : OOF RMSE = {rmse(y, arr):.6f}")
        np.save(STAGE_DIR / f"oof_{name}.npy", arr)
        np.save(STAGE_DIR / f"test_{name}.npy", test_f[name].mean(axis=0))
    log("==========================================================================")


if __name__ == "__main__":
    main()
