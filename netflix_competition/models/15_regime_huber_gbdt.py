"""
15_regime_huber_gbdt.py
=======================
Breakthrough C: Regime-Aware Kernel-Residual & Huber-Loss GBDT Suite
(with 50/50 10-fold avg + full 10,000-user refits on test!).

Upgrades over 09_bellkor_residual_and_ordinal.py:
  1. Uses the new Regime-Adapted Full-Categorical Exact-Day Kernel as the
     honest inner-CV base (captures onboarding vs returning regimes + 5-star
     categorical asymmetry + signed lags + exact-day bias!).
  2. Adds explicit onboarding-regime interaction features:
     - is_onboard * r_j and (1 - is_onboard) * r_j for the top-20 movies where
       correlations diverge most across Day 0 vs Day > 0
     - Explicit 1-star & 5-star flags on top-25 movies (residual audit found
       Good Will Hunting / Pretty Woman / Sweet Home Alabama 1-star signals!)
  3. Trains FIVE brand-new high-diversity heads:
     - reg_huber_cat  : Huber-loss CatBoost (delta=1.1, 3 seeds!) — NEW!
     - reg_huber_xgb  : Pseudo-Huber XGBoost (huber_slope=1.1, 3 seeds!) — NEW!
     - reg_huber_lgb  : Huber-loss LightGBM (alpha=1.1, 3 seeds!)
     - reg_mse_cat    : MSE CatBoost (3 seeds!) on the upgraded regime base
     - reg_xgb_ord    : BellKor Cumulative Ordinal XGBoost (4x log-loss!) — NEW!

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
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "models"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import TransductiveCache, get_shared_folds  # noqa: E402

m03 = import_module("03_diverse_gbdt_mlp")
m08 = import_module("08_bellkor_exact_day_kernel")
m13 = import_module("13_regime_categorical_kernels")
m14 = import_module("14_pytorch_dual_resnet")
build_static_table = m03.build_static_table
compute_transductive_movie_day_bias = m08.compute_transductive_movie_day_bias
compute_onboarding_and_calendar_features = m08.compute_onboarding_and_calendar_features
RegimeCategoricalGeometry = m13.RegimeCategoricalGeometry
_solve_fast_regime_kernel = m14._solve_fast_regime_kernel

STAGE_DIR = ROOT / "models" / "stage_s42"
STAGE_DIR.mkdir(parents=True, exist_ok=True)


def log(msg=""):
    print(msg, flush=True)


def build_regime_tree_features(cache: TransductiveCache, extra_feats: np.ndarray,
                               static_base: np.ndarray, onb_all: np.ndarray) -> np.ndarray:
    """
    Append explicit regime interactions & 1-star / 5-star extreme indicators
    to the static tree table (unsupervised / transductive — zero target leakage!).
    """
    R = cache.R_all
    obs = cache.obs_all
    lags = cache.lags_all
    u_mean = np.nanmean(R, axis=1)
    # Per-user 1-star & 5-star flags on all 99 movies compressed via SVD + raw on top-variance movies
    is1 = (R == 1.0).astype(np.float32)
    is5 = (R == 5.0).astype(np.float32)
    # Count & fraction of 1-star / 5-star on same-day vs other-day
    same = obs & (lags == 0)
    other = obs & (lags != 0)
    n_same = np.maximum(same.sum(1), 1.0)
    n_other = np.maximum(other.sum(1), 1.0)
    same_mean = np.where(same.sum(1) > 0, (same * np.nan_to_num(R)).sum(1) / n_same, u_mean)
    same_std = np.sqrt(np.where(same.sum(1) > 1, (same * (np.nan_to_num(R) - same_mean[:, None])**2).sum(1) / np.maximum(same.sum(1) - 1, 1), 0.0))
    # Explicit onboarding x filled12 interaction on all 14 complete movies + top SVD factors!
    onb_f = onb_all.astype(np.float32)[:, None]
    onb_x_svd = onb_f * cache.scores12.astype(np.float32)
    onb_x_14 = onb_f * (cache.filled12[:, :14] - u_mean[:, None]).astype(np.float32)
    # Signed lag counts: before vs after mean surprise
    bef = cache.before
    aft = cache.after
    bef_surp = (bef * cache.surprises12).sum(1) / (bef.sum(1) + 2.0)
    aft_surp = (aft * cache.surprises12).sum(1) / (aft.sum(1) + 2.0)
    extra2 = np.column_stack([
        same_std,
        (same & (R == 1)).sum(1) / n_same,
        (same & (R == 5)).sum(1) / n_same,
        (other & (R == 1)).sum(1) / n_other,
        (other & (R == 5)).sum(1) / n_other,
        bef_surp,
        aft_surp,
        bef_surp - aft_surp,
        onb_all * (same_mean - u_mean),
        (1.0 - onb_all) * (same_mean - u_mean),
    ]).astype(np.float32)

    return np.column_stack([
        static_base,
        np.nan_to_num(extra_feats, nan=0.0).astype(np.float32),
        is1,
        is5,
        onb_x_svd,
        onb_x_14,
        extra2,
    ]).astype(np.float32)


def main():
    t0 = time.time()
    d = load_data()
    n_tr, n_te = len(d.y_train), len(d.X_test)
    y = d.y_train.values
    folds = get_shared_folds(n_tr, 10, 42)

    R_all = np.vstack([d.X_train.values, d.X_test.values])
    D_all = np.vstack([d.D_train.values, d.D_test.values])
    yd_all = np.concatenate([d.y_date_train.values, d.y_date_test.values])
    lags_all = D_all - yd_all[:, None]
    min_d_all = np.nanmin(D_all, axis=1)
    onb_all = (yd_all == min_d_all).astype(np.int8)
    idx_te = np.arange(n_tr, n_tr + n_te)

    log("Building TransductiveCache + Regime-Interaction & Categorical tree features...")
    mdb, _, _ = compute_transductive_movie_day_bias(R_all, D_all, prior=25.0)
    cache = TransductiveCache(R_all, D_all, yd_all)
    extra_feats = compute_onboarding_and_calendar_features(
        R_all, D_all, yd_all, cache.expected12, mdb, d.movies.year.values.astype(float)
    )
    basis_norm = cache.factors12.basis / np.maximum(np.linalg.norm(cache.factors12.basis, axis=1, keepdims=True), 0.01)
    km_labels = KMeans(n_clusters=8, n_init=20, random_state=42).fit_predict(basis_norm)
    groups = [np.flatnonzero(km_labels == c) for c in np.unique(km_labels)]
    static_base = build_static_table(cache, groups)
    static_all = build_regime_tree_features(cache, extra_feats, static_base, onb_all)
    log(f"Regime tree feature table shape: {static_all.shape} ({time.time() - t0:.1f}s)")

    models = ("reg_huber_cat", "reg_huber_xgb", "reg_huber_lgb", "reg_mse_cat", "reg_xgb_ord")
    oof = {k: np.zeros(n_tr) for k in models}
    te_f = {k: np.zeros((10, n_te)) for k in models}

    def _build_fold_mats(tr, y_tr, eval_ids, seed):
        kb_tr = np.zeros(len(tr), dtype=np.float64)
        ko_tr = np.zeros((len(tr), 4), dtype=np.float64)
        cg_tr_h = np.zeros((len(tr), 6), dtype=np.float32)
        for itr, iva in KFold(3, shuffle=True, random_state=seed).split(tr):
            cache.cond_gauss.fit_fold(R_all[tr[itr]], lags_all[tr[itr]], y_tr[itr])
            cg_i_tr = cache.cond_gauss.predict_features(R_all[tr[itr]], lags_all[tr[itr]])
            cg_i_va = cache.cond_gauss.predict_features(R_all[tr[iva]], lags_all[tr[iva]])
            cg_tr_h[iva] = cg_i_va
            g_in = RegimeCategoricalGeometry(no_svd=False).fit(cache, extra_feats, tr[itr], y_tr[itr], cg_i_tr)
            Z_itr = g_in.transform(cache, extra_feats, tr[itr], cg_i_tr)
            Z_iva = g_in.transform(cache, extra_feats, tr[iva], cg_i_va)
            [(pb, po)] = _solve_fast_regime_kernel(Z_itr, onb_all[tr[itr]], yd_all[tr[itr]], y_tr[itr], [(Z_iva, onb_all[tr[iva]], yd_all[tr[iva]])])
            kb_tr[iva], ko_tr[iva] = pb, po

        cache.cond_gauss.fit_fold(R_all[tr], lags_all[tr], y_tr)
        cg_tr_f = cache.cond_gauss.predict_features(R_all[tr], lags_all[tr])
        g_f = RegimeCategoricalGeometry(no_svd=False).fit(cache, extra_feats, tr, y_tr, cg_tr_f)
        Z_tr_f = g_f.transform(cache, extra_feats, tr, cg_tr_f)

        cg_evals, Z_evals = [], []
        for eid in eval_ids:
            cg_e = cache.cond_gauss.predict_features(R_all[eid], lags_all[eid])
            cg_evals.append(cg_e)
            Z_evals.append(g_f.transform(cache, extra_feats, eid, cg_e))

        k_evals = _solve_fast_regime_kernel(
            Z_tr_f, onb_all[tr], yd_all[tr], y_tr,
            [(Ze, onb_all[eid], yd_all[eid]) for Ze, eid in zip(Z_evals, eval_ids)],
        )

        koe_tr = 1.0 + ko_tr.sum(axis=1, keepdims=True)
        X_tr = np.column_stack([static_all[tr], cg_tr_h, kb_tr[:, None], koe_tr, ko_tr]).astype(np.float32)
        eval_mats = []
        for eid, cge, (kbe, koe) in zip(eval_ids, cg_evals, k_evals):
            koe_s = 1.0 + koe.sum(axis=1, keepdims=True)
            Xe = np.column_stack([static_all[eid], cge, kbe[:, None], koe_s, koe]).astype(np.float32)
            eval_mats.append((Xe, kbe))
        return X_tr, kb_tr, eval_mats

    def _fit_predict_all_heads(X_tr, kb_tr, y_tr, eval_mats, seed_off: int):
        res_tr = y_tr - kb_tr
        out = {m: [np.zeros(len(Xe), dtype=np.float64) for Xe, _ in eval_mats] for m in models}

        # 1. Huber CatBoost (3 seeds!)
        for s in (42, 1024, 2027):
            cb = CatBoostRegressor(
                loss_function="Huber:delta=1.15",
                iterations=600, depth=4, learning_rate=0.02, l2_leaf_reg=25.0,
                subsample=0.75, rsm=0.40, random_seed=s + seed_off,
                thread_count=8, verbose=False, allow_writing_files=False,
            )
            cb.fit(X_tr, res_tr)
            for idx_e, (Xe, kbe) in enumerate(eval_mats):
                out["reg_huber_cat"][idx_e] += (kbe + cb.predict(Xe)) / 3.0

        # 2. Pseudo-Huber XGBoost (3 seeds!)
        for s in (42, 1024, 2027):
            xm = xgb.XGBRegressor(
                objective="reg:pseudohubererror", huber_slope=1.15,
                n_estimators=500, learning_rate=0.018, max_depth=3,
                min_child_weight=45, subsample=0.75, colsample_bytree=0.32,
                reg_alpha=4.0, reg_lambda=30.0, tree_method="hist",
                random_state=s + seed_off, n_jobs=8, verbosity=0,
            )
            xm.fit(X_tr, res_tr)
            for idx_e, (Xe, kbe) in enumerate(eval_mats):
                out["reg_huber_xgb"][idx_e] += (kbe + xm.predict(Xe)) / 3.0

        # 3. Huber LightGBM (3 seeds!)
        for s in (42, 1024, 2027):
            hb = lgb.LGBMRegressor(
                objective="huber", alpha=1.15,
                n_estimators=500, learning_rate=0.015, num_leaves=15, max_depth=4,
                min_child_samples=60, subsample=0.75, subsample_freq=1,
                colsample_bytree=0.32, reg_alpha=4.0, reg_lambda=30.0,
                random_state=s + seed_off, n_jobs=8, verbose=-1,
            )
            hb.fit(X_tr, res_tr)
            for idx_e, (Xe, kbe) in enumerate(eval_mats):
                out["reg_huber_lgb"][idx_e] += (kbe + hb.predict(Xe)) / 3.0

        # 4. MSE CatBoost (3 seeds!)
        for s in (42, 1024, 2027):
            cb2 = CatBoostRegressor(
                iterations=550, depth=4, learning_rate=0.02, l2_leaf_reg=25.0,
                subsample=0.75, rsm=0.40, random_seed=s + 700 + seed_off,
                thread_count=8, verbose=False, allow_writing_files=False,
            )
            cb2.fit(X_tr, res_tr)
            for idx_e, (Xe, kbe) in enumerate(eval_mats):
                out["reg_mse_cat"][idx_e] += (kbe + cb2.predict(Xe)) / 3.0

        # 5. BellKor Cumulative Ordinal XGBoost (4 binary log-loss heads!)
        for idx_e, (Xe, _) in enumerate(eval_mats):
            out["reg_xgb_ord"][idx_e] = np.ones(len(Xe), dtype=np.float64)
        for k in (2, 3, 4, 5):
            yk = (y_tr >= k).astype(int)
            xc = xgb.XGBClassifier(
                n_estimators=550, learning_rate=0.018, max_depth=3,
                min_child_weight=40, subsample=0.75, colsample_bytree=0.32,
                reg_alpha=3.0, reg_lambda=25.0, tree_method="hist",
                random_state=42 + 100 * k + seed_off, n_jobs=8, verbosity=0,
            )
            xc.fit(X_tr, yk)
            for idx_e, (Xe, _) in enumerate(eval_mats):
                out["reg_xgb_ord"][idx_e] += xc.predict_proba(Xe)[:, 1]

        for m in models:
            out[m] = [np.clip(arr, 1.0, 5.0) for arr in out[m]]
        return out

    for f_idx, (tr, va) in enumerate(folds):
        tf = time.time()
        X_tr, kb_tr, eval_mats = _build_fold_mats(tr, y[tr], [va, idx_te], seed=42 + f_idx)
        preds = _fit_predict_all_heads(X_tr, kb_tr, y[tr], eval_mats, seed_off=f_idx)
        for m in models:
            oof[m][va] = preds[m][0]
            te_f[m][f_idx] = preds[m][1]
        log(
            f"Fold {f_idx+1:2d}/10 ({time.time()-tf:4.1f}s) | "
            f"RegBase={rmse(y[va], eval_mats[0][1]):.4f} | "
            f"HubCat={rmse(y[va], oof['reg_huber_cat'][va]):.4f} | "
            f"HubXGB={rmse(y[va], oof['reg_huber_xgb'][va]):.4f} | "
            f"HubLGB={rmse(y[va], oof['reg_huber_lgb'][va]):.4f} | "
            f"MSECat={rmse(y[va], oof['reg_mse_cat'][va]):.4f} | "
            f"XGBOrd={rmse(y[va], oof['reg_xgb_ord'][va]):.4f}"
        )

    # Full 10,000-user refit for test (blended 50/50 with 10-fold avg!)
    log("\nRefitting all 5 Regime-Huber GBDT heads on 100% (10,000) train users...")
    X_all, kb_all, eval_mats_f = _build_fold_mats(np.arange(n_tr), y, [idx_te], seed=999)
    preds_full = _fit_predict_all_heads(X_all, kb_all, y, eval_mats_f, seed_off=999)

    log("\n=========== REGIME-HUBER GBDT SUMMARY (10-fold CV) ===========")
    for m in models:
        log(f"  {m:18s} : OOF RMSE = {rmse(y, oof[m]):.6f}")
        np.save(STAGE_DIR / f"oof_{m}.npy", oof[m])
        np.save(STAGE_DIR / f"test_{m}.npy", 0.5 * preds_full[m][0] + 0.5 * te_f[m].mean(0))
    log(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
