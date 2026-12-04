"""
03_diverse_gbdt_mlp.py
======================
Steps B & C: Diverse GBDT families (CatBoost, LightGBM, XGBoost, Cumulative
Ordinal LightGBM) + Regularized Multi-Seed Neural Network (MLP) on the
transductive + relational feature representation.

Strict nested hygiene (ZERO target leakage):
  - Same 10-fold CV split as Step A and Tamir's repo (KFold, n_splits=10, seed=42).
  - Inside each outer fold (9,000 train users), target-dependent features
    (ConditionalGaussian, target-neighbor movie groups, and the linear
    collaborative ridge base prediction) are computed via 4-fold INNER CV on tr.
  - Trees predict the residual (y - base_pred), except Ordinal LightGBM which
    predicts P(y >= k) for k=2,3,4,5 via binary log-loss and outputs
    E[y] = 1 + sum P(y >= k).
  - Multi-seed bagging (3 seeds for GBDTs, 5 seeds for MLP) cuts variance.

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
from catboost import CatBoostRegressor
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import (  # noqa: E402
    TransductiveCache,
    compute_fold_relevance,
    compute_occasion_blocks,
    get_shared_folds,
)

STAGE_DIR = ROOT / "models" / "stage_s42"
STAGE_DIR.mkdir(parents=True, exist_ok=True)


def log(msg=""):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Feature helpers
# ---------------------------------------------------------------------------
def group_context(R: np.ndarray, lags: np.ndarray, movies: np.ndarray, expected: np.ndarray):
    sel = R[:, movies]
    valid = np.isfinite(sel)
    delta = np.nan_to_num(sel - expected[:, movies])
    cnt = valid.sum(axis=1)
    gaps = np.where(valid, np.abs(lags[:, movies]), np.inf)
    same = (gaps == 0)
    close7 = np.exp(-gaps / 7.0)
    close32 = np.exp(-gaps / 32.0)
    avail = np.maximum(cnt, 1)
    return np.column_stack([
        cnt / len(movies),
        np.nansum(sel, axis=1) / avail,
        delta.sum(axis=1) / (cnt + 2.0),
        same.sum(axis=1) / (cnt + 1.0),
        (close7 * delta).sum(axis=1) / (close7.sum(axis=1) + 2.0),
        (close32 * delta).sum(axis=1) / (close32.sum(axis=1) + 2.0),
        (close32 * np.nan_to_num(sel - 3.5)).sum(axis=1) / (close32.sum(axis=1) + 2.0),
    ])


def target_neighbor_groups(R_tr: np.ndarray, y_tr: np.ndarray):
    u_mean = np.nanmean(R_tr, axis=1)
    res = R_tr - u_mean[:, None]
    cent = res - np.nanmean(res, axis=0)
    cov = np.nansum(cent * (y_tr - y_tr.mean())[:, None], axis=0)
    scale = np.sqrt(np.nansum(cent**2, axis=0) * np.isfinite(R_tr).sum(axis=0))
    order = np.argsort(cov / np.maximum(scale, 1.0))
    return [order[-5:], order[-15:], order[-30:], order[:12]]


def build_static_table(cache: TransductiveCache, groups: list[np.ndarray]) -> np.ndarray:
    """Unsupervised / transductive tabular features for all 12,931 users."""
    R = cache.R_all
    lags = cache.lags_all
    obs = cache.obs_all.astype(np.float32)
    occ = compute_occasion_blocks(R, lags, cache.expected12, np.ones(R.shape[1]))
    # Cluster group contexts (8 clusters x 7 features = 56 features)
    grp_feats = [group_context(R, lags, g, cache.expected12) for g in groups]
    # Compact movie-level timing features: same-day surprise & close-30 surprise on top-variance
    # Plus all 99 filled ratings, 99 observed indicators, 12+20 SVD scores, summary block, occasion summaries
    mat = np.column_stack([
        cache.filled12,
        obs,
        cache.scores12,
        cache.scores20,
        cache.summary_block,
        occ[5],
        *grp_feats,
    ])
    return np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_fold_dynamic_features(cache: TransductiveCache, static_all: np.ndarray,
                                tr: np.ndarray, y_tr: np.ndarray,
                                eval_indices: list[np.ndarray], seed: int = 42):
    """
    Leakage-free fold features:
      - 6 ConditionalGaussian features
      - 28 Target-neighbor group features (4 groups x 7 stats)
      - 16 Affinity-weighted multi-scale temporal summaries
      - 1 Collaborative Ridge base prediction
    Computed via 4-fold INNER CV for `tr`, and full-`tr` fit for `eval_indices`.
    """
    n_tr = len(tr)
    n_dyn = 6 + 28 + 16
    dyn_tr = np.zeros((n_tr, n_dyn), dtype=np.float32)
    base_tr = np.zeros(n_tr, dtype=np.float64)

    def _compute_dyn(idx_fit, y_fit, idx_pred):
        cache.cond_gauss.fit_fold(cache.R_all[idx_fit], cache.lags_all[idx_fit], y_fit)
        cg = cache.cond_gauss.predict_features(cache.R_all[idx_pred], cache.lags_all[idx_pred])
        nb_groups = target_neighbor_groups(cache.R_all[idx_fit], y_fit)
        nb = np.column_stack([
            group_context(cache.R_all[idx_pred], cache.lags_all[idx_pred], g, cache.expected12[idx_pred])
            for g in nb_groups
        ])
        _, saff = compute_fold_relevance(cache.R_all[idx_fit], y_fit, cache.factors12.means)
        aff_w = np.abs(saff)
        R_p = cache.R_all[idx_pred]
        obs_p = cache.obs_all[idx_pred]
        u_m = np.nanmean(R_p, axis=1)
        R_dev = np.where(obs_p, R_p - u_m[:, None], 0.0)
        surp = cache.surprises12[idx_pred]
        aff_list = []
        for wt in (obs_p.astype(float), cache.same[idx_pred].astype(float),
                   cache.near_7[idx_pred], cache.near_30[idx_pred]):
            denom = (wt * aff_w[None, :]).sum(axis=1) + 0.5
            aff_list.append(((wt * saff[None, :]) * R_dev).sum(axis=1) / denom)
            aff_list.append(((wt * saff[None, :]) * surp).sum(axis=1) / denom)
            pm = wt * np.maximum(saff, 0.0)[None, :]
            nm = wt * np.maximum(-saff, 0.0)[None, :]
            aff_list.append((pm * R_dev).sum(axis=1) / (pm.sum(axis=1) + 0.3))
            aff_list.append((nm * R_dev).sum(axis=1) / (nm.sum(axis=1) + 0.3))
        aff = np.column_stack(aff_list)
        return np.nan_to_num(np.column_stack([cg, nb, aff]), nan=0.0).astype(np.float32)

    # Inner 4-fold CV for honest training-set dynamic features & ridge base
    inner_kf = KFold(n_splits=4, shuffle=True, random_state=seed)
    for itr, iva in inner_kf.split(tr):
        dyn_tr[iva] = _compute_dyn(tr[itr], y_tr[itr], tr[iva])
        # Fit collaborative ridge on static + dyn_itr (use direct compute for itr)
        sc = StandardScaler()
        X_in_tr = sc.fit_transform(static_all[tr[itr]])
        X_in_va = sc.transform(static_all[tr[iva]])
        rg = Ridge(alpha=4500.0).fit(X_in_tr, y_tr[itr])
        base_tr[iva] = 0.5 * rg.predict(X_in_va) + 0.5 * dyn_tr[iva, 2]  # blend ridge + CG_time

    # Full tr fit for eval_indices (va, te)
    sc_full = StandardScaler()
    X_s_tr = sc_full.fit_transform(static_all[tr])
    rg_full = Ridge(alpha=5000.0).fit(X_s_tr, y_tr)

    dyn_evals = []
    base_evals = []
    for idx_ev in eval_indices:
        d_ev = _compute_dyn(tr, y_tr, idx_ev)
        b_ev = 0.5 * rg_full.predict(sc_full.transform(static_all[idx_ev])) + 0.5 * d_ev[:, 2]
        dyn_evals.append(d_ev)
        base_evals.append(b_ev)

    X_tr_full = np.column_stack([static_all[tr], dyn_tr, base_tr.astype(np.float32)])
    X_ev_fulls = [
        np.column_stack([static_all[idx_ev], d_ev, b_ev.astype(np.float32)])
        for idx_ev, d_ev, b_ev in zip(eval_indices, dyn_evals, base_evals)
    ]
    return X_tr_full, base_tr, X_ev_fulls, base_evals


# ---------------------------------------------------------------------------
# Main 10-fold CV Run
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    d = load_data()
    n_tr = len(d.y_train)
    n_te = len(d.X_test)
    y = d.y_train.values
    folds = get_shared_folds(n_tr, n_splits=10, seed=42)

    R_all = np.vstack([d.X_train.values, d.X_test.values])
    D_all = np.vstack([d.D_train.values, d.D_test.values])
    yd_all = np.concatenate([d.y_date_train.values, d.y_date_test.values])
    idx_te = np.arange(n_tr, n_tr + n_te)

    log("Building TransductiveCache & unsupervised movie clusters...")
    cache = TransductiveCache(R_all, D_all, yd_all)
    basis_norm = cache.factors12.basis / np.maximum(np.linalg.norm(cache.factors12.basis, axis=1, keepdims=True), 0.01)
    km_labels = KMeans(n_clusters=8, n_init=20, random_state=42).fit_predict(basis_norm)
    groups = [np.flatnonzero(km_labels == c) for c in np.unique(km_labels)]
    static_all = build_static_table(cache, groups)
    log(f"Static table shape: {static_all.shape} ({time.time() - t0:.1f}s)")

    # OOF & fold-averaged test predictions
    oof = {k: np.zeros(n_tr) for k in ("base_ridge_cg", "cat_resid", "lgb_resid", "xgb_resid", "lgb_ordinal", "mlp_resid")}
    test_f = {k: np.zeros((10, n_te)) for k in oof}

    SEEDS_GBDT = (42, 1024, 2027)
    SEEDS_MLP = (42, 101, 202, 303, 404)

    for f_idx, (tr, va) in enumerate(folds):
        tf = time.time()
        X_tr, base_tr, [X_va, X_te], [base_va, base_te] = build_fold_dynamic_features(
            cache, static_all, tr, y[tr], [va, idx_te], seed=42 + f_idx
        )
        res_tr = y[tr] - base_tr
        oof["base_ridge_cg"][va] = np.clip(base_va, 1.0, 5.0)
        test_f["base_ridge_cg"][f_idx] = np.clip(base_te, 1.0, 5.0)

        # ---- 1. Multi-seed CatBoost Residual ----
        p_va_c, p_te_c = np.zeros(len(va)), np.zeros(n_te)
        for s in SEEDS_GBDT:
            cb = CatBoostRegressor(
                iterations=900, depth=5, learning_rate=0.025, l2_leaf_reg=16.0,
                subsample=0.8, rsm=0.5, random_seed=s + f_idx,
                thread_count=8, verbose=False, allow_writing_files=False,
            )
            cb.fit(X_tr, res_tr)
            p_va_c += (base_va + cb.predict(X_va)) / len(SEEDS_GBDT)
            p_te_c += (base_te + cb.predict(X_te)) / len(SEEDS_GBDT)
        oof["cat_resid"][va] = np.clip(p_va_c, 1.0, 5.0)
        test_f["cat_resid"][f_idx] = np.clip(p_te_c, 1.0, 5.0)

        # ---- 2. Multi-seed LightGBM Residual ----
        p_va_l, p_te_l = np.zeros(len(va)), np.zeros(n_te)
        for s in SEEDS_GBDT:
            gbm = lgb.LGBMRegressor(
                n_estimators=750, learning_rate=0.02, num_leaves=23, max_depth=6,
                min_child_samples=45, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.40, reg_alpha=2.0, reg_lambda=18.0,
                random_state=s + f_idx, n_jobs=8, verbose=-1,
            )
            gbm.fit(X_tr, res_tr)
            p_va_l += (base_va + gbm.predict(X_va)) / len(SEEDS_GBDT)
            p_te_l += (base_te + gbm.predict(X_te)) / len(SEEDS_GBDT)
        oof["lgb_resid"][va] = np.clip(p_va_l, 1.0, 5.0)
        test_f["lgb_resid"][f_idx] = np.clip(p_te_l, 1.0, 5.0)

        # ---- 3. Multi-seed XGBoost Residual (on full collaborative/relational features!) ----
        p_va_x, p_te_x = np.zeros(len(va)), np.zeros(n_te)
        for s in SEEDS_GBDT:
            xm = xgb.XGBRegressor(
                n_estimators=750, learning_rate=0.02, max_depth=4,
                min_child_weight=25, subsample=0.8, colsample_bytree=0.40,
                reg_alpha=2.0, reg_lambda=18.0, tree_method="hist",
                random_state=s + f_idx, n_jobs=8, verbosity=0,
            )
            xm.fit(X_tr, res_tr)
            p_va_x += (base_va + xm.predict(X_va)) / len(SEEDS_GBDT)
            p_te_x += (base_te + xm.predict(X_te)) / len(SEEDS_GBDT)
        oof["xgb_resid"][va] = np.clip(p_va_x, 1.0, 5.0)
        test_f["xgb_resid"][f_idx] = np.clip(p_te_x, 1.0, 5.0)

        # ---- 4. Cumulative Ordinal LightGBM (4 binary log-loss heads -> E[y]) ----
        p_va_o = np.ones(len(va), dtype=np.float64)
        p_te_o = np.ones(n_te, dtype=np.float64)
        for k in (2, 3, 4, 5):
            yk = (y[tr] >= k).astype(int)
            pk_va, pk_te = np.zeros(len(va)), np.zeros(n_te)
            for s in SEEDS_GBDT[:2]:
                clf = lgb.LGBMClassifier(
                    n_estimators=650, learning_rate=0.02, num_leaves=23, max_depth=6,
                    min_child_samples=45, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.40, reg_alpha=2.0, reg_lambda=18.0,
                    random_state=s + 100 * k + f_idx, n_jobs=8, verbose=-1,
                )
                clf.fit(X_tr, yk)
                pk_va += clf.predict_proba(X_va)[:, 1] / 2.0
                pk_te += clf.predict_proba(X_te)[:, 1] / 2.0
            p_va_o += pk_va
            p_te_o += pk_te
        oof["lgb_ordinal"][va] = np.clip(p_va_o, 1.0, 5.0)
        test_f["lgb_ordinal"][f_idx] = np.clip(p_te_o, 1.0, 5.0)

        # ---- 5. Multi-seed Regularized MLP Residual (Neural Net) ----
        sc_m = StandardScaler()
        Xm_tr = np.clip(sc_m.fit_transform(X_tr), -4.5, 4.5)
        Xm_va = np.clip(sc_m.transform(X_va), -4.5, 4.5)
        Xm_te = np.clip(sc_m.transform(X_te), -4.5, 4.5)
        p_va_m, p_te_m = np.zeros(len(va)), np.zeros(n_te)
        for s in SEEDS_MLP:
            mlp = MLPRegressor(
                hidden_layer_sizes=(128, 64), activation="relu", alpha=8.0,
                batch_size=128, learning_rate_init=1e-3, max_iter=60,
                early_stopping=True, validation_fraction=0.15, n_iter_no_change=8,
                random_state=s + f_idx,
            )
            mlp.fit(Xm_tr, res_tr)
            p_va_m += (base_va + mlp.predict(Xm_va)) / len(SEEDS_MLP)
            p_te_m += (base_te + mlp.predict(Xm_te)) / len(SEEDS_MLP)
        oof["mlp_resid"][va] = np.clip(p_va_m, 1.0, 5.0)
        test_f["mlp_resid"][f_idx] = np.clip(p_te_m, 1.0, 5.0)

        log(
            f"Fold {f_idx+1:2d}/10 ({time.time()-tf:4.1f}s) | "
            f"Base={rmse(y[va], oof['base_ridge_cg'][va]):.4f} | "
            f"Cat={rmse(y[va], oof['cat_resid'][va]):.4f} | "
            f"LGB={rmse(y[va], oof['lgb_resid'][va]):.4f} | "
            f"XGB={rmse(y[va], oof['xgb_resid'][va]):.4f} | "
            f"Ord={rmse(y[va], oof['lgb_ordinal'][va]):.4f} | "
            f"MLP={rmse(y[va], oof['mlp_resid'][va]):.4f}"
        )

    log("\n============= STEPS B & C SUMMARY (10-fold CV, seed=42) =============")
    for name, arr in oof.items():
        log(f"  {name:18s} : OOF RMSE = {rmse(y, arr):.6f}")
        np.save(STAGE_DIR / f"oof_{name}.npy", arr)
        np.save(STAGE_DIR / f"test_{name}.npy", test_f[name].mean(axis=0))
    log("=====================================================================")
    log(f"Done in {time.time()-t0:.1f}s. Saved to {STAGE_DIR}")


if __name__ == "__main__":
    main()
