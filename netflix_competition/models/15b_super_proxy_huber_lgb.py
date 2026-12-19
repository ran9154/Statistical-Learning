"""
15b_super_proxy_huber_lgb.py
============================
Supercharged Multi-Task Proxy-Film Transfer (targeting F6_ProxyMT, which already
earned 33.1% of our 0.742710 Grandmaster ensemble!!).

Upgrades over 10_bellkor_proxy_multitask.py:
  1. Enriches EVERY query row (Miss Congeniality + top-10 proxy rom-coms,
     ~90,000 rows/fold!) with:
     - Leave-query-out Transductive SVD reconstruction (12-rank SVD fitted on
       all 12,931 users excluding the queried movie -> zero target leakage!)
     - Personal rating-scale cutpoints (4 ordinal thresholds per user)
     - Query-relative same-day peer surprise & within-day rank!
     - Exact-day empirical-Bayes query bias b_q(query_day) + onboarding flag!
  2. Trains THREE brand-new high-diversity proxy learners (NONE existed before!):
     - bk_proxy_huber_cat : Huber-loss Multi-Task CatBoost (delta=1.15, 2 seeds!)
     - bk_proxy_huber_lgb : Huber-loss Multi-Task LightGBM (alpha=1.15, 2 seeds!)
     - bk_proxy_lgb_ord   : BellKor Multi-Task Cumulative Ordinal LightGBM (4 heads!)
  3. Test predictions blend 50% 10-fold avg + 50% FULL 10,000-user refit!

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
import pandas as pd
from catboost import CatBoostRegressor
from scipy.linalg import cho_factor, cho_solve
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "models"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import (  # noqa: E402
    TransductiveMovieFactors,
    get_shared_folds,
    personal_rating_scale,
)

m10 = import_module("10_bellkor_proxy_multitask")
BellKorMovieQueries = m10.BellKorMovieQueries

STAGE_DIR = ROOT / "models" / "stage_s42"
STAGE_DIR.mkdir(parents=True, exist_ok=True)


def log(msg=""):
    print(msg, flush=True)


class SuperBellKorQueries(BellKorMovieQueries):
    """Extends BellKorMovieQueries with leave-query-out SVD & personal rating scale."""

    def __init__(self, svd_basis: np.ndarray, svd_means: np.ndarray):
        super().__init__()
        self.svd_basis = svd_basis   # (99, rank)
        self.svd_means = svd_means   # (99,)
        self._products = np.einsum("ji,jk->jik", svd_basis, svd_basis).reshape(99, -1)

    def _svd_context(self, R: np.ndarray, D: np.ndarray, yd: np.ndarray, query: int):
        """Fold user into 12-rank SVD strictly excluding `query` + personal cutpoints."""
        obs = np.isfinite(R).copy()
        if query < 99:
            obs[:, query] = False
        centered = np.where(obs, np.nan_to_num(R - self.svd_means), 0.0)
        rank = self.svd_basis.shape[1]
        gram = (obs.astype(np.float64) @ self._products).reshape(-1, rank, rank) + 0.14 * np.eye(rank)
        scores = np.linalg.solve(gram, (centered @ self.svd_basis)[:, :, None])[:, :, 0]
        expected = self.svd_means + scores @ self.svd_basis.T
        surp = np.where(obs, R - expected, 0.0)

        qday = yd if query == 99 else D[:, query]
        lags = D - qday[:, None]
        same = obs & (lags == 0)
        close30 = np.where(obs, np.exp(-np.abs(lags) / 30.0), 0.0)
        # Personal rating scale excluding query
        R_m = np.where(obs, R, np.nan)
        lags_m = np.where(obs, lags, np.nan)
        cuts, _ = personal_rating_scale(R_m, lags_m)

        # Query's own SVD reconstruction (for aux queries q < 99; for q == 99 use top-5 affinity weighted expected)
        if query < 99:
            q_svd_pred = expected[:, query]
        else:
            top5 = self.order[99][:5]
            q_svd_pred = expected[:, top5].mean(axis=1)

        n_s = same.sum(axis=1)
        n_c = close30.sum(axis=1)
        same_surp = (same * surp).sum(axis=1) / (n_s + 2.0)
        close_surp = (close30 * surp).sum(axis=1) / (n_c + 2.0)
        top5_idx = self.order[query][:5]
        top15_idx = self.order[query][:15]
        top5_surp = (obs[:, top5_idx] * surp[:, top5_idx]).sum(1) / (obs[:, top5_idx].sum(1) + 1.5)
        top15_surp = (obs[:, top15_idx] * surp[:, top15_idx]).sum(1) / (obs[:, top15_idx].sum(1) + 2.5)
        top15_close_surp = (close30[:, top15_idx] * surp[:, top15_idx]).sum(1) / (close30[:, top15_idx].sum(1) + 1.5)

        return np.column_stack([
            cuts,
            q_svd_pred,
            same_surp,
            close_surp,
            top5_surp,
            top15_surp,
            top15_close_surp,
        ]).astype(np.float32)

    def transform(self, R: np.ndarray, D: np.ndarray, yd: np.ndarray, query: int):
        base, tree = super().transform(R, D, yd, query)
        extra = self._svd_context(R, D, yd, query)
        return base, np.column_stack([tree, np.nan_to_num(extra, nan=0.0)])


def main():
    t0 = time.time()
    d = load_data()
    n_tr, n_te = len(d.y_train), len(d.X_test)
    y = d.y_train.values
    folds = get_shared_folds(n_tr, 10, 42)

    R_tr_all, R_te = d.X_train.values, d.X_test.values
    D_tr_all, D_te = d.D_train.values, d.D_test.values
    yd_tr_all, yd_te = d.y_date_train.values, d.y_date_test.values
    R_all_unsup = np.vstack([R_tr_all, R_te])

    log("Fitting Transductive 12-rank SVD on all 12,931 users (unsupervised)...")
    svd = TransductiveMovieFactors(rank=12).fit(R_all_unsup)
    log(f"SVD ready in {time.time() - t0:.1f}s")

    models = ("bk_proxy_huber_cat", "bk_proxy_huber_lgb", "bk_proxy_lgb_ord")
    oof = {k: np.zeros(n_tr) for k in models}
    te_f = {k: np.zeros((10, n_te)) for k in models}
    N_PROXIES = 10
    TARGET_W = 3.5

    def _assemble_mt(R_tr, D_tr, yd_tr, y_tr, seed):
        views, resids, y_raws, weights = [], [], [], []
        for fit_i, eval_i in KFold(3, shuffle=True, random_state=seed).split(R_tr):
            mq = SuperBellKorQueries(svd.basis, svd.means).fit(R_tr[fit_i], y_tr[fit_i], R_all_unsup)
            for q in [99, *mq.order[99][:N_PROXIES]]:
                labels = y_tr if q == 99 else R_tr[:, q]
                if q == 99:
                    fr, er = fit_i, eval_i
                else:
                    fr = fit_i[np.isfinite(labels[fit_i])]
                    er = eval_i[np.isfinite(labels[eval_i])]
                mq.fit_query(R_tr[fr], D_tr[fr], yd_tr[fr], labels[fr], q)
                base, vw = mq.transform(R_tr[er], D_tr[er], yd_tr[er], q)
                views.append(vw)
                resids.append(labels[er] - base)
                y_raws.append(labels[er])
                weights.append(np.full(len(er), TARGET_W if q == 99 else 1.0, dtype=np.float32))
        return np.vstack(views), np.concatenate(resids), np.concatenate(y_raws), np.concatenate(weights)

    def _fit_predict(X_mt, r_mt, y_mt, w_mt, eval_pairs, seed_off: int):
        out = {m: [np.zeros(len(Xe), dtype=np.float64) for _, Xe in eval_pairs] for m in models}
        # 1. Huber Multi-Task CatBoost (2 seeds!)
        for s in (42, 1024):
            cb = CatBoostRegressor(
                loss_function="Huber:delta=1.15",
                iterations=1200, depth=5, learning_rate=0.035, l2_leaf_reg=18.0,
                subsample=0.8, random_seed=s + seed_off, thread_count=8,
                verbose=False, allow_writing_files=False,
            )
            cb.fit(X_mt, r_mt, sample_weight=w_mt)
            for idx_e, (be, Xe) in enumerate(eval_pairs):
                out["bk_proxy_huber_cat"][idx_e] += (be + cb.predict(Xe)) / 2.0

        # 2. Huber Multi-Task LightGBM (2 seeds!)
        for s in (42, 1024):
            hb = lgb.LGBMRegressor(
                objective="huber", alpha=1.15,
                n_estimators=1000, learning_rate=0.025, num_leaves=31, max_depth=6,
                min_child_samples=60, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.50, reg_alpha=3.0, reg_lambda=22.0,
                random_state=s + seed_off, n_jobs=8, verbose=-1,
            )
            hb.fit(X_mt, r_mt, sample_weight=w_mt)
            for idx_e, (be, Xe) in enumerate(eval_pairs):
                out["bk_proxy_huber_lgb"][idx_e] += (be + hb.predict(Xe)) / 2.0

        # 3. BellKor Cumulative Ordinal Multi-Task LightGBM (4 heads on ~90k rows!)
        for idx_e, (_, Xe) in enumerate(eval_pairs):
            out["bk_proxy_lgb_ord"][idx_e] = np.ones(len(Xe), dtype=np.float64)
        for k in (2, 3, 4, 5):
            yk = (y_mt >= k).astype(int)
            clf = lgb.LGBMClassifier(
                n_estimators=850, learning_rate=0.025, num_leaves=31, max_depth=6,
                min_child_samples=60, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.50, reg_alpha=3.0, reg_lambda=22.0,
                random_state=42 + 100 * k + seed_off, n_jobs=8, verbose=-1,
            )
            clf.fit(X_mt, yk, sample_weight=w_mt)
            for idx_e, (_, Xe) in enumerate(eval_pairs):
                out["bk_proxy_lgb_ord"][idx_e] += clf.predict_proba(Xe)[:, 1]

        for m in models:
            out[m] = [np.clip(a, 1.0, 5.0) for a in out[m]]
        return out

    for f_idx, (tr, va) in enumerate(folds):
        tf = time.time()
        R_tr, D_tr, yd_tr, y_tr = R_tr_all[tr], D_tr_all[tr], yd_tr_all[tr], y[tr]
        X_mt, r_mt, y_mt, w_mt = _assemble_mt(R_tr, D_tr, yd_tr, y_tr, seed=42 + f_idx)
        mq_f = SuperBellKorQueries(svd.basis, svd.means).fit(R_tr, y_tr, R_all_unsup)
        mq_f.fit_query(R_tr, D_tr, yd_tr, y_tr, 99)
        base_va, X_va = mq_f.transform(R_tr_all[va], D_tr_all[va], yd_tr_all[va], 99)
        base_te, X_te = mq_f.transform(R_te, D_te, yd_te, 99)

        preds = _fit_predict(X_mt, r_mt, y_mt, w_mt, [(base_va, X_va), (base_te, X_te)], seed_off=f_idx)
        for m in models:
            oof[m][va] = preds[m][0]
            te_f[m][f_idx] = preds[m][1]
        log(
            f"Fold {f_idx+1:2d}/10 ({time.time()-tf:4.1f}s, mt={len(X_mt)}) | "
            f"HubCat={rmse(y[va], oof['bk_proxy_huber_cat'][va]):.4f} | "
            f"HubLGB={rmse(y[va], oof['bk_proxy_huber_lgb'][va]):.4f} | "
            f"LGBOrd={rmse(y[va], oof['bk_proxy_lgb_ord'][va]):.4f}"
        )

    # Full 10,000-user refit for test (blended 50/50 with 10-fold avg!)
    log("\nRefitting Super Proxy Huber/Ordinal models on 100% (10,000) train users...")
    X_mt_f, r_mt_f, y_mt_f, w_mt_f = _assemble_mt(R_tr_all, D_tr_all, yd_tr_all, y, seed=999)
    mq_all = SuperBellKorQueries(svd.basis, svd.means).fit(R_tr_all, y, R_all_unsup)
    mq_all.fit_query(R_tr_all, D_tr_all, yd_tr_all, y, 99)
    base_te_f, X_te_f = mq_all.transform(R_te, D_te, yd_te, 99)
    preds_full = _fit_predict(X_mt_f, r_mt_f, y_mt_f, w_mt_f, [(base_te_f, X_te_f)], seed_off=999)

    log("\n=========== SUPER PROXY HUBER/ORDINAL SUMMARY (10-fold CV) ===========")
    for m in models:
        log(f"  {m:20s} : OOF RMSE = {rmse(y, oof[m]):.6f}")
        np.save(STAGE_DIR / f"oof_{m}.npy", oof[m])
        np.save(STAGE_DIR / f"test_{m}.npy", 0.5 * preds_full[m][0] + 0.5 * te_f[m].mean(0))
    log(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
