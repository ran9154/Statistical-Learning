"""
10_bellkor_proxy_multitask.py
=============================
Upgraded Multi-Task Proxy-Film Transfer with BellKor Exact-Day + Onboarding
features AND 100% proxy coverage (~95,000+ training rows per fold!).

Key upgrades over 05b_proxy_multitask.py:
  1. For EVERY query movie q (10 proxy movies + Miss Congeniality):
     - Adds exact-day query-movie bias b_q(query_day) (computed strictly on
       fitting users, NEVER leaking eval/val/test labels!).
     - Adds query onboarding flag (query_day == min_date) + log1p(days_since_first)
       + log1p(query_day_volume)!
  2. Uses 100% of observed proxy ratings on tr (~95,000 rows/fold instead of 61k).
  3. Trains THREE new high-diversity multi-task models:
     - bk_proxy_cat     : Multi-seed CatBoost residual on BellKor proxy ridge
     - bk_proxy_xgb     : Multi-seed XGBoost residual on BellKor proxy ridge (NEW!)
     - bk_proxy_cat_ord : Cumulative Ordinal CatBoost on all ~95k rows (NEW!)

Saves OOF & test predictions to netflix_competition/models/stage_s42/.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.linalg import cho_factor, cho_solve
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import get_shared_folds  # noqa: E402

STAGE_DIR = ROOT / "models" / "stage_s42"
STAGE_DIR.mkdir(parents=True, exist_ok=True)


def log(msg=""):
    print(msg, flush=True)


class BellKorMovieQueries:
    """Query-relative representation + exact-day residual & onboarding context."""

    def fit(self, R_tr: np.ndarray, y_tr: np.ndarray, R_all_unsup: np.ndarray):
        self.means = np.nanmean(R_all_unsup, axis=0)
        joint = np.column_stack([R_tr, y_tr])
        self.query_means = np.nanmean(joint, axis=0)
        user_bias = np.nanmean(R_tr - self.means, axis=1)
        centered = joint - self.query_means - user_bias[:, None]
        mask = np.isfinite(centered).astype(float)
        val = np.nan_to_num(centered)
        shared_ss = (val**2).T @ mask
        shared = mask.T @ mask
        aff = (val.T @ val) / np.sqrt(np.maximum(shared_ss * shared_ss.T, 1.0))
        self.affinities = aff[:, :99] * (shared[:, :99] / (shared[:, :99] + 150.0))
        self.order = []
        for q, corr in enumerate(self.affinities):
            choices = np.arange(99)
            choices = choices[choices != q]
            self.order.append(choices[np.argsort(-corr[choices])])
        return self

    def views(self, R: np.ndarray, D: np.ndarray, yd: np.ndarray, query: int):
        query_day = yd if query == 99 else D[:, query]
        order = self.order[query]
        r = R[:, order]
        seen = np.isfinite(r)
        delta = r - self.means[order]
        d_ord = D[:, order]
        gap = d_ord - query_day[:, None]
        same = (gap == 0) & seen
        close7 = np.where(seen, np.exp(-np.abs(gap) / 7.0), 0.0)
        close45 = np.where(seen, np.exp(-np.abs(gap) / 45.0), 0.0)
        n = seen.sum(axis=1)
        user_bias = np.nansum(delta, axis=1) / (n + 4.0)
        surprise = np.nan_to_num(delta - user_bias[:, None])

        # Onboarding context relative to query_day (using only non-query dates!)
        min_d = np.nanmin(d_ord, axis=1)
        is_onb = (query_day <= min_d).astype(float)
        days_from_first = np.maximum(query_day - min_d, 0.0)

        linear = np.column_stack([
            np.nan_to_num(delta),
            0.65 * seen,
            0.85 * close45 * surprise,
            0.50 * same,
            0.50 * np.maximum(-surprise, 0.0),
        ])

        stats = [
            query_day,
            np.full(len(R), self.query_means[query]),
            user_bias,
            np.nanstd(r, axis=1),
            np.log1p(n),
            is_onb,
            np.log1p(days_from_first),
        ]
        corr = self.affinities[query, order]
        for positions in (np.arange(len(order)), np.arange(5), np.arange(16), np.arange(len(order) - 12, len(order))):
            vals = r[:, positions]
            obs = seen[:, positions]
            for wt in (obs, close45[:, positions]):
                cnt = wt.sum(axis=1)
                stats.extend([
                    np.log1p(cnt),
                    (wt * surprise[:, positions]).sum(axis=1) / (3.0 + cnt),
                ])
                stats.extend((wt * (vals == v)).sum(axis=1) / (3.0 + cnt) for v in range(1, 6))

        affinity = np.broadcast_to(corr, r.shape)
        nearest = np.argsort(np.where(seen, -(corr + 0.10 * close45), np.inf), axis=1)[:, :12]
        neighbor = [np.take_along_axis(v, nearest, axis=1) for v in (r, close45, affinity)]
        day_mass = (same * np.nan_to_num(r)).sum(axis=1)
        stats.extend([
            same.sum(axis=1),
            day_mass / (same.sum(axis=1) + 1.0),
            (close7 * surprise).sum(axis=1) / (close7.sum(axis=1) + 2.0),
            (np.where(seen, gap < 0, False)).sum(axis=1) / np.maximum(n, 1),
        ])
        tree = np.column_stack([*stats, *neighbor, r[:, :15], close45[:, :15], r[:, -6:]])
        return linear, np.nan_to_num(tree, nan=0.0).astype(np.float32), query_day

    def fit_query(self, R: np.ndarray, D: np.ndarray, yd: np.ndarray, y: np.ndarray, query: int):
        linear, _, qday = self.views(R, D, yd, query)
        self.mean_ = linear.mean(axis=0)
        centered = linear - self.mean_
        self.intercept_ = float(np.mean(y))
        gram = centered.T @ centered
        gram.flat[:: len(gram) + 1] += max(20.0, 0.055 * len(y))
        self.coef_ = cho_solve(
            cho_factor(gram, check_finite=False),
            centered.T @ (y - self.intercept_),
            check_finite=False,
        )
        # Fit empirical-Bayes exact-day residual map on fitting users ONLY!
        pred_fit = np.clip(self.intercept_ + centered @ self.coef_, 1.0, 5.0)
        res_fit = y - pred_fit
        g = pd.Series(res_fit).groupby(qday).agg(["sum", "count"])
        self.day_bias_ = (g["sum"] / (g["count"] + 65.0))
        self.day_vol_ = np.log1p(g["count"])

    def transform(self, R: np.ndarray, D: np.ndarray, yd: np.ndarray, query: int):
        linear, tree, qday = self.views(R, D, yd, query)
        raw_base = np.clip(self.intercept_ + (linear - self.mean_) @ self.coef_, 1.0, 5.0)
        d_bias = pd.Series(qday).map(self.day_bias_).fillna(0.0).values
        d_vol = pd.Series(qday).map(self.day_vol_).fillna(0.0).values
        base = np.clip(raw_base + d_bias, 1.0, 5.0)
        return base, np.column_stack([tree, raw_base.astype(np.float32), d_bias.astype(np.float32), d_vol.astype(np.float32), base.astype(np.float32)])


def main():
    t0 = time.time()
    d = load_data()
    n_tr, n_te = len(d.y_train), len(d.X_test)
    y = d.y_train.values
    folds = get_shared_folds(n_tr, n_splits=10, seed=42)

    R_tr_all, R_te = d.X_train.values, d.X_test.values
    D_tr_all, D_te = d.D_train.values, d.D_test.values
    yd_tr_all, yd_te = d.y_date_train.values, d.y_date_test.values
    R_all_unsup = np.vstack([R_tr_all, R_te])

    models = ("bk_proxy_cat", "bk_proxy_xgb", "bk_proxy_cat_ord")
    oof = {k: np.zeros(n_tr) for k in models}
    test_f = {k: np.zeros((10, n_te)) for k in models}

    N_PROXIES = 10
    TARGET_W = 3.5

    for f_idx, (tr, va) in enumerate(folds):
        tf = time.time()
        R_tr, D_tr, yd_tr, y_tr = R_tr_all[tr], D_tr_all[tr], yd_tr_all[tr], y[tr]
        R_va, D_va, yd_va = R_tr_all[va], D_tr_all[va], yd_tr_all[va]

        views, resids, y_raws, weights = [], [], [], []
        for fit_i, eval_i in KFold(3, shuffle=True, random_state=42 + f_idx).split(R_tr):
            mq = BellKorMovieQueries().fit(R_tr[fit_i], y_tr[fit_i], R_all_unsup)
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

        X_mt = np.vstack(views)
        r_mt = np.concatenate(resids)
        y_mt = np.concatenate(y_raws)
        w_mt = np.concatenate(weights)

        mq_full = BellKorMovieQueries().fit(R_tr, y_tr, R_all_unsup)
        mq_full.fit_query(R_tr, D_tr, yd_tr, y_tr, 99)
        base_va, X_va = mq_full.transform(R_va, D_va, yd_va, 99)
        base_te, X_te = mq_full.transform(R_te, D_te, yd_te, 99)

        # 1. BellKor Proxy CatBoost (2 seeds)
        p_va_c, p_te_c = np.zeros(len(va)), np.zeros(n_te)
        for s in (42, 1024):
            cb = CatBoostRegressor(
                iterations=1150, depth=5, learning_rate=0.035, l2_leaf_reg=18.0,
                subsample=0.8, random_seed=s + f_idx, thread_count=8,
                verbose=False, allow_writing_files=False,
            )
            cb.fit(X_mt, r_mt, sample_weight=w_mt)
            p_va_c += (base_va + cb.predict(X_va)) / 2.0
            p_te_c += (base_te + cb.predict(X_te)) / 2.0
        oof["bk_proxy_cat"][va] = np.clip(p_va_c, 1.0, 5.0)
        test_f["bk_proxy_cat"][f_idx] = np.clip(p_te_c, 1.0, 5.0)

        # 2. BellKor Proxy XGBoost (2 seeds, NEW family!)
        p_va_x, p_te_x = np.zeros(len(va)), np.zeros(n_te)
        for s in (42, 1024):
            xm = xgb.XGBRegressor(
                n_estimators=950, learning_rate=0.025, max_depth=4,
                min_child_weight=50, subsample=0.8, colsample_bytree=0.50,
                reg_alpha=3.0, reg_lambda=25.0, tree_method="hist",
                random_state=s + f_idx, n_jobs=8, verbosity=0,
            )
            xm.fit(X_mt, r_mt, sample_weight=w_mt)
            p_va_x += (base_va + xm.predict(X_va)) / 2.0
            p_te_x += (base_te + xm.predict(X_te)) / 2.0
        oof["bk_proxy_xgb"][va] = np.clip(p_va_x, 1.0, 5.0)
        test_f["bk_proxy_xgb"][f_idx] = np.clip(p_te_x, 1.0, 5.0)

        # 3. BellKor Cumulative Ordinal Proxy CatBoost (4 heads on all ~95k rows!)
        p_va_o = np.ones(len(va), dtype=np.float64)
        p_te_o = np.ones(n_te, dtype=np.float64)
        for k in (2, 3, 4, 5):
            yk = (y_mt >= k).astype(int)
            clf = CatBoostClassifier(
                iterations=850, depth=5, learning_rate=0.035, l2_leaf_reg=18.0,
                subsample=0.8, random_seed=42 + 100 * k + f_idx, thread_count=8,
                verbose=False, allow_writing_files=False,
            )
            clf.fit(X_mt, yk, sample_weight=w_mt)
            p_va_o += clf.predict_proba(X_va)[:, 1]
            p_te_o += clf.predict_proba(X_te)[:, 1]
        oof["bk_proxy_cat_ord"][va] = np.clip(p_va_o, 1.0, 5.0)
        test_f["bk_proxy_cat_ord"][f_idx] = np.clip(p_te_o, 1.0, 5.0)

        log(
            f"Fold {f_idx+1:2d}/10 ({time.time()-tf:4.1f}s, mt_rows={len(X_mt)}) | "
            f"BKProxyCat={rmse(y[va], oof['bk_proxy_cat'][va]):.4f} | "
            f"BKProxyXGB={rmse(y[va], oof['bk_proxy_xgb'][va]):.4f} | "
            f"BKProxyCatO={rmse(y[va], oof['bk_proxy_cat_ord'][va]):.4f}"
        )

    log("\n=========== BELLKOR PROXY MULTI-TASK SUMMARY (10-fold CV) ===========")
    for name in models:
        log(f"  {name:18s} : OOF RMSE = {rmse(y, oof[name]):.6f}")
        np.save(STAGE_DIR / f"oof_{name}.npy", oof[name])
        np.save(STAGE_DIR / f"test_{name}.npy", test_f[name].mean(axis=0))
    log(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
