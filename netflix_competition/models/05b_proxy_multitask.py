"""
05b_proxy_multitask.py
======================
Upgraded Multi-Task Proxy-Film Transfer Learning (~60,000+ training rows/fold!).

For each outer fold (9,000 train users), we identify the top-10 auxiliary movies
most correlated with Miss Congeniality (strictly on the training fold).
We construct query-relative features (so column k always means "k-th closest
movie to the queried film", whether the query is Miss Congeniality OR a proxy
movie like The Wedding Planner / Two Weeks Notice / Sweet Home Alabama!),
masking out the queried movie's own rating & date.

We fit THREE diverse learners on the combined ~60,000-row multi-task dataset
(target weight = 3.0, proxy weight = 1.0):
  1. proxy_cat      : Multi-seed CatBoost predicting query-specific ridge residuals
  2. proxy_lgb      : Multi-seed LightGBM predicting query-specific ridge residuals
  3. proxy_lgb_ord  : Cumulative Ordinal LightGBM (4 binary log-loss heads on all
                      ~60,000 multi-task rows -> E[y] = 1 + sum P(y >= k))!

Saves OOF & test predictions to netflix_competition/models/stage_s42/.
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


class MovieQueries:
    """Query-relative representation so target & proxy films share identical feature semantics."""

    def fit(self, R_tr: np.ndarray, y_tr: np.ndarray, R_all_unsup: np.ndarray):
        # Transductive movie means on all 12,931 users (unsupervised)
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
        gap = D[:, order] - query_day[:, None]
        same = (gap == 0) & seen
        close7 = np.where(seen, np.exp(-np.abs(gap) / 7.0), 0.0)
        close45 = np.where(seen, np.exp(-np.abs(gap) / 45.0), 0.0)
        n = seen.sum(axis=1)
        user_bias = np.nansum(delta, axis=1) / (n + 4.0)
        surprise = np.nan_to_num(delta - user_bias[:, None])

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
        return linear, np.nan_to_num(tree, nan=0.0).astype(np.float32)

    def fit_query(self, R: np.ndarray, D: np.ndarray, yd: np.ndarray, y: np.ndarray, query: int):
        linear, _ = self.views(R, D, yd, query)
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

    def transform(self, R: np.ndarray, D: np.ndarray, yd: np.ndarray, query: int):
        linear, tree = self.views(R, D, yd, query)
        base = np.clip(self.intercept_ + (linear - self.mean_) @ self.coef_, 1.0, 5.0)
        return base, np.column_stack([tree, base.astype(np.float32)])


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

    oof = {k: np.zeros(n_tr) for k in ("proxy_cat", "proxy_lgb", "proxy_lgb_ord")}
    test_f = {k: np.zeros((10, n_te)) for k in oof}

    N_PROXIES = 10
    PROXY_FRAC = 0.65
    TARGET_W = 3.2

    for f_idx, (tr, va) in enumerate(folds):
        tf = time.time()
        rng = np.random.default_rng(42 + f_idx)
        R_tr, D_tr, yd_tr, y_tr = R_tr_all[tr], D_tr_all[tr], yd_tr_all[tr], y[tr]
        R_va, D_va, yd_va = R_tr_all[va], D_tr_all[va], yd_tr_all[va]

        views, resids, y_raws, weights = [], [], [], []
        for fit_i, eval_i in KFold(3, shuffle=True, random_state=42 + f_idx).split(R_tr):
            mq = MovieQueries().fit(R_tr[fit_i], y_tr[fit_i], R_all_unsup)
            for q in [99, *mq.order[99][:N_PROXIES]]:
                labels = y_tr if q == 99 else R_tr[:, q]
                if q == 99:
                    fr, er = fit_i, eval_i
                else:
                    fr = fit_i[np.isfinite(labels[fit_i])]
                    er = eval_i[np.isfinite(labels[eval_i]) & (rng.random(len(eval_i)) < PROXY_FRAC)]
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

        # Full-tr target query transform for va & te
        mq_full = MovieQueries().fit(R_tr, y_tr, R_all_unsup)
        mq_full.fit_query(R_tr, D_tr, yd_tr, y_tr, 99)
        base_va, X_va = mq_full.transform(R_va, D_va, yd_va, 99)
        base_te, X_te = mq_full.transform(R_te, D_te, yd_te, 99)

        # 1. Multi-seed Proxy CatBoost
        p_va_c, p_te_c = np.zeros(len(va)), np.zeros(n_te)
        for s in (42, 1024):
            cb = CatBoostRegressor(
                iterations=1050, depth=5, learning_rate=0.035, l2_leaf_reg=16.0,
                subsample=0.8, random_seed=s + f_idx, thread_count=8,
                verbose=False, allow_writing_files=False,
            )
            cb.fit(X_mt, r_mt, sample_weight=w_mt)
            p_va_c += (base_va + cb.predict(X_va)) / 2.0
            p_te_c += (base_te + cb.predict(X_te)) / 2.0
        oof["proxy_cat"][va] = np.clip(p_va_c, 1.0, 5.0)
        test_f["proxy_cat"][f_idx] = np.clip(p_te_c, 1.0, 5.0)

        # 2. Multi-seed Proxy LightGBM
        p_va_l, p_te_l = np.zeros(len(va)), np.zeros(n_te)
        for s in (42, 1024):
            gbm = lgb.LGBMRegressor(
                n_estimators=900, learning_rate=0.025, num_leaves=31, max_depth=6,
                min_child_samples=60, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.50, reg_alpha=3.0, reg_lambda=20.0,
                random_state=s + f_idx, n_jobs=8, verbose=-1,
            )
            gbm.fit(X_mt, r_mt, sample_weight=w_mt)
            p_va_l += (base_va + gbm.predict(X_va)) / 2.0
            p_te_l += (base_te + gbm.predict(X_te)) / 2.0
        oof["proxy_lgb"][va] = np.clip(p_va_l, 1.0, 5.0)
        test_f["proxy_lgb"][f_idx] = np.clip(p_te_l, 1.0, 5.0)

        # 3. Cumulative Ordinal Proxy LightGBM (trained on all ~60,000 multi-task rows!)
        p_va_o = np.ones(len(va), dtype=np.float64)
        p_te_o = np.ones(n_te, dtype=np.float64)
        for k in (2, 3, 4, 5):
            yk = (y_mt >= k).astype(int)
            clf = lgb.LGBMClassifier(
                n_estimators=750, learning_rate=0.025, num_leaves=31, max_depth=6,
                min_child_samples=60, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.50, reg_alpha=3.0, reg_lambda=20.0,
                random_state=42 + 100 * k + f_idx, n_jobs=8, verbose=-1,
            )
            clf.fit(X_mt, yk, sample_weight=w_mt)
            p_va_o += clf.predict_proba(X_va)[:, 1]
            p_te_o += clf.predict_proba(X_te)[:, 1]
        oof["proxy_lgb_ord"][va] = np.clip(p_va_o, 1.0, 5.0)
        test_f["proxy_lgb_ord"][f_idx] = np.clip(p_te_o, 1.0, 5.0)

        log(
            f"Fold {f_idx+1:2d}/10 ({time.time()-tf:4.1f}s, mt_rows={len(X_mt)}) | "
            f"ProxyCat={rmse(y[va], oof['proxy_cat'][va]):.4f} | "
            f"ProxyLGB={rmse(y[va], oof['proxy_lgb'][va]):.4f} | "
            f"ProxyOrd={rmse(y[va], oof['proxy_lgb_ord'][va]):.4f}"
        )

    log("\n=========== PROXY MULTI-TASK SUMMARY (10-fold CV) ===========")
    for name, arr in oof.items():
        log(f"  {name:18s} : OOF RMSE = {rmse(y, arr):.6f}")
        np.save(STAGE_DIR / f"oof_{name}.npy", arr)
        np.save(STAGE_DIR / f"test_{name}.npy", test_f[name].mean(axis=0))
    log(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
