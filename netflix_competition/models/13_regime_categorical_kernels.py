"""
13_regime_categorical_kernels.py
================================
Breakthrough A: Hierarchical Regime-Adapted + Full-Categorical + Signed-Lag
Exact-Day Kernels.

Directly fixes BOTH major structural gaps uncovered by 12_deep_residual_audit.py:
  1. Onboarding (Day 0, 43.3%, RMSE 0.783) vs Returning (Day > 0, 56.7%, RMSE 0.710)
     have dramatically different movie/same-day correlations (e.g. Patch Adams same-day:
     0.134 vs 0.308; Saving Private Ryan: -0.098 vs +0.070; Sweet Home Alabama other:
     0.304 vs 0.397).
     -> Daumé Hierarchical Domain-Adaptation Product Kernel (strictly PSD!):
            K_total = K_base * (1 + beta * I(onb_u == onb_v)) + w_day * I(yd_u == yd_v)
        Shares strength across all 9,000 users while letting Day-0 and Day>0 learn
        their own distinct similarity geometry!
  2. Residual audit showed 1-star indicators (Good Will Hunting -0.028, Pretty Woman -0.021)
     and lag direction (before vs after) still carried uncaptured signal.
     -> Adds full 5-star categorical one-hot blocks I(r == 1..5) + signed lag blocks
        I(lags < 0) and I(lags > 0) + explicit onboarding regime indicators!

Produces FOUR diverse, super-strong kernel models (10-fold CV, seed=42, plus
50/50 10-fold + 100%-data refit for test predictions):
  1. regime_cat_rbf     : Regime-Adapted Full-Categorical RBF+Poly2 + Exact-Day
  2. regime_cat_mat     : Regime-Adapted Full-Categorical Matérn-3/2 + Exact-Day
  3. regime_cat_ord     : Regime-Adapted Cumulative Ordinal Kernel (reused Cholesky!)
  4. regime_pure_cat    : Pure Categorical/Ordinal/Timing Kernel (NO SVD imputation!)

Saves OOF & test predictions to netflix_competition/models/stage_s42/.
"""

from __future__ import annotations

import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.model_selection import ShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "models"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import (  # noqa: E402
    TransductiveCache,
    compute_fold_relevance,
    compute_occasion_blocks,
    get_shared_folds,
)

m02 = import_module("02_relational_kernels")
m08 = import_module("08_bellkor_exact_day_kernel")
kernel_matern32 = m02.kernel_matern32
kernel_rbf_poly = m02.kernel_rbf_poly
compute_transductive_movie_day_bias = m08.compute_transductive_movie_day_bias
compute_onboarding_and_calendar_features = m08.compute_onboarding_and_calendar_features

STAGE_DIR = ROOT / "models" / "stage_s42"
STAGE_DIR.mkdir(parents=True, exist_ok=True)


def log(msg=""):
    print(msg, flush=True)


class RegimeCategoricalGeometry:
    """
    Upgraded geometry adding:
      - Full 5-star categorical indicators I(r == 1), I(r == 2), I(r == 3), I(r == 4), I(r == 5)
      - Signed lag direction blocks: I(lags < 0) and I(lags > 0)
      - Clean onboarding & calendar features
      - Optional `no_svd=True` mode for a genuinely distinct non-SVD categorical kernel!
    """

    def __init__(self, no_svd: bool = False):
        self.no_svd = no_svd

    def fit(self, cache: TransductiveCache, extra_feats: np.ndarray,
            idx_tr: np.ndarray, y_tr: np.ndarray, cg_tr: np.ndarray):
        self.rel, self.saff = compute_fold_relevance(cache.R_all[idx_tr], y_tr, cache.factors12.means)
        blocks = self._raw_blocks(cache, extra_feats, idx_tr, cg_tr)
        self.scales = [(b.mean(0), np.maximum(b.std(0), fl)) for b, fl, _, _ in blocks]
        return self

    def _raw_blocks(self, cache: TransductiveCache, extra_feats: np.ndarray,
                    idx: np.ndarray, cg: np.ndarray):
        R = cache.R_all[idx]
        lags = cache.lags_all[idx]
        obs = cache.obs_all[idx]
        filled12 = cache.filled12[idx]
        surp12 = cache.surprises12[idx]
        rel, saff = self.rel, self.saff

        # 5-star categorical one-hot indicators (99 x 5) — explicitly captures 1-star / 5-star asymmetry!
        cat_1 = (R == 1.0).astype(float)
        cat_2 = (R == 2.0).astype(float)
        cat_3 = (R == 3.0).astype(float)
        cat_4 = (R == 4.0).astype(float)
        cat_5 = (R == 5.0).astype(float)

        # Signed lag direction indicators (captures before vs after Miss Congeniality!)
        bef = cache.before[idx].astype(float)
        aft = cache.after[idx].astype(float)
        same = cache.same[idx].astype(float)

        # Affinity summaries
        aff_w = np.abs(saff)
        u_mean = np.nanmean(R, axis=1)
        R_dev = np.where(obs, R - u_mean[:, None], 0.0)
        aff_feats = []
        for wt in (obs.astype(float), same, cache.near_7[idx], cache.near_30[idx], bef, aft):
            denom = (wt * aff_w[None, :]).sum(1) + 0.5
            aff_feats.append(((wt * saff[None, :]) * R_dev).sum(1) / denom)
            aff_feats.append(((wt * saff[None, :]) * surp12).sum(1) / denom)
            pm = wt * np.maximum(saff, 0.0)[None, :]
            nm = wt * np.maximum(-saff, 0.0)[None, :]
            aff_feats.append((pm * R_dev).sum(1) / (pm.sum(1) + 0.3))
            aff_feats.append((nm * R_dev).sum(1) / (nm.sum(1) + 0.3))

        occ = compute_occasion_blocks(R, lags, cache.expected12[idx], rel)
        summary_all = np.column_stack([cache.summary_block[idx], np.column_stack(aff_feats), extra_feats[idx], cg])

        if self.no_svd:
            # Pure categorical + ordinal + timing + occasion + CG geometry (ZERO SVD filling!)
            R_zero = np.where(obs, R - u_mean[:, None], 0.0)
            return [
                (R_zero, 0.30, rel, 0.140),
                (cache.relative[idx], 0.30, rel, 0.110),
                (cat_1, 0.15, rel, 0.045),
                (cat_2, 0.20, rel, 0.035),
                (cat_3, 0.25, rel, 0.035),
                (cat_4, 0.25, rel, 0.035),
                (cat_5, 0.25, rel, 0.045),
                (obs.astype(float), 0.24, rel, 0.085),
                (same, 0.25, rel, 0.045),
                (bef, 0.25, rel, 0.030),
                (aft, 0.25, rel, 0.030),
                (cache.near_7[idx] * R_zero, 0.22, rel, 0.050),
                (cache.near_30[idx] * R_zero, 0.25, rel, 0.055),
                (cache.date_pct[idx], 0.22, 1.0, 0.030),
                (cache.chronology[idx], 0.24, 1.0, 0.030),
                (cache.batch[idx], 0.50, 1.0, 0.020),
                (occ[0], 0.30, rel, 0.055),
                (occ[3], 0.12, rel, 0.035),
                (occ[5], 0.15, 1.0, 0.040),
                (summary_all, 0.15, 1.0, 0.050),
            ]

        return [
            (filled12, 0.25, rel, 0.125),
            (cache.relative[idx], 0.30, rel, 0.075),
            # Full 5-star categorical block!
            (cat_1, 0.15, rel, 0.028),
            (cat_2, 0.20, rel, 0.018),
            (cat_3, 0.25, rel, 0.016),
            (cat_4, 0.25, rel, 0.016),
            (cat_5, 0.25, rel, 0.024),
            (obs.astype(float), 0.24, rel, 0.062),
            (cache.scores12[idx], 0.15, 1.0, 0.082),
            (cache.scores20[idx], 0.15, 1.0, 0.040),
            (cache.near_7[idx] * surp12, 0.22, rel, 0.042),
            (cache.near_30[idx] * surp12, 0.25, rel, 0.050),
            (same, 0.25, rel, 0.032),
            (bef, 0.25, rel, 0.018),
            (aft, 0.25, rel, 0.018),
            (cache.date_pct[idx], 0.22, 1.0, 0.026),
            (cache.chronology[idx], 0.24, 1.0, 0.026),
            (cache.batch[idx], 0.50, 1.0, 0.018),
            (occ[0], 0.30, rel, 0.050),
            (occ[1], 0.25, rel, 0.040),
            (occ[2], 0.15, rel, 0.035),
            (occ[3], 0.12, rel, 0.025),
            (occ[4], 0.10, rel, 0.020),
            (occ[5], 0.15, 1.0, 0.042),
            (summary_all, 0.15, 1.0, 0.072),
        ]

    def transform(self, cache: TransductiveCache, extra_feats: np.ndarray,
                  idx: np.ndarray, cg: np.ndarray) -> np.ndarray:
        blocks = self._raw_blocks(cache, extra_feats, idx, cg)
        parts = []
        for (b, _, r, w), (m, s) in zip(blocks, self.scales):
            z = np.clip((b - m) / s, -4.5, 4.5)
            parts.append(z * np.sqrt(w * r / b.shape[1]))
        return np.ascontiguousarray(np.column_stack(parts), dtype=np.float32)


def regime_day_kernel(A, B, onb_A, onb_B, yd_A, yd_B, kfn,
                      beta_regime: float, w_day0: float, w_day1: float = 0.0) -> np.ndarray:
    """
    Strictly PSD Hierarchical Regime + Exact-Day Kernel:
        K(u, v) = K_base(u, v) * (1 + beta * I(onb_u == onb_v))
                  + w_day0 * I(yd_u == yd_v)
                  + w_day1 * exp(-|yd_u - yd_v| / 2.0)
    """
    K = kfn(A, B)
    if beta_regime > 0:
        same_reg = (onb_A[:, None] == onb_B[None, :]).astype(np.float32)
        K = K * (np.float32(1.0) + np.float32(beta_regime) * same_reg)
    dd = np.abs(yd_A[:, None] - yd_B[None, :])
    if w_day0 > 0:
        K += np.float32(w_day0) * (dd == 0).astype(np.float32)
    if w_day1 > 0:
        K += np.float32(w_day1) * np.exp(-np.float32(0.5) * dd.astype(np.float32))
    return K


def tune_and_solve(Z_tr, onb_tr, yd_tr, y_tr, eval_tuples, kfn,
                   penalties=(10.0, 14.0, 18.0, 24.0), betas=(0.0, 0.18, 0.35),
                   prior_M: float = 80.0, seed: int = 42, also_ord: bool = False):
    """Tune (pen, beta_regime) strictly on 20% inner split, then refit on all Z_tr."""
    tr_i, va_i = next(ShuffleSplit(n_splits=1, test_size=0.20, random_state=seed).split(Z_tr))
    K_b_in = kfn(Z_tr[tr_i], Z_tr[tr_i])
    K_b_va = kfn(Z_tr[va_i], Z_tr[tr_i])
    reg_in = (onb_tr[tr_i][:, None] == onb_tr[tr_i][None, :]).astype(np.float32)
    reg_va = (onb_tr[va_i][:, None] == onb_tr[tr_i][None, :]).astype(np.float32)
    d0_in = (yd_tr[tr_i][:, None] == yd_tr[tr_i][None, :]).astype(np.float32)
    d0_va = (yd_tr[va_i][:, None] == yd_tr[tr_i][None, :]).astype(np.float32)
    mu_in = float(y_tr[tr_i].mean())
    yc_in = np.asarray(y_tr[tr_i] - mu_in, dtype=np.float32)
    y_va = y_tr[va_i]

    best_sc, best_cfg = np.inf, (14.0, 0.18)
    for beta in betas:
        mult_in = np.float32(1.0) + np.float32(beta) * reg_in
        mult_va = np.float32(1.0) + np.float32(beta) * reg_va
        Kb_in_r = K_b_in * mult_in
        Kb_va_r = K_b_va * mult_va
        for pen in penalties:
            eff_pen = pen * (1.0 + 0.5 * beta)
            w_d0 = np.float32(eff_pen / prior_M)
            G = np.asfortranarray(Kb_in_r + w_d0 * d0_in)
            G.flat[:: len(G) + 1] += np.float32(eff_pen)
            fac = cho_factor(G, lower=True, check_finite=False, overwrite_a=True)
            w = cho_solve(fac, yc_in, check_finite=False)
            pred = np.clip(mu_in + (Kb_va_r + w_d0 * d0_va) @ w, 1.0, 5.0)
            sc = rmse(y_va, pred)
            if sc < best_sc:
                best_sc, best_cfg = sc, (pen, beta)
    del K_b_in, K_b_va, reg_in, reg_va, d0_in, d0_va

    pen, beta = best_cfg
    eff_pen = pen * (1.0 + 0.5 * beta)
    w_d0 = float(eff_pen / prior_M)

    G = np.asfortranarray(regime_day_kernel(Z_tr, Z_tr, onb_tr, onb_tr, yd_tr, yd_tr, kfn, beta, w_d0))
    G.flat[:: len(G) + 1] += np.float32(eff_pen)
    fac = cho_factor(G, lower=True, check_finite=False, overwrite_a=True)
    mu = float(y_tr.mean())
    wm = cho_solve(fac, np.asarray(y_tr - mu, dtype=np.float32), check_finite=False)
    if also_ord:
        Y_o = np.column_stack([(y_tr >= k).astype(np.float32) for k in (2, 3, 4, 5)])
        mu_o = Y_o.mean(axis=0)
        Wo = cho_solve(fac, Y_o - mu_o, check_finite=False)
    del G

    preds, ords = [], []
    for Z_ev, onb_ev, yd_ev in eval_tuples:
        p = np.empty(len(Z_ev), dtype=np.float64)
        o = np.empty(len(Z_ev), dtype=np.float64) if also_ord else None
        for i in range(0, len(Z_ev), 512):
            K = regime_day_kernel(
                Z_ev[i : i + 512], Z_tr, onb_ev[i : i + 512], onb_tr,
                yd_ev[i : i + 512], yd_tr, kfn, beta, w_d0,
            )
            p[i : i + 512] = np.clip(mu + K @ wm, 1.0, 5.0)
            if also_ord:
                o[i : i + 512] = np.clip(1.0 + np.clip(mu_o + K @ Wo, 0.0, 1.0).sum(axis=1), 1.0, 5.0)
        preds.append(p)
        if also_ord:
            ords.append(o)
    return best_cfg, preds, ords


def main():
    t0 = time.time()
    d = load_data()
    n_tr, n_te = len(d.y_train), len(d.X_test)
    y = d.y_train.values
    folds = get_shared_folds(n_tr, 10, 42)

    R_all = np.vstack([d.X_train.values, d.X_test.values])
    D_all = np.vstack([d.D_train.values, d.D_test.values])
    yd_all = np.concatenate([d.y_date_train.values, d.y_date_test.values])
    min_d_all = np.nanmin(D_all, axis=1)
    onb_all = (yd_all == min_d_all).astype(np.int8)
    idx_te = np.arange(n_tr, n_tr + n_te)

    log("Building TransductiveCache + onboarding/calendar features...")
    mdb, _, _ = compute_transductive_movie_day_bias(R_all, D_all, prior=25.0)
    cache = TransductiveCache(R_all, D_all, yd_all)
    extra_feats = compute_onboarding_and_calendar_features(
        R_all, D_all, yd_all, cache.expected12, mdb, d.movies.year.values.astype(float)
    )
    log(f"Ready in {time.time() - t0:.1f}s")

    names = ("regime_cat_rbf", "regime_cat_mat", "regime_cat_ord", "regime_pure_cat")
    oof = {k: np.zeros(n_tr) for k in names}
    te_f = {k: np.zeros((10, n_te)) for k in names}
    cfgs = {k: [] for k in ("rbf", "mat", "pure")}

    for f_idx, (tr, va) in enumerate(folds):
        tf = time.time()
        cache.cond_gauss.fit_fold(R_all[tr], cache.lags_all[tr], y[tr])
        cg_tr = cache.cond_gauss.predict_features(R_all[tr], cache.lags_all[tr])
        cg_va = cache.cond_gauss.predict_features(R_all[va], cache.lags_all[va])
        cg_te = cache.cond_gauss.predict_features(R_all[idx_te], cache.lags_all[idx_te])

        # Main Regime + Full-Categorical geometry
        g1 = RegimeCategoricalGeometry(no_svd=False).fit(cache, extra_feats, tr, y[tr], cg_tr)
        Z_tr = g1.transform(cache, extra_feats, tr, cg_tr)
        Z_va = g1.transform(cache, extra_feats, va, cg_va)
        Z_te = g1.transform(cache, extra_feats, idx_te, cg_te)

        ev = [(Z_va, onb_all[va], yd_all[va]), (Z_te, onb_all[idx_te], yd_all[idx_te])]
        c_rbf, [p_va_r, p_te_r], _ = tune_and_solve(
            Z_tr, onb_all[tr], yd_all[tr], y[tr], ev, kernel_rbf_poly,
            penalties=(10.0, 14.0, 18.0, 24.0), betas=(0.0, 0.18, 0.35), seed=42 + f_idx,
        )
        c_mat, [p_va_m, p_te_m], [p_va_o, p_te_o] = tune_and_solve(
            Z_tr, onb_all[tr], yd_all[tr], y[tr], ev, kernel_matern32,
            penalties=(10.0, 14.0, 18.0, 24.0), betas=(0.0, 0.18, 0.35), seed=142 + f_idx, also_ord=True,
        )

        # Pure non-SVD Categorical + Timing + Occasion geometry!
        g2 = RegimeCategoricalGeometry(no_svd=True).fit(cache, extra_feats, tr, y[tr], cg_tr)
        Z2_tr = g2.transform(cache, extra_feats, tr, cg_tr)
        Z2_va = g2.transform(cache, extra_feats, va, cg_va)
        Z2_te = g2.transform(cache, extra_feats, idx_te, cg_te)
        ev2 = [(Z2_va, onb_all[va], yd_all[va]), (Z2_te, onb_all[idx_te], yd_all[idx_te])]
        c_pure, [p_va_p, p_te_p], _ = tune_and_solve(
            Z2_tr, onb_all[tr], yd_all[tr], y[tr], ev2, kernel_matern32,
            penalties=(8.0, 12.0, 16.0, 22.0), betas=(0.0, 0.18, 0.35), seed=242 + f_idx,
        )

        oof["regime_cat_rbf"][va], te_f["regime_cat_rbf"][f_idx] = p_va_r, p_te_r
        oof["regime_cat_mat"][va], te_f["regime_cat_mat"][f_idx] = p_va_m, p_te_m
        oof["regime_cat_ord"][va], te_f["regime_cat_ord"][f_idx] = p_va_o, p_te_o
        oof["regime_pure_cat"][va], te_f["regime_pure_cat"][f_idx] = p_va_p, p_te_p
        cfgs["rbf"].append(c_rbf)
        cfgs["mat"].append(c_mat)
        cfgs["pure"].append(c_pure)

        log(
            f"Fold {f_idx+1:2d}/10 ({time.time()-tf:4.1f}s) | "
            f"RegRBF={rmse(y[va], p_va_r):.4f}{c_rbf} | "
            f"RegMat={rmse(y[va], p_va_m):.4f}{c_mat} | "
            f"RegOrd={rmse(y[va], p_va_o):.4f} | "
            f"PureCat={rmse(y[va], p_va_p):.4f}{c_pure}"
        )

    # Full 10,000-user refits for test predictions (blended 50/50 with 10-fold avg!)
    log("\nRefitting all 4 Regime-Categorical kernels on 100% (10,000) train users...")
    idx_all = np.arange(n_tr)
    cache.cond_gauss.fit_fold(R_all[idx_all], cache.lags_all[idx_all], y)
    cg_all = cache.cond_gauss.predict_features(R_all[idx_all], cache.lags_all[idx_all])
    cg_te_f = cache.cond_gauss.predict_features(R_all[idx_te], cache.lags_all[idx_te])

    g1_f = RegimeCategoricalGeometry(no_svd=False).fit(cache, extra_feats, idx_all, y, cg_all)
    Z_all = g1_f.transform(cache, extra_feats, idx_all, cg_all)
    Z_te_f = g1_f.transform(cache, extra_feats, idx_te, cg_te_f)
    ev_f = [(Z_te_f, onb_all[idx_te], yd_all[idx_te])]

    pr_med, br_med = float(np.median([c[0] for c in cfgs["rbf"]])), float(np.median([c[1] for c in cfgs["rbf"]]))
    pm_med, bm_med = float(np.median([c[0] for c in cfgs["mat"]])), float(np.median([c[1] for c in cfgs["mat"]]))
    _, [te_r_full], _ = tune_and_solve(Z_all, onb_all[idx_all], yd_all[idx_all], y, ev_f, kernel_rbf_poly, (pr_med,), (br_med,))
    _, [te_m_full], [te_o_full] = tune_and_solve(Z_all, onb_all[idx_all], yd_all[idx_all], y, ev_f, kernel_matern32, (pm_med,), (bm_med,), also_ord=True)

    g2_f = RegimeCategoricalGeometry(no_svd=True).fit(cache, extra_feats, idx_all, y, cg_all)
    Z2_all = g2_f.transform(cache, extra_feats, idx_all, cg_all)
    Z2_te_f = g2_f.transform(cache, extra_feats, idx_te, cg_te_f)
    pp_med, bp_med = float(np.median([c[0] for c in cfgs["pure"]])), float(np.median([c[1] for c in cfgs["pure"]]))
    _, [te_p_full], _ = tune_and_solve(Z2_all, onb_all[idx_all], yd_all[idx_all], y, [(Z2_te_f, onb_all[idx_te], yd_all[idx_te])], kernel_matern32, (pp_med,), (bp_med,))

    full_map = {
        "regime_cat_rbf": te_r_full,
        "regime_cat_mat": te_m_full,
        "regime_cat_ord": te_o_full,
        "regime_pure_cat": te_p_full,
    }
    log("\n=========== REGIME-ADAPTED CATEGORICAL KERNEL SUMMARY (10-fold CV) ===========")
    for name in names:
        log(f"  {name:20s} : OOF RMSE = {rmse(y, oof[name]):.6f}")
        np.save(STAGE_DIR / f"oof_{name}.npy", oof[name])
        np.save(STAGE_DIR / f"test_{name}.npy", 0.5 * full_map[name] + 0.5 * te_f[name].mean(0))
    log(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
