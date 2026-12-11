"""
07g_exact_day_and_denoising_test.py
===================================
Fast test (strictly 10-fold CV, seed=42) of:
  1. Exact-day movie bias b_j(d_{u,j}) for all 99 auxiliary movies (transductive,
     leave-one-out so a user's own rating never leaks into their own movie-day mean!)
  2. Exact-day target random effect kernel: w0 * I(yd_u == yd_v) + w1 * I(|yd_u - yd_v| == 1)
     integrated DIRECTLY inside our Matérn-3/2 Kernel Ridge + Cumulative Ordinal Kernel!
  3. Explicit onboarding-regime features (is_onboard = (y_date == min_date),
     log1p(days_since_first), onboard_binge_ratio, post_onboard_ratings_mean/surprise,
     movie-day-denoised ratings & surprises)!

Saves two brand-new upgraded models:
  - kernel_bellkor_mat  (Transductive BellKor Matérn-3/2 + Exact-Day Kernel)
  - kernel_bellkor_ord  (Transductive BellKor Cumulative Ordinal + Exact-Day Kernel)
into netflix_competition/models/stage_s42/!
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.model_selection import ShuffleSplit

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


def compute_transductive_movie_day_bias(R_all: np.ndarray, D_all: np.ndarray, prior: float = 25.0):
    """
    Leave-one-out transductive movie-day bias b_j(d_{u,j}) across ALL 12,931 users
    (strictly unsupervised — NEVER uses y!).

    For each movie j and rating date d:
      residual_{u,j} = R_{u,j} - mu_j - b_u
      b_j(d) for user u = (sum_{v != u, d_{v,j} = d} residual_{v,j}) / (count_{v != u} + prior)

    Returns:
      movie_day_bias  : (N, 99) expected day-specific shift of movie j on the day user u rated it
      R_denoised      : (N, 99) R_all - movie_day_bias (NaN preserved)
      day_vol_log     : (N, 99) log1p(# of other users rating movie j on that exact day)
    """
    N, M = R_all.shape
    obs = np.isfinite(R_all)
    mu_j = np.nanmean(R_all, axis=0)
    b_u = np.nanmean(R_all - mu_j[None, :], axis=1)
    resid = R_all - mu_j[None, :] - b_u[:, None]

    movie_day_bias = np.zeros((N, M), dtype=np.float64)
    day_vol_log = np.zeros((N, M), dtype=np.float64)

    for j in range(M):
        m = obs[:, j]
        dj = D_all[m, j]
        rj = resid[m, j]
        df_j = pd.DataFrame({"d": dj, "r": rj})
        g = df_j.groupby("d")["r"].agg(["sum", "count"])
        tot_s = pd.Series(dj).map(g["sum"]).values
        tot_c = pd.Series(dj).map(g["count"]).values
        # Exact leave-one-out: subtract user's own rating & 1 from count!
        loo_s = tot_s - rj
        loo_c = tot_c - 1.0
        movie_day_bias[m, j] = loo_s / (loo_c + prior)
        day_vol_log[m, j] = np.log1p(loo_c)

    R_denoised = np.where(obs, R_all - movie_day_bias, np.nan)
    return movie_day_bias, R_denoised, day_vol_log


def compute_onboarding_and_calendar_features(R_all: np.ndarray, D_all: np.ndarray,
                                             yd_all: np.ndarray, expected: np.ndarray,
                                             movie_day_bias: np.ndarray, movie_years: np.ndarray):
    """
    Rich domain features discovered from error diagnostics:
      - Onboarding regime: is_y_onboard (y_date == min_date), log1p(days_since_first),
        n_onboard_movies, frac_onboard, onboard_mean, post_onboard_mean,
        onboard_vs_later_shift (huge distinction between memory binge vs DVD watching!)
      - Calendar features: sin/cos day-of-year, day-of-week, log1p(exact y_date volume across all 12,931 users)
      - Release-year preference: user's rating slope vs movie release year, mean movie age at rating time
      - Movie-day bias summary: user's mean movie-day bias overall & on same day as y
    """
    N = len(R_all)
    obs = np.isfinite(R_all)
    lags = D_all - yd_all[:, None]
    min_d = np.nanmin(D_all, axis=1)
    max_d = np.nanmax(D_all, axis=1)
    u_mean = np.nanmean(R_all, axis=1)
    surp = np.where(obs, R_all - expected, 0.0)

    is_onboard = (yd_all == min_d).astype(float)
    is_before_all = (yd_all < min_d).astype(float)
    days_since_first = np.maximum(yd_all - min_d, 0.0)
    days_until_last = np.maximum(max_d - yd_all, 0.0)
    span = np.maximum(max_d - min_d, 0.0)

    onb_mask = obs & (D_all == min_d[:, None])
    later_mask = obs & (D_all > min_d[:, None])
    n_onb = onb_mask.sum(axis=1)
    n_lat = later_mask.sum(axis=1)
    n_obs = obs.sum(axis=1)

    onb_surp = (onb_mask * surp).sum(axis=1) / (n_onb + 3.0)
    lat_surp = (later_mask * surp).sum(axis=1) / (n_lat + 3.0)
    onb_r = (onb_mask * np.nan_to_num(R_all - u_mean[:, None])).sum(axis=1) / (n_onb + 3.0)
    lat_r = (later_mask * np.nan_to_num(R_all - u_mean[:, None])).sum(axis=1) / (n_lat + 3.0)

    # Number of distinct rating days & burstiness
    n_days = np.array([len(np.unique(D_all[i, obs[i]])) for i in range(N)], dtype=float)

    # Calendar / seasonality / transductive exact-day volume
    doy = yd_all % 365.25
    dow = yd_all % 7.0
    yd_vol = pd.Series(yd_all).map(pd.Series(yd_all).value_counts()).values - 1.0

    # Release-year preference & age at rating time
    yr_c = movie_years - movie_years.mean()
    yr_slope = np.nansum((R_all - u_mean[:, None]) * yr_c[None, :], axis=1) / np.maximum(
        np.where(obs, yr_c[None, :] ** 2, 0.0).sum(axis=1), 1.0
    )
    mean_yr = np.where(obs, movie_years[None, :], 0.0).sum(axis=1) / np.maximum(n_obs, 1.0)
    age_at_rating = D_all - (movie_years[None, :] - 1997.0) * 365.25
    mean_age = np.nanmean(age_at_rating, axis=1)

    # Global exact-day auxiliary mood on day yd_all (transductive across all 12,931 users!)
    mu_m = np.nanmean(R_all, axis=0)
    b_u = np.nanmean(R_all - mu_m[None, :], axis=1)
    res_all = R_all - mu_m[None, :] - b_u[:, None]
    day_df = pd.DataFrame({"d": D_all[obs], "r": res_all[obs]}).groupby("d")["r"].agg(["sum", "count"])
    day_mood_map = day_df["sum"] / (day_df["count"] + 50.0)
    global_day_mood = pd.Series(yd_all).map(day_mood_map).fillna(0.0).values

    # Same-day movie_day_bias average
    same = obs & (lags == 0)
    same_mdb = (same * movie_day_bias).sum(axis=1) / (same.sum(axis=1) + 2.0)
    all_mdb = (obs * movie_day_bias).sum(axis=1) / (n_obs + 2.0)

    return np.column_stack([
        is_onboard,
        is_before_all,
        np.log1p(days_since_first),
        np.log1p(days_until_last),
        np.log1p(span),
        np.log1p(n_onb),
        n_onb / np.maximum(n_obs, 1.0),
        np.log1p(n_days),
        n_obs / np.maximum(n_days, 1.0),
        onb_surp,
        lat_surp,
        onb_surp - lat_surp,
        onb_r,
        lat_r,
        is_onboard * onb_surp,
        (1.0 - is_onboard) * lat_surp,
        np.sin(2.0 * np.pi * doy / 365.25),
        np.cos(2.0 * np.pi * doy / 365.25),
        np.sin(2.0 * np.pi * dow / 7.0),
        np.cos(2.0 * np.pi * dow / 7.0),
        np.log1p(np.maximum(yd_vol, 0.0)),
        yr_slope,
        mean_yr,
        mean_age,
        global_day_mood,
        same_mdb,
        all_mdb,
    ])


def bellkor_kernel(A: np.ndarray, B: np.ndarray,
                   yd_A: np.ndarray, yd_B: np.ndarray,
                   w_day0: float = 0.20, w_day1: float = 0.04) -> np.ndarray:
    """Matérn-3/2 + Linear + Poly2 + Exact-Day Random-Effect Kernel (PSD!)."""
    dot = A @ B.T
    dist2 = np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1) - 2.0 * dot, 0.0)
    d = np.sqrt(dist2 + 1e-12)
    s3d = np.float32(1.7320508 * 0.90) * d
    K = np.float32(0.85) * dot + np.float32(0.35) * (dot * dot) + np.float32(1.15) * (1.0 + s3d) * np.exp(-s3d)
    # Exact-day kernel: I(yd_A == yd_B) is strictly PSD (Gram matrix of one-hot day indicators!),
    # plus short-range exponential exp(-|yd_A - yd_B| / 1.5) which is also strictly PSD!
    day_diff = np.abs(yd_A[:, None] - yd_B[None, :])
    if w_day0 > 0:
        K += np.float32(w_day0) * (day_diff == 0).astype(np.float32)
    if w_day1 > 0:
        K += np.float32(w_day1) * np.exp(-np.float32(1.0 / 1.5) * day_diff.astype(np.float32))
    return K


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

    log("Computing transductive movie-day biases (12,931 users, LOO, zero y)...")
    mdb, R_denoised, day_vol_log = compute_transductive_movie_day_bias(R_all, D_all, prior=25.0)
    # Build TransductiveCache on BOTH raw and movie-day-denoised ratings!
    cache = TransductiveCache(R_all, D_all, yd_all)
    cache_dn = TransductiveCache(R_denoised, D_all, yd_all)
    extra_feats = compute_onboarding_and_calendar_features(
        R_all, D_all, yd_all, cache.expected12, mdb, d.movies.year.values.astype(float)
    )
    log(f"Caches & BellKor features built in {time.time() - t0:.1f}s (extra_feats={extra_feats.shape})")

    # Build geometry combining denoised factors + raw factors + onboarding/calendar + occasion + CG
    def build_geom_fold(tr, y_tr, eval_list, cg_dict):
        rel, saff = compute_fold_relevance(R_all[tr], y_tr, cache.factors12.means)
        aff_w = np.abs(saff)

        def _blocks(idx, cg):
            R = R_all[idx]
            lags = cache.lags_all[idx]
            obs = cache.obs_all[idx]
            filled12 = cache.filled12[idx]
            filled_dn = cache_dn.filled12[idx]
            surp12 = cache.surprises12[idx]
            surp_dn = cache_dn.surprises12[idx]
            u_mean = np.nanmean(R, axis=1)
            R_dev = np.where(obs, R - u_mean[:, None], 0.0)
            aff_feats = []
            for wt in (obs.astype(float), cache.same[idx].astype(float), cache.near_7[idx], cache.near_30[idx]):
                denom = (wt * aff_w[None, :]).sum(1) + 0.5
                aff_feats.append(((wt * saff[None, :]) * R_dev).sum(1) / denom)
                aff_feats.append(((wt * saff[None, :]) * surp_dn).sum(1) / denom)
                pm = wt * np.maximum(saff, 0.0)[None, :]
                nm = wt * np.maximum(-saff, 0.0)[None, :]
                aff_feats.append((pm * R_dev).sum(1) / (pm.sum(1) + 0.3))
                aff_feats.append((nm * R_dev).sum(1) / (nm.sum(1) + 0.3))
            occ = compute_occasion_blocks(R, lags, cache.expected12[idx], rel)
            summary_all = np.column_stack([cache.summary_block[idx], np.column_stack(aff_feats), extra_feats[idx], cg])
            return [
                (filled12, 0.25, rel, 0.085),
                (filled_dn, 0.25, rel, 0.075),         # Movie-day de-noised ratings!
                (cache.relative[idx], 0.30, rel, 0.080),
                (np.maximum(3.0 - filled12, 0.0), 0.35, rel, 0.025),
                (np.maximum(filled12 - 4.0, 0.0), 0.30, rel, 0.025),
                (obs.astype(float), 0.24, rel, 0.065),
                (cache.scores12[idx], 0.15, 1.0, 0.055),
                (cache_dn.scores12[idx], 0.15, 1.0, 0.055),  # Denoised SVD factors!
                (cache.scores20[idx], 0.15, 1.0, 0.035),
                (cache.near_7[idx] * surp_dn, 0.22, rel, 0.045),
                (cache.near_30[idx] * surp_dn, 0.25, rel, 0.050),
                (cache.same[idx].astype(float), 0.25, rel, 0.035),
                (cache.date_pct[idx], 0.22, 1.0, 0.025),
                (cache.chronology[idx], 0.24, 1.0, 0.025),
                (cache.batch[idx], 0.50, 1.0, 0.020),
                (mdb[idx], 0.06, rel, 0.025),          # Per-movie day-specific bias!
                (occ[0], 0.30, rel, 0.050),
                (occ[1], 0.25, rel, 0.040),
                (occ[2], 0.15, rel, 0.035),
                (occ[3], 0.12, rel, 0.025),
                (occ[4], 0.10, rel, 0.020),
                (occ[5], 0.15, 1.0, 0.040),
                (summary_all, 0.15, 1.0, 0.085),
            ]

        tr_b = _blocks(tr, cg_dict["tr"])
        scales = [(b.mean(0), np.maximum(b.std(0), fl)) for b, fl, _, _ in tr_b]

        def _tx(idx, cg):
            parts = []
            for (b, _, r, w), (m, s) in zip(_blocks(idx, cg), scales):
                z = np.clip((b - m) / s, -4.5, 4.5)
                parts.append(z * np.sqrt(w * r / b.shape[1]))
            return np.ascontiguousarray(np.column_stack(parts), dtype=np.float32)

        return _tx(tr, cg_dict["tr"]), [_tx(idx, cg_dict[k]) for k, idx in eval_list]

    oof_bk_mat = np.zeros(n_tr)
    oof_bk_ord = np.zeros(n_tr)
    te_bk_mat = np.zeros((10, n_te))
    te_bk_ord = np.zeros((10, n_te))
    chosen_cfg = []

    for f_idx, (tr, va) in enumerate(folds):
        tf = time.time()
        cache.cond_gauss.fit_fold(R_all[tr], cache.lags_all[tr], y[tr])
        cg_tr = cache.cond_gauss.predict_features(R_all[tr], cache.lags_all[tr])
        cg_va = cache.cond_gauss.predict_features(R_all[va], cache.lags_all[va])
        cg_te = cache.cond_gauss.predict_features(R_all[idx_te], cache.lags_all[idx_te])

        Z_tr, [Z_va, Z_te] = build_geom_fold(
            tr, y[tr], [("va", va), ("te", idx_te)], {"tr": cg_tr, "va": cg_va, "te": cg_te}
        )
        yd_tr = yd_all[tr]
        yd_va = yd_all[va]
        yd_te = yd_all[idx_te]

        # Inner tuning of (pen, w_day0) on 20% inner split!
        tr_i, va_i = next(ShuffleSplit(n_splits=1, test_size=0.20, random_state=42 + f_idx).split(Z_tr))
        # Precompute base Matérn-3/2 Gram on inner split once
        G_base = bellkor_kernel(Z_tr[tr_i], Z_tr[tr_i], yd_tr[tr_i], yd_tr[tr_i], w_day0=0.0, w_day1=0.0)
        K_base = bellkor_kernel(Z_tr[va_i], Z_tr[tr_i], yd_tr[va_i], yd_tr[tr_i], w_day0=0.0, w_day1=0.0)
        dd_in = np.abs(yd_tr[tr_i][:, None] - yd_tr[tr_i][None, :])
        dd_va = np.abs(yd_tr[va_i][:, None] - yd_tr[tr_i][None, :])
        D0_in = (dd_in == 0).astype(np.float32)
        D0_va = (dd_va == 0).astype(np.float32)
        D1_in = np.exp(-np.float32(1.0 / 1.5) * dd_in.astype(np.float32))
        D1_va = np.exp(-np.float32(1.0 / 1.5) * dd_va.astype(np.float32))
        mu_in = float(y[tr[tr_i]].mean())
        yc_in = np.asarray(y[tr[tr_i]] - mu_in, dtype=np.float32)

        best_sc, best_cfg = np.inf, (12.0, 0.16, 0.03)
        for w_d0, w_d1 in ((0.0, 0.0), (0.10, 0.02), (0.18, 0.03), (0.28, 0.04)):
            G_in = G_base + np.float32(w_d0) * D0_in + np.float32(w_d1) * D1_in
            K_in = K_base + np.float32(w_d0) * D0_va + np.float32(w_d1) * D1_va
            for pen in (8.0, 12.0, 16.0, 22.0):
                M = np.asfortranarray(G_in.copy())
                M.flat[:: len(M) + 1] += np.float32(pen)
                fac = cho_factor(M, lower=True, check_finite=False, overwrite_a=True)
                w = cho_solve(fac, yc_in, check_finite=False)
                sc = rmse(y[tr[va_i]], np.clip(mu_in + K_in @ w, 1.0, 5.0))
                if sc < best_sc:
                    best_sc, best_cfg = sc, (pen, w_d0, w_d1)
        del G_base, K_base, D0_in, D0_va, D1_in, D1_va

        pen, w_d0, w_d1 = best_cfg
        chosen_cfg.append(best_cfg)

        # Full fold solve (MSE + Cumulative Ordinal reusing Cholesky!)
        G = bellkor_kernel(Z_tr, Z_tr, yd_tr, yd_tr, w_day0=w_d0, w_day1=w_d1)
        G = np.asfortranarray(G)
        G.flat[:: len(G) + 1] += np.float32(pen)
        fac = cho_factor(G, lower=True, check_finite=False, overwrite_a=True)
        mu = float(y[tr].mean())
        w_mse = cho_solve(fac, np.asarray(y[tr] - mu, dtype=np.float32), check_finite=False)
        Y_ord = np.column_stack([(y[tr] >= k).astype(np.float32) for k in (2, 3, 4, 5)])
        mu_ord = Y_ord.mean(axis=0)
        W_ord = cho_solve(fac, Y_ord - mu_ord, check_finite=False)
        del G

        for target_arr, ord_arr, Z_ev, yd_ev in [
            (oof_bk_mat, oof_bk_ord, Z_va, yd_va),
            (te_bk_mat[f_idx], te_bk_ord[f_idx], Z_te, yd_te),
        ]:
            p_out = np.empty(len(Z_ev), dtype=np.float64)
            o_out = np.empty(len(Z_ev), dtype=np.float64)
            for i in range(0, len(Z_ev), 512):
                K_ev = bellkor_kernel(Z_ev[i : i + 512], Z_tr, yd_ev[i : i + 512], yd_tr, w_day0=w_d0, w_day1=w_d1)
                p_out[i : i + 512] = np.clip(mu + K_ev @ w_mse, 1.0, 5.0)
                probs = np.clip(mu_ord + K_ev @ W_ord, 0.0, 1.0)
                o_out[i : i + 512] = np.clip(1.0 + probs.sum(axis=1), 1.0, 5.0)
            if Z_ev is Z_va:
                oof_bk_mat[va] = p_out
                oof_bk_ord[va] = o_out
            else:
                te_bk_mat[f_idx] = p_out
                te_bk_ord[f_idx] = o_out

        log(f"Fold {f_idx+1:2d}/10 ({time.time()-tf:4.1f}s) | BK_Mat={rmse(y[va], oof_bk_mat[va]):.4f} | BK_Ord={rmse(y[va], oof_bk_ord[va]):.4f} | cfg=(p={pen}, d0={w_d0}, d1={w_d1})")

    # Full-data refit for test
    idx_all = np.arange(n_tr)
    cache.cond_gauss.fit_fold(R_all[idx_all], cache.lags_all[idx_all], y)
    cg_all = cache.cond_gauss.predict_features(R_all[idx_all], cache.lags_all[idx_all])
    cg_te_f = cache.cond_gauss.predict_features(R_all[idx_te], cache.lags_all[idx_te])
    Z_all, [Z_te_f] = build_geom_fold(idx_all, y, [("te", idx_te)], {"tr": cg_all, "te": cg_te_f})
    med_p = float(np.median([c[0] for c in chosen_cfg]))
    med_d0 = float(np.median([c[1] for c in chosen_cfg]))
    med_d1 = float(np.median([c[2] for c in chosen_cfg]))
    G = np.asfortranarray(bellkor_kernel(Z_all, Z_all, yd_all[idx_all], yd_all[idx_all], w_day0=med_d0, w_day1=med_d1))
    G.flat[:: len(G) + 1] += np.float32(med_p)
    fac = cho_factor(G, lower=True, check_finite=False, overwrite_a=True)
    mu = float(y.mean())
    w_mse = cho_solve(fac, np.asarray(y - mu, dtype=np.float32), check_finite=False)
    Y_ord = np.column_stack([(y >= k).astype(np.float32) for k in (2, 3, 4, 5)])
    mu_ord = Y_ord.mean(axis=0)
    W_ord = cho_solve(fac, Y_ord - mu_ord, check_finite=False)
    del G

    te_mat_full = np.empty(n_te)
    te_ord_full = np.empty(n_te)
    for i in range(0, n_te, 512):
        K_ev = bellkor_kernel(Z_te_f[i : i + 512], Z_all, yd_all[idx_te][i : i + 512], yd_all[idx_all], w_day0=med_d0, w_day1=med_d1)
        te_mat_full[i : i + 512] = np.clip(mu + K_ev @ w_mse, 1.0, 5.0)
        te_ord_full[i : i + 512] = np.clip(1.0 + np.clip(mu_ord + K_ev @ W_ord, 0.0, 1.0).sum(axis=1), 1.0, 5.0)

    log("\n=========== BELLKOR EXACT-DAY + DENOISED KERNEL SUMMARY ===========")
    log(f"  kernel_bellkor_mat : OOF RMSE = {rmse(y, oof_bk_mat):.6f}  (prev kernel_mat = 0.745915!)")
    log(f"  kernel_bellkor_ord : OOF RMSE = {rmse(y, oof_bk_ord):.6f}  (prev kernel_ord = 0.746629!)")
    log("===================================================================")

    np.save(STAGE_DIR / "oof_kernel_bellkor_mat.npy", oof_bk_mat)
    np.save(STAGE_DIR / "test_kernel_bellkor_mat.npy", 0.5 * te_mat_full + 0.5 * te_bk_mat.mean(0))
    np.save(STAGE_DIR / "oof_kernel_bellkor_ord.npy", oof_bk_ord)
    np.save(STAGE_DIR / "test_kernel_bellkor_ord.npy", 0.5 * te_ord_full + 0.5 * te_bk_ord.mean(0))


if __name__ == "__main__":
    main()
