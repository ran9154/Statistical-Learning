"""
12_deep_residual_audit.py
=========================
Deep diagnostic audit of our 0.742817 Pure-BellKor-12 OOF predictions
(which scored 0.74000 exact on the official hidden test set!).

Searches systematically for EVERY remaining pocket of signal:
  1. Slope/intercept/nonlinear calibration & extreme-tail bias
  2. Individual movie ratings, 1-star/5-star indicators, missingness, lags
  3. Exact-day / neighboring-day / onboarding-cohort / calendar-date structure
  4. Onboarding (y_date == min_date) vs Returning (y_date > min_date) deep split:
     - Do same-day movies predict y differently on Day 0 vs Day > 0?
     - Do BEFORE movies vs AFTER movies predict y differently?
  5. Exact pairwise movie interactions & user-user residual similarity
  6. Per-user exact-date overlap with OTHER users (do users who share MULTIPLE
     exact rating dates across the 99 movies share correlated residuals?!)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import get_shared_folds  # noqa: E402

STAGE_DIR = ROOT / "models" / "stage_s42"


def fit_convex(P, y, l2=0.005):
    n, m = P.shape
    w0 = np.ones(m) / m
    res = minimize(
        lambda w: float(np.mean((P @ w - y) ** 2) + l2 * np.sum((w - w0) ** 2)),
        w0,
        jac=lambda w: (2.0 / n) * (P.T @ (P @ w - y)) + 2.0 * l2 * (w - w0),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-12, "maxiter": 600},
    )
    w = np.maximum(res.x, 0.0)
    return w / w.sum()


def main():
    d = load_data()
    y = d.y_train.values
    X = d.X_train.values
    D = d.D_train.values
    yd = d.y_date_train.values
    obs = np.isfinite(X)
    lags = D - yd[:, None]
    min_d = np.nanmin(D, axis=1)
    is_onb = (yd == min_d)
    folds = get_shared_folds(len(y), 10, 42)

    ms = [
        "bk_kres_cat", "bk_kres_lgb", "bk_kres_xgb", "bk_kres_huber",
        "bk_cat_ord", "bk_lgb_ord",
        "bk_proxy_cat", "bk_proxy_xgb", "bk_proxy_cat_ord",
        "kernel_day_rbf", "kernel_day_smf_mat", "bk_mlp_resid",
    ]
    P = np.column_stack([np.load(STAGE_DIR / f"oof_{m}.npy") for m in ms])
    oof = np.zeros(len(y))
    for tr, va in folds:
        w = fit_convex(P[tr], y[tr], l2=0.005)
        oof[va] = np.clip(P[va] @ w, 1.0, 5.0)
    err = y - oof
    print(f"Base Pure-BellKor-12 OOF RMSE: {rmse(y, oof):.6f}")
    print(f"Mean err: {err.mean():+.6f}, pred std: {oof.std():.5f}, optimal OLS slope: {np.cov(y, oof)[0,1]/np.var(oof):.5f}")

    # 1. Check nested linear slope/intercept re-calibration (convex blends shrink slightly!)
    oof_cal = np.zeros(len(y))
    slopes = []
    for tr, va in folds:
        X1 = np.column_stack([oof[tr], np.ones(len(tr))])
        coef = np.linalg.lstsq(X1, y[tr], rcond=None)[0]
        slopes.append(coef[0])
        oof_cal[va] = np.clip(coef[0] * oof[va] + coef[1], 1.0, 5.0)
    print(f"1. Nested linear recalibration: OOF={rmse(y, oof_cal):.6f} (gain={rmse(y, oof)-rmse(y, oof_cal):+.6f}, mean slope={np.mean(slopes):.4f})")

    # 2. Check Onboard vs Returning slope & bias!
    for lbl, m in [("Onboard (day 0, 43.3%)", is_onb), ("Returning (day > 0, 56.7%)", ~is_onb)]:
        sl = np.cov(y[m], oof[m])[0, 1] / np.var(oof[m])
        print(f"   {lbl:28s}: RMSE={rmse(y[m], oof[m]):.5f}, bias={err[m].mean():+.5f}, slope={sl:.5f}")

    # 3. Check movie ratings, 1-star, 5-star, missingness, lag signs vs residual!
    print("\n2. Strongest single-movie correlations with residual (e = y - pred):")
    rows = []
    for j, t in enumerate(d.movies.title):
        m = obs[:, j]
        r_val = np.corrcoef(X[m, j], err[m])[0, 1]
        r_1 = np.corrcoef((X[:, j] == 1).astype(float), err)[0, 1]
        r_5 = np.corrcoef((X[:, j] == 5).astype(float), err)[0, 1]
        r_miss = np.corrcoef((~m).astype(float), err)[0, 1] if m.sum() < len(y) else 0.0
        r_same = np.corrcoef((m & (lags[:, j] == 0)).astype(float), err)[0, 1]
        r_bef = np.corrcoef((m & (lags[:, j] < 0)).astype(float), err)[0, 1]
        r_aft = np.corrcoef((m & (lags[:, j] > 0)).astype(float), err)[0, 1]
        mx = max(abs(r_val), abs(r_1), abs(r_5), abs(r_miss), abs(r_same), abs(r_bef), abs(r_aft))
        rows.append((j, t[:26], r_val, r_1, r_5, r_miss, r_same, r_bef, r_aft, mx))
    dfm = pd.DataFrame(rows, columns=["j", "title", "val", "is1", "is5", "miss", "same", "bef", "aft", "max"])
    print(dfm.sort_values("max", ascending=False).head(15).drop(columns="max").round(4).to_string(index=False))

    # 4. Check: Do Onboarding users vs Returning users have DIFFERENT movie correlations with y?!
    print("\n3. Top movies where corr(r_j, y) DIFFERS MOST between Onboard (day 0) and Returning (day > 0):")
    diffs = []
    for j, t in enumerate(d.movies.title):
        m0 = obs[:, j] & is_onb
        m1 = obs[:, j] & (~is_onb)
        c0 = np.corrcoef(X[m0, j], y[m0])[0, 1]
        c1 = np.corrcoef(X[m1, j], y[m1])[0, 1]
        # Also same-day corr on Onboard vs Returning!
        ms0 = m0 & (lags[:, j] == 0)
        ms1 = m1 & (lags[:, j] == 0)
        cs0 = np.corrcoef(X[ms0, j], y[ms0])[0, 1] if ms0.sum() > 100 else np.nan
        cs1 = np.corrcoef(X[ms1, j], y[ms1])[0, 1] if ms1.sum() > 100 else np.nan
        diffs.append((t[:28], c0, c1, c1 - c0, cs0, cs1))
    dfd = pd.DataFrame(diffs, columns=["title", "r_onb", "r_ret", "diff", "r_same_onb", "r_same_ret"])
    dfd["ad"] = dfd["diff"].abs()
    print(dfd.sort_values("ad", ascending=False).head(12).drop(columns="ad").round(3).to_string(index=False))

    # 5. Check: How much better is same-day correlation vs other-day correlation on Onboard vs Returning?
    print("\n4. Top-5 rom-coms: same-day vs other-day corr with y, SPLIT by Onboard vs Returning!")
    for j in [67, 34, 9, 44, 70]:  # Wedding Planner, Two Weeks Notice, Sweet Home Alabama, etc.
        pass
    corrs_all = [np.corrcoef(X[obs[:, j], j], y[obs[:, j]])[0, 1] for j in range(99)]
    for j in np.argsort(corrs_all)[-6:][::-1]:
        t = d.movies.title.iloc[j][:26]
        res_str = []
        for lbl, reg in [("ONB", is_onb), ("RET", ~is_onb)]:
            ms = obs[:, j] & reg & (lags[:, j] == 0)
            mo = obs[:, j] & reg & (lags[:, j] != 0)
            res_str.append(f"{lbl}: same={np.corrcoef(X[ms,j],y[ms])[0,1]:.3f}(n={ms.sum():4d}) other={np.corrcoef(X[mo,j],y[mo])[0,1]:.3f}(n={mo.sum():4d})")
        print(f"  {t:26s} | " + " | ".join(res_str))

    # 6. Check EXACT DATE CO-OCCURRENCE across users (do two users sharing >=2 exact rating dates
    #    on ANY movies share correlated residuals — e.g. Netflix queue / household / cohort?!)
    print("\n5. Checking residual correlation vs user-user feature/prediction patterns:")
    # Check if residual correlates with ANY non-linear function of the 12 model predictions
    p_std = P.std(axis=1)
    p_range = P.max(axis=1) - P.min(axis=1)
    p_skew = ((P - P.mean(axis=1, keepdims=True)) ** 3).mean(axis=1) / (p_std ** 3 + 1e-8)
    print(f"  corr(p_std, err)={np.corrcoef(p_std, err)[0,1]:+.4f} | corr(p_range, err)={np.corrcoef(p_range, err)[0,1]:+.4f} | corr(p_skew, err)={np.corrcoef(p_skew, err)[0,1]:+.4f}")

    # Check if residual correlates with exact-day rating counts of OTHER movies on day yd!
    # E.g., did Miss Congeniality get rated on a day when OTHER rom-coms spiked in volume?!
    print("\n6. Check movie-level exact-day target bias vs lag=1..7 & Netflix exact-date bursts:")
    for bw_mode, w_fn in [
        ("exact lag=0", lambda df: (df == 0).astype(float)),
        ("lag 0 + 0.3*lag1", lambda df: (df == 0) + 0.3 * (df == 1)),
        ("lag 1..5 only (exclude 0!)", lambda df: ((df >= 1) & (df <= 5)).astype(float)),
    ]:
        oof_d = np.zeros(len(y))
        for tr, va in folds:
            diff = np.abs(yd[va][:, None] - yd[tr][None, :])
            W = w_fn(diff)
            oof_d[va] = np.clip(oof[va] + (W @ err[tr]) / (W.sum(1) + 150.0), 1.0, 5.0)
        print(f"  {bw_mode:28s}: OOF={rmse(y, oof_d):.6f} ({rmse(y, oof)-rmse(y, oof_d):+.6f})")

    # 7. Check user-rating-distribution entropy, consecutive-movie correlation, & same-day rating variance!
    same_m = obs & (lags == 0)
    n_same = same_m.sum(axis=1)
    same_mean = np.where(n_same > 0, (same_m * np.nan_to_num(X)).sum(1) / np.maximum(n_same, 1), np.nanmean(X, 1))
    same_var = np.where(n_same > 1, (same_m * (np.nan_to_num(X) - same_mean[:, None])**2).sum(1) / np.maximum(n_same - 1, 1), 0.0)
    # Check exact-day variance of ALL ratings on day yd!
    print(f"  corr(same_std, err)={np.corrcoef(np.sqrt(same_var), err)[0,1]:+.4f} | corr(same_std, |err|)={np.corrcoef(np.sqrt(same_var), np.abs(err))[0,1]:+.4f}")

    # 8. Check correlation of residual with user's rating of EACH movie RELATIVE TO EXACT-DAY peers
    #    and check if rating Miss Congeniality on the SAME DAY as a 1-star or 5-star movie matters!
    same_1 = (same_m & (X == 1)).sum(1)
    same_5 = (same_m & (X == 5)).sum(1)
    print(f"  corr(same_1>0, err)={np.corrcoef((same_1>0).astype(float), err)[0,1]:+.4f} | corr(same_5>0, err)={np.corrcoef((same_5>0).astype(float), err)[0,1]:+.4f}")


if __name__ == "__main__":
    main()
