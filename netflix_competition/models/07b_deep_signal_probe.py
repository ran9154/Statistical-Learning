"""
07b_deep_signal_probe.py
========================
Quick probe of:
  1. Exact Netflix temporal regime shifts (mean/std of X and y by date window)
  2. Onboarding-day (y_date == min_date) vs returning-user (y_date > min_date) behavior
  3. Exact duplicate rating-date / batch patterns & movie release-year interactions
  4. Pruned / clean subset stacking check on our EXISTING 24 models
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import get_shared_folds  # noqa: E402

STAGE_DIR = ROOT / "models" / "stage_s42"


def fit_convex(P, y, l2=0.01):
    n, m = P.shape
    w0 = np.ones(m) / m
    res = minimize(
        lambda w: float(np.mean((P @ w - y) ** 2) + l2 * np.sum((w - w0) ** 2)),
        w0,
        jac=lambda w: (2.0 / n) * (P.T @ (P @ w - y)) + 2.0 * l2 * (w - w0),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-12, "maxiter": 500},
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
    folds = get_shared_folds(len(y), 10, 42)

    names = [p.stem[4:] for p in sorted(STAGE_DIR.glob("oof_*.npy"))
             if not p.stem.endswith("_feats") and (STAGE_DIR / f"test_{p.stem[4:]}.npy").exists()]
    P_all = np.column_stack([np.load(STAGE_DIR / f"oof_{n}.npy") for n in names])

    # 1. Greedy forward / backward model selection (strictly nested!) to see clean ensemble ceiling
    print("=== 1. Clean subset convex blend (nested 10-fold CV) ===")
    core = [
        "kres_cat", "kres_lgb", "kres_xgb",
        "cat_ordinal", "lgb_ordinal", "xgb_ordinal",
        "proxy_cat", "proxy_lgb", "proxy_lgb_ord",
        "smf_lgb", "smf_cat",
        "kernel_mat", "kernel_smf_matern",
    ]
    idx_core = [names.index(c) for c in core]
    for l2 in (0.0, 1e-4, 5e-4, 2e-3, 5e-3, 1e-2):
        oof = np.zeros(len(y))
        for tr, va in folds:
            w = fit_convex(P_all[tr][:, idx_core], y[tr], l2=l2)
            oof[va] = np.clip(P_all[va][:, idx_core] @ w, 1.0, 5.0)
        print(f"  Core-13 (l2={l2:7.4f}): OOF RMSE = {rmse(y, oof):.6f}")

    # Best core OOF for diagnostics
    oof_best = np.zeros(len(y))
    for tr, va in folds:
        w = fit_convex(P_all[tr][:, idx_core], y[tr], l2=2e-3)
        oof_best[va] = np.clip(P_all[va][:, idx_core] @ w, 1.0, 5.0)
    err = y - oof_best

    # 2. Onboarding vs returning user regime!
    min_d = np.nanmin(D, axis=1)
    days_since_first = yd - min_d
    print("\n=== 2. Onboarding vs Returning User Regime (y_date - min_date) ===")
    bins = [-9999, -1, 0, 7, 60, 365, 9999]
    labels = ["before_all_99", "exact_day_0 (onboard)", "1-7d", "8-60d", "61-365d", ">365d"]
    grp = pd.cut(days_since_first, bins=bins, labels=labels)
    df = pd.DataFrame({
        "grp": grp, "y": y, "pred": oof_best, "err": err,
        "same_cnt": ((lags == 0) & obs).sum(1),
        "n_obs": obs.sum(1),
    })
    print(df.groupby("grp", observed=True).agg(
        n=("y", "size"), y_mean=("y", "mean"), pred_mean=("pred", "mean"),
        bias=("err", "mean"), rmse=("err", lambda s: np.sqrt(np.mean(s**2))),
        med_same=("same_cnt", "median"),
    ).round(4).to_string())

    # 3. Check 2004-H2 jump — exact day-bucket breakdown!
    print("\n=== 3. Fine-grained target-date (y_date) buckets around 2003-2005 ===")
    yd_bins = [1100, 1400, 1700, 2000, 2200, 2400, 2550, 2650, 2720, 2780, 2850, 3000]
    df_d = pd.DataFrame({
        "b": pd.cut(yd, yd_bins), "y": y, "pred": oof_best, "err": err,
        "u_mean": np.nanmean(X, axis=1), "u_std": np.nanstd(X, axis=1),
    })
    print(df_d.groupby("b", observed=True).agg(
        n=("y", "size"), y_mean=("y", "mean"), bias=("err", "mean"),
        rmse=("err", lambda s: np.sqrt(np.mean(s**2))),
        u_mean=("u_mean", "mean"), u_std=("u_std", "mean"),
    ).round(4).to_string())

    # 4. Check exact-date cluster bursts in y_date (are specific dates anomalous?)
    print("\n=== 4. Top 10 most frequent exact y_date values ===")
    vc = pd.Series(yd).value_counts().head(10)
    for dt_val, cnt in vc.items():
        m = (yd == dt_val)
        print(f"  y_date={int(dt_val)} ({pd.Timestamp('1997-01-01')+pd.Timedelta(days=int(dt_val)):%Y-%m-%d}): n={cnt:3d}, y_mean={y[m].mean():.3f}, bias={err[m].mean():+.3f}, rmse={np.sqrt(np.mean(err[m]**2)):.4f}")

    # 5. Check test set distribution of days_since_first & y_date >= 2720!
    D_te = d.D_test.values
    yd_te = d.y_date_test.values
    min_d_te = np.nanmin(D_te, axis=1)
    print("\n=== 5. Train vs Test share of onboarding & late-2004 ===")
    print(f"  y_date == min_date : train={(days_since_first==0).mean():.3f}, test={(yd_te==min_d_te).mean():.3f}")
    print(f"  y_date <  min_date : train={(days_since_first<0).mean():.3f}, test={(yd_te<min_d_te).mean():.3f}")
    print(f"  y_date >= 2720     : train={(yd>=2720).mean():.3f}, test={(yd_te>=2720).mean():.3f}")

    # 6. Check if movie-date time drift (r_{u,j} - mu_j(d_{u,j})) differs from global r_{u,j} - mu_j!
    # Look at overall mean rating across all 99 movies vs rating date!
    print("\n=== 6. Global auxiliary rating mean & std by rating date (Netflix scale drift!) ===")
    flat_d = D[obs]
    flat_r = X[obs]
    for lo, hi in [(700, 1500), (1500, 2000), (2000, 2400), (2400, 2650), (2650, 2750), (2750, 3000)]:
        m = (flat_d >= lo) & (flat_d < hi)
        print(f"  date [{lo:4d},{hi:4d}): n={m.sum():7d}, mean_r={flat_r[m].mean():.4f}, std_r={flat_r[m].std():.4f}")


if __name__ == "__main__":
    main()
