"""
07_error_diagnostics.py
=======================
Deep diagnostic audit of our 0.743865 OOF super-ensemble residuals (e = y - pred)
to discover EVERY remaining source of signal before designing Round 4 models.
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
    lags = D - yd[:, None]
    obs = np.isfinite(X)
    folds = get_shared_folds(len(y), 10, 42)

    names = [p.stem[4:] for p in sorted(STAGE_DIR.glob("oof_*.npy"))
             if not p.stem.endswith("_feats") and (STAGE_DIR / f"test_{p.stem[4:]}.npy").exists()]
    P_all = np.column_stack([np.load(STAGE_DIR / f"oof_{n}.npy") for n in names])
    keep = [j for j in range(len(names)) if rmse(y, P_all[:, j]) < 0.754]
    names = [names[j] for j in keep]
    P = P_all[:, keep]

    oof_ens = np.zeros(len(y))
    for tr, va in folds:
        w = fit_convex(P[tr], y[tr], l2=0.01)
        oof_ens[va] = np.clip(P[va] @ w, 1.0, 5.0)
    err = y - oof_ens
    print(f"Base nested ensemble OOF RMSE: {rmse(y, oof_ens):.6f}")
    print(f"Mean residual: {err.mean():+.6f}, Std: {err.std():.6f}")

    # 1. Calibration by predicted value decile
    print("\n1. Calibration by predicted decile (positive err = underpredicted):")
    q = pd.qcut(oof_ens, 10)
    df_cal = pd.DataFrame({"pred": oof_ens, "y": y, "err": err, "dec": q})
    g = df_cal.groupby("dec", observed=True).agg(
        n=("y", "size"), pred_mean=("pred", "mean"), y_mean=("y", "mean"),
        bias=("err", "mean"), rmse=("err", lambda s: np.sqrt(np.mean(s**2))),
    )
    print(g.round(4).to_string())

    # 2. Check linear / spline / post-hoc calibration (strictly nested!)
    from sklearn.linear_model import Ridge
    for deg in (1, 2, 3):
        oof_c = np.zeros(len(y))
        feats = np.column_stack([(oof_ens - 3.6) ** k for k in range(1, deg + 1)])
        for tr, va in folds:
            rg = Ridge(alpha=50.0).fit(feats[tr], y[tr])
            oof_c[va] = np.clip(rg.predict(feats[va]), 1.0, 5.0)
        print(f"Nested poly deg={deg} calibration OOF RMSE: {rmse(y, oof_c):.6f} ({rmse(y, oof_ens)-rmse(y, oof_c):+.6f})")

    # 3. Check residual correlations with raw movies, missingness, lags, date features
    print("\n2. Top movie ratings correlated with residual e = y - pred:")
    movie_corrs = []
    for j, title in enumerate(d.movies.title):
        m = obs[:, j]
        r_val = np.corrcoef(X[m, j], err[m])[0, 1]
        r_miss = np.corrcoef((~m).astype(float), err)[0, 1] if m.sum() < len(y) else 0.0
        same = m & (lags[:, j] == 0)
        r_same = np.corrcoef(same.astype(float), err)[0, 1]
        r_lag = np.corrcoef(lags[m, j], err[m])[0, 1]
        movie_corrs.append((j, title[:28], r_val, r_miss, r_same, r_lag))
    mc = pd.DataFrame(movie_corrs, columns=["j", "title", "r_val", "r_miss", "r_same", "r_lag"])
    mc["max_abs"] = mc[["r_val", "r_miss", "r_same", "r_lag"]].abs().max(axis=1)
    print(mc.sort_values("max_abs", ascending=False).head(15).round(4).to_string(index=False))

    # 4. Check residual correlations with user/date/session/model-spread meta-features
    print("\n3. Residual correlations with meta/temporal/user features:")
    same_cnt = ((lags == 0) & obs).sum(axis=1)
    n_obs = obs.sum(axis=1)
    u_mean = np.nanmean(X, axis=1)
    u_std = np.nanstd(X, axis=1)
    p_std = P.std(axis=1)
    min_d = np.nanmin(D, axis=1)
    max_d = np.nanmax(D, axis=1)
    # Day of week, day of year, exact calendar date, days since release of Miss Congeniality
    dow = yd % 7
    doy = yd % 365.25
    # Exact date duplicates across users! Are there burst dates / Netflix UI changes?
    # User's rating-date entropy / # distinct rating days!
    n_days = np.array([len(np.unique(D[i, obs[i]])) for i in range(len(y))])
    # Fraction of movies rated on the user's VERY FIRST day on Netflix (onboarding binge!)
    onboard_day = (D == min_d[:, None]) & obs
    is_y_onboard = (yd == min_d).astype(float)
    n_onboard = onboard_day.sum(axis=1)
    # Exact lag=0 vs lag=+-1 vs lag=+-2..7
    lag_1 = ((np.abs(lags) == 1) & obs).sum(axis=1)
    # Number of 5-star and 1-star ratings by user
    f1 = (X == 1).sum(axis=1) / n_obs
    f5 = (X == 5).sum(axis=1) / n_obs
    # Mean release year of movies rated by user & movies rated 5 stars
    yrs = d.movies.year.values
    mean_yr = (np.where(obs, yrs[None, :], 0.0).sum(axis=1)) / n_obs
    # Release-year weighted rating slope (does user prefer older or newer movies?)
    yr_c = yrs - yrs.mean()
    yr_slope = np.nansum((X - u_mean[:, None]) * yr_c[None, :], axis=1) / np.maximum(np.where(obs, yr_c[None, :]**2, 0.0).sum(axis=1), 1.0)
    # Age of movie at rating time: D - (year - 1997)*365.25
    movie_rel_day = (yrs - 1997.0) * 365.25
    age_at_rating = D - movie_rel_day[None, :]
    mean_age_rated = np.nanmean(age_at_rating, axis=1)

    meta = {
        "y_date": yd, "days_since_first": yd - min_d, "days_until_last": max_d - yd,
        "span": max_d - min_d, "n_days": n_days, "is_y_onboard": is_y_onboard,
        "n_onboard": n_onboard, "same_cnt": same_cnt, "lag_1_cnt": lag_1,
        "n_obs": n_obs, "u_mean": u_mean, "u_std": u_std, "p_std": p_std,
        "f1": f1, "f5": f5, "dow": dow, "sin_doy": np.sin(2*np.pi*doy/365.25),
        "cos_doy": np.cos(2*np.pi*doy/365.25), "mean_yr": mean_yr, "yr_slope": yr_slope,
        "mean_age_rated": mean_age_rated,
    }
    for k, v in meta.items():
        r = np.corrcoef(v, err)[0, 1]
        r_abs = np.corrcoef(v, np.abs(err))[0, 1]
        print(f"  {k:18s}: corr(v, err)={r:+.4f}  |  corr(v, |err|)={r_abs:+.4f}")

    # 5. Check calendar-date regime shifts! (Netflix changed its rating UI / scale in 2004!)
    print("\n4. Residual bias & RMSE by target-date half-year (check Netflix regime shifts!):")
    origin = pd.Timestamp("1997-01-01")
    dt = origin + pd.to_timedelta(yd, unit="D")
    hy = dt.year.astype(str) + "-H" + np.where(dt.month <= 6, "1", "2")
    df_t = pd.DataFrame({"hy": hy, "y": y, "pred": oof_ens, "err": err, "yd": yd})
    gt = df_t.groupby("hy").agg(
        n=("y", "size"), y_mean=("y", "mean"), pred_mean=("pred", "mean"),
        bias=("err", "mean"), rmse=("err", lambda s: np.sqrt(np.mean(s**2))),
    )
    print(gt.round(4).to_string())

    # 6. Check per-model marginal drop-one impact on ensemble RMSE
    print("\n5. Leave-one-model-out / group ablation:")
    families = {
        "KRes_GBDT": [i for i, n in enumerate(names) if n.startswith("kres_")],
        "Ordinal_GBDT": [i for i, n in enumerate(names) if n.endswith("_ordinal") and not n.startswith("kernel_")],
        "Proxy_MT": [i for i, n in enumerate(names) if n.startswith("proxy_")],
        "Kernels": [i for i, n in enumerate(names) if n.startswith("kernel_")],
        "SessionMF": [i for i, n in enumerate(names) if n.startswith("smf_")],
        "Base_GBDT_MLP": [i for i, n in enumerate(names) if n in ("cat_resid", "lgb_resid", "xgb_resid", "cat_direct", "mlp_resid", "base_ridge_cg")],
    }
    for fam, idxs in families.items():
        keep_f = [i for i in range(len(names)) if i not in idxs]
        oof_f = np.zeros(len(y))
        for tr, va in folds:
            w = fit_convex(P[tr][:, keep_f], y[tr], l2=0.01)
            oof_f[va] = np.clip(P[va][:, keep_f] @ w, 1.0, 5.0)
        sc = rmse(y, oof_f)
        print(f"  Drop {fam:15s} ({len(idxs):2d} models): OOF={sc:.6f} (delta={sc - rmse(y, oof_ens):+.6f})")


if __name__ == "__main__":
    main()
