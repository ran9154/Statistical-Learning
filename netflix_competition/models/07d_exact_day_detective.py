"""
07d_exact_day_detective.py
==========================
Statistical detective check on the exact-day signal we just discovered!
Tests:
  1. Exact y_date target residual smoothing across priors & fold-by-fold consistency
  2. Test-set overlap: how many of the 2,931 test users share exact y_date with train?
  3. Exact-day *onboarding* cohort (min_date) effect!
  4. Exact-day *global Netflix mood* across all 99 movies on day t (transductive!)
  5. Exact-day *movie-date* drift mu_j(d_{u,j}) across all 12,931 users!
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


def fit_convex(P, y, l2=0.10):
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
    X_tr, X_te = d.X_train.values, d.X_test.values
    D_tr, D_te = d.D_train.values, d.D_test.values
    yd_tr, yd_te = d.y_date_train.values, d.y_date_test.values
    min_tr = np.nanmin(D_tr, axis=1)
    min_te = np.nanmin(D_te, axis=1)
    folds = get_shared_folds(len(y), 10, 42)

    names = [p.stem[4:] for p in sorted(STAGE_DIR.glob("oof_*.npy"))
             if not p.stem.endswith("_feats") and (STAGE_DIR / f"test_{p.stem[4:]}.npy").exists()]
    P_all = np.column_stack([np.load(STAGE_DIR / f"oof_{n}.npy") for n in names])
    core = [
        "kres_cat", "kres_lgb", "kres_xgb",
        "cat_ordinal", "lgb_ordinal", "xgb_ordinal",
        "proxy_cat", "proxy_lgb", "proxy_lgb_ord",
        "smf_lgb", "smf_cat",
        "kernel_mat", "kernel_smf_matern",
    ]
    P = P_all[:, [names.index(c) for c in core]]

    oof_base = np.zeros(len(y))
    for tr, va in folds:
        w = fit_convex(P[tr], y[tr], l2=0.10)
        oof_base[va] = np.clip(P[va] @ w, 1.0, 5.0)
    base_sc = rmse(y, oof_base)
    print(f"Base Core-13 (l2=0.10): {base_sc:.6f}")

    # 1. Exact y_date residual smoothing across priors + per-fold wins
    print("\n1. Exact same y_date residual smoothing (strictly nested 10-fold CV):")
    for prior in (10.0, 20.0, 40.0, 80.0, 150.0, 300.0):
        oof_s = np.zeros(len(y))
        wins = 0
        for tr, va in folds:
            err_tr = y[tr] - oof_base[tr]
            s_map = pd.Series(err_tr).groupby(yd_tr[tr]).agg(["sum", "count"])
            sums = pd.Series(yd_tr[va]).map(s_map["sum"]).fillna(0.0).values
            cnts = pd.Series(yd_tr[va]).map(s_map["count"]).fillna(0.0).values
            oof_s[va] = np.clip(oof_base[va] + sums / (cnts + prior), 1.0, 5.0)
            wins += int(rmse(y[va], oof_s[va]) < rmse(y[va], oof_base[va]))
        sc = rmse(y, oof_s)
        print(f"  prior={prior:5.1f} -> OOF={sc:.6f} (gain={base_sc-sc:+.6f}, {wins}/10 folds)")

    # Check +-1 day window too!
    print("\n2. Exact +-1 day y_date smoothing:")
    for prior in (20.0, 50.0, 100.0, 200.0):
        oof_s = np.zeros(len(y))
        wins = 0
        for tr, va in folds:
            err_tr = y[tr] - oof_base[tr]
            diff = np.abs(yd_tr[va][:, None] - yd_tr[tr][None, :])
            W = np.where(diff == 0, 1.0, np.where(diff == 1, 0.35, 0.0))
            oof_s[va] = np.clip(oof_base[va] + (W @ err_tr) / (W.sum(1) + prior), 1.0, 5.0)
            wins += int(rmse(y[va], oof_s[va]) < rmse(y[va], oof_base[va]))
        sc = rmse(y, oof_s)
        print(f"  +-1d prior={prior:5.1f} -> OOF={sc:.6f} (gain={base_sc-sc:+.6f}, {wins}/10 folds)")

    # 3. Exact min_date (signup cohort) smoothing!
    print("\n3. Exact same min_date (Netflix signup day) smoothing:")
    for prior in (20.0, 60.0, 150.0):
        oof_s = np.zeros(len(y))
        wins = 0
        for tr, va in folds:
            err_tr = y[tr] - oof_base[tr]
            s_map = pd.Series(err_tr).groupby(min_tr[tr]).agg(["sum", "count"])
            sums = pd.Series(min_tr[va]).map(s_map["sum"]).fillna(0.0).values
            cnts = pd.Series(min_tr[va]).map(s_map["count"]).fillna(0.0).values
            oof_s[va] = np.clip(oof_base[va] + sums / (cnts + prior), 1.0, 5.0)
            wins += int(rmse(y[va], oof_s[va]) < rmse(y[va], oof_base[va]))
        sc = rmse(y, oof_s)
        print(f"  min_date prior={prior:5.1f} -> OOF={sc:.6f} (gain={base_sc-sc:+.6f}, {wins}/10 folds)")

    # 4. Exact y_date overlap between train and test!
    vc_tr = pd.Series(yd_tr).value_counts()
    cnt_te = pd.Series(yd_te).map(vc_tr).fillna(0).values
    print(f"\n4. Test users sharing exact y_date with >=1 train user: {(cnt_te >= 1).mean():.3f}, "
          f">=5: {(cnt_te >= 5).mean():.3f}, median train peers on exact y_date: {np.median(cnt_te):.1f}")

    # 5. Global daily rating mood across all 99 movies on exact day yd_tr!
    R_all = np.vstack([X_tr, X_te])
    D_all = np.vstack([D_tr, D_te])
    obs_all = np.isfinite(R_all)
    mu_m = np.nanmean(R_all, axis=0)
    mu_u = np.nanmean(R_all - mu_m, axis=1)
    resid_all = R_all - mu_m[None, :] - mu_u[:, None]
    # Group all ~1.08M ratings by exact calendar date!
    day_df = pd.DataFrame({"d": D_all[obs_all], "r": resid_all[obs_all]}).groupby("d")["r"].agg(["sum", "count"])
    day_mood = (day_df["sum"] / (day_df["count"] + 50.0))
    mood_tr = pd.Series(yd_tr).map(day_mood).fillna(0.0).values
    err = y - oof_base
    print(f"\n5. Global Netflix exact-day mood on y_date: corr(mood, err) = {np.corrcoef(mood_tr, err)[0, 1]:+.4f} "
          f"(std of day_mood = {mood_tr.std():.4f})")
    # Also test exact-day mood of ONLY the top-15 rom-coms on day y_date!
    top_mc = np.argsort([-abs(np.corrcoef(X_tr[np.isfinite(X_tr[:, j]), j], y[np.isfinite(X_tr[:, j])])[0, 1]) for j in range(99)])[:15]
    obs_top = obs_all[:, top_mc]
    d_top = D_all[:, top_mc][obs_top]
    r_top = resid_all[:, top_mc][obs_top]
    top_df = pd.DataFrame({"d": d_top, "r": r_top}).groupby("d")["r"].agg(["sum", "count"])
    top_mood = pd.Series(yd_tr).map(top_df["sum"] / (top_df["count"] + 20.0)).fillna(0.0).values
    print(f"   Top-15 rom-com exact-day mood on y_date: corr(mood, err) = {np.corrcoef(top_mood, err)[0, 1]:+.4f}")

    # 6. Check if y_date == 2247 or exact days have huge ANOVA F-statistic on err!
    vc = pd.Series(yd_tr).value_counts()
    big_days = vc[vc >= 10].index
    m_big = np.isin(yd_tr, big_days)
    from scipy.stats import f_oneway
    groups = [err[yd_tr == d_val] for d_val in big_days]
    f_stat, p_val = f_oneway(*groups)
    print(f"\n6. ANOVA of residual across {len(big_days)} days with n>=10 (covering {m_big.sum()} users): F={f_stat:.3f}, p={p_val:.6f}!")


if __name__ == "__main__":
    main()
