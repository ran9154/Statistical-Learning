"""
07e_verify_exact_day.py
=======================
100% ZERO-LEAKAGE verification of the exact-day signal!
Never touches `va` anywhere when computing training residuals.
Also checks:
  - Raw y ANOVA across exact y_date (zero models!)
  - Exact-day smoothing of (y - u_mean14) (zero models!)
  - Exact-day smoothing of (y - tr_only_ridge_pred) (100% leak-free!)
  - Exact-day ANOVA on ALL 99 auxiliary movies (12,931 users, zero y!)
  - Exact-day rating-volume (popularity of y_date) & exact-day auxiliary movie behavior!
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f_oneway
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import get_shared_folds  # noqa: E402


def main():
    d = load_data()
    y = d.y_train.values
    X_tr, X_te = d.X_train.values, d.X_test.values
    D_tr, D_te = d.D_train.values, d.D_test.values
    yd_tr, yd_te = d.y_date_train.values, d.y_date_test.values
    folds = get_shared_folds(len(y), 10, 42)

    # 1. Pure zero-model ANOVA of (y - u_mean14) across exact y_date!
    u14 = np.nanmean(X_tr[:, :14], axis=1)
    resid0 = y - u14
    vc = pd.Series(yd_tr).value_counts()
    big = vc[vc >= 10].index
    f0, p0 = f_oneway(*[y[yd_tr == dv] for dv in big])
    f1, p1 = f_oneway(*[resid0[yd_tr == dv] for dv in big])
    print(f"1. ZERO-MODEL ANOVA across {len(big)} days (n>=10):")
    print(f"   Raw y          : F={f0:.3f}, p={p0:.6e}")
    print(f"   Raw (y - u14)  : F={f1:.3f}, p={p1:.6e}")

    # 2. 100% LEAK-FREE test: fit simple Ridge ONLY on tr (inner-OOF for tr residuals!),
    #    then add exact-day residual smoothing to va!
    X_imp = np.where(np.isfinite(X_tr), X_tr, np.nanmean(X_tr, axis=0))
    X_feat = np.column_stack([X_imp, np.isnan(X_tr).astype(float)])
    oof_rg = np.zeros(len(y))
    oof_rg_day = {pr: np.zeros(len(y)) for pr in (40.0, 80.0, 150.0)}
    for tr, va in folds:
        sc = StandardScaler()
        Z_tr = sc.fit_transform(X_feat[tr])
        Z_va = sc.transform(X_feat[va])
        rg = Ridge(alpha=2000.0).fit(Z_tr, y[tr])
        p_va = np.clip(rg.predict(Z_va), 1.0, 5.0)
        oof_rg[va] = p_va
        # Strictly tr-only residuals (using tr in-sample or inner-CV — let's use exact LOO via hat diag or 5-fold inner CV!)
        p_tr_in = np.zeros(len(tr))
        for itr, iva in get_shared_folds(len(tr), 5, 123):
            sci = StandardScaler()
            rgi = Ridge(alpha=2000.0).fit(sci.fit_transform(X_feat[tr[itr]]), y[tr[itr]])
            p_tr_in[iva] = np.clip(rgi.predict(sci.transform(X_feat[tr[iva]])), 1.0, 5.0)
        err_tr = y[tr] - p_tr_in
        s_map = pd.Series(err_tr).groupby(yd_tr[tr]).agg(["sum", "count"])
        sums = pd.Series(yd_tr[va]).map(s_map["sum"]).fillna(0.0).values
        cnts = pd.Series(yd_tr[va]).map(s_map["count"]).fillna(0.0).values
        for pr in oof_rg_day:
            oof_rg_day[pr][va] = np.clip(p_va + sums / (cnts + pr), 1.0, 5.0)

    b_rg = rmse(y, oof_rg)
    print(f"\n2. 100% LEAK-FREE Ridge baseline: {b_rg:.6f}")
    for pr, arr in oof_rg_day.items():
        wins = sum(rmse(y[va], arr[va]) < rmse(y[va], oof_rg[va]) for _, va in folds)
        print(f"   + exact y_date (prior={pr:5.1f}): {rmse(y, arr):.6f} (gain={b_rg - rmse(y, arr):+.6f}, {wins}/10 folds)")

    # 3. Check exact-day effect on ALL 99 auxiliary movies (12,931 users, ZERO y!)
    R_all = np.vstack([X_tr, X_te])
    D_all = np.vstack([D_tr, D_te])
    obs_all = np.isfinite(R_all)
    u_all = np.nanmean(R_all, axis=1)
    pvals = []
    fstats = []
    for j in range(99):
        m = obs_all[:, j]
        dj = D_all[m, j]
        rj = R_all[m, j] - u_all[m]
        vcj = pd.Series(dj).value_counts()
        bigj = vcj[vcj >= 10].index
        if len(bigj) >= 20:
            fj, pj = f_oneway(*[rj[dj == dv] for dv in bigj])
            fstats.append(fj)
            pvals.append((pj, fj, d.movies.title.iloc[j]))
    pvals.sort()
    print(f"\n3. Exact-day ANOVA on ALL 99 auxiliary movies (12,931 users, ZERO y!):")
    print(f"   Movies with p < 0.01: {sum(p < 0.01 for p, _, _ in pvals)}/99  |  p < 0.001: {sum(p < 0.001 for p, _, _ in pvals)}/99  |  median F={np.median(fstats):.3f}")
    print("   Top 10 movies with strongest exact-day shifts:")
    for pj, fj, title in pvals[:10]:
        print(f"     {title[:35]:35s}: F={fj:.3f}, p={pj:.3e}")

    # 4. Check what's happening on the EXACT same day for Miss Congeniality!
    #    Does the NUMBER of users rating MC on day yd_tr (log1p(day_count)) predict y or err?
    all_yd = np.concatenate([yd_tr, yd_te])
    yd_vol = pd.Series(all_yd).value_counts()
    vol_tr = pd.Series(yd_tr).map(yd_vol).values
    print(f"\n4. Exact-day MC rating volume (train+test): corr(log1p(vol), y)={np.corrcoef(np.log1p(vol_tr), y)[0,1]:+.4f}, "
          f"corr(log1p(vol), y-u14)={np.corrcoef(np.log1p(vol_tr), resid0)[0,1]:+.4f}")

    # 5. Check exact-day variance! What is the estimated true daily variance sigma_day^2 vs noise sigma_eps^2?
    #    Under random effects model: y - pred = d_t + eps_i, F = 1 + n_bar * (sigma_day^2 / sigma_eps^2)
    print(f"\n5. Check exact-day signal on SAME-DAY vs DIFFERENT-DAY users (onboard vs returning)!")
    min_tr = np.nanmin(D_tr, axis=1)
    onb = (yd_tr == min_tr)
    for label, mask in [("Onboard (day 0)", onb), ("Returning (day > 0)", ~onb)]:
        vc_m = pd.Series(yd_tr[mask]).value_counts()
        big_m = vc_m[vc_m >= 8].index
        fm, pm = f_oneway(*[resid0[mask][yd_tr[mask] == dv] for dv in big_m])
        print(f"   {label:22s}: {len(big_m):3d} days (n>=8) -> F={fm:.3f}, p={pm:.4e}")


if __name__ == "__main__":
    main()
