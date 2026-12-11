"""
07c_temporal_and_onboard_check.py
=================================
Quick 3-second nested-CV diagnostic checks on our Core-13 residuals:
  1. Smooth non-linear y_date effect (RBF/Nadaraya-Watson on y_date, strictly nested)
  2. Regime-specific optimal ensemble weights (is_onboard == 1 vs 0, and high vs low u_std)
  3. Exact movie-time-drift residuals: r_{u,j} - mu_j(d_{u,j})
  4. Check if the 0.743652 Core-13 blend can go even lower with clean feature/model pruning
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
    D = d.D_train.values
    yd = d.y_date_train.values
    X = d.X_train.values
    min_d = np.nanmin(D, axis=1)
    is_onboard = (yd == min_d)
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
    idx = [names.index(c) for c in core]
    P = P_all[:, idx]

    # 1. Sweep l2 on Core-13
    print("=== 1. Core-13 convex blend L2 sweep ===")
    for l2 in (0.005, 0.01, 0.02, 0.04, 0.08, 0.15):
        oof = np.zeros(len(y))
        for tr, va in folds:
            w = fit_convex(P[tr], y[tr], l2=l2)
            oof[va] = np.clip(P[va] @ w, 1.0, 5.0)
        print(f"  l2={l2:6.3f} -> OOF RMSE = {rmse(y, oof):.6f}")

    # Base OOF at l2=0.01
    oof_base = np.zeros(len(y))
    for tr, va in folds:
        w = fit_convex(P[tr], y[tr], l2=0.01)
        oof_base[va] = np.clip(P[va] @ w, 1.0, 5.0)
    print(f"\nBase Core-13 (l2=0.01): {rmse(y, oof_base):.6f}")

    # 2. Check smooth y_date kernel correction (strictly nested!)
    print("\n=== 2. Nested smooth y_date residual correction ===")
    for bw in (15.0, 30.0, 60.0, 120.0):
        for prior in (20.0, 60.0, 150.0):
            oof_t = np.zeros(len(y))
            for tr, va in folds:
                err_tr = y[tr] - oof_base[tr]
                K = np.exp(-0.5 * ((yd[va][:, None] - yd[tr][None, :]) / bw) ** 2)
                corr = (K @ err_tr) / (K.sum(axis=1) + prior)
                oof_t[va] = np.clip(oof_base[va] + corr, 1.0, 5.0)
            sc = rmse(y, oof_t)
            if sc < rmse(y, oof_base):
                print(f"  GAIN! bw={bw:5.1f}, prior={prior:5.1f} -> OOF={sc:.6f} ({rmse(y, oof_base)-sc:+.6f})")

    # 3. Check regime-specific ensemble weights (onboard vs returning)!
    print("\n=== 3. Regime-specific convex weights (is_onboard == 1 vs 0) ===")
    for l2 in (0.01, 0.03, 0.08):
        oof_reg = np.zeros(len(y))
        for tr, va in folds:
            for flag in (False, True):
                m_tr = is_onboard[tr] == flag
                m_va = is_onboard[va] == flag
                w_r = fit_convex(P[tr][m_tr], y[tr][m_tr], l2=l2)
                oof_reg[va[m_va]] = np.clip(P[va][m_va] @ w_r, 1.0, 5.0)
        print(f"  Regime-split Core-13 (l2={l2:5.2f}): OOF={rmse(y, oof_reg):.6f} ({rmse(y, oof_base)-rmse(y, oof_reg):+.6f})")

    # Print deployed weights separately on onboard vs returning!
    w_on = fit_convex(P[is_onboard], y[is_onboard], l2=0.02)
    w_ret = fit_convex(P[~is_onboard], y[~is_onboard], l2=0.02)
    print("\nOptimal weights: Onboard (Day 0, 43.3%) vs Returning (Day >0, 56.7%):")
    for j, c in enumerate(core):
        print(f"  {c:20s}: onboard={100*w_on[j]:5.1f}%  |  returning={100*w_ret[j]:5.1f}%")

    # 4. Check per-model RMSE on Onboard vs Returning!
    print("\nPer-model RMSE on Onboard vs Returning:")
    for j, c in enumerate(core):
        print(f"  {c:20s}: onboard={rmse(y[is_onboard], P[is_onboard, j]):.4f}  |  returning={rmse(y[~is_onboard], P[~is_onboard, j]):.4f}")

    # 5. Check if rank-1..5 SVD on ALL 100 movies (with y included on tr only!) helps
    # Wait: check correlation of exact y_date neighbors' y with our residual!
    print("\n=== 4. Does exact same y_date (other users who rated MC on the EXACT same day) predict err? ===")
    oof_same_d = np.zeros(len(y))
    for tr, va in folds:
        err_tr = y[tr] - oof_base[tr]
        s_map = pd.Series(err_tr).groupby(yd[tr]).agg(["sum", "count"])
        sums = pd.Series(yd[va]).map(s_map["sum"]).fillna(0.0).values
        cnts = pd.Series(yd[va]).map(s_map["count"]).fillna(0.0).values
        oof_same_d[va] = np.clip(oof_base[va] + sums / (cnts + 30.0), 1.0, 5.0)
    print(f"  Exact same y_date residual smoothing (prior=30): OOF={rmse(y, oof_same_d):.6f} ({rmse(y, oof_base)-rmse(y, oof_same_d):+.6f})")


if __name__ == "__main__":
    main()
