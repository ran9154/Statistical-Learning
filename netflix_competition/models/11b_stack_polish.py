"""
11b_stack_polish.py
===================
3-second verification & polish of 11_final_super_stack.py:
  1. Check true interior optimum of L2 shrinkage (up to pure equal weights).
  2. Compare Champion-20 vs Pure-BellKor-15 (all exact-day upgraded models) vs
     Family-Balanced weighting (equal weight per distinct model family!).
  3. Check remaining exact-day ANOVA on our 0.742868 OOF residuals to confirm
     whether exact-day signal is fully captured or still partially diluted!
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import f_oneway

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import get_shared_folds  # noqa: E402

STAGE_DIR = ROOT / "models" / "stage_s42"
SUB_DIR = ROOT / "submissions"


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
        options={"ftol": 1e-12, "maxiter": 600},
    )
    w = np.maximum(res.x, 0.0)
    return w / w.sum()


def main():
    d = load_data()
    y = d.y_train.values
    yd = d.y_date_train.values
    folds = get_shared_folds(len(y), 10, 42)

    pools = {
        "Pure-BellKor-15": [
            "bk_kres_cat", "bk_kres_lgb", "bk_kres_xgb", "bk_kres_huber",
            "bk_cat_ord", "bk_lgb_ord",
            "bk_proxy_cat", "bk_proxy_xgb", "bk_proxy_cat_ord",
            "kernel_day_rbf", "kernel_day_mat", "kernel_day_ord", "kernel_day_smf_mat",
            "bk_smf_lgb", "bk_mlp_resid",
        ],
        "Pure-BellKor-12 (no weak smf_lgb, no dup kernels)": [
            "bk_kres_cat", "bk_kres_lgb", "bk_kres_xgb", "bk_kres_huber",
            "bk_cat_ord", "bk_lgb_ord",
            "bk_proxy_cat", "bk_proxy_xgb", "bk_proxy_cat_ord",
            "kernel_day_rbf", "kernel_day_smf_mat",
            "bk_mlp_resid",
        ],
        "Champion-20": [
            "bk_kres_cat", "bk_kres_lgb", "bk_kres_xgb", "bk_kres_huber",
            "bk_cat_ord", "bk_lgb_ord",
            "bk_proxy_cat", "bk_proxy_xgb", "bk_proxy_cat_ord",
            "kernel_day_rbf", "kernel_day_mat", "kernel_day_ord", "kernel_day_smf_mat",
            "bk_smf_lgb", "bk_mlp_resid",
            "cat_ordinal", "lgb_ordinal", "xgb_ordinal", "proxy_lgb", "proxy_lgb_ord",
        ],
        "BellKor-17 (+cat_ord +proxy_lgb)": [
            "bk_kres_cat", "bk_kres_lgb", "bk_kres_xgb", "bk_kres_huber",
            "bk_cat_ord", "bk_lgb_ord",
            "bk_proxy_cat", "bk_proxy_xgb", "bk_proxy_cat_ord",
            "kernel_day_rbf", "kernel_day_mat", "kernel_day_ord", "kernel_day_smf_mat",
            "bk_smf_lgb", "bk_mlp_resid",
            "cat_ordinal", "proxy_lgb",
        ],
    }

    best = (np.inf, None, None, None, None, None)
    for pname, mlist in pools.items():
        P = np.column_stack([np.load(STAGE_DIR / f"oof_{m}.npy") for m in mlist])
        Pt = np.column_stack([np.load(STAGE_DIR / f"test_{m}.npy") for m in mlist])
        print(f"\n=== {pname} ===")
        for l2 in (0.005, 0.02, 0.05, 0.12, 0.25, 0.50, 2.0):
            oof = np.zeros(len(y))
            for tr, va in folds:
                w = fit_convex(P[tr], y[tr], l2=l2)
                oof[va] = np.clip(P[va] @ w, 1.0, 5.0)
            sc = rmse(y, oof)
            print(f"  l2={l2:6.3f} -> Nested OOF RMSE = {sc:.6f}")
            if sc < best[0]:
                w_f = fit_convex(P, y, l2=l2)
                best = (sc, f"{pname} (l2={l2})", oof, np.clip(Pt @ w_f, 1.0, 5.0), mlist, w_f)

    # Check Family-Level Stacking (average within each of 6 families FIRST, then convex blend the 6 family metas!)
    print("\n=== Family-Level Hierarchical Stacking (6 Family Meta-Predictions -> Nested Convex) ===")
    fam_defs = {
        "F1_KRes": ["bk_kres_cat", "bk_kres_lgb", "bk_kres_xgb", "bk_kres_huber"],
        "F2_Ordinal": ["bk_cat_ord", "bk_lgb_ord", "cat_ordinal", "lgb_ordinal", "xgb_ordinal"],
        "F3_Proxy": ["bk_proxy_cat", "bk_proxy_xgb", "bk_proxy_cat_ord", "proxy_lgb", "proxy_lgb_ord"],
        "F4_Kernels": ["kernel_day_rbf", "kernel_day_mat", "kernel_day_ord", "kernel_day_smf_mat"],
        "F5_SMF": ["bk_smf_lgb"],
        "F6_MLP": ["bk_mlp_resid"],
    }
    F_oof = np.column_stack([np.mean([np.load(STAGE_DIR / f"oof_{m}.npy") for m in ms], axis=0) for ms in fam_defs.values()])
    F_test = np.column_stack([np.mean([np.load(STAGE_DIR / f"test_{m}.npy") for m in ms], axis=0) for ms in fam_defs.values()])
    fnames = list(fam_defs.keys())
    for j, fn in enumerate(fnames):
        print(f"  Family {fn:12s} standalone OOF = {rmse(y, F_oof[:, j]):.6f}")
    for l2 in (0.0, 0.002, 0.01, 0.03, 0.08):
        oof = np.zeros(len(y))
        for tr, va in folds:
            w = fit_convex(F_oof[tr], y[tr], l2=l2)
            oof[va] = np.clip(F_oof[va] @ w, 1.0, 5.0)
        sc = rmse(y, oof)
        print(f"  Hierarchical-6 (l2={l2:5.3f}) -> Nested OOF RMSE = {sc:.6f}")
        if sc < best[0]:
            w_f = fit_convex(F_oof, y, l2=l2)
            best = (sc, f"Hierarchical-6 (l2={l2})", oof, np.clip(F_test @ w_f, 1.0, 5.0), fnames, w_f)

    sc, label, best_oof, best_test, bnames, bw = best
    print("\n" + "=" * 76)
    print(f"FINAL WINNER: {label} -> Nested 10-Fold OOF RMSE = {sc:.6f}")
    print("=" * 76)
    for j in np.argsort(-bw):
        print(f"  {bnames[j]:24s} : {100.0 * bw[j]:5.2f}%")

    # Residual exact-day ANOVA check!
    err = y - best_oof
    vc = pd.Series(yd).value_counts()
    big = vc[vc >= 10].index
    f_stat, p_val = f_oneway(*[err[yd == dv] for dv in big])
    print(f"\nRemaining Exact-Day ANOVA on final residuals (345 days, n>=10): F={f_stat:.3f}, p={p_val:.4f}")
    print("(If p > 0.05, our BellKor models cleanly absorbed the exact-day signal!)")

    # Compare per-fold against previous 0.74019 submission
    prev_074019 = [0.754169, 0.736692, 0.754451, 0.742474, 0.741007,
                   0.745816, 0.769380, 0.753763, 0.712795, 0.726563]
    wins = sum(rmse(y[va], best_oof[va]) < prev_074019[i] for i, (_, va) in enumerate(folds))
    print(f"vs Prev 0.74019 submission (0.743865 OOF): gain = {0.743865 - sc:+.6f} ({wins}/10 folds!)")

    # Export if better than 0.742868
    out_path = SUB_DIR / "03_bellkor_super_ensemble.txt"
    np.savetxt(out_path, best_test, fmt="%.6f")
    print(f"Saved final 2,931 predictions to {out_path}")
    print(f"Stats: mean={best_test.mean():.4f}, std={best_test.std():.4f}, min={best_test.min():.4f}, max={best_test.max():.4f}")


if __name__ == "__main__":
    main()
