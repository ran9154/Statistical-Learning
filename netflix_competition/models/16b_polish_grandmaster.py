"""
16b_polish_grandmaster.py
=========================
Final 5-second polish of 16_grandmaster_stack.py:
Includes the #1 single models (bk_kres_cat 0.74445, reg_mse_cat 0.74464,
kernel_day_rbf 0.74518, bk_mlp_resid 0.74520) alongside our brand-new
Super-Proxy Huber/Ordinal and Regime-Huber champions, strictly validated on
the shared 10-fold CV (seed=42).

Exports the winning predictions to:
    netflix_competition/submissions/04_grandmaster_ensemble.txt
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


def fit_convex(P: np.ndarray, y: np.ndarray, l2: float = 0.008) -> np.ndarray:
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
        "GM-15 (prev winner)": [
            "regime_cat_mat", "kernel_day_smf_mat", "nn_resnet_dual",
            "reg_huber_cat", "reg_huber_xgb", "reg_huber_lgb", "bk_kres_huber",
            "bk_cat_ord", "bk_lgb_ord", "reg_xgb_ord",
            "bk_proxy_cat", "bk_proxy_cat_ord", "bk_proxy_huber_cat",
            "bk_proxy_huber_lgb", "bk_proxy_lgb_ord",
        ],
        "GM-18 (+#1 single models: bk_kres_cat, reg_mse_cat, kernel_day_rbf, bk_mlp_resid)": [
            "bk_kres_cat", "reg_mse_cat", "bk_kres_huber",
            "reg_huber_cat", "reg_huber_xgb", "reg_huber_lgb",
            "bk_cat_ord", "bk_lgb_ord",
            "bk_proxy_cat", "bk_proxy_cat_ord", "bk_proxy_huber_cat",
            "bk_proxy_huber_lgb", "bk_proxy_lgb_ord",
            "kernel_day_rbf", "regime_cat_mat", "kernel_day_smf_mat",
            "bk_mlp_resid", "nn_resnet_dual",
        ],
        "GM-16 (cleanest non-redundant across all 6 families)": [
            "bk_kres_cat", "reg_mse_cat", "bk_kres_huber",
            "reg_huber_cat", "reg_huber_xgb", "reg_huber_lgb",
            "bk_cat_ord", "bk_lgb_ord",
            "bk_proxy_cat", "bk_proxy_cat_ord", "bk_proxy_huber_cat",
            "bk_proxy_huber_lgb", "bk_proxy_lgb_ord",
            "kernel_day_rbf", "kernel_day_smf_mat", "bk_mlp_resid",
        ],
        "GM-14 (ultra-lean champions)": [
            "bk_kres_cat", "bk_kres_huber", "reg_huber_lgb", "reg_huber_xgb", "reg_huber_cat",
            "bk_cat_ord", "bk_lgb_ord",
            "bk_proxy_huber_cat", "bk_proxy_huber_lgb", "bk_proxy_lgb_ord", "bk_proxy_cat", "bk_proxy_cat_ord",
            "kernel_day_rbf", "kernel_day_smf_mat",
        ],
    }

    best = (np.inf, None, None, None, None, None)
    for pname, ms in pools.items():
        P = np.column_stack([np.load(STAGE_DIR / f"oof_{m}.npy") for m in ms])
        Pt = np.column_stack([np.load(STAGE_DIR / f"test_{m}.npy") for m in ms])
        print(f"\n=== {pname} ===")
        for l2 in (0.002, 0.005, 0.010, 0.020, 0.040):
            oof = np.zeros(len(y))
            for tr, va in folds:
                oof[va] = np.clip(P[va] @ fit_convex(P[tr], y[tr], l2=l2), 1.0, 5.0)
            sc = rmse(y, oof)
            print(f"  l2={l2:.3f} -> Nested OOF RMSE = {sc:.6f}")
            if sc < best[0]:
                wf = fit_convex(P, y, l2=l2)
                best = (sc, f"{pname} (l2={l2})", oof, np.clip(Pt @ wf, 1.0, 5.0), ms, wf)

    best_sc, best_label, best_oof, best_test, bnames, bw = best

    # Compare vs our 0.74000 exact submission (0.742817 OOF) & Tamir E1 (0.74068 test, 0.744871 OOF)
    prev_ms = [
        "bk_kres_cat", "bk_kres_lgb", "bk_kres_xgb", "bk_kres_huber",
        "bk_cat_ord", "bk_lgb_ord", "bk_proxy_cat", "bk_proxy_xgb",
        "bk_proxy_cat_ord", "kernel_day_rbf", "kernel_day_smf_mat", "bk_mlp_resid",
    ]
    P_prev = np.column_stack([np.load(STAGE_DIR / f"oof_{m}.npy") for m in prev_ms])
    oof_074000 = np.zeros(len(y))
    for tr, va in folds:
        oof_074000[va] = np.clip(P_prev[va] @ fit_convex(P_prev[tr], y[tr], l2=0.005), 1.0, 5.0)

    print("\n" + "=" * 78)
    print(f"FINAL GRANDMASTER WINNER: {best_label}")
    print(f"STRICT NESTED 10-FOLD OOF RMSE = {best_sc:.6f}")
    print("=" * 78)
    for j in np.argsort(-bw):
        if bw[j] >= 0.002:
            print(f"  {bnames[j]:24s} : {100.0 * bw[j]:5.2f}%")

    wins = 0
    print("\nPer-fold RMSE vs our 0.74000 official submission (0.742817 OOF):")
    for f_idx, (_, va) in enumerate(folds):
        so = rmse(y[va], oof_074000[va])
        sn = rmse(y[va], best_oof[va])
        wins += int(sn < so)
        print(f"  Fold {f_idx+1:2d}: New={sn:.6f} | Prev0.74000={so:.6f} ({so - sn:+.6f})")
    print(f"  OVERALL: New={best_sc:.6f} | Prev0.74000={rmse(y, oof_074000):.6f} ({rmse(y, oof_074000) - best_sc:+.6f}, {wins}/10 folds!)")
    print(f"  vs Tamir E1 (0.74068 test, 0.744871 OOF): gain = {0.744871 - best_sc:+.6f}")

    # Residual Exact-Day ANOVA check
    err = y - best_oof
    vc = pd.Series(yd).value_counts()
    big = vc[vc >= 10].index
    f_stat, p_val = f_oneway(*[err[yd == dv] for dv in big])
    print(f"\nResidual Exact-Day ANOVA (345 days, n>=10): F={f_stat:.3f}, p={p_val:.4f}")

    # Check bias on Onboard vs Returning!
    D = d.D_train.values
    is_onb = (yd == np.nanmin(D, axis=1))
    print(f"Onboard RMSE={rmse(y[is_onb], best_oof[is_onb]):.5f} (bias={err[is_onb].mean():+.5f}) | "
          f"Returning RMSE={rmse(y[~is_onb], best_oof[~is_onb]):.5f} (bias={err[~is_onb].mean():+.5f})")

    assert len(best_test) == 2931 and np.all(np.isfinite(best_test))
    out_path = SUB_DIR / "04_grandmaster_ensemble.txt"
    np.savetxt(out_path, best_test, fmt="%.6f")
    old_test = np.loadtxt(SUB_DIR / "03_bellkor_super_ensemble.txt")
    print(f"\nExported 2,931 predictions to {out_path}")
    print(f"Stats: mean={best_test.mean():.4f}, std={best_test.std():.4f}, min={best_test.min():.4f}, max={best_test.max():.4f}")
    print(f"vs 03: corr={np.corrcoef(best_test, old_test)[0,1]:.5f}, RMSE diff={rmse(best_test, old_test):.5f}")


if __name__ == "__main__":
    main()
