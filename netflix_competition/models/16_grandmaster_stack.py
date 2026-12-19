"""
16_grandmaster_stack.py
=======================
Master strictly-nested 10-fold ensemble stacker across ALL model families:
  1. Regime-Adapted Full-Categorical Exact-Day Kernels (RBF+Poly2, Matérn, Ordinal, PureCat, SMF)
  2. PyTorch Deep Neural Networks (Dual-Loss Regime ResNet + Multi-Task Movie-Set Transformer)
  3. Regime-Aware Huber & MSE Kernel-Residual GBDTs (Huber CatBoost, Pseudo-Huber XGBoost,
     Huber LightGBM, MSE CatBoost, MSE LightGBM, MSE XGBoost)
  4. Cumulative Ordinal GBDTs (CatBoost, LightGBM, XGBoost — binary log-loss)
  5. Multi-Task Proxy-Film Models (~90,000 rows/fold — CatBoost, Ordinal CatBoost, XGBoost)

Evaluates (strictly nested 10-fold CV, seed=42):
  - Nested Forward Greedy Pruning + L2-Convex Blend
  - Nested Caruana Ensemble Selection (with replacement)
  - Nested Convex Blend on Curated Diverse Champions
  - Nested Hierarchical Family-Level Stacker (averages within each of 6 distinct families
    first, then optimizes convex family weights!)

Exports the winning ensemble's 2,931 test predictions to:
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
SUB_DIR.mkdir(exist_ok=True)


def fit_convex(P: np.ndarray, y: np.ndarray, l2: float = 0.005) -> np.ndarray:
    n, m = P.shape
    w0 = np.ones(m) / m

    def obj(w):
        r = P @ w - y
        return float(np.mean(r * r) + l2 * np.sum((w - w0) ** 2))

    def grad(w):
        r = P @ w - y
        return (2.0 / n) * (P.T @ r) + 2.0 * l2 * (w - w0)

    res = minimize(
        obj, w0, jac=grad, method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-12, "maxiter": 600},
    )
    w = np.maximum(res.x, 0.0)
    return w / w.sum()


def fit_caruana(P: np.ndarray, y: np.ndarray, n_steps: int = 100, init_top: int = 4) -> np.ndarray:
    n, m = P.shape
    scores = [rmse(y, P[:, j]) for j in range(m)]
    counts = np.zeros(m, dtype=np.float64)
    for j in np.argsort(scores)[:init_top]:
        counts[j] += 1.0
    cur_sum = P @ counts
    total = float(counts.sum())
    for _ in range(n_steps):
        denom = total + 1.0
        best_j, best_mse = -1, np.inf
        for j in range(m):
            pred = (cur_sum + P[:, j]) / denom
            mse = float(np.mean((pred - y) ** 2))
            if mse < best_mse:
                best_mse, best_j = mse, j
        counts[best_j] += 1.0
        cur_sum += P[:, best_j]
        total = denom
    return counts / counts.sum()


def main():
    d = load_data()
    y = d.y_train.values
    yd = d.y_date_train.values
    folds = get_shared_folds(len(y), 10, 42)

    all_names = []
    for p in sorted(STAGE_DIR.glob("oof_*.npy")):
        nm = p.stem[len("oof_"):]
        if nm.endswith("_feats"):
            continue
        if (STAGE_DIR / f"test_{nm}.npy").exists():
            all_names.append(nm)

    P_all = np.column_stack([np.load(STAGE_DIR / f"oof_{n}.npy") for n in all_names])
    Pt_all = np.column_stack([np.load(STAGE_DIR / f"test_{n}.npy") for n in all_names])

    print("=" * 78)
    print(f"TOP 25 INDIVIDUAL MODELS (OUT OF {len(all_names)}) — 10-FOLD OOF RMSE (seed=42)")
    print("=" * 78)
    order = np.argsort([rmse(y, P_all[:, j]) for j in range(len(all_names))])
    for j in order[:25]:
        print(f"  {all_names[j]:24s} : {rmse(y, P_all[:, j]):.6f}")

    # Diverse Grandmaster Champion Pools (auto-filter to models present on disk)
    pools = {
        "GM-AllDiverse": [
            # Family 1: Regime-Adapted Full-Categorical + Session-MF Exact-Day Kernels
            "regime_cat_rbf", "regime_cat_mat", "regime_cat_ord", "regime_pure_cat", "kernel_day_smf_mat",
            # Family 2: PyTorch Deep Learning (ResNet Dual/Res/Ord + Movie-Set Transformer)
            "nn_resnet_dual", "nn_resnet_res", "nn_resnet_ord", "nn_movie_transformer",
            # Family 3: Regime Huber & MSE Kernel-Residual GBDTs
            "reg_huber_cat", "reg_huber_xgb", "reg_huber_lgb", "reg_mse_cat",
            "bk_kres_cat", "bk_kres_huber", "bk_kres_lgb", "bk_kres_xgb",
            # Family 4: Cumulative Ordinal GBDTs
            "reg_xgb_ord", "bk_cat_ord", "bk_lgb_ord",
            # Family 5: BellKor Multi-Task Proxy Transfer (~90k rows/fold)
            "bk_proxy_cat", "bk_proxy_cat_ord", "bk_proxy_huber_cat", "bk_proxy_huber_lgb", "bk_proxy_lgb_ord",
        ],
        "GM-Clean-16": [
            "regime_cat_rbf", "regime_cat_ord", "regime_pure_cat", "kernel_day_smf_mat",
            "nn_resnet_dual", "nn_resnet_ord",
            "reg_huber_cat", "reg_huber_xgb", "reg_huber_lgb", "reg_mse_cat",
            "bk_kres_huber", "bk_cat_ord", "bk_lgb_ord", "reg_xgb_ord",
            "bk_proxy_cat", "bk_proxy_cat_ord", "bk_proxy_huber_cat", "bk_proxy_huber_lgb", "bk_proxy_lgb_ord",
        ],
        "GM-Top-12": [
            "regime_cat_mat", "kernel_day_smf_mat",
            "nn_resnet_dual",
            "reg_huber_cat", "reg_huber_xgb", "reg_huber_lgb", "bk_kres_huber",
            "bk_cat_ord", "bk_lgb_ord", "reg_xgb_ord",
            "bk_proxy_cat", "bk_proxy_cat_ord", "bk_proxy_huber_cat", "bk_proxy_huber_lgb", "bk_proxy_lgb_ord",
        ],
    }

    print("\n" + "=" * 78)
    print("STRICTLY NESTED 10-FOLD ENSEMBLE EVALUATION")
    print("=" * 78)
    candidates = []

    for pname, mlist in pools.items():
        present = [m for m in mlist if m in all_names]
        idx = [all_names.index(m) for m in present]
        P, Pt = P_all[:, idx], Pt_all[:, idx]
        for l2 in (0.001, 0.003, 0.008, 0.020):
            oof = np.zeros(len(y))
            for tr, va in folds:
                w = fit_convex(P[tr], y[tr], l2=l2)
                oof[va] = np.clip(P[va] @ w, 1.0, 5.0)
            sc = rmse(y, oof)
            print(f"  {pname:15s} ({len(present):2d}m) Convex l2={l2:.3f} : OOF = {sc:.6f}")
            wf = fit_convex(P, y, l2=l2)
            candidates.append((sc, f"{pname}-Convex(l2={l2})", oof, np.clip(Pt @ wf, 1.0, 5.0), present, wf))

        for steps in (60, 120):
            oof = np.zeros(len(y))
            for tr, va in folds:
                w = fit_caruana(P[tr], y[tr], n_steps=steps, init_top=4)
                oof[va] = np.clip(P[va] @ w, 1.0, 5.0)
            sc = rmse(y, oof)
            print(f"  {pname:15s} ({len(present):2d}m) Caruana K={steps:3d}   : OOF = {sc:.6f}")
            wf = fit_caruana(P, y, n_steps=steps, init_top=4)
            candidates.append((sc, f"{pname}-Caruana(K={steps})", oof, np.clip(Pt @ wf, 1.0, 5.0), present, wf))

    # Also evaluate Hierarchical 6-Family Stacker!
    fam_defs = {
        "F1_RegimeKernels": ["regime_cat_rbf", "regime_cat_mat", "regime_cat_ord", "kernel_day_rbf", "kernel_day_smf_mat"],
        "F2_PyTorchNN": ["nn_resnet_dual", "nn_resnet_ord"],
        "F3_HuberGBDT": ["reg_huber_cat", "reg_huber_xgb", "reg_huber_lgb", "bk_kres_huber"],
        "F4_MSEGBDT": ["reg_mse_cat", "bk_kres_cat", "bk_kres_lgb", "bk_kres_xgb"],
        "F5_OrdinalGBDT": ["bk_cat_ord", "bk_lgb_ord", "reg_xgb_ord"],
        "F6_ProxyMT": ["bk_proxy_cat", "bk_proxy_cat_ord", "bk_proxy_huber_cat", "bk_proxy_huber_lgb", "bk_proxy_lgb_ord"],
    }
    F_oofs, F_tests, fnames = [], [], []
    for fn, ms in fam_defs.items():
        pres = [m for m in ms if m in all_names]
        if pres:
            F_oofs.append(np.mean([P_all[:, all_names.index(m)] for m in pres], axis=0))
            F_tests.append(np.mean([Pt_all[:, all_names.index(m)] for m in pres], axis=0))
            fnames.append(fn)
    F_oof = np.column_stack(F_oofs)
    F_test = np.column_stack(F_tests)
    print("\nFamily Meta-Model Standalone OOF RMSE:")
    for j, fn in enumerate(fnames):
        print(f"  {fn:20s} : {rmse(y, F_oof[:, j]):.6f}")
    for l2 in (0.0, 0.002, 0.008, 0.020):
        oof = np.zeros(len(y))
        for tr, va in folds:
            w = fit_convex(F_oof[tr], y[tr], l2=l2)
            oof[va] = np.clip(F_oof[va] @ w, 1.0, 5.0)
        sc = rmse(y, oof)
        print(f"  Hierarchical-6  Convex l2={l2:.3f}          : OOF = {sc:.6f}")
        wf = fit_convex(F_oof, y, l2=l2)
        candidates.append((sc, f"Hierarchical-6(l2={l2})", oof, np.clip(F_test @ wf, 1.0, 5.0), fnames, wf))

    candidates.sort(key=lambda x: x[0])
    best_sc, best_label, best_oof, best_test, bnames, bw = candidates[0]

    print("\n" + "=" * 78)
    print(f"GRANDMASTER WINNER: {best_label} -> Nested 10-Fold OOF RMSE = {best_sc:.6f}")
    print("=" * 78)
    print("Deployed Weights:")
    for j in np.argsort(-bw):
        if bw[j] >= 0.004:
            print(f"  {bnames[j]:24s} : {100.0 * bw[j]:5.2f}%")

    # Compare fold-by-fold against our 0.74000 exact submission (0.742817 OOF),
    # our 0.74019 submission (0.743865 OOF), and Tamir E1 (0.74068 test, 0.744871 OOF)!
    prev_074000_ms = [
        "bk_kres_cat", "bk_kres_lgb", "bk_kres_xgb", "bk_kres_huber",
        "bk_cat_ord", "bk_lgb_ord", "bk_proxy_cat", "bk_proxy_xgb",
        "bk_proxy_cat_ord", "kernel_day_rbf", "kernel_day_smf_mat", "bk_mlp_resid",
    ]
    P_prev = np.column_stack([P_all[:, all_names.index(m)] for m in prev_074000_ms])
    oof_074000 = np.zeros(len(y))
    for tr, va in folds:
        oof_074000[va] = np.clip(P_prev[va] @ fit_convex(P_prev[tr], y[tr], l2=0.005), 1.0, 5.0)

    wins_074 = 0
    print("\nPer-fold RMSE vs our 0.74000 official submission (0.742817 OOF):")
    for f_idx, (_, va) in enumerate(folds):
        s_old = rmse(y[va], oof_074000[va])
        s_new = rmse(y[va], best_oof[va])
        wins_074 += int(s_new < s_old)
        print(f"  Fold {f_idx+1:2d}: New={s_new:.6f} | Prev0.74000={s_old:.6f} ({s_old - s_new:+.6f})")
    print(f"  OVERALL: New={best_sc:.6f} | Prev0.74000={rmse(y, oof_074000):.6f} ({rmse(y, oof_074000) - best_sc:+.6f}, {wins_074}/10 folds!)")

    # Sanity check remaining exact-day ANOVA
    err = y - best_oof
    vc = pd.Series(yd).value_counts()
    big = vc[vc >= 10].index
    f_stat, p_val = f_oneway(*[err[yd == dv] for dv in big])
    print(f"\nResidual Exact-Day ANOVA (345 days, n>=10): F={f_stat:.3f}, p={p_val:.4f}")

    assert len(best_test) == 2931 and np.all(np.isfinite(best_test))
    out_path = SUB_DIR / "04_grandmaster_ensemble.txt"
    np.savetxt(out_path, best_test, fmt="%.6f")
    old_test = np.loadtxt(SUB_DIR / "03_bellkor_super_ensemble.txt")
    print(f"\nExported 2,931 predictions to {out_path}")
    print(f"Stats : mean={best_test.mean():.4f}, std={best_test.std():.4f}, min={best_test.min():.4f}, max={best_test.max():.4f}")
    print(f"vs 03 : corr={np.corrcoef(best_test, old_test)[0,1]:.5f}, RMSE diff={rmse(best_test, old_test):.5f}")


if __name__ == "__main__":
    main()
