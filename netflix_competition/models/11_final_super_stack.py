"""
11_final_super_stack.py
=======================
Clean, strictly nested 10-fold ensemble selection & stacking across ALL models
in netflix_competition/models/stage_s42/ (including the BellKor Exact-Day
breakthrough models!).

Compares (strictly out-of-fold on the shared 10 folds, seed=42):
  1. Nested Caruana Ensemble Selection (greedy forward selection with replacement,
     K=60 steps — zero weight to weak/redundant models, ultra-stable weights!)
  2. Nested L2-Regularized Convex Blend on our curated BellKor Champion Pool
  3. Nested L2-Regularized Convex Blend on ALL strong models (<0.753 OOF)
  4. Nested Ridge Stacker on the Champion Pool

Exports the winning ensemble's 2,931 test predictions to:
    netflix_competition/submissions/03_bellkor_super_ensemble.txt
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
SUB_DIR = ROOT / "submissions"
SUB_DIR.mkdir(exist_ok=True)


def fit_convex_weights(P: np.ndarray, y: np.ndarray, l2_reg: float = 0.02) -> np.ndarray:
    n, m = P.shape
    w0 = np.ones(m) / m

    def obj(w):
        r = P @ w - y
        return float(np.mean(r * r) + l2_reg * np.sum((w - w0) ** 2))

    def grad(w):
        r = P @ w - y
        return (2.0 / n) * (P.T @ r) + 2.0 * l2_reg * (w - w0)

    res = minimize(
        obj, w0, jac=grad, method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-12, "maxiter": 600},
    )
    w = np.maximum(res.x, 0.0)
    return w / w.sum()


def fit_caruana_weights(P: np.ndarray, y: np.ndarray, n_steps: int = 80, init_top: int = 5) -> np.ndarray:
    """Caruana (2004) greedy ensemble selection with replacement."""
    n, m = P.shape
    scores = [rmse(y, P[:, j]) for j in range(m)]
    counts = np.zeros(m, dtype=np.float64)
    # Initialize with top `init_top` diverse models
    for j in np.argsort(scores)[:init_top]:
        counts[j] += 1.0
    cur_sum = P @ counts
    total = float(counts.sum())

    for _ in range(n_steps):
        best_j, best_mse = -1, np.inf
        denom = total + 1.0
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
    folds = get_shared_folds(len(y), 10, 42)

    names = []
    for p in sorted(STAGE_DIR.glob("oof_*.npy")):
        name = p.stem[len("oof_"):]
        if name.endswith("_feats"):
            continue
        if (STAGE_DIR / f"test_{name}.npy").exists():
            names.append(name)

    P_oof = np.column_stack([np.load(STAGE_DIR / f"oof_{n}.npy") for n in names])
    P_test = np.column_stack([np.load(STAGE_DIR / f"test_{n}.npy") for n in names])

    print("=" * 76)
    print(f"ALL {len(names)} INDIVIDUAL MODELS — 10-FOLD OOF RMSE (seed=42)")
    print("=" * 76)
    order = np.argsort([rmse(y, P_oof[:, j]) for j in range(len(names))])
    for j in order:
        print(f"  {names[j]:24s} : {rmse(y, P_oof[:, j]):.6f}")

    # Curated diverse Champion Pool (1-3 strongest non-redundant models per family!)
    champion_candidates = [
        # Family 1: Exact-Day Kernel-Residual GBDTs (MSE + Huber)
        "bk_kres_cat", "bk_kres_lgb", "bk_kres_xgb", "bk_kres_huber",
        # Family 2: Exact-Day Cumulative Ordinal GBDTs
        "bk_cat_ord", "bk_lgb_ord",
        # Family 3: Exact-Day Multi-Task Proxy Transfer (~95k rows/fold)
        "bk_proxy_cat", "bk_proxy_xgb", "bk_proxy_cat_ord",
        # Family 4: Exact-Day Kernels (RBF+Poly2, Matérn, Ordinal, Session-MF)
        "kernel_day_rbf", "kernel_day_mat", "kernel_day_ord", "kernel_day_smf_mat",
        # Family 5: Exact-Day Session-MF & Neural Net (MLP)
        "bk_smf_lgb", "bk_mlp_resid",
        # Family 6: Strong non-day-kernel diverse complements (earlier ordinal & proxy LGB)
        "cat_ordinal", "lgb_ordinal", "xgb_ordinal", "proxy_lgb", "proxy_lgb_ord",
    ]
    champ_idx = [names.index(c) for c in champion_candidates if c in names]
    champ_names = [names[j] for j in champ_idx]
    P_ch_oof = P_oof[:, champ_idx]
    P_ch_test = P_test[:, champ_idx]

    # Also test ALL strong models (<0.7535 OOF)
    strong_idx = [j for j in range(len(names)) if rmse(y, P_oof[:, j]) < 0.7535]
    strong_names = [names[j] for j in strong_idx]
    P_st_oof = P_oof[:, strong_idx]
    P_st_test = P_test[:, strong_idx]

    print("\n" + "=" * 76)
    print("STRICTLY NESTED 10-FOLD ENSEMBLE EVALUATION")
    print("=" * 76)

    candidates = []

    # 1. Nested Caruana Ensemble Selection on Champion Pool
    for steps in (40, 80, 150):
        oof_c = np.zeros(len(y))
        w_folds = []
        for tr, va in folds:
            w = fit_caruana_weights(P_ch_oof[tr], y[tr], n_steps=steps, init_top=4)
            w_folds.append(w)
            oof_c[va] = np.clip(P_ch_oof[va] @ w, 1.0, 5.0)
        sc = rmse(y, oof_c)
        print(f"  Caruana Champion-{len(champ_names)} (steps={steps:3d})  : OOF RMSE = {sc:.6f}")
        w_full = fit_caruana_weights(P_ch_oof, y, n_steps=steps, init_top=4)
        candidates.append((sc, f"Caruana-Champ-{steps}", oof_c, np.clip(P_ch_test @ w_full, 1.0, 5.0), champ_names, w_full))

    # 2. Nested Convex Blend on Champion Pool
    for l2 in (0.0, 0.005, 0.02, 0.05, 0.12):
        oof_c = np.zeros(len(y))
        for tr, va in folds:
            w = fit_convex_weights(P_ch_oof[tr], y[tr], l2_reg=l2)
            oof_c[va] = np.clip(P_ch_oof[va] @ w, 1.0, 5.0)
        sc = rmse(y, oof_c)
        print(f"  Convex Champion-{len(champ_names)} (l2={l2:6.3f})    : OOF RMSE = {sc:.6f}")
        w_full = fit_convex_weights(P_ch_oof, y, l2_reg=l2)
        candidates.append((sc, f"Convex-Champ-l2={l2}", oof_c, np.clip(P_ch_test @ w_full, 1.0, 5.0), champ_names, w_full))

    # 3. Nested Convex Blend on All Strong Models
    for l2 in (0.01, 0.05, 0.12):
        oof_c = np.zeros(len(y))
        for tr, va in folds:
            w = fit_convex_weights(P_st_oof[tr], y[tr], l2_reg=l2)
            oof_c[va] = np.clip(P_st_oof[va] @ w, 1.0, 5.0)
        sc = rmse(y, oof_c)
        print(f"  Convex AllStrong-{len(strong_names)} (l2={l2:6.3f})   : OOF RMSE = {sc:.6f}")
        w_full = fit_convex_weights(P_st_oof, y, l2_reg=l2)
        candidates.append((sc, f"Convex-AllStrong-l2={l2}", oof_c, np.clip(P_st_test @ w_full, 1.0, 5.0), strong_names, w_full))

    # 4. Nested Ridge Stacker on Champion Pool
    for alpha in (100.0, 300.0, 800.0):
        oof_r = np.zeros(len(y))
        for tr, va in folds:
            rg = Ridge(alpha=alpha).fit(P_ch_oof[tr], y[tr])
            oof_r[va] = np.clip(rg.predict(P_ch_oof[va]), 1.0, 5.0)
        sc = rmse(y, oof_r)
        print(f"  Ridge Champion-{len(champ_names)} (alpha={alpha:5.1f}) : OOF RMSE = {sc:.6f}")
        rg_f = Ridge(alpha=alpha).fit(P_ch_oof, y)
        candidates.append((sc, f"Ridge-Champ-a={alpha}", oof_r, np.clip(rg_f.predict(P_ch_test), 1.0, 5.0), champ_names, rg_f.coef_))

    # Pick winner
    candidates.sort(key=lambda x: x[0])
    best_sc, best_label, best_oof, best_test, best_names, best_w = candidates[0]

    print("\n" + "=" * 76)
    print(f"WINNING ENSEMBLE: {best_label} -> Nested 10-Fold OOF RMSE = {best_sc:.6f}")
    print("=" * 76)
    print("Deployed Weights:")
    for j in np.argsort(-best_w):
        if abs(best_w[j]) >= 0.005:
            print(f"  {best_names[j]:24s} : {100.0 * best_w[j]:5.2f}%")

    # Compare fold-by-fold against BOTH our previous 0.74019 submission (0.743865 OOF)
    # AND Tamir's Ensemble 1 (0.74068 test, 0.744871 OOF)!
    tamir_e1 = [0.757005, 0.738350, 0.755093, 0.742744, 0.740880,
                0.745180, 0.770701, 0.753939, 0.713968, 0.729337]
    prev_074019 = [0.754169, 0.736692, 0.754451, 0.742474, 0.741007,
                   0.745816, 0.769380, 0.753763, 0.712795, 0.726563]

    w_e1 = w_prev = 0
    print("\nPer-fold RMSE vs Prev Submission (0.74019 test) & Tamir E1 (0.74068 test):")
    for f_idx, (_, va) in enumerate(folds):
        s_new = rmse(y[va], best_oof[va])
        w_e1 += int(s_new < tamir_e1[f_idx])
        w_prev += int(s_new < prev_074019[f_idx])
        print(f"  Fold {f_idx+1:2d}: New={s_new:.6f} | Prev0.74019={prev_074019[f_idx]:.6f} ({prev_074019[f_idx]-s_new:+.6f}) | E1={tamir_e1[f_idx]:.6f} ({tamir_e1[f_idx]-s_new:+.6f})")
    print(f"  OVERALL: New={best_sc:.6f} | vs Prev(0.743865)={0.743865-best_sc:+.6f} ({w_prev}/10 folds) | vs E1(0.744871)={0.744871-best_sc:+.6f} ({w_e1}/10 folds)")

    # Sanity check & export
    assert len(best_test) == 2931 and np.all(np.isfinite(best_test))
    out_path = SUB_DIR / "03_bellkor_super_ensemble.txt"
    np.savetxt(out_path, best_test, fmt="%.6f")
    # Also compare correlation & mean abs diff with 02_super_ensemble.txt
    old_test = np.loadtxt(SUB_DIR / "02_super_ensemble.txt")
    print(f"\nExported 2,931 predictions to {out_path}")
    print(f"New test stats : mean={best_test.mean():.4f}, std={best_test.std():.4f}, min={best_test.min():.4f}, max={best_test.max():.4f}")
    print(f"vs 02_super_ens: corr={np.corrcoef(best_test, old_test)[0,1]:.5f}, RMSE diff={rmse(best_test, old_test):.5f}")


if __name__ == "__main__":
    main()
