"""
04_stack_and_submit.py
======================
Step D: Strictly nested 10-fold stacking & convex ensembling across all
models saved in models/stage_s42/, plus final submission export.

Evaluates:
  1. Every individual model's 10-fold OOF RMSE (seed=42).
  2. Pairwise residual correlation matrix (to check true diversity).
  3. Nested 10-fold Constrained Convex Blend (weights >= 0, sum = 1, L2 shrunk
     toward uniform) -- weights fitted on 9 folds, evaluated on the 10th!
  4. Nested 10-fold Ridge Stacker (allows slight intercept/shrinkage adjustment).
  5. Exports the winning ensemble's 2,931 test predictions to
     netflix_competition/submissions/02_super_ensemble.txt.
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


def fit_convex_weights(P: np.ndarray, y: np.ndarray, l2_reg: float = 1e-3) -> np.ndarray:
    """Solve min ||P w - y||^2 / n + l2_reg * ||w - 1/m||^2  s.t. w >= 0, sum(w) = 1."""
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
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = np.maximum(res.x, 0.0)
    return w / w.sum()


def main():
    d = load_data()
    y = d.y_train.values
    folds = get_shared_folds(len(y), n_splits=10, seed=42)

    # Discover all saved model OOF/test pairs
    names = []
    for p in sorted(STAGE_DIR.glob("oof_*.npy")):
        name = p.stem[len("oof_"):]
        if name.endswith("_feats"):
            continue
        if (STAGE_DIR / f"test_{name}.npy").exists():
            names.append(name)

    if not names:
        raise RuntimeError(f"No model predictions found in {STAGE_DIR}")

    P_oof = np.column_stack([np.load(STAGE_DIR / f"oof_{n}.npy") for n in names])
    P_test = np.column_stack([np.load(STAGE_DIR / f"test_{n}.npy") for n in names])

    print("=" * 72)
    print("INDIVIDUAL MODEL 10-FOLD OOF RMSE (seed=42)")
    print("=" * 72)
    order = np.argsort([rmse(y, P_oof[:, j]) for j in range(len(names))])
    for j in order:
        print(f"  {names[j]:22s} : {rmse(y, P_oof[:, j]):.6f}")

    # Residual correlation matrix (top 8 models)
    res_df = pd.DataFrame({names[j]: P_oof[:, j] - y for j in order[:8]})
    print("\nPairwise residual correlation (top models):")
    print(res_df.corr().round(3).to_string())

    # Exclude weak base-only diagnostics (>0.754 OOF) so L2 shrinkage pulls toward strong models only
    keep = [j for j in range(len(names)) if rmse(y, P_oof[:, j]) < 0.754]
    P_oof_k = P_oof[:, keep]
    P_test_k = P_test[:, keep]
    names_k = [names[j] for j in keep]

    # Nested 10-fold CV for Convex Blend (several L2 shrinkages)
    print("\n" + "=" * 72)
    print(f"NESTED 10-FOLD ENSEMBLE EVALUATION ({len(names_k)} strong models, strictly out-of-fold)")
    print("=" * 72)
    best_l2, best_oof_conv, best_sc_conv = None, None, np.inf
    for l2 in (0.0, 5e-4, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2):
        oof_c = np.zeros(len(y))
        for tr, va in folds:
            w = fit_convex_weights(P_oof_k[tr], y[tr], l2_reg=l2)
            oof_c[va] = np.clip(P_oof_k[va] @ w, 1.0, 5.0)
        sc = rmse(y, oof_c)
        print(f"  Nested Convex Blend (l2={l2:7.4f}) : OOF RMSE = {sc:.6f}")
        if sc < best_sc_conv:
            best_sc_conv, best_l2, best_oof_conv = sc, l2, oof_c

    # Nested 10-fold CV for Ridge Stacker
    best_a, best_oof_ridge, best_sc_ridge = None, None, np.inf
    for a in (50.0, 150.0, 300.0, 600.0, 1200.0):
        oof_r = np.zeros(len(y))
        for tr, va in folds:
            rg = Ridge(alpha=a).fit(P_oof_k[tr], y[tr])
            oof_r[va] = np.clip(rg.predict(P_oof_k[va]), 1.0, 5.0)
        sc = rmse(y, oof_r)
        if sc < best_sc_ridge:
            best_sc_ridge, best_a, best_oof_ridge = sc, a, oof_r
    print(f"  Nested Ridge Stacker (alpha={best_a:6.1f}) : OOF RMSE = {best_sc_ridge:.6f}")

    # Full-data weights for deployment
    w_full = fit_convex_weights(P_oof_k, y, l2_reg=best_l2)
    print("\nDeployed Convex Blend Weights (fitted on all 10,000 OOF rows):")
    for j in np.argsort(-w_full):
        if w_full[j] >= 0.005:
            print(f"  {names_k[j]:22s} : {100.0 * w_full[j]:5.2f}%")

    # Per-fold comparison against Tamir's Ensemble 1 (0.744871) & Ensemble 2 (0.744392)
    tamir_e1 = [0.757005, 0.738350, 0.755093, 0.742744, 0.740880,
                0.745180, 0.770701, 0.753939, 0.713968, 0.729337]
    tamir_e2 = [0.756173, 0.738965, 0.754631, 0.743117, 0.741783,
                0.744594, 0.769542, 0.752186, 0.712587, 0.728849]
    best_oof = best_oof_conv if best_sc_conv <= best_sc_ridge else best_oof_ridge
    wins_e1 = wins_e2 = 0
    print("\nPer-fold RMSE vs Tamir Ensemble 1 (test 0.74068) & Ensemble 2 (test 0.74074):")
    for f_idx, (_, va) in enumerate(folds):
        s_ours = rmse(y[va], best_oof[va])
        w1 = s_ours < tamir_e1[f_idx]
        w2 = s_ours < tamir_e2[f_idx]
        wins_e1 += int(w1)
        wins_e2 += int(w2)
        print(f"  Fold {f_idx+1:2d}: Ours={s_ours:.6f} | E1={tamir_e1[f_idx]:.6f} ({tamir_e1[f_idx]-s_ours:+.6f}) | E2={tamir_e2[f_idx]:.6f} ({tamir_e2[f_idx]-s_ours:+.6f})")
    print(f"  OVERALL: Ours={rmse(y, best_oof):.6f} | E1=0.744871 ({0.744871-rmse(y, best_oof):+.6f}, {wins_e1}/10 folds) | E2=0.744392 ({0.744392-rmse(y, best_oof):+.6f}, {wins_e2}/10 folds)")

    # Export test predictions
    if best_sc_conv <= best_sc_ridge:
        test_pred = np.clip(P_test_k @ w_full, 1.0, 5.0)
    else:
        rg_full = Ridge(alpha=best_a).fit(P_oof_k, y)
        test_pred = np.clip(rg_full.predict(P_test_k), 1.0, 5.0)

    assert len(test_pred) == 2931 and np.all(np.isfinite(test_pred))
    out_path = SUB_DIR / "02_super_ensemble.txt"
    np.savetxt(out_path, test_pred, fmt="%.6f")
    print(f"\nExported 2,931 predictions to {out_path}")
    print(f"Test pred stats: mean={test_pred.mean():.4f}, std={test_pred.std():.4f}, min={test_pred.min():.4f}, max={test_pred.max():.4f}")


if __name__ == "__main__":
    main()
