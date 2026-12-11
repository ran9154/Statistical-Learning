"""
08b_pure_exact_day_kernel.py
============================
Clean controlled ablation: takes our EXACT 0.745915 Transductive Matérn-3/2
Kernel (02_relational_kernels.py) — zero noisy column dilution — and ONLY
adds the theory-derived Exact-Day Random-Effect Kernel:
    K_total = K_matern32 + (pen / M) * I(y_date_u == y_date_v)
where M = (1 - rho) / rho = 80 (from our zero-model ANOVA / autocorr!).

Also tests BOTH:
  - kernel_pure_day_mat : Matérn-3/2 + Exact-Day Kernel (fixed M=80)
  - kernel_pure_day_rbf : RBF+Poly2 + Exact-Day Kernel (fixed M=80)
  - kernel_pure_day_ord : Cumulative Ordinal + Exact-Day Kernel (reused Cholesky!)
"""

from __future__ import annotations

import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "models"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import TransductiveCache, get_shared_folds  # noqa: E402

m02 = import_module("02_relational_kernels")
RelationalGeometry = m02.RelationalGeometry
kernel_matern32 = m02.kernel_matern32
kernel_rbf_poly = m02.kernel_rbf_poly

STAGE_DIR = ROOT / "models" / "stage_s42"
STAGE_DIR.mkdir(parents=True, exist_ok=True)


def log(msg=""):
    print(msg, flush=True)


def solve_with_day(Z_tr, yd_tr, y_tr, eval_pairs, kfn, pen: float, prior_M: float = 80.0, also_ord: bool = False):
    w_d0 = np.float32(pen / prior_M)
    G = kfn(Z_tr, Z_tr) + w_d0 * (yd_tr[:, None] == yd_tr[None, :]).astype(np.float32)
    G = np.asfortranarray(G)
    G.flat[:: len(G) + 1] += np.float32(pen)
    fac = cho_factor(G, lower=True, check_finite=False, overwrite_a=True)
    mu = float(y_tr.mean())
    w_m = cho_solve(fac, np.asarray(y_tr - mu, dtype=np.float32), check_finite=False)
    if also_ord:
        Y_o = np.column_stack([(y_tr >= k).astype(np.float32) for k in (2, 3, 4, 5)])
        mu_o = Y_o.mean(axis=0)
        W_o = cho_solve(fac, Y_o - mu_o, check_finite=False)
    del G

    preds, ords = [], []
    for Z_ev, yd_ev in eval_pairs:
        p = np.empty(len(Z_ev), dtype=np.float64)
        o = np.empty(len(Z_ev), dtype=np.float64) if also_ord else None
        for i in range(0, len(Z_ev), 512):
            K = kfn(Z_ev[i : i + 512], Z_tr) + w_d0 * (yd_ev[i : i + 512, None] == yd_tr[None, :]).astype(np.float32)
            p[i : i + 512] = np.clip(mu + K @ w_m, 1.0, 5.0)
            if also_ord:
                o[i : i + 512] = np.clip(1.0 + np.clip(mu_o + K @ W_o, 0.0, 1.0).sum(axis=1), 1.0, 5.0)
        preds.append(p)
        if also_ord:
            ords.append(o)
    return preds, ords


def main():
    t0 = time.time()
    d = load_data()
    n_tr, n_te = len(d.y_train), len(d.X_test)
    y = d.y_train.values
    folds = get_shared_folds(n_tr, 10, 42)

    R_all = np.vstack([d.X_train.values, d.X_test.values])
    D_all = np.vstack([d.D_train.values, d.D_test.values])
    yd_all = np.concatenate([d.y_date_train.values, d.y_date_test.values])
    idx_te = np.arange(n_tr, n_tr + n_te)

    cache = TransductiveCache(R_all, D_all, yd_all)
    oof_m, oof_r, oof_o = np.zeros(n_tr), np.zeros(n_tr), np.zeros(n_tr)
    te_m, te_r, te_o = np.zeros((10, n_te)), np.zeros((10, n_te)), np.zeros((10, n_te))
    oof_prev = np.load(STAGE_DIR / "oof_kernel_mat.npy")

    for f_idx, (tr, va) in enumerate(folds):
        tf = time.time()
        cache.cond_gauss.fit_fold(R_all[tr], cache.lags_all[tr], y[tr])
        cg_tr = cache.cond_gauss.predict_features(R_all[tr], cache.lags_all[tr])
        cg_va = cache.cond_gauss.predict_features(R_all[va], cache.lags_all[va])
        cg_te = cache.cond_gauss.predict_features(R_all[idx_te], cache.lags_all[idx_te])

        geom = RelationalGeometry().fit(cache, tr, y[tr], cg_tr)
        Z_tr = geom.transform(cache, tr, cg_tr)
        Z_va = geom.transform(cache, va, cg_va)
        Z_te = geom.transform(cache, idx_te, cg_te)

        [pm_va, pm_te], [po_va, po_te] = solve_with_day(
            Z_tr, yd_all[tr], y[tr], [(Z_va, yd_all[va]), (Z_te, yd_all[idx_te])],
            kernel_matern32, pen=12.0, prior_M=80.0, also_ord=True,
        )
        [pr_va, pr_te], _ = solve_with_day(
            Z_tr, yd_all[tr], y[tr], [(Z_va, yd_all[va]), (Z_te, yd_all[idx_te])],
            kernel_rbf_poly, pen=14.0, prior_M=80.0, also_ord=False,
        )
        oof_m[va], te_m[f_idx] = pm_va, pm_te
        oof_o[va], te_o[f_idx] = po_va, po_te
        oof_r[va], te_r[f_idx] = pr_va, pr_te
        log(f"Fold {f_idx+1:2d}/10 ({time.time()-tf:4.1f}s) | DayMat={rmse(y[va], pm_va):.4f} (prev={rmse(y[va], oof_prev[va]):.4f}, {rmse(y[va], oof_prev[va])-rmse(y[va], pm_va):+.4f}) | DayRBF={rmse(y[va], pr_va):.4f} | DayOrd={rmse(y[va], po_va):.4f}")

    # Full-data refit
    idx_all = np.arange(n_tr)
    cache.cond_gauss.fit_fold(R_all[idx_all], cache.lags_all[idx_all], y)
    cg_all = cache.cond_gauss.predict_features(R_all[idx_all], cache.lags_all[idx_all])
    cg_te_f = cache.cond_gauss.predict_features(R_all[idx_te], cache.lags_all[idx_te])
    g_f = RelationalGeometry().fit(cache, idx_all, y, cg_all)
    Z_all = g_f.transform(cache, idx_all, cg_all)
    Z_te_f = g_f.transform(cache, idx_te, cg_te_f)
    [tm_f], [to_f] = solve_with_day(Z_all, yd_all[idx_all], y, [(Z_te_f, yd_all[idx_te])], kernel_matern32, 12.0, 80.0, True)
    [tr_f], _ = solve_with_day(Z_all, yd_all[idx_all], y, [(Z_te_f, yd_all[idx_te])], kernel_rbf_poly, 14.0, 80.0, False)

    wins = sum(rmse(y[va], oof_m[va]) < rmse(y[va], oof_prev[va]) for _, va in folds)
    log("\n=========== PURE EXACT-DAY KERNEL ABLATION (10-fold CV) ===========")
    log(f"  kernel_day_mat : OOF RMSE = {rmse(y, oof_m):.6f}  (vs prev 0.745915 -> {0.745915-rmse(y, oof_m):+.6f}, {wins}/10 folds!)")
    log(f"  kernel_day_rbf : OOF RMSE = {rmse(y, oof_r):.6f}  (vs prev 0.746080 -> {0.746080-rmse(y, oof_r):+.6f})")
    log(f"  kernel_day_ord : OOF RMSE = {rmse(y, oof_o):.6f}  (vs prev 0.746629 -> {0.746629-rmse(y, oof_o):+.6f})")
    log("===================================================================")

    np.save(STAGE_DIR / "oof_kernel_day_mat.npy", oof_m)
    np.save(STAGE_DIR / "test_kernel_day_mat.npy", 0.5 * tm_f + 0.5 * te_m.mean(0))
    np.save(STAGE_DIR / "oof_kernel_day_rbf.npy", oof_r)
    np.save(STAGE_DIR / "test_kernel_day_rbf.npy", 0.5 * tr_f + 0.5 * te_r.mean(0))
    np.save(STAGE_DIR / "oof_kernel_day_ord.npy", oof_o)
    np.save(STAGE_DIR / "test_kernel_day_ord.npy", 0.5 * to_f + 0.5 * te_o.mean(0))


if __name__ == "__main__":
    main()
