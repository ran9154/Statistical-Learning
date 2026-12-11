"""
10b_day_smf_kernel.py
=====================
Adds our theory-derived Exact-Day Kernel (M=80) to the Transductive Session-MF
Matérn-3/2 Kernel (different geometry from RelationalGeometry -> high diversity!)
plus a clean Exact-Day Session-MF LightGBM.

Saves OOF & test predictions to netflix_competition/models/stage_s42/.
"""

from __future__ import annotations

import sys
import time
import warnings
from importlib import import_module
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "models"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import TransductiveCache, get_shared_folds  # noqa: E402

m02b = import_module("02b_session_mf_kernel")
m03b = import_module("03b_transductive_session_mf")
fit_transductive_session_mf = m03b.fit_transductive_session_mf
build_smf_geometry = m02b.build_smf_geometry
kernel_smf_matern = m02b.kernel_smf_matern

STAGE_DIR = ROOT / "models" / "stage_s42"
STAGE_DIR.mkdir(parents=True, exist_ok=True)


def log(msg=""):
    print(msg, flush=True)


def solve_smf_day(Z_tr, yd_tr, y_tr, eval_pairs, pen: float = 10.0, prior_M: float = 80.0):
    wd = np.float32(pen / prior_M)
    G = np.asfortranarray(kernel_smf_matern(Z_tr, Z_tr) + wd * (yd_tr[:, None] == yd_tr[None, :]).astype(np.float32))
    G.flat[:: len(G) + 1] += np.float32(pen)
    fac = cho_factor(G, lower=True, check_finite=False, overwrite_a=True)
    mu = float(y_tr.mean())
    w = cho_solve(fac, np.asarray(y_tr - mu, dtype=np.float32), check_finite=False)
    del G
    outs = []
    for Z_ev, yd_ev in eval_pairs:
        p = np.empty(len(Z_ev), dtype=np.float64)
        for i in range(0, len(Z_ev), 512):
            K = kernel_smf_matern(Z_ev[i : i + 512], Z_tr) + wd * (yd_ev[i : i + 512, None] == yd_tr[None, :]).astype(np.float32)
            p[i : i + 512] = np.clip(mu + K @ w, 1.0, 5.0)
        outs.append(p)
    return outs


def main():
    t0 = time.time()
    d = load_data()
    n_tr, n_te = len(d.y_train), len(d.X_test)
    y = d.y_train.values
    folds = get_shared_folds(n_tr, 10, 42)

    R_all = np.vstack([d.X_train.values, d.X_test.values])
    D_all = np.vstack([d.D_train.values, d.D_test.values])
    yd_all = np.concatenate([d.y_date_train.values, d.y_date_test.values])
    lags_all = D_all - yd_all[:, None]
    idx_te = np.arange(n_tr, n_tr + n_te)

    cache = TransductiveCache(R_all, D_all, yd_all)
    basic_smf, aux_smf = fit_transductive_session_mf(R_all, lags_all, yd_all)
    log(f"Ready in {time.time() - t0:.1f}s")

    oof_k, oof_l = np.zeros(n_tr), np.zeros(n_tr)
    te_k, te_l = np.zeros((10, n_te)), np.zeros((10, n_te))

    for f_idx, (tr, va) in enumerate(folds):
        tf = time.time()
        # 1. Exact-Day Session-MF Matérn Kernel
        Z_tr, [Z_va, Z_te] = build_smf_geometry(cache, basic_smf, tr, y[tr], [va, idx_te])
        [pk_va, pk_te] = solve_smf_day(Z_tr, yd_all[tr], y[tr], [(Z_va, yd_all[va]), (Z_te, yd_all[idx_te])], pen=10.0, prior_M=80.0)
        oof_k[va], te_k[f_idx] = pk_va, pk_te

        # 2. Exact-Day Session-MF LightGBM (adds leak-free inner-CV exact-day residual to SMF Ridge base!)
        base_tr = np.zeros(len(tr))
        for itr, iva in KFold(4, shuffle=True, random_state=42 + f_idx).split(tr):
            sc = StandardScaler()
            Xb_tr = sc.fit_transform(basic_smf[tr[itr]])
            Xb_va = sc.transform(basic_smf[tr[iva]])
            rg = Ridge(alpha=0.55 * len(itr)).fit(Xb_tr, y[tr[itr]])
            p_in_va = rg.predict(Xb_va)
            # Exact-day residual bias fitted strictly on itr
            res_itr = y[tr[itr]] - rg.predict(Xb_tr)
            gm = pd.Series(res_itr).groupby(yd_all[tr[itr]]).agg(["sum", "count"])
            db = pd.Series(yd_all[tr[iva]]).map(gm["sum"] / (gm["count"] + 75.0)).fillna(0.0).values
            base_tr[iva] = np.clip(p_in_va + db, 1.0, 5.0)

        sc_f = StandardScaler()
        Xb_tr_f = sc_f.fit_transform(basic_smf[tr])
        rg_f = Ridge(alpha=0.55 * len(tr)).fit(Xb_tr_f, y[tr])
        res_f = y[tr] - rg_f.predict(Xb_tr_f)
        gm_f = pd.Series(res_f).groupby(yd_all[tr]).agg(["sum", "count"])
        d_map = gm_f["sum"] / (gm_f["count"] + 75.0)
        p_va_r = np.clip(rg_f.predict(sc_f.transform(basic_smf[va])) + pd.Series(yd_all[va]).map(d_map).fillna(0.0).values, 1.0, 5.0)
        p_te_r = np.clip(rg_f.predict(sc_f.transform(basic_smf[idx_te])) + pd.Series(yd_all[idx_te]).map(d_map).fillna(0.0).values, 1.0, 5.0)

        X_tr_a = np.column_stack([aux_smf[tr], base_tr.astype(np.float32)])
        X_va_a = np.column_stack([aux_smf[va], p_va_r.astype(np.float32)])
        X_te_a = np.column_stack([aux_smf[idx_te], p_te_r.astype(np.float32)])
        res_tr = y[tr] - base_tr

        p_va_l, p_te_l = np.zeros(len(va)), np.zeros(n_te)
        for s in (42, 1024, 2027):
            gbm = lgb.LGBMRegressor(
                n_estimators=700, learning_rate=0.02, num_leaves=23, max_depth=6,
                min_child_samples=45, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.45, reg_alpha=2.0, reg_lambda=18.0,
                random_state=s + f_idx, n_jobs=8, verbose=-1,
            )
            gbm.fit(X_tr_a, res_tr)
            p_va_l += (p_va_r + gbm.predict(X_va_a)) / 3.0
            p_te_l += (p_te_r + gbm.predict(X_te_a)) / 3.0
        oof_l[va], te_l[f_idx] = np.clip(p_va_l, 1.0, 5.0), np.clip(p_te_l, 1.0, 5.0)

        log(f"Fold {f_idx+1:2d}/10 ({time.time()-tf:4.1f}s) | DaySMF_Mat={rmse(y[va], pk_va):.4f} | DaySMF_LGB={rmse(y[va], oof_l[va]):.4f}")

    # Full-data refit for kernel
    idx_all = np.arange(n_tr)
    Z_all, [Z_te_f] = build_smf_geometry(cache, basic_smf, idx_all, y, [idx_te])
    [tk_f] = solve_smf_day(Z_all, yd_all[idx_all], y, [(Z_te_f, yd_all[idx_te])], pen=10.0, prior_M=80.0)

    log("\n=========== EXACT-DAY SESSION-MF SUMMARY (10-fold CV) ===========")
    log(f"  kernel_day_smf_mat : OOF RMSE = {rmse(y, oof_k):.6f}  (prev 0.747033)")
    log(f"  bk_smf_lgb         : OOF RMSE = {rmse(y, oof_l):.6f}  (prev 0.753208)")
    log("=================================================================")

    np.save(STAGE_DIR / "oof_kernel_day_smf_mat.npy", oof_k)
    np.save(STAGE_DIR / "test_kernel_day_smf_mat.npy", 0.5 * tk_f + 0.5 * te_k.mean(0))
    np.save(STAGE_DIR / "oof_bk_smf_lgb.npy", oof_l)
    np.save(STAGE_DIR / "test_bk_smf_lgb.npy", te_l.mean(0))


if __name__ == "__main__":
    main()
