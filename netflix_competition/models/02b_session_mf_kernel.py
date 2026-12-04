"""
02b_session_mf_kernel.py
========================
A genuinely different Kernel Geometry built on:
  1. Transductive Persistent + User-Day Matrix Factorization (ALS) profiles
     (u_i, local_0, local_10, local_45, local_240, local movie proxies)
  2. Pure Taste + Personal Ordinal Scale + Movie-Date Percentiles
  3. Evaluated with TWO distinct kernels:
     - kernel_smf_matern : Matérn-3/2 + Linear on Session-MF + Taste Geometry
     - kernel_smf_lapl   : Pure L1-distance Laplacian + Cosine Kernel (maximally
                           different from L2/RBF/Poly2!)

Uses the exact shared 10 folds (seed=42). Saves OOF & test predictions to
netflix_competition/models/stage_s42/.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.model_selection import ShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "models"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import (  # noqa: E402
    TransductiveCache,
    compute_fold_relevance,
    get_shared_folds,
)
from importlib import import_module  # noqa: E402

m03b = import_module("03b_transductive_session_mf")
fit_transductive_session_mf = m03b.fit_transductive_session_mf

STAGE_DIR = ROOT / "models" / "stage_s42"
STAGE_DIR.mkdir(parents=True, exist_ok=True)


def log(msg=""):
    print(msg, flush=True)


def kernel_smf_matern(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    dot = A @ B.T
    dist2 = np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1) - 2.0 * dot, 0.0)
    d = np.sqrt(dist2 + 1e-12)
    s3d = np.float32(1.7320508 * 0.95) * d
    return 0.75 * dot + 0.30 * (dot * dot) + 1.25 * (1.0 + s3d) * np.exp(-s3d)


def kernel_laplacian_cos(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    # L2-normalized cosine + L2-sqrt exponential (exponential / Matérn-1/2 kernel)
    dot = A @ B.T
    dist2 = np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1) - 2.0 * dot, 0.0)
    d = np.sqrt(dist2 + 1e-12)
    na = np.sqrt(np.maximum((A * A).sum(1), 1e-8))[:, None]
    nb = np.sqrt(np.maximum((B * B).sum(1), 1e-8))[None, :]
    cos = dot / (na * nb)
    return 0.80 * dot + 0.45 * cos + 1.35 * np.exp(-0.95 * d)


def cholesky_factor(gram: np.ndarray, penalty: float):
    M = np.array(gram, order="F", copy=True)
    M.flat[:: len(M) + 1] += np.float32(penalty)
    return cho_factor(M, lower=True, check_finite=False, overwrite_a=True)


def fit_predict_kernel(X_tr, y_tr, X_eval_list, kfn, penalties=(6.0, 10.0, 15.0, 22.0, 32.0), seed=42):
    tr_i, va_i = next(ShuffleSplit(n_splits=1, test_size=0.20, random_state=seed).split(X_tr))
    G_in = kfn(X_tr[tr_i], X_tr[tr_i])
    K_va = kfn(X_tr[va_i], X_tr[tr_i])
    mu_in = float(y_tr[tr_i].mean())
    yc_in = np.asarray(y_tr[tr_i] - mu_in, dtype=np.float32)

    best_pen, best_sc = penalties[0], np.inf
    for p in penalties:
        fac = cholesky_factor(G_in, p)
        w = cho_solve(fac, yc_in, check_finite=False)
        sc = rmse(y_tr[va_i], np.clip(mu_in + K_va @ w, 1.0, 5.0))
        if sc < best_sc:
            best_sc, best_pen = sc, p
    del G_in, K_va

    G = kfn(X_tr, X_tr)
    fac = cholesky_factor(G, best_pen)
    mu = float(y_tr.mean())
    w = cho_solve(fac, np.asarray(y_tr - mu, dtype=np.float32), check_finite=False)
    del G

    preds = []
    for X_ev in X_eval_list:
        out = np.empty(len(X_ev), dtype=np.float64)
        for i in range(0, len(X_ev), 512):
            out[i : i + 512] = np.clip(mu + kfn(X_ev[i : i + 512], X_tr) @ w, 1.0, 5.0)
        preds.append(out)
    return best_pen, preds


def build_smf_geometry(cache: TransductiveCache, basic_smf: np.ndarray,
                       tr: np.ndarray, y_tr: np.ndarray, eval_indices: list[np.ndarray]):
    rel, _ = compute_fold_relevance(cache.R_all[tr], y_tr, cache.factors12.means)
    # Build blocks combining SessionMF basic representation + pure taste/ordinal/timing
    def _blocks(idx):
        return [
            (basic_smf[idx], 0.22, 1.0, 0.34),
            (cache.filled12[idx], 0.25, rel, 0.17),
            (cache.relative[idx], 0.30, rel, 0.11),
            (cache.obs_all[idx].astype(float), 0.24, rel, 0.08),
            (cache.scores12[idx], 0.15, 1.0, 0.08),
            (cache.near_30[idx] * cache.surprises12[idx], 0.25, rel, 0.08),
            (cache.same[idx].astype(float), 0.25, rel, 0.05),
            (cache.summary_block[idx], 0.15, 1.0, 0.09),
        ]

    tr_blocks = _blocks(tr)
    scales = [(b.mean(0), np.maximum(b.std(0), fl)) for b, fl, _, _ in tr_blocks]

    def _transform(idx):
        parts = []
        for (b, _, r, w), (m, s) in zip(_blocks(idx), scales):
            z = np.clip((b - m) / s, -4.5, 4.5)
            parts.append(z * np.sqrt(w * r / b.shape[1]))
        return np.ascontiguousarray(np.column_stack(parts), dtype=np.float32)

    return _transform(tr), [_transform(idx) for idx in eval_indices]


def main():
    t0 = time.time()
    d = load_data()
    n_tr, n_te = len(d.y_train), len(d.X_test)
    y = d.y_train.values
    folds = get_shared_folds(n_tr, n_splits=10, seed=42)

    R_all = np.vstack([d.X_train.values, d.X_test.values])
    D_all = np.vstack([d.D_train.values, d.D_test.values])
    yd_all = np.concatenate([d.y_date_train.values, d.y_date_test.values])
    lags_all = D_all - yd_all[:, None]
    idx_te = np.arange(n_tr, n_tr + n_te)

    log("Building TransductiveCache + Transductive SessionMF...")
    cache = TransductiveCache(R_all, D_all, yd_all)
    basic_smf, _ = fit_transductive_session_mf(R_all, lags_all, yd_all)
    log(f"Ready in {time.time() - t0:.1f}s")

    oof_m, oof_l = np.zeros(n_tr), np.zeros(n_tr)
    te_m, te_l = np.zeros((10, n_te)), np.zeros((10, n_te))
    pm_list, pl_list = [], []

    for f_idx, (tr, va) in enumerate(folds):
        tf = time.time()
        Z_tr, [Z_va, Z_te] = build_smf_geometry(cache, basic_smf, tr, y[tr], [va, idx_te])
        pm, [p_va_m, p_te_m] = fit_predict_kernel(Z_tr, y[tr], [Z_va, Z_te], kernel_smf_matern, seed=42 + f_idx)
        pl, [p_va_l, p_te_l] = fit_predict_kernel(Z_tr, y[tr], [Z_va, Z_te], kernel_laplacian_cos, seed=142 + f_idx)
        oof_m[va], te_m[f_idx] = p_va_m, p_te_m
        oof_l[va], te_l[f_idx] = p_va_l, p_te_l
        pm_list.append(pm)
        pl_list.append(pl)
        log(f"Fold {f_idx+1:2d}/10 ({time.time()-tf:4.1f}s) | SMF_Mat={rmse(y[va], p_va_m):.4f} (p={pm:4.1f}) | SMF_ExpCos={rmse(y[va], p_va_l):.4f} (p={pl:4.1f})")

    # Full-data refit
    idx_tr_all = np.arange(n_tr)
    Z_all, [Z_te_full] = build_smf_geometry(cache, basic_smf, idx_tr_all, y, [idx_te])
    _, [te_m_full] = fit_predict_kernel(Z_all, y, [Z_te_full], kernel_smf_matern, penalties=(float(np.median(pm_list)),))
    _, [te_l_full] = fit_predict_kernel(Z_all, y, [Z_te_full], kernel_laplacian_cos, penalties=(float(np.median(pl_list)),))

    log("\n=========== SESSION-MF KERNEL SUMMARY (10-fold CV) ===========")
    log(f"  kernel_smf_matern  : OOF RMSE = {rmse(y, oof_m):.6f}")
    log(f"  kernel_smf_expcos  : OOF RMSE = {rmse(y, oof_l):.6f}")
    log("==============================================================")

    np.save(STAGE_DIR / "oof_kernel_smf_matern.npy", oof_m)
    np.save(STAGE_DIR / "test_kernel_smf_matern.npy", 0.5 * te_m_full + 0.5 * te_m.mean(0))
    np.save(STAGE_DIR / "oof_kernel_smf_expcos.npy", oof_l)
    np.save(STAGE_DIR / "test_kernel_smf_expcos.npy", 0.5 * te_l_full + 0.5 * te_l.mean(0))


if __name__ == "__main__":
    main()
