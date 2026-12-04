"""
02_relational_kernels.py
========================
Step A: Transductive unsupervised representations + relational features +
diverse exact Kernel Ridge models on the shared seed-42 10-fold CV.

Models evaluated (10-fold CV, seed=42, identical to Tamir's split):
  1. cond_gauss_time   : Exact per-user time-weighted Conditional Gaussian E[y | O_u]
  2. kernel_rbf_poly   : Upgraded Transductive Session+Occasion Kernel (Linear+Poly2+RBF)
  3. kernel_matern     : Transductive Session+Occasion Matérn-3/2 + Linear Kernel
  4. kernel_ordinal    : Cumulative Ordinal Kernel Ridge (reuses Cholesky factor!)
  5. kernel_blend      : Simple OOF blend of the kernel family

All OOF and test predictions (plus leak-free relational features for downstream
GBDTs and Neural Nets) are saved to netflix_competition/models/stage_s42/.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.model_selection import ShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import (  # noqa: E402
    TransductiveCache,
    compute_fold_relevance,
    compute_occasion_blocks,
    get_shared_folds,
)

STAGE_DIR = ROOT / "models" / "stage_s42"
STAGE_DIR.mkdir(parents=True, exist_ok=True)


def log(msg=""):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Feature Geometry Builder (uses TransductiveCache + fold-only relevance & CG)
# ---------------------------------------------------------------------------
class RelationalGeometry:
    """Builds the scaled multi-block user representation for kernel & neural models."""

    def fit(self, cache: TransductiveCache, idx_tr: np.ndarray, y_tr: np.ndarray,
            cg_tr: np.ndarray | None = None):
        self.relevance, self.signed_aff = compute_fold_relevance(
            cache.R_all[idx_tr], y_tr, cache.factors12.means
        )
        blocks = self._raw_blocks(cache, idx_tr, cg_tr)
        self.scales = [
            (b.mean(axis=0), np.maximum(b.std(axis=0), floor))
            for b, floor, _, _ in blocks
        ]
        return self

    def _raw_blocks(self, cache: TransductiveCache, idx: np.ndarray,
                    cg_feats: np.ndarray | None = None):
        R = cache.R_all[idx]
        lags = cache.lags_all[idx]
        obs = cache.obs_all[idx]
        filled12 = cache.filled12[idx]
        scores12 = cache.scores12[idx]
        scores20 = cache.scores20[idx]
        expected12 = cache.expected12[idx]
        surp12 = cache.surprises12[idx]
        rel = self.relevance
        saff = self.signed_aff

        # Affinity-weighted relational user summaries (NEW)
        aff_w = np.abs(saff)
        u_mean = np.nanmean(R, axis=1)
        R_dev = np.where(obs, R - u_mean[:, None], 0.0)
        aff_feats = []
        for w_time in (obs.astype(float), cache.same[idx].astype(float),
                       cache.near_7[idx], cache.near_30[idx]):
            wt = w_time * aff_w[None, :]
            denom = wt.sum(axis=1) + 0.5
            # Signed affinity-weighted rating & surprise
            aff_feats.append(((w_time * saff[None, :]) * R_dev).sum(axis=1) / denom)
            aff_feats.append(((w_time * saff[None, :]) * surp12).sum(axis=1) / denom)
            # Positively vs negatively correlated movie averages
            pos_m = w_time * np.maximum(saff, 0.0)[None, :]
            neg_m = w_time * np.maximum(-saff, 0.0)[None, :]
            aff_feats.append((pos_m * R_dev).sum(axis=1) / (pos_m.sum(axis=1) + 0.3))
            aff_feats.append((neg_m * R_dev).sum(axis=1) / (neg_m.sum(axis=1) + 0.3))
        aff_block = np.column_stack(aff_feats)

        occ = compute_occasion_blocks(R, lags, expected12, rel)

        extra_summary = [cache.summary_block[idx], aff_block]
        if cg_feats is not None:
            extra_summary.append(cg_feats)
        summary_all = np.column_stack(extra_summary)

        # (block, std_floor, relevance_vec_or_1, block_weight)
        blocks = [
            (filled12, 0.25, rel, 0.145),
            (cache.relative[idx], 0.30, rel, 0.085),
            (np.maximum(3.0 - filled12, 0.0), 0.35, rel, 0.025),
            (np.maximum(filled12 - 4.0, 0.0), 0.30, rel, 0.025),
            (obs.astype(float), 0.24, rel, 0.070),
            (scores12, 0.15, 1.0, 0.090),
            (scores20, 0.15, 1.0, 0.045),
            (cache.near_7[idx] * surp12, 0.22, rel, 0.045),
            (cache.near_30[idx] * surp12, 0.25, rel, 0.055),
            (cache.same[idx].astype(float), 0.25, rel, 0.035),
            (cache.date_pct[idx], 0.22, 1.0, 0.030),
            (cache.chronology[idx], 0.24, 1.0, 0.030),
            (cache.batch[idx], 0.50, 1.0, 0.020),
            # Occasion peer blocks
            (occ[0], 0.30, rel, 0.055),
            (occ[1], 0.25, rel, 0.045),
            (occ[2], 0.15, rel, 0.040),
            (occ[3], 0.12, rel, 0.030),
            (occ[4], 0.10, rel, 0.025),
            (occ[5], 0.15, 1.0, 0.045),
            # Rich summary + affinity + conditional Gaussian block
            (summary_all, 0.15, 1.0, 0.080),
        ]
        return blocks

    def transform(self, cache: TransductiveCache, idx: np.ndarray,
                  cg_feats: np.ndarray | None = None) -> np.ndarray:
        blocks = self._raw_blocks(cache, idx, cg_feats)
        parts = []
        for (block, _, rel, weight), (mean, scale) in zip(blocks, self.scales):
            scaled = np.clip((block - mean) / scale, -4.5, 4.5)
            parts.append(scaled * np.sqrt(weight * rel / block.shape[1]))
        return np.ascontiguousarray(np.column_stack(parts), dtype=np.float32)


# ---------------------------------------------------------------------------
# Kernel Functions & Exact Cholesky Solvers
# ---------------------------------------------------------------------------
def kernel_rbf_poly(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    dot = A @ B.T
    dist2 = np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1) - 2.0 * dot, 0.0)
    return dot + 0.50 * (dot * dot) + 0.65 * np.exp(-0.85 * dist2)


def kernel_matern32(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    dot = A @ B.T
    dist2 = np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1) - 2.0 * dot, 0.0)
    d = np.sqrt(dist2 + 1e-12)
    s3d = np.float32(1.7320508 * 0.90) * d
    return 0.85 * dot + 0.35 * (dot * dot) + 1.15 * (1.0 + s3d) * np.exp(-s3d)


def cholesky_factor(gram: np.ndarray, penalty: float):
    M = np.array(gram, order="F", copy=True)
    M.flat[:: len(M) + 1] += np.float32(penalty)
    return cho_factor(M, lower=True, check_finite=False, overwrite_a=True)


def fit_predict_kernel(X_tr: np.ndarray, y_tr: np.ndarray, X_eval_list: list[np.ndarray],
                       kfn, penalties=(6.0, 10.0, 14.0, 20.0, 28.0), seed=42,
                       also_ordinal: bool = False):
    """Tune penalty on a 20% inner split, refit on all X_tr, predict on X_eval_list."""
    tr_i, va_i = next(ShuffleSplit(n_splits=1, test_size=0.20, random_state=seed).split(X_tr))
    G_in = kfn(X_tr[tr_i], X_tr[tr_i])
    K_va = kfn(X_tr[va_i], X_tr[tr_i])
    mu_in = float(y_tr[tr_i].mean())
    yc_in = np.asarray(y_tr[tr_i] - mu_in, dtype=np.float32)

    best_pen, best_sc = penalties[0], np.inf
    for p in penalties:
        fac = cholesky_factor(G_in, p)
        w = cho_solve(fac, yc_in, check_finite=False)
        pred = np.clip(mu_in + K_va @ w, 1.0, 5.0)
        sc = rmse(y_tr[va_i], pred)
        if sc < best_sc:
            best_sc, best_pen = sc, p
    del G_in, K_va

    # Refit on full X_tr
    G = kfn(X_tr, X_tr)
    fac = cholesky_factor(G, best_pen)
    mu = float(y_tr.mean())
    w = cho_solve(fac, np.asarray(y_tr - mu, dtype=np.float32), check_finite=False)

    # Optional: cumulative ordinal targets I(y >= 2..5) reusing the SAME Cholesky factor!
    if also_ordinal:
        Y_ord = np.column_stack([(y_tr >= k).astype(np.float32) for k in (2, 3, 4, 5)])
        mu_ord = Y_ord.mean(axis=0)
        W_ord = cho_solve(fac, Y_ord - mu_ord, check_finite=False)

    del G

    preds = []
    ord_preds = []
    for X_ev in X_eval_list:
        p_out = np.empty(len(X_ev), dtype=np.float64)
        o_out = np.empty(len(X_ev), dtype=np.float64) if also_ordinal else None
        for i in range(0, len(X_ev), 512):
            K_ev = kfn(X_ev[i : i + 512], X_tr)
            p_out[i : i + 512] = np.clip(mu + K_ev @ w, 1.0, 5.0)
            if also_ordinal:
                probs = np.clip(mu_ord + K_ev @ W_ord, 0.0, 1.0)
                o_out[i : i + 512] = np.clip(1.0 + probs.sum(axis=1), 1.0, 5.0)
        preds.append(p_out)
        if also_ordinal:
            ord_preds.append(o_out)

    return best_pen, preds, (ord_preds if also_ordinal else None)


# ---------------------------------------------------------------------------
# Main 10-fold CV + Full-Data Test Run
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    d = load_data()
    n_tr = len(d.y_train)
    n_te = len(d.X_test)
    y = d.y_train.values
    folds = get_shared_folds(n_tr, n_splits=10, seed=42)

    R_all = np.vstack([d.X_train.values, d.X_test.values])
    D_all = np.vstack([d.D_train.values, d.D_test.values])
    yd_all = np.concatenate([d.y_date_train.values, d.y_date_test.values])
    idx_te = np.arange(n_tr, n_tr + n_te)

    log("Building TransductiveCache on all 12,931 users (unsupervised, no y)...")
    cache = TransductiveCache(R_all, D_all, yd_all)
    log(f"TransductiveCache built in {time.time() - t0:.1f}s")

    # Arrays for OOF & Test predictions
    oof_cg_raw = np.zeros(n_tr)
    oof_cg_time = np.zeros(n_tr)
    oof_cg_feats = np.zeros((n_tr, 6), dtype=np.float64)
    oof_rbf = np.zeros(n_tr)
    oof_ord = np.zeros(n_tr)
    oof_mat = np.zeros(n_tr)

    test_rbf_folds = np.zeros((10, n_te))
    test_ord_folds = np.zeros((10, n_te))
    test_mat_folds = np.zeros((10, n_te))
    test_cg_feats_folds = np.zeros((10, n_te, 6))

    pens_rbf, pens_mat = [], []

    for f_idx, (tr, va) in enumerate(folds):
        tf = time.time()
        # 1. Exact per-user Conditional Gaussian (fitted strictly on tr)
        cache.cond_gauss.fit_fold(R_all[tr], cache.lags_all[tr], y[tr])
        # Compute CG features for tr (using tr cov), va, and te
        cg_tr = cache.cond_gauss.predict_features(R_all[tr], cache.lags_all[tr])
        cg_va = cache.cond_gauss.predict_features(R_all[va], cache.lags_all[va])
        cg_te = cache.cond_gauss.predict_features(R_all[idx_te], cache.lags_all[idx_te])

        oof_cg_feats[va] = cg_va
        test_cg_feats_folds[f_idx] = cg_te
        oof_cg_raw[va] = np.clip(cg_va[:, 0], 1.0, 5.0)
        oof_cg_time[va] = np.clip(cg_va[:, 2], 1.0, 5.0)

        # 2. Build RelationalGeometry (strictly on tr)
        geom = RelationalGeometry().fit(cache, tr, y[tr], cg_tr)
        Z_tr = geom.transform(cache, tr, cg_tr)
        Z_va = geom.transform(cache, va, cg_va)
        Z_te = geom.transform(cache, idx_te, cg_te)

        # 3. Kernel 1: Upgraded RBF+Poly2 + Cumulative Ordinal
        p_rbf, [pred_va_rbf, pred_te_rbf], [pred_va_ord, pred_te_ord] = fit_predict_kernel(
            Z_tr, y[tr], [Z_va, Z_te], kernel_rbf_poly,
            penalties=(6.0, 10.0, 14.0, 20.0, 28.0), seed=42 + f_idx, also_ordinal=True,
        )
        oof_rbf[va] = pred_va_rbf
        oof_ord[va] = pred_va_ord
        test_rbf_folds[f_idx] = pred_te_rbf
        test_ord_folds[f_idx] = pred_te_ord
        pens_rbf.append(p_rbf)

        # 4. Kernel 2: Matérn-3/2 + Linear
        p_mat, [pred_va_mat, pred_te_mat], _ = fit_predict_kernel(
            Z_tr, y[tr], [Z_va, Z_te], kernel_matern32,
            penalties=(8.0, 12.0, 18.0, 26.0, 36.0), seed=142 + f_idx, also_ordinal=False,
        )
        oof_mat[va] = pred_va_mat
        test_mat_folds[f_idx] = pred_te_mat
        pens_mat.append(p_mat)

        log(
            f"Fold {f_idx+1:2d}/10 ({time.time()-tf:4.1f}s) | "
            f"CG_time={rmse(y[va], oof_cg_time[va]):.4f} | "
            f"RBF={rmse(y[va], oof_rbf[va]):.4f} (p={p_rbf:4.1f}) | "
            f"Ord={rmse(y[va], oof_ord[va]):.4f} | "
            f"Mat={rmse(y[va], oof_mat[va]):.4f} (p={p_mat:4.1f})"
        )

    # Full-data refit for test predictions (also keep fold-average!)
    log("\nRefitting kernels on all 10,000 training users for test predictions...")
    idx_tr_all = np.arange(n_tr)
    cache.cond_gauss.fit_fold(R_all[idx_tr_all], cache.lags_all[idx_tr_all], y)
    cg_all = cache.cond_gauss.predict_features(R_all[idx_tr_all], cache.lags_all[idx_tr_all])
    cg_te_full = cache.cond_gauss.predict_features(R_all[idx_te], cache.lags_all[idx_te])
    geom_full = RelationalGeometry().fit(cache, idx_tr_all, y, cg_all)
    Z_all = geom_full.transform(cache, idx_tr_all, cg_all)
    Z_te_full = geom_full.transform(cache, idx_te, cg_te_full)

    med_rbf = float(np.median(pens_rbf))
    med_mat = float(np.median(pens_mat))
    _, [test_rbf_full], [test_ord_full] = fit_predict_kernel(
        Z_all, y, [Z_te_full], kernel_rbf_poly, penalties=(med_rbf,), also_ordinal=True
    )
    _, [test_mat_full], _ = fit_predict_kernel(
        Z_all, y, [Z_te_full], kernel_matern32, penalties=(med_mat,), also_ordinal=False
    )

    # Blend fold-average (50%) + full-data refit (50%) for lower variance on test
    test_rbf = 0.5 * test_rbf_full + 0.5 * test_rbf_folds.mean(axis=0)
    test_ord = 0.5 * test_ord_full + 0.5 * test_ord_folds.mean(axis=0)
    test_mat = 0.5 * test_mat_full + 0.5 * test_mat_folds.mean(axis=0)
    test_cg_time = np.clip(0.5 * cg_te_full[:, 2] + 0.5 * test_cg_feats_folds[:, :, 2].mean(axis=0), 1.0, 5.0)

    log("\n================ STEP A SUMMARY (10-fold CV, seed=42) ================")
    log(f"  Conditional Gaussian (raw)      : OOF RMSE = {rmse(y, oof_cg_raw):.6f}")
    log(f"  Conditional Gaussian (time-wt)  : OOF RMSE = {rmse(y, oof_cg_time):.6f}")
    log(f"  Transductive Kernel RBF+Poly2   : OOF RMSE = {rmse(y, oof_rbf):.6f}  (Tamir SessionKernel = 0.746294)")
    log(f"  Transductive Kernel Ordinal     : OOF RMSE = {rmse(y, oof_ord):.6f}")
    log(f"  Transductive Kernel Matern-3/2  : OOF RMSE = {rmse(y, oof_mat):.6f}")
    blend_k = 0.45 * oof_rbf + 0.35 * oof_mat + 0.20 * oof_ord
    log(f"  Kernel-only blend (45/35/20)    : OOF RMSE = {rmse(y, blend_k):.6f}  (Tamir Ensemble 1 = 0.744871)")
    log("======================================================================")

    # Save OOF & test arrays for stacking + downstream GBDTs
    np.save(STAGE_DIR / "oof_cg_feats.npy", oof_cg_feats)
    np.save(STAGE_DIR / "test_cg_feats.npy", cg_te_full)
    np.save(STAGE_DIR / "oof_cg_time.npy", oof_cg_time)
    np.save(STAGE_DIR / "test_cg_time.npy", test_cg_time)
    np.save(STAGE_DIR / "oof_kernel_rbf.npy", oof_rbf)
    np.save(STAGE_DIR / "test_kernel_rbf.npy", test_rbf)
    np.save(STAGE_DIR / "oof_kernel_ord.npy", oof_ord)
    np.save(STAGE_DIR / "test_kernel_ord.npy", test_ord)
    np.save(STAGE_DIR / "oof_kernel_mat.npy", oof_mat)
    np.save(STAGE_DIR / "test_kernel_mat.npy", test_mat)
    log(f"Saved all Step A artifacts to {STAGE_DIR} (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
