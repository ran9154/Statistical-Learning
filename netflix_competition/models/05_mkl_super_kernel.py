"""
05_mkl_super_kernel.py
======================
Multiple Kernel Learning (MKL) Super-Kernel.

Instead of hand-guessing feature block weights, we decompose the user
representation into 5 distinct semantic views:
  1. Taste view      : Transductive SVD (rank 12+20), filled ratings, personal ordinal scale
  2. Session view    : Multi-scale temporal surprises (same-day, 7d, 30d), chronology, batch
  3. Occasion view   : Within-day peer comparisons & nearest earlier/later occasion stats
  4. Session-MF view : Transductive Persistent + User-Day ALS factorization profiles
  5. Missing+Summary : Observation indicators, Conditional Gaussian, affinity summaries

For each view we build a dedicated PSD kernel matrix (Matérn-3/2, RBF, Poly2, Linear)
and optimize the convex/positive kernel combination weights + ridge penalty strictly
on a 20% inner holdout per fold!

Also computes the Cumulative Ordinal MKL Super-Kernel reusing the EXACT SAME
Cholesky factorization (0 extra factorization cost).

Saves OOF & test predictions to netflix_competition/models/stage_s42/.
"""

from __future__ import annotations

import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from sklearn.model_selection import ShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "models"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import (  # noqa: E402
    TransductiveCache,
    compute_fold_relevance,
    compute_occasion_blocks,
    get_shared_folds,
)

m03b = import_module("03b_transductive_session_mf")
fit_transductive_session_mf = m03b.fit_transductive_session_mf

STAGE_DIR = ROOT / "models" / "stage_s42"
STAGE_DIR.mkdir(parents=True, exist_ok=True)


def log(msg=""):
    print(msg, flush=True)


def _scale_concat(block_list, scales):
    parts = []
    for (b, _, rel, w), (m, s) in zip(block_list, scales):
        z = np.clip((b - m) / s, -4.5, 4.5)
        parts.append(z * np.sqrt(w * rel / b.shape[1]))
    return np.ascontiguousarray(np.column_stack(parts), dtype=np.float32)


def _matern32(A: np.ndarray, B: np.ndarray, gamma: float = 0.90) -> np.ndarray:
    dot = A @ B.T
    dist2 = np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1) - 2.0 * dot, 0.0)
    s3d = np.float32(1.7320508 * gamma) * np.sqrt(dist2 + 1e-12)
    return (1.0 + s3d) * np.exp(-s3d)


def _rbf(A: np.ndarray, B: np.ndarray, gamma: float = 0.85) -> np.ndarray:
    dot = A @ B.T
    dist2 = np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1) - 2.0 * dot, 0.0)
    return np.exp(-np.float32(gamma) * dist2)


class MultiViewGeometry:
    """Produces 5 separate normalized views for Multiple Kernel Learning."""

    def fit(self, cache: TransductiveCache, basic_smf: np.ndarray,
            idx_tr: np.ndarray, y_tr: np.ndarray, cg_tr: np.ndarray):
        self.rel, self.saff = compute_fold_relevance(cache.R_all[idx_tr], y_tr, cache.factors12.means)
        views = self._raw_views(cache, basic_smf, idx_tr, cg_tr)
        self.scales = {}
        for k, blks in views.items():
            self.scales[k] = [(b.mean(0), np.maximum(b.std(0), fl)) for b, fl, _, _ in blks]
        return self

    def _raw_views(self, cache: TransductiveCache, basic_smf: np.ndarray,
                   idx: np.ndarray, cg: np.ndarray):
        R = cache.R_all[idx]
        lags = cache.lags_all[idx]
        obs = cache.obs_all[idx]
        filled12 = cache.filled12[idx]
        surp12 = cache.surprises12[idx]
        rel, saff = self.rel, self.saff

        aff_w = np.abs(saff)
        u_mean = np.nanmean(R, axis=1)
        R_dev = np.where(obs, R - u_mean[:, None], 0.0)
        aff_feats = []
        for wt in (obs.astype(float), cache.same[idx].astype(float), cache.near_7[idx], cache.near_30[idx]):
            denom = (wt * aff_w[None, :]).sum(1) + 0.5
            aff_feats.append(((wt * saff[None, :]) * R_dev).sum(1) / denom)
            aff_feats.append(((wt * saff[None, :]) * surp12).sum(1) / denom)
            pm = wt * np.maximum(saff, 0.0)[None, :]
            nm = wt * np.maximum(-saff, 0.0)[None, :]
            aff_feats.append((pm * R_dev).sum(1) / (pm.sum(1) + 0.3))
            aff_feats.append((nm * R_dev).sum(1) / (nm.sum(1) + 0.3))
        aff_block = np.column_stack(aff_feats)
        occ = compute_occasion_blocks(R, lags, cache.expected12[idx], rel)

        return {
            "taste": [
                (filled12, 0.25, rel, 0.38),
                (cache.relative[idx], 0.30, rel, 0.22),
                (np.maximum(3.0 - filled12, 0.0), 0.35, rel, 0.07),
                (np.maximum(filled12 - 4.0, 0.0), 0.30, rel, 0.07),
                (cache.scores12[idx], 0.15, 1.0, 0.18),
                (cache.scores20[idx], 0.15, 1.0, 0.08),
            ],
            "session": [
                (cache.near_7[idx] * surp12, 0.22, rel, 0.26),
                (cache.near_30[idx] * surp12, 0.25, rel, 0.30),
                (cache.same[idx].astype(float), 0.25, rel, 0.16),
                (cache.date_pct[idx], 0.22, 1.0, 0.10),
                (cache.chronology[idx], 0.24, 1.0, 0.10),
                (cache.batch[idx], 0.50, 1.0, 0.08),
            ],
            "occasion": [
                (occ[0], 0.30, rel, 0.24),
                (occ[1], 0.25, rel, 0.20),
                (occ[2], 0.15, rel, 0.18),
                (occ[3], 0.12, rel, 0.12),
                (occ[4], 0.10, rel, 0.10),
                (occ[5], 0.15, 1.0, 0.16),
            ],
            "smf": [
                (basic_smf[idx], 0.22, 1.0, 1.0),
            ],
            "meta": [
                (obs.astype(float), 0.24, rel, 0.48),
                (np.column_stack([cache.summary_block[idx], aff_block, cg]), 0.15, 1.0, 0.52),
            ],
        }

    def transform(self, cache: TransductiveCache, basic_smf: np.ndarray,
                  idx: np.ndarray, cg: np.ndarray) -> dict[str, np.ndarray]:
        views = self._raw_views(cache, basic_smf, idx, cg)
        return {k: _scale_concat(blks, self.scales[k]) for k, blks in views.items()}


def compute_subkernels(VA: dict[str, np.ndarray], VB: dict[str, np.ndarray]) -> list[np.ndarray]:
    """Compute 6 diverse PSD sub-kernels between view dicts VA and VB."""
    # Combined global vector for linear + poly2 + global matern
    GA = np.hstack([
        np.sqrt(np.float32(0.36)) * VA["taste"],
        np.sqrt(np.float32(0.18)) * VA["session"],
        np.sqrt(np.float32(0.18)) * VA["occasion"],
        np.sqrt(np.float32(0.14)) * VA["smf"],
        np.sqrt(np.float32(0.14)) * VA["meta"],
    ])
    GB = np.hstack([
        np.sqrt(np.float32(0.36)) * VB["taste"],
        np.sqrt(np.float32(0.18)) * VB["session"],
        np.sqrt(np.float32(0.18)) * VB["occasion"],
        np.sqrt(np.float32(0.14)) * VB["smf"],
        np.sqrt(np.float32(0.14)) * VB["meta"],
    ])
    dot_g = GA @ GB.T
    return [
        dot_g,                                        # 0: Global Linear
        dot_g * dot_g,                                # 1: Global Poly2 (feature interactions!)
        _matern32(GA, GB, gamma=0.90),                # 2: Global Matérn-3/2
        _matern32(VA["taste"], VB["taste"], 0.85),    # 3: Taste Matérn-3/2
        _matern32(VA["session"], VB["session"], 0.85) + _matern32(VA["occasion"], VB["occasion"], 0.85),  # 4: Session+Occasion Matérn
        _rbf(VA["smf"], VB["smf"], 0.75) + (VA["meta"] @ VB["meta"].T),  # 5: Session-MF + Missing/Meta
    ]


def fit_mkl_weights(V_tr: dict[str, np.ndarray], y_tr: np.ndarray, seed: int = 42):
    """Optimize the 6 sub-kernel weights + penalty strictly on a 20% inner split."""
    tr_i, va_i = next(ShuffleSplit(n_splits=1, test_size=0.20, random_state=seed).split(y_tr))
    V_in = {k: v[tr_i] for k, v in V_tr.items()}
    V_va = {k: v[va_i] for k, v in V_tr.items()}
    K_ins = compute_subkernels(V_in, V_in)
    K_vas = compute_subkernels(V_va, V_in)
    mu_in = float(y_tr[tr_i].mean())
    yc_in = np.asarray(y_tr[tr_i] - mu_in, dtype=np.float32)
    y_va = y_tr[va_i]

    # Fast grid / coordinate search over sensible MKL weight presets + penalty
    presets = [
        np.array([0.90, 0.40, 1.10, 0.35, 0.25, 0.25], dtype=np.float32),
        np.array([0.85, 0.45, 1.25, 0.20, 0.35, 0.30], dtype=np.float32),
        np.array([1.00, 0.35, 0.90, 0.45, 0.40, 0.35], dtype=np.float32),
        np.array([0.80, 0.50, 1.00, 0.50, 0.20, 0.20], dtype=np.float32),
        np.array([0.95, 0.40, 1.30, 0.10, 0.15, 0.15], dtype=np.float32),
    ]
    best_sc, best_w, best_pen = np.inf, presets[0], 14.0
    for w_k in presets:
        G = sum(w * K for w, K in zip(w_k, K_ins))
        Kv = sum(w * K for w, K in zip(w_k, K_vas))
        for pen in (10.0, 16.0, 24.0, 34.0):
            M = np.array(G, order="F", copy=True)
            M.flat[:: len(M) + 1] += np.float32(pen)
            fac = cho_factor(M, lower=True, check_finite=False, overwrite_a=True)
            alpha = cho_solve(fac, yc_in, check_finite=False)
            sc = rmse(y_va, np.clip(mu_in + Kv @ alpha, 1.0, 5.0))
            if sc < best_sc:
                best_sc, best_w, best_pen = sc, w_k, pen
    del K_ins, K_vas
    return best_w, best_pen, best_sc


def solve_and_predict_mkl(V_tr, y_tr, V_eval_list, w_k, pen):
    K_trs = compute_subkernels(V_tr, V_tr)
    G = sum(w * K for w, K in zip(w_k, K_trs))
    del K_trs
    G = np.asfortranarray(G)
    G.flat[:: len(G) + 1] += np.float32(pen)
    fac = cho_factor(G, lower=True, check_finite=False, overwrite_a=True)

    mu = float(y_tr.mean())
    alpha = cho_solve(fac, np.asarray(y_tr - mu, dtype=np.float32), check_finite=False)

    # Reuse the EXACT SAME Cholesky factor for Cumulative Ordinal MKL!
    Y_ord = np.column_stack([(y_tr >= k).astype(np.float32) for k in (2, 3, 4, 5)])
    mu_ord = Y_ord.mean(axis=0)
    W_ord = cho_solve(fac, Y_ord - mu_ord, check_finite=False)
    del G

    preds, ord_preds = [], []
    for V_ev in V_eval_list:
        n_ev = len(next(iter(V_ev.values())))
        p_out = np.empty(n_ev, dtype=np.float64)
        o_out = np.empty(n_ev, dtype=np.float64)
        for i in range(0, n_ev, 512):
            sub_ev = {k: v[i : i + 512] for k, v in V_ev.items()}
            K_evs = compute_subkernels(sub_ev, V_tr)
            K_ev = sum(w * K for w, K in zip(w_k, K_evs))
            p_out[i : i + 512] = np.clip(mu + K_ev @ alpha, 1.0, 5.0)
            probs = np.clip(mu_ord + K_ev @ W_ord, 0.0, 1.0)
            o_out[i : i + 512] = np.clip(1.0 + probs.sum(axis=1), 1.0, 5.0)
        preds.append(p_out)
        ord_preds.append(o_out)
    return preds, ord_preds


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

    oof_mkl, oof_mkl_ord = np.zeros(n_tr), np.zeros(n_tr)
    te_mkl, te_mkl_ord = np.zeros((10, n_te)), np.zeros((10, n_te))
    chosen_w, chosen_p = [], []

    for f_idx, (tr, va) in enumerate(folds):
        tf = time.time()
        cache.cond_gauss.fit_fold(R_all[tr], lags_all[tr], y[tr])
        cg_tr = cache.cond_gauss.predict_features(R_all[tr], lags_all[tr])
        cg_va = cache.cond_gauss.predict_features(R_all[va], lags_all[va])
        cg_te = cache.cond_gauss.predict_features(R_all[idx_te], lags_all[idx_te])

        geom = MultiViewGeometry().fit(cache, basic_smf, tr, y[tr], cg_tr)
        V_tr = geom.transform(cache, basic_smf, tr, cg_tr)
        V_va = geom.transform(cache, basic_smf, va, cg_va)
        V_te = geom.transform(cache, basic_smf, idx_te, cg_te)

        w_k, pen, _ = fit_mkl_weights(V_tr, y[tr], seed=42 + f_idx)
        chosen_w.append(w_k)
        chosen_p.append(pen)

        [p_va, p_te], [o_va, o_te] = solve_and_predict_mkl(V_tr, y[tr], [V_va, V_te], w_k, pen)
        oof_mkl[va], te_mkl[f_idx] = p_va, p_te
        oof_mkl_ord[va], te_mkl_ord[f_idx] = o_va, o_te
        log(f"Fold {f_idx+1:2d}/10 ({time.time()-tf:4.1f}s) | MKL={rmse(y[va], p_va):.4f} (p={pen:4.1f}) | MKL_Ord={rmse(y[va], o_va):.4f}")

    # Full-data refit
    idx_all = np.arange(n_tr)
    cache.cond_gauss.fit_fold(R_all[idx_all], lags_all[idx_all], y)
    cg_all = cache.cond_gauss.predict_features(R_all[idx_all], lags_all[idx_all])
    cg_te_f = cache.cond_gauss.predict_features(R_all[idx_te], lags_all[idx_te])
    geom_f = MultiViewGeometry().fit(cache, basic_smf, idx_all, y, cg_all)
    V_all = geom_f.transform(cache, basic_smf, idx_all, cg_all)
    V_te_f = geom_f.transform(cache, basic_smf, idx_te, cg_te_f)
    w_med = np.mean(chosen_w, axis=0).astype(np.float32)
    p_med = float(np.median(chosen_p))
    [te_full], [te_ord_full] = solve_and_predict_mkl(V_all, y, [V_te_f], w_med, p_med)

    log("\n============= MKL SUPER-KERNEL SUMMARY (10-fold CV) =============")
    log(f"  kernel_mkl_super     : OOF RMSE = {rmse(y, oof_mkl):.6f}")
    log(f"  kernel_mkl_ordinal   : OOF RMSE = {rmse(y, oof_mkl_ord):.6f}")
    log("=================================================================")

    np.save(STAGE_DIR / "oof_kernel_mkl_super.npy", oof_mkl)
    np.save(STAGE_DIR / "test_kernel_mkl_super.npy", 0.5 * te_full + 0.5 * te_mkl.mean(0))
    np.save(STAGE_DIR / "oof_kernel_mkl_ordinal.npy", oof_mkl_ord)
    np.save(STAGE_DIR / "test_kernel_mkl_ordinal.npy", 0.5 * te_ord_full + 0.5 * te_mkl_ord.mean(0))


if __name__ == "__main__":
    main()
