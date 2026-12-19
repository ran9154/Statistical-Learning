"""
14_pytorch_dual_resnet.py
=========================
Breakthrough B1: Multi-Seed PyTorch Regime-Gated Dual-Loss Tabular ResNet.

A genuinely distinct Deep Learning family (no trees, no kernel Gram matrix):
  - Inputs: full RegimeCategoricalGeometry + SessionMF factors + 27 onboarding /
    calendar features + honest 3-fold inner-CV Exact-Day Regime Kernel predictions
    & 4 ordinal probabilities (ZERO target leakage!).
  - Architecture:
      * Input projection Linear(D, 256) -> LayerNorm -> SiLU -> Dropout(0.35)
      * 2 Pre-Norm Residual Blocks (256 -> 256, SiLU, Dropout 0.35)
      * Learned Regime Gate conditioned on [is_onboard, u_std, log1p(n_same), log1p(days_since_first)]
      * Dual Heads:
          1. Continuous residual head: y_res = clamp(kbase + gate * delta, 1, 5)
          2. Cumulative ordinal head: 4 logits z_2..z_5 -> y_ord = 1 + sum sigmoid(z_k)
  - Joint Dual Loss:
      0.55 * SmoothL1Loss(y_res, y, beta=1.1) + 0.25 * MSE(y_ord, y) + 0.20 * BCE(z_k, y >= k)
  - Training: AdamW (weight_decay=3e-2) + CosineAnnealingLR + best-val checkpointing
    + 4 seeds per fold + 50/50 blend of 10-fold avg and full 10,000-user refit on test!

Saves THREE neural predictions to netflix_competition/models/stage_s42/:
  - nn_resnet_dual  (0.5 * y_res + 0.5 * y_ord)
  - nn_resnet_res   (Huber/SmoothL1 residual head)
  - nn_resnet_ord   (Cumulative ordinal head)
"""

from __future__ import annotations

import sys
import time
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.linalg import cho_factor, cho_solve
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "models"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import TransductiveCache, get_shared_folds  # noqa: E402

m02 = import_module("02_relational_kernels")
m03b = import_module("03b_transductive_session_mf")
m08 = import_module("08_bellkor_exact_day_kernel")
m13 = import_module("13_regime_categorical_kernels")
kernel_matern32 = m02.kernel_matern32
kernel_rbf_poly = m02.kernel_rbf_poly
fit_transductive_session_mf = m03b.fit_transductive_session_mf
compute_transductive_movie_day_bias = m08.compute_transductive_movie_day_bias
compute_onboarding_and_calendar_features = m08.compute_onboarding_and_calendar_features
RegimeCategoricalGeometry = m13.RegimeCategoricalGeometry
regime_day_kernel = m13.regime_day_kernel

STAGE_DIR = ROOT / "models" / "stage_s42"
STAGE_DIR.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(8)


def log(msg=""):
    print(msg, flush=True)


def _solve_fast_regime_kernel(Z_tr, onb_tr, yd_tr, y_tr, eval_tuples, beta: float = 0.0, prior_M: float = 80.0):
    """Clean Exact-Day Matérn + RBF base (beta=0.0 proven strongest on 9/10 folds!)."""
    mu = float(y_tr.mean())
    yc = np.asarray(y_tr - mu, dtype=np.float32)
    Y_o = np.column_stack([(y_tr >= k).astype(np.float32) for k in (2, 3, 4, 5)])
    mu_o = Y_o.mean(axis=0)

    eff_m = 12.0 * (1.0 + 0.5 * beta)
    wd_m = eff_m / prior_M
    Gm = np.asfortranarray(regime_day_kernel(Z_tr, Z_tr, onb_tr, onb_tr, yd_tr, yd_tr, kernel_matern32, beta, wd_m))
    Gm.flat[:: len(Gm) + 1] += np.float32(eff_m)
    fac_m = cho_factor(Gm, lower=True, check_finite=False, overwrite_a=True)
    wm = cho_solve(fac_m, yc, check_finite=False)
    Wo = cho_solve(fac_m, Y_o - mu_o, check_finite=False)
    del Gm

    eff_r = 14.0 * (1.0 + 0.5 * beta)
    wd_r = eff_r / prior_M
    Gr = np.asfortranarray(regime_day_kernel(Z_tr, Z_tr, onb_tr, onb_tr, yd_tr, yd_tr, kernel_rbf_poly, beta, wd_r))
    Gr.flat[:: len(Gr) + 1] += np.float32(eff_r)
    fac_r = cho_factor(Gr, lower=True, check_finite=False, overwrite_a=True)
    wr = cho_solve(fac_r, yc, check_finite=False)
    del Gr

    outs = []
    for Z_ev, onb_ev, yd_ev in eval_tuples:
        pm = np.empty(len(Z_ev), dtype=np.float64)
        pr = np.empty(len(Z_ev), dtype=np.float64)
        po = np.empty((len(Z_ev), 4), dtype=np.float64)
        for i in range(0, len(Z_ev), 512):
            Km = regime_day_kernel(Z_ev[i : i + 512], Z_tr, onb_ev[i : i + 512], onb_tr, yd_ev[i : i + 512], yd_tr, kernel_matern32, beta, wd_m)
            Kr = regime_day_kernel(Z_ev[i : i + 512], Z_tr, onb_ev[i : i + 512], onb_tr, yd_ev[i : i + 512], yd_tr, kernel_rbf_poly, beta, wd_r)
            pm[i : i + 512] = np.clip(mu + Km @ wm, 1.0, 5.0)
            pr[i : i + 512] = np.clip(mu + Kr @ wr, 1.0, 5.0)
            po[i : i + 512] = np.clip(mu_o + Km @ Wo, 0.0, 1.0)
        outs.append((0.5 * pm + 0.5 * pr, po))
    return outs


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + 0.5 * self.net(x)


class DualRegimeResNet(nn.Module):
    def __init__(self, in_dim: int, gate_dim: int = 4, hidden: int = 224, dropout: float = 0.35):
        super().__init__()
        self.in_drop = nn.Dropout(0.15)
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden))
        self.b1 = ResBlock(hidden, dropout)
        self.b2 = ResBlock(hidden, dropout)
        self.head_norm = nn.LayerNorm(hidden)
        self.res_head = nn.Linear(hidden, 1)
        self.ord_head = nn.Linear(hidden, 4)
        # Learnable skip from the 4 kernel ordinal probs (initialized as logit skip)
        self.ord_skip = nn.Linear(4, 4)
        self.gate = nn.Sequential(nn.Linear(gate_dim, 16), nn.SiLU(), nn.Linear(16, 1), nn.Sigmoid())
        # Initialize residual output near zero so training starts cleanly from kbase!
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

    def forward(self, x, gate_x, kbase, kord):
        h = self.proj(self.in_drop(x))
        h = self.b2(self.b1(h))
        h = self.head_norm(h)
        g = 2.0 * self.gate(gate_x).squeeze(-1)
        delta = self.res_head(h).squeeze(-1)
        y_res = kbase + g * delta
        # Ordinal head combines kernel ordinal log-odds + learned deep correction
        k_clipped = torch.clamp(kord, 1e-4, 1.0 - 1e-4)
        k_logits = torch.log(k_clipped / (1.0 - k_clipped))
        logits = k_logits + 0.25 * self.ord_skip(kord) + self.ord_head(h)
        y_ord = 1.0 + torch.sigmoid(logits).sum(dim=-1)
        return y_res, y_ord, logits


def train_one_seed(X_tr, g_tr, kb_tr, ko_tr, y_tr, eval_inputs, seed: int, epochs: int = 28):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr_i, va_i = next(ShuffleSplit(n_splits=1, test_size=0.14, random_state=seed).split(X_tr))

    def _t(a):
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))

    Xt, gt, kbt, kot, yt = _t(X_tr[tr_i]), _t(g_tr[tr_i]), _t(kb_tr[tr_i]), _t(ko_tr[tr_i]), _t(y_tr[tr_i])
    Xv, gv, kbv, kov, yv = _t(X_tr[va_i]), _t(g_tr[va_i]), _t(kb_tr[va_i]), _t(ko_tr[va_i]), y_tr[va_i]
    Yt_ord = torch.stack([(yt >= k).float() for k in (2, 3, 4, 5)], dim=-1)

    model = DualRegimeResNet(X_tr.shape[1], g_tr.shape[1], hidden=224, dropout=0.38)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=4e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    huber = nn.SmoothL1Loss(beta=1.15)
    bce = nn.BCEWithLogitsLoss()

    best_sc, best_state = np.inf, None
    bs = 256
    n = len(tr_i)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            yr, yo, lg = model(Xt[idx], gt[idx], kbt[idx], kot[idx])
            loss = (
                0.45 * huber(yr, yt[idx])
                + 0.20 * torch.mean((yr - yt[idx]) ** 2)
                + 0.20 * torch.mean((yo - yt[idx]) ** 2)
                + 0.15 * bce(lg, Yt_ord[idx])
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            pr, po, _ = model(Xv, gv, kbv, kov)
            p_dual = np.clip(0.5 * pr.numpy() + 0.5 * po.numpy(), 1.0, 5.0)
            sc = rmse(yv, p_dual)
            if sc < best_sc:
                best_sc = sc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    outs = []
    with torch.no_grad():
        for Xe, ge, kbe, koe in eval_inputs:
            pr, po, _ = model(_t(Xe), _t(ge), _t(kbe), _t(koe))
            pr_np = np.clip(pr.numpy(), 1.0, 5.0)
            po_np = np.clip(po.numpy(), 1.0, 5.0)
            outs.append((0.5 * pr_np + 0.5 * po_np, pr_np, po_np))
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
    min_d_all = np.nanmin(D_all, axis=1)
    onb_all = (yd_all == min_d_all).astype(np.int8)
    idx_te = np.arange(n_tr, n_tr + n_te)

    log("Building TransductiveCache, SessionMF & onboarding features for PyTorch Dual ResNet...")
    mdb, _, _ = compute_transductive_movie_day_bias(R_all, D_all, prior=25.0)
    cache = TransductiveCache(R_all, D_all, yd_all)
    _, aux_smf = fit_transductive_session_mf(R_all, lags_all, yd_all)
    extra_feats = compute_onboarding_and_calendar_features(
        R_all, D_all, yd_all, cache.expected12, mdb, d.movies.year.values.astype(float)
    )
    # 4 gate context features: [is_onboard, u_std, log1p(n_same), log1p(days_since_first)]
    gate_all = np.column_stack([
        onb_all.astype(np.float32),
        np.nanstd(R_all, axis=1),
        np.log1p(cache.same.sum(axis=1)),
        np.log1p(np.maximum(yd_all - min_d_all, 0.0)),
    ]).astype(np.float32)
    log(f"Ready in {time.time() - t0:.1f}s")

    oof = {k: np.zeros(n_tr) for k in ("nn_resnet_dual", "nn_resnet_res", "nn_resnet_ord")}
    te_f = {k: np.zeros((10, n_te)) for k in oof}
    SEEDS = (42, 101, 202, 303)

    def _build_fold_nn_inputs(tr, y_tr, eval_ids, seed):
        # Honest 3-fold inner CV of Regime-Adapted Exact-Day Kernel on tr
        kb_tr = np.zeros(len(tr), dtype=np.float64)
        ko_tr = np.zeros((len(tr), 4), dtype=np.float64)
        cg_tr_h = np.zeros((len(tr), 6), dtype=np.float32)
        for itr, iva in KFold(3, shuffle=True, random_state=seed).split(tr):
            cache.cond_gauss.fit_fold(R_all[tr[itr]], lags_all[tr[itr]], y_tr[itr])
            cg_i_tr = cache.cond_gauss.predict_features(R_all[tr[itr]], lags_all[tr[itr]])
            cg_i_va = cache.cond_gauss.predict_features(R_all[tr[iva]], lags_all[tr[iva]])
            cg_tr_h[iva] = cg_i_va
            g_in = RegimeCategoricalGeometry(no_svd=False).fit(cache, extra_feats, tr[itr], y_tr[itr], cg_i_tr)
            Z_itr = g_in.transform(cache, extra_feats, tr[itr], cg_i_tr)
            Z_iva = g_in.transform(cache, extra_feats, tr[iva], cg_i_va)
            [(pb, po)] = _solve_fast_regime_kernel(Z_itr, onb_all[tr[itr]], yd_all[tr[itr]], y_tr[itr], [(Z_iva, onb_all[tr[iva]], yd_all[tr[iva]])])
            kb_tr[iva], ko_tr[iva] = pb, po

        # Full tr geometry + kernel for eval_ids
        cache.cond_gauss.fit_fold(R_all[tr], lags_all[tr], y_tr)
        cg_tr_f = cache.cond_gauss.predict_features(R_all[tr], lags_all[tr])
        g_f = RegimeCategoricalGeometry(no_svd=False).fit(cache, extra_feats, tr, y_tr, cg_tr_f)
        Z_tr_f = g_f.transform(cache, extra_feats, tr, cg_tr_f)

        cg_evals, Z_evals = [], []
        for eid in eval_ids:
            cg_e = cache.cond_gauss.predict_features(R_all[eid], lags_all[eid])
            cg_evals.append(cg_e)
            Z_evals.append(g_f.transform(cache, extra_feats, eid, cg_e))

        k_evals = _solve_fast_regime_kernel(
            Z_tr_f, onb_all[tr], yd_all[tr], y_tr,
            [(Ze, onb_all[eid], yd_all[eid]) for Ze, eid in zip(Z_evals, eval_ids)],
        )

        # Compact rich neural input: scaled Z_f + aux_smf + kb + ko (standardized cleanly on tr)
        X_tr_raw = np.column_stack([Z_tr_f, aux_smf[tr], cg_tr_h, kb_tr[:, None], ko_tr]).astype(np.float32)
        sc_x = StandardScaler()
        X_tr_s = np.clip(sc_x.fit_transform(X_tr_raw), -4.5, 4.5).astype(np.float32)
        sc_g = StandardScaler()
        g_tr_s = np.clip(sc_g.fit_transform(gate_all[tr]), -4.0, 4.0).astype(np.float32)

        eval_packaged = []
        for Ze, eid, cge, (kbe, koe) in zip(Z_evals, eval_ids, cg_evals, k_evals):
            Xe_raw = np.column_stack([Ze, aux_smf[eid], cge, kbe[:, None], koe]).astype(np.float32)
            Xe_s = np.clip(sc_x.transform(Xe_raw), -4.5, 4.5).astype(np.float32)
            ge_s = np.clip(sc_g.transform(gate_all[eid]), -4.0, 4.0).astype(np.float32)
            eval_packaged.append((Xe_s, ge_s, kbe, koe))
        return X_tr_s, g_tr_s, kb_tr, ko_tr, eval_packaged

    for f_idx, (tr, va) in enumerate(folds):
        tf = time.time()
        X_tr_s, g_tr_s, kb_tr, ko_tr, eval_pkg = _build_fold_nn_inputs(tr, y[tr], [va, idx_te], seed=42 + f_idx)
        p_va = [np.zeros(len(va)) for _ in range(3)]
        p_te = [np.zeros(n_te) for _ in range(3)]
        for s in SEEDS:
            out_va, out_te = train_one_seed(X_tr_s, g_tr_s, kb_tr, ko_tr, y[tr], eval_pkg, seed=s + f_idx)
            for k in range(3):
                p_va[k] += out_va[k] / len(SEEDS)
                p_te[k] += out_te[k] / len(SEEDS)
        for k, nm in enumerate(("nn_resnet_dual", "nn_resnet_res", "nn_resnet_ord")):
            oof[nm][va] = p_va[k]
            te_f[nm][f_idx] = p_te[k]
        log(
            f"Fold {f_idx+1:2d}/10 ({time.time()-tf:4.1f}s) | "
            f"KBase={rmse(y[va], eval_pkg[0][2]):.4f} | "
            f"NNDual={rmse(y[va], oof['nn_resnet_dual'][va]):.4f} | "
            f"NNRes={rmse(y[va], oof['nn_resnet_res'][va]):.4f} | "
            f"NNOrd={rmse(y[va], oof['nn_resnet_ord'][va]):.4f}"
        )

    # Full 10,000-user refit for test (blended 50/50 with 10-fold avg!)
    log("\nRefitting PyTorch Dual ResNet on 100% (10,000) train users (6 seeds)...")
    idx_all = np.arange(n_tr)
    X_all_s, g_all_s, kb_all, ko_all, eval_pkg_f = _build_fold_nn_inputs(idx_all, y, [idx_te], seed=999)
    te_full = [np.zeros(n_te) for _ in range(3)]
    for s in (42, 101, 202, 303, 404, 505):
        [out_te] = train_one_seed(X_all_s, g_all_s, kb_all, ko_all, y, eval_pkg_f, seed=s + 999)
        for k in range(3):
            te_full[k] += out_te[k] / 6.0

    log("\n=========== PYTORCH DUAL RESNET SUMMARY (10-fold CV) ===========")
    for k, nm in enumerate(("nn_resnet_dual", "nn_resnet_res", "nn_resnet_ord")):
        log(f"  {nm:18s} : OOF RMSE = {rmse(y, oof[nm]):.6f}")
        np.save(STAGE_DIR / f"oof_{nm}.npy", oof[nm])
        np.save(STAGE_DIR / f"test_{nm}.npy", 0.5 * te_full[k] + 0.5 * te_f[nm].mean(0))
    log(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
