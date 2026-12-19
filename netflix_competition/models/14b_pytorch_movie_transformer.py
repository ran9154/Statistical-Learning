"""
14b_pytorch_movie_transformer.py
================================
Breakthrough B2: End-to-End Multi-Task Movie-Set Cross-Attention Transformer!

A 100% genuinely different Deep Learning paradigm from Kernels, GBDTs, and MLPs:
  - Treats each user's history as a SET of observed movie tokens (ZERO imputation!):
        token_{u,j} = MovieEmb(j) + StarEmb(r_{u,j}) + MovieEmb(j) * StarGain(r_{u,j})
                      + TimeMLP([log1p(|lag|), sign(lag), I(lag==0), exp(-|lag|/7),
                                 exp(-|lag|/45), is_onboard, movie_age])
  - Multi-Head Cross-Attention (4 heads, d_model=48):
        Query = MovieEmb(q) + QueryContextMLP(user_scale_cuts, u_mean, u_std, is_onboard,
                                              log1p(n_same), exact_day_bias_q)
        attends over ALL observed context movies j != q (strictly masking out q!).
  - Multi-Task Joint Training across Miss Congeniality (weight 4.0) + the 10
    most-correlated proxy rom-coms (~100,000 user-movie pairs per fold!!),
    with dual Huber-MSE + Cumulative Ordinal BCE loss!
  - Multi-seed (3 seeds/fold) + 50/50 blend of 10-fold avg and full 10,000-user refit!

Saves OOF & test predictions (`nn_movie_transformer`) to
netflix_competition/models/stage_s42/.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import KFold, ShuffleSplit

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import get_shared_folds, personal_rating_scale  # noqa: E402

STAGE_DIR = ROOT / "models" / "stage_s42"
STAGE_DIR.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(8)


def log(msg=""):
    print(msg, flush=True)


class MovieSetCrossAttentionNet(nn.Module):
    """Multi-head cross-attention from query movie q over user's observed movies."""

    def __init__(self, n_movies: int = 100, d_model: int = 48, n_heads: int = 4, ctx_dim: int = 10):
        super().__init__()
        self.d_model = d_model
        self.movie_emb = nn.Embedding(n_movies, d_model)
        self.star_emb = nn.Embedding(6, d_model)     # 0=missing, 1..5=stars
        self.star_gain = nn.Embedding(6, 1)          # scalar multiplicative modulation
        self.time_mlp = nn.Sequential(
            nn.Linear(6, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.tok_norm = nn.LayerNorm(d_model)

        self.query_mlp = nn.Sequential(
            nn.Linear(d_model + ctx_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.attn1 = nn.MultiheadAttention(d_model, n_heads, dropout=0.15, batch_first=True)
        self.attn2 = nn.MultiheadAttention(d_model, n_heads, dropout=0.15, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model * 2 + ctx_dim, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(96, 48),
            nn.SiLU(),
        )
        self.res_head = nn.Linear(48, 1)
        self.ord_head = nn.Linear(48, 4)
        self.movie_bias = nn.Embedding(n_movies, 1)

    def forward(self, movie_ids, stars, time_feats, obs_mask, q_id, ctx_feats, base_pred):
        # movie_ids: (B, 99), stars: (B, 99) int 0..5, time_feats: (B, 99, 6), obs_mask: (B, 99) bool (True=valid)
        me = self.movie_emb(movie_ids)
        se = self.star_emb(stars)
        sg = self.star_gain(stars)
        te = self.time_mlp(time_feats)
        tokens = self.tok_norm(me * (1.0 + 0.3 * sg) + se + te)

        qe = self.movie_emb(q_id)
        q_in = self.query_mlp(torch.cat([qe, ctx_feats], dim=-1)).unsqueeze(1)  # (B, 1, D)
        key_pad = ~obs_mask  # True = ignore/mask!

        a1, _ = self.attn1(q_in, tokens, tokens, key_padding_mask=key_pad, need_weights=False)
        h1 = self.norm1(q_in + a1)
        a2, _ = self.attn2(h1, tokens, tokens, key_padding_mask=key_pad, need_weights=False)
        h2 = self.norm2(h1 + a2).squeeze(1)

        # Also pooled mean of same-day tokens (time_feats[:, :, 2] == is_same_day)
        same_w = (time_feats[:, :, 2] * obs_mask.float()).unsqueeze(-1)
        same_pool = (tokens * same_w).sum(dim=1) / (same_w.sum(dim=1) + 1.0)

        feat = self.ffn(torch.cat([h2, same_pool, ctx_feats], dim=-1))
        y_res = base_pred + self.movie_bias(q_id).squeeze(-1) + self.res_head(feat).squeeze(-1)
        logits = self.ord_head(feat)
        y_ord = 1.0 + torch.sigmoid(logits).sum(dim=-1)
        return y_res, y_ord, logits


def build_query_batch(R, D, yd, q_idx, u_idx, q_means, db_vals, min_d):
    """Build tokenized inputs for a batch of (user u, query movie q) pairs (fully vectorized!)."""
    Ru = R[u_idx]                 # (B, 99)
    Du = D[u_idx]                 # (B, 99)
    obs = np.isfinite(Ru).copy()  # (B, 99)

    q_day = np.where(q_idx == 99, yd[u_idx], Du[np.arange(len(u_idx)), np.minimum(q_idx, 98)])
    is_aux = q_idx < 99
    if np.any(is_aux):
        obs[np.arange(len(u_idx))[is_aux], q_idx[is_aux]] = False

    stars = np.where(obs, np.nan_to_num(Ru, nan=0.0), 0.0).astype(np.int64)
    lags = np.where(obs, Du - q_day[:, None], 0.0)
    abs_lag = np.abs(lags)
    same = obs & (lags == 0)

    t_feats = np.stack([
        np.where(obs, np.log1p(abs_lag) / 7.0, 0.0),
        np.where(obs, np.sign(lags), 0.0),
        same.astype(np.float32),
        np.where(obs, np.exp(-abs_lag / 7.0), 0.0),
        np.where(obs, np.exp(-abs_lag / 45.0), 0.0),
        np.where(obs, (Du == min_d[u_idx, None]).astype(np.float32), 0.0),
    ], axis=-1).astype(np.float32)

    n_obs = np.maximum(obs.sum(axis=1), 1.0)
    u_mean = np.where(obs, np.nan_to_num(Ru), 0.0).sum(axis=1) / n_obs
    u_var = np.where(obs, (np.nan_to_num(Ru) - u_mean[:, None]) ** 2, 0.0).sum(axis=1) / n_obs
    u_std = np.sqrt(np.maximum(u_var, 1e-4))
    n_same = same.sum(axis=1)
    same_mean = np.where(n_same > 0, (same * np.nan_to_num(Ru)).sum(axis=1) / np.maximum(n_same, 1.0), u_mean)
    is_onb = (q_day <= min_d[u_idx]).astype(np.float32)

    db = db_vals
    base = np.clip(q_means[q_idx] + (u_mean - 3.93) + db, 1.0, 5.0).astype(np.float32)

    ctx = np.column_stack([
        (u_mean - 3.93),
        (u_std - 0.89),
        (same_mean - u_mean),
        np.log1p(n_same) / 4.0,
        n_obs / 99.0,
        is_onb,
        np.log1p(np.maximum(q_day - min_d[u_idx], 0.0)) / 7.0,
        (q_day - 2300.0) / 500.0,
        q_means[q_idx] - 3.6,
        db * 4.0,
    ]).astype(np.float32)

    return stars, t_feats, obs, ctx, base


def _lookup_db(D, yd, q_idx, u_idx, day_bias_maps):
    q_day = np.where(q_idx == 99, yd[u_idx], D[u_idx, np.minimum(q_idx, 98)])
    db = np.zeros(len(u_idx), dtype=np.float32)
    for q_val in np.unique(q_idx):
        m = (q_idx == q_val)
        dmap = day_bias_maps.get(int(q_val))
        if dmap is not None:
            db[m] = pd.Series(q_day[m]).map(dmap).fillna(0.0).values
    return db


def fit_and_predict_transformer(R, D, yd, min_d, tr, y_tr, eval_ids, seeds=(42, 101, 202), epochs: int = 16):
    # Identify top-10 proxy movies strictly on tr
    obs_tr = np.isfinite(R[tr])
    corrs = []
    for j in range(99):
        m = obs_tr[:, j]
        corrs.append(np.corrcoef(R[tr[m], j], y_tr[m])[0, 1])
    top_proxies = list(np.argsort(corrs)[-10:][::-1])

    q_means = np.zeros(100, dtype=np.float32)
    q_means[:99] = np.nanmean(R[tr], axis=0)
    q_means[99] = float(y_tr.mean())

    # Build day_bias_maps strictly on tr (inner-CV for tr training pairs to prevent leakage!)
    u_m_tr = np.nanmean(R[tr], axis=1)
    day_maps_full = {}
    for q in [99, *top_proxies]:
        if q == 99:
            res = y_tr - (q_means[99] + (u_m_tr - 3.93))
            g = pd.Series(res).groupby(yd[tr]).agg(["sum", "count"])
        else:
            m = obs_tr[:, q]
            res = R[tr[m], q] - (q_means[q] + (u_m_tr[m] - 3.93))
            g = pd.Series(res).groupby(D[tr[m], q]).agg(["sum", "count"])
        day_maps_full[int(q)] = g["sum"] / (g["count"] + 75.0)

    # Assemble multi-task index list (user_id, query_id, label, weight) on tr
    tr_i, va_i = next(ShuffleSplit(n_splits=1, test_size=0.12, random_state=seeds[0]).split(tr))
    u_fit, y_fit = tr[tr_i], y_tr[tr_i]
    u_val, y_val = tr[va_i], y_tr[va_i]

    # Fit day_bias_maps strictly on u_fit for training/inner-val!
    u_m_fit = np.nanmean(R[u_fit], axis=1)
    obs_fit = np.isfinite(R[u_fit])
    day_maps_fit = {}
    for q in [99, *top_proxies]:
        if q == 99:
            res = y_fit - (q_means[99] + (u_m_fit - 3.93))
            g = pd.Series(res).groupby(yd[u_fit]).agg(["sum", "count"])
        else:
            m = obs_fit[:, q]
            res = R[u_fit[m], q] - (q_means[q] + (u_m_fit[m] - 3.93))
            g = pd.Series(res).groupby(D[u_fit[m], q]).agg(["sum", "count"])
        day_maps_fit[int(q)] = g["sum"] / (g["count"] + 75.0)

    mt_u, mt_q, mt_y, mt_w = [], [], [], []
    # Target movie (weight 4.5)
    mt_u.append(u_fit)
    mt_q.append(np.full(len(u_fit), 99, dtype=np.int64))
    mt_y.append(y_fit.astype(np.float32))
    mt_w.append(np.full(len(u_fit), 4.5, dtype=np.float32))
    # 10 proxy movies (weight 1.0)
    for q in top_proxies:
        m = obs_fit[:, q]
        mt_u.append(u_fit[m])
        mt_q.append(np.full(m.sum(), q, dtype=np.int64))
        mt_y.append(R[u_fit[m], q].astype(np.float32))
        mt_w.append(np.ones(m.sum(), dtype=np.float32))
    mt_u = np.concatenate(mt_u)
    mt_q = np.concatenate(mt_q)
    mt_y = np.concatenate(mt_y)
    mt_w = np.concatenate(mt_w)

    movie_ids_template = torch.arange(99, dtype=torch.long)

    # Precompute exact-day bias lookups ONCE outside epoch loop!
    mt_db = _lookup_db(D, yd, mt_q, mt_u, day_maps_fit)
    val_q = np.full(len(u_val), 99, dtype=np.int64)
    val_db = _lookup_db(D, yd, val_q, u_val, day_maps_fit)
    st_v, tf_v, ob_v, cx_v, bs_v = build_query_batch(R, D, yd, val_q, u_val, q_means, val_db, min_d)
    eval_batches = []
    for eid in eval_ids:
        eq = np.full(len(eid), 99, dtype=np.int64)
        edb = _lookup_db(D, yd, eq, eid, day_maps_full)
        eval_batches.append(build_query_batch(R, D, yd, eq, eid, q_means, edb, min_d))

    preds_out = [np.zeros(len(eid), dtype=np.float64) for eid in eval_ids]
    bs = 512

    for s in seeds:
        torch.manual_seed(s)
        np.random.seed(s)
        rng = np.random.default_rng(s)
        model = MovieSetCrossAttentionNet(n_movies=100, d_model=48, n_heads=4, ctx_dim=10)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

        best_sc, best_state = np.inf, None
        n_mt = len(mt_u)

        for ep in range(epochs):
            model.train()
            perm = rng.permutation(n_mt)
            for i in range(0, n_mt, bs):
                idx = perm[i : i + bs]
                st, tf, ob, cx, bp = build_query_batch(R, D, yd, mt_q[idx], mt_u[idx], q_means, mt_db[idx], min_d)
                mids = movie_ids_template.unsqueeze(0).expand(len(idx), -1)
                yt = torch.from_numpy(mt_y[idx])
                wt = torch.from_numpy(mt_w[idx])
                yt_o = torch.stack([(yt >= k).float() for k in (2, 3, 4, 5)], dim=-1)

                opt.zero_grad()
                yr, yo, lg = model(
                    mids, torch.from_numpy(st), torch.from_numpy(tf), torch.from_numpy(ob),
                    torch.from_numpy(mt_q[idx]), torch.from_numpy(cx), torch.from_numpy(bp),
                )
                l_mse = (wt * (yr - yt) ** 2).mean()
                l_ord_mse = (wt * (yo - yt) ** 2).mean()
                l_bce = (wt.unsqueeze(-1) * nn.functional.binary_cross_entropy_with_logits(lg, yt_o, reduction="none")).mean()
                loss = 0.55 * l_mse + 0.25 * l_ord_mse + 0.20 * l_bce
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                mids_v = movie_ids_template.unsqueeze(0).expand(len(u_val), -1)
                pr, po, _ = model(
                    mids_v, torch.from_numpy(st_v), torch.from_numpy(tf_v), torch.from_numpy(ob_v),
                    torch.full((len(u_val),), 99, dtype=torch.long), torch.from_numpy(cx_v), torch.from_numpy(bs_v),
                )
                pv = np.clip(0.55 * pr.numpy() + 0.45 * po.numpy(), 1.0, 5.0)
                sc = rmse(y_val, pv)
                if sc < best_sc:
                    best_sc = sc
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            for e_idx, (st_e, tf_e, ob_e, cx_e, bs_e) in enumerate(eval_batches):
                n_e = len(st_e)
                p_e = np.empty(n_e, dtype=np.float64)
                for i in range(0, n_e, 512):
                    sl = slice(i, i + 512)
                    mids_e = movie_ids_template.unsqueeze(0).expand(len(st_e[sl]), -1)
                    pr, po, _ = model(
                        mids_e, torch.from_numpy(st_e[sl]), torch.from_numpy(tf_e[sl]), torch.from_numpy(ob_e[sl]),
                        torch.full((len(st_e[sl]),), 99, dtype=torch.long), torch.from_numpy(cx_e[sl]), torch.from_numpy(bs_e[sl]),
                    )
                    p_e[sl] = np.clip(0.55 * pr.numpy() + 0.45 * po.numpy(), 1.0, 5.0)
                preds_out[e_idx] += p_e / len(seeds)

    return preds_out


def main():
    t0 = time.time()
    d = load_data()
    n_tr, n_te = len(d.y_train), len(d.X_test)
    y = d.y_train.values
    folds = get_shared_folds(n_tr, 10, 42)

    R_all = np.vstack([d.X_train.values, d.X_test.values])
    D_all = np.vstack([d.D_train.values, d.D_test.values])
    yd_all = np.concatenate([d.y_date_train.values, d.y_date_test.values])
    min_d = np.nanmin(D_all, axis=1)
    idx_te = np.arange(n_tr, n_tr + n_te)

    oof = np.zeros(n_tr)
    te_f = np.zeros((10, n_te))

    for f_idx, (tr, va) in enumerate(folds):
        tf = time.time()
        p_va, p_te = fit_and_predict_transformer(
            R_all, D_all, yd_all, min_d, tr, y[tr], [va, idx_te],
            seeds=(42 + f_idx, 1042 + f_idx), epochs=14,
        )
        oof[va] = p_va
        te_f[f_idx] = p_te
        log(f"Fold {f_idx+1:2d}/10 ({time.time()-tf:4.1f}s) | MovieTransformer={rmse(y[va], p_va):.4f}")

    # Full 10,000-user refit (3 seeds) blended 50/50 with 10-fold avg!
    log("\nRefitting Movie-Set Transformer on 100% (10,000) train users...")
    [te_full] = fit_and_predict_transformer(
        R_all, D_all, yd_all, min_d, np.arange(n_tr), y, [idx_te],
        seeds=(42, 1042, 2042), epochs=14,
    )

    log("\n=========== PYTORCH MOVIE-SET TRANSFORMER SUMMARY (10-fold CV) ===========")
    log(f"  nn_movie_transformer : OOF RMSE = {rmse(y, oof):.6f}")
    log(f"Done in {time.time() - t0:.1f}s")
    np.save(STAGE_DIR / "oof_nn_movie_transformer.npy", oof)
    np.save(STAGE_DIR / "test_nn_movie_transformer.npy", 0.5 * te_full + 0.5 * te_f.mean(0))


if __name__ == "__main__":
    main()
