"""
01_ridge_xgboost.py -- first models: Ridge & XGBoost under 10-fold CV
=====================================================================

Run from the repo root:
    python netflix_competition/models/01_ridge_xgboost.py

What it does
------------
1. Builds features with several missing-value strategies (see src/features.py).
2. Ridge regression (standardised features), alpha tuned on the 10-fold CV.
3. XGBoost (native NaN handling vs. imputed input), #trees chosen by 10-fold CV.
4. A simple Ridge+XGB blend of the out-of-fold predictions.
5. Refits the best models on the full training set and writes test predictions
   (2931 numbers, one per line) to netflix_competition/submissions/.

All results are written to models/results_01.md and OOF predictions to models/oof/.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_loader import load_data            # noqa: E402
from cv import get_folds, rmse, cross_validate  # noqa: E402
from features import impute, build_features  # noqa: E402

OUT_DIR = ROOT / "models"
OOF_DIR = OUT_DIR / "oof"
SUB_DIR = ROOT / "submissions"
OOF_DIR.mkdir(exist_ok=True)
SUB_DIR.mkdir(exist_ok=True)

ALPHAS = np.logspace(-1, 4, 16)
results = []      # rows for the results table


def log(msg=""):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Data, folds and the imputed matrices (fitted on train+test X, no y)
# ---------------------------------------------------------------------------
d = load_data()
n_tr = len(d.y_train)
y = d.y_train.values
folds = get_folds(n_tr)

X_all = pd.concat([d.X_train, d.X_test], ignore_index=True)
D_all = pd.concat([d.D_train, d.D_test], ignore_index=True)
yd_all = pd.concat([d.y_date_train, d.y_date_test], ignore_index=True)

IMPUTATIONS = {
    "mean": dict(method="mean"),
    "user_mean": dict(method="user_mean"),
    "baseline": dict(method="baseline"),
    "softimpute_k5": dict(method="softimpute", rank=5),
    "softimpute_k10": dict(method="softimpute", rank=10),
    "softimpute_k20": dict(method="softimpute", rank=20),
}
imputed = {}
for name, kw in IMPUTATIONS.items():
    t = time.time()
    imputed[name] = impute(X_all.values, **kw)
    log(f"imputation {name:15s} done in {time.time() - t:.1f}s")


def features(imp: str | None, **kw) -> pd.DataFrame:
    return build_features(X_all, D_all, yd_all, None if imp is None else imputed[imp], **kw)


# ---------------------------------------------------------------------------
# Ridge
# ---------------------------------------------------------------------------
def run_ridge(name: str, F: pd.DataFrame):
    Ftr = F.values[:n_tr]
    best = (np.inf, None, None)
    for a in ALPHAS:
        score, oof, _ = cross_validate(
            lambda: make_pipeline(StandardScaler(), Ridge(alpha=a)), Ftr, y, folds)
        if score < best[0]:
            best = (score, a, oof)
    score, a, oof = best
    log(f"  Ridge | {name:45s} | p={F.shape[1]:3d} | alpha={a:9.2f} | CV-RMSE={score:.4f}")
    results.append(dict(model="Ridge", features=name, p=F.shape[1],
                        params=f"alpha={a:.2f}", cv_rmse=score))
    return score, a, oof


log("\n=== Ridge ===")
# Course baseline: linear regression on the 14 fully-observed movies only
F14 = features(None, indicators=False, user_stats=False, date_feats=False).iloc[:, :14]
run_ridge("first 14 movies only (≈ course LR baseline)", F14)

ridge_runs = {}
for imp in IMPUTATIONS:
    ridge_runs[imp] = run_ridge(f"99 movies [{imp}] + indicators + user + dates",
                                features(imp))

# ablations on the best imputation
best_imp = min(ridge_runs, key=lambda k: ridge_runs[k][0])
log(f"\nAblations using imputation = {best_imp}")
run_ridge(f"99 movies [{best_imp}] only", features(best_imp, indicators=False,
                                                   user_stats=False, date_feats=False))
run_ridge(f"99 movies [{best_imp}] + indicators", features(best_imp, user_stats=False,
                                                           date_feats=False))
run_ridge(f"99 movies [{best_imp}] + indicators + user", features(best_imp, date_feats=False))

best_ridge_score, best_ridge_alpha, best_ridge_oof = ridge_runs[best_imp]
np.save(OOF_DIR / "ridge_best.npy", best_ridge_oof)

# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------
XGB_PARAMS = dict(objective="reg:squarederror", eta=0.02, max_depth=4,
                  subsample=0.8, colsample_bytree=0.5, min_child_weight=10,
                  reg_lambda=5.0, nthread=8, seed=0, eval_metric="rmse")


def run_xgb(name: str, F: pd.DataFrame, params=XGB_PARAMS):
    Ftr = F.values[:n_tr]
    dtrain = xgb.DMatrix(Ftr, label=y, missing=np.nan)
    # choose the number of trees with the SAME 10 folds
    cvres = xgb.cv(params, dtrain, num_boost_round=5000, folds=folds,
                   early_stopping_rounds=200, verbose_eval=False)
    n_rounds = len(cvres)
    # out-of-fold predictions with that number of trees
    oof = np.zeros(n_tr)
    for tr, va in folds:
        bst = xgb.train(params, xgb.DMatrix(Ftr[tr], label=y[tr]), n_rounds)
        oof[va] = np.clip(bst.predict(xgb.DMatrix(Ftr[va])), 1, 5)
    score = rmse(y, oof)
    log(f"  XGB   | {name:45s} | p={F.shape[1]:3d} | trees={n_rounds:5d} | CV-RMSE={score:.4f}")
    results.append(dict(model="XGBoost", features=name, p=F.shape[1],
                        params=f"trees={n_rounds}, depth={params['max_depth']}, "
                               f"eta={params['eta']}", cv_rmse=score))
    return score, n_rounds, oof


log("\n=== XGBoost ===")
xgb_runs = {
    "native NaN": run_xgb("99 movies [NaN native] + user + dates",
                          features(None, indicators=False)),
    best_imp: run_xgb(f"99 movies [{best_imp}] + indicators + user + dates",
                      features(best_imp)),
}
best_xgb_key = min(xgb_runs, key=lambda k: xgb_runs[k][0])
best_xgb_score, best_xgb_rounds, best_xgb_oof = xgb_runs[best_xgb_key]
np.save(OOF_DIR / "xgb_best.npy", best_xgb_oof)

# ---------------------------------------------------------------------------
# Simple blend of OOF predictions
# ---------------------------------------------------------------------------
log("\n=== Blend (Ridge + XGB) ===")
ws = np.linspace(0, 1, 21)
blend_scores = [rmse(y, w * best_ridge_oof + (1 - w) * best_xgb_oof) for w in ws]
w_best = ws[int(np.argmin(blend_scores))]
log(f"  best weight on Ridge = {w_best:.2f}  CV-RMSE = {min(blend_scores):.4f}")
results.append(dict(model="Blend", features=f"{w_best:.2f}*Ridge + {1 - w_best:.2f}*XGB",
                    p=np.nan, params="", cv_rmse=min(blend_scores)))

# ---------------------------------------------------------------------------
# Refit on full train, predict test
# ---------------------------------------------------------------------------
F_r = features(best_imp)
ridge = make_pipeline(StandardScaler(), Ridge(alpha=best_ridge_alpha)).fit(F_r.values[:n_tr], y)
p_ridge = np.clip(ridge.predict(F_r.values[n_tr:]), 1, 5)

F_x = features(None, indicators=False) if best_xgb_key == "native NaN" else features(best_imp)
bst = xgb.train(XGB_PARAMS, xgb.DMatrix(F_x.values[:n_tr], label=y), best_xgb_rounds)
p_xgb = np.clip(bst.predict(xgb.DMatrix(F_x.values[n_tr:])), 1, 5)
p_blend = w_best * p_ridge + (1 - w_best) * p_xgb

for name, p in [("01_ridge", p_ridge), ("01_xgb", p_xgb), ("01_blend", p_blend)]:
    assert len(p) == 2931
    np.savetxt(SUB_DIR / f"{name}.txt", p, fmt="%.5f")
log(f"\nTest predictions written to {SUB_DIR}")

# ---------------------------------------------------------------------------
# Results table
# ---------------------------------------------------------------------------
res = pd.DataFrame(results)
res["cv_rmse"] = res["cv_rmse"].round(4)
md = ["# Results 01 – Ridge & XGBoost (10-fold CV)", "",
      "Generated by `01_ridge_xgboost.py`. Same 10 folds (seed 2027) for every model.", "",
      "| Model | Features | p | Params | CV-RMSE |", "|---|---|---|---|---|"]
for _, r in res.iterrows():
    p = "" if pd.isna(r.p) else int(r.p)
    md.append(f"| {r.model} | {r.features} | {p} | {r.params} | **{r.cv_rmse:.4f}** |")
md += ["", "Benchmarks (test set): linear regression 0.7769 · bonus < 0.76 · double bonus < 0.745"]
(OUT_DIR / "results_01.md").write_text("\n".join(md), encoding="utf-8")
log("\n" + res.to_string(index=False))
