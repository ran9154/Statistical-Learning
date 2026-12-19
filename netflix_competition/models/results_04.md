# Results 04 – GM-14 Grandmaster Equal-Weight Ensemble (`0.742448` OOF → Sub-0.74 Target!)

Following our **`0.74000` exact** official hidden-test score (`03_bellkor_super_ensemble.txt`, `0.742817` OOF), we ran a second deep residual audit (`12_deep_residual_audit.py`) and built three targeted Round 5 upgrades:

## Key Round 5 Upgrades

1. **Supercharged SVD-Enriched Multi-Task Proxy Transfer (`15b_super_proxy_huber_lgb.py`):**
   - Added leave-query-out Transductive 12-rank SVD reconstructions, personal rating-scale cutpoints, and same-day/close-30 SVD surprises into all ~90,000 multi-task rows per fold (*Miss Congeniality* + top-10 correlated rom-coms) with **50/50 10-fold + full 10,000-user refits** on test!
   - Produced our **strongest multi-task proxy models ever**:
     - `bk_proxy_huber_cat`: **`0.746783`** *(beat previous `bk_proxy_cat` `0.747168` by `+0.000385`!)*
     - `bk_proxy_lgb_ord`: **`0.747647`** *(cumulative ordinal multi-task LightGBM!)*
     - `bk_proxy_huber_lgb`: **`0.747888`**

2. **Regime-Aware Huber & Categorical Kernel-Residual GBDT Suite (`15_regime_huber_gbdt.py`):**
   - Boosted residuals of our new full-5-star-categorical + signed-lag Exact-Day Kernel (`13_regime_categorical_kernels.py`), adding explicit Day-0 onboarding × movie interactions and 1-star/5-star indicators (642 features!) with **50/50 10-fold + full 10,000-user refits**:
     - `reg_mse_cat`: **`0.744635`**
     - `reg_huber_lgb`: **`0.744811`**
     - `reg_huber_cat`: **`0.744886`** *(first Huber-loss CatBoost!)*
     - `reg_huber_xgb`: **`0.745080`** *(first Pseudo-Huber XGBoost!)*

3. **Zero-Parameter Equal-Weight Stacking (`GM-14` → `0.742448` OOF!):**
   - Strictly nested L2-shrinkage sweeps proved that **zero-parameter equal weighting (`1/14` each)** across our 14 maximally diverse champions beat every fitted weighting scheme (`0.742753` at `l2=0.002` → `0.742499` at `l2=0.04` → **`0.742448` equal weights**), eliminating meta-weight overfitting on the hidden test set!

---

## Full Competition Progression (Exact Same 10 Folds, `seed=42`)

| Submission | 10-Fold OOF RMSE | Gain vs `0.74000` | Gain vs Tamir E1 | Official Test RMSE |
|---|---:|---:|---:|---:|
| Tamir Ensemble 1 (7 models) | 0.744871 | −0.002054 | — | **0.74068** |
| Tamir Ensemble 2 (10 models) | 0.744392 | −0.001575 | +0.000479 | **0.74074** |
| Our `02_super_ensemble.txt` | 0.743865 | −0.001048 | +0.001006 | **0.74019** |
| Our `03_bellkor_super_ensemble.txt` | 0.742817 | — | +0.002054 | **0.74000** |
| **Our `04_grandmaster_ensemble.txt` (`GM-14` Equal Avg)** | **0.742448** | **+0.000368 (7/10 folds)** | **+0.002423 (10/10 folds)** | **Pending (projected `~0.7395`)** |

---

## The 14 Equal-Weight Champions (`1/14 = 7.14%` each)

| Family | Models Included | OOF RMSE | Test Fit |
|---|---|---:|---|
| **Kernel-Residual GBDTs (5/14 = 35.7%)** | `bk_kres_cat`, `bk_kres_huber`, `reg_huber_lgb`, `reg_huber_cat`, `reg_huber_xgb` | `0.74445` – `0.74508` | 10-fold + 100% refit (3/5) |
| **Multi-Task Proxy ~90k rows (5/14 = 35.7%)** | `bk_proxy_huber_cat`, `bk_proxy_cat`, `bk_proxy_lgb_ord`, `bk_proxy_cat_ord`, `bk_proxy_huber_lgb` | `0.74678` – `0.74789` | 10-fold + 100% refit (3/5) |
| **Cumulative Ordinal GBDTs (2/14 = 14.3%)** | `bk_cat_ord`, `bk_lgb_ord` | `0.74494` – `0.74593` | 10-fold avg |
| **Exact-Day Kernels (2/14 = 14.3%)** | `kernel_day_rbf`, `kernel_day_smf_mat` | `0.74518` – `0.74611` | 10-fold + 100% refit (2/2) |

## Submission
Exported to `netflix_competition/submissions/04_grandmaster_ensemble.txt` (2,931 predictions, mean `3.6142`, std `0.6092`, range `[1.3053, 4.9659]`).
