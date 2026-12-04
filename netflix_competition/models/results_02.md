# Results 02 – Transductive Relational Kernels, Ordinal GBDTs, Session MF & Nested Stacking (10-fold CV, seed=42)

All models below use the exact same 10-fold CV split (`KFold(n_splits=10, shuffle=True, random_state=42)`) with **zero target leakage** (transductive unsupervised representations use `X_train + X_test` and `D_train + D_test` only; all target-dependent features and stacking weights are nested strictly inside each fold).

## Individual Models (10-fold OOF RMSE)

| Model | Family / Loss | OOF RMSE |
|---|---|---:|
| `kernel_mat` | Transductive Relational Matérn-3/2 Kernel | **0.745915** |
| `kernel_rbf` | Transductive Relational RBF + Poly2 Kernel | 0.746080 |
| `kernel_ord` | Cumulative Ordinal Kernel (reused Cholesky) | 0.746629 |
| `kernel_smf_matern` | Transductive Session-MF Matérn-3/2 Kernel | 0.747033 |
| `cat_resid` | Multi-seed CatBoost Residual (MSE) | 0.747293 |
| `cat_ordinal` | Cumulative Ordinal CatBoost (4× binary log-loss) | 0.747768 |
| `xgb_resid` | Multi-seed XGBoost Residual (MSE) | 0.748275 |
| `xgb_ordinal` | Cumulative Ordinal XGBoost (4× binary log-loss) | 0.748369 |
| `kernel_smf_expcos` | Transductive Session-MF Exponential + Cosine Kernel | 0.748458 |
| `cat_direct` | Multi-seed Direct CatBoost (non-residual) | 0.748459 |
| `lgb_ordinal` | Cumulative Ordinal LightGBM (4× binary log-loss) | 0.748520 |
| `lgb_resid` | Multi-seed LightGBM Residual (MSE) | 0.749035 |
| `mlp_resid` | 5-seed Regularized MLP Neural Net Residual | 0.749223 |
| `smf_cat` | Transductive Session-MF CatBoost | 0.752765 |
| `smf_lgb` | Transductive Session-MF LightGBM | 0.753208 |

## Nested 10-fold Ensemble Comparison

| Ensemble | 10-fold OOF RMSE | vs Tamir E1 (0.744871 → 0.74068 test) | vs Tamir E2 (0.744392 → 0.74074 test) |
|---|---:|---:|---:|
| **Nested Ridge Stacker (alpha=50)** | **0.744340** | **−0.000531 (6/10 folds)** | **−0.000052** |
| Nested Convex Blend | 0.744409 | −0.000462 | +0.000017 |

### Key Drivers of the Improvement
1. **Transductive unsupervised learning** on all 12,931 users' auxiliary ratings & dates (+29% unsupervised data, zero target leakage).
2. **Relational features**: exact per-user Conditional Gaussian inference (standard & time-precision weighted), multi-scale temporal decays (1d/7d/30d/180d), affinity-weighted session summaries, and within-occasion peer comparisons.
3. **Cumulative Ordinal GBDTs (`P(y >= 2..5)` → `E[y] = 1 + sum P`)**: optimizing binary log-loss instead of L2 MSE produced the lowest residual correlations (`0.985–0.988`) with the kernels and earned **36.4%** of the deployed convex ensemble weight.
4. **Matérn-3/2 & Session-MF Kernels**: beat Tamir's best standalone model (`0.746294` → **0.745915**).

## Submission
Exported to `netflix_competition/submissions/02_super_ensemble.txt` (2,931 predictions, mean `3.6117`, range `[1.3482, 4.9904]`).
