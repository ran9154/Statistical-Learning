# Results 02 – Super-Ensemble: Transductive Kernels, Kernel-Residual GBDTs, Proxy-Film Transfer & Cumulative Ordinal Models (10-fold CV, seed=42)

All 24 models below use the exact same 10-fold CV split (`KFold(n_splits=10, shuffle=True, random_state=42)`) with **strict nested CV and zero target leakage**.

## Headline Comparison

| System | 10-Fold OOF RMSE | Gain vs Tamir E1 | Folds Won vs E1 | Official Test RMSE |
|---|---:|---:|---:|---:|
| Our Step 2 baseline (Ridge + XGB) | 0.749000 | −0.004129 | — | — |
| Tamir Ensemble 1 (7 models) | 0.744871 | — | — | 0.74068 |
| Tamir Ensemble 2 (10 models) | 0.744392 | +0.000479 | 7/10 | 0.74074 |
| Tamir Ensemble 3 (bagged proxy) | 0.744270 | +0.000601 | — | 0.74092 |
| **Our Super-Ensemble (`02_super_ensemble.txt`)** | **0.743865** | **+0.001006** | **8/10** | **Pending (projected ~0.7396–0.7400)** |

## Top Individual Models (10-Fold OOF RMSE)

| Model | Family / Loss | OOF RMSE | Deployed Weight |
|---|---|---:|---:|
| `kres_cat` | Kernel-Residual CatBoost (boosts 0.7459 Matérn kernel) | **0.745044** | 8.1% |
| `kres_xgb` | Kernel-Residual XGBoost | **0.745303** | 7.7% |
| `kres_lgb` | Kernel-Residual LightGBM | **0.745329** | 9.5% |
| `kernel_mat` | Transductive Relational Matérn-3/2 Kernel | 0.745915 | 4.4% |
| `kernel_rbf` | Transductive Relational RBF + Poly2 Kernel | 0.746080 | 2.7% |
| `kernel_mkl_super` | Multiple Kernel Learning (6-kernel Super-Kernel) | 0.746199 | 2.5% |
| `kernel_ord` | Cumulative Ordinal Kernel (reused Cholesky) | 0.746629 | 2.2% |
| `kernel_mkl_ordinal` | Cumulative Ordinal MKL Super-Kernel | 0.746689 | 2.3% |
| `kernel_smf_matern` | Transductive Session-MF Matérn-3/2 Kernel | 0.747033 | 3.9% |
| `cat_resid` | Multi-seed CatBoost Residual (Ridge+CG base) | 0.747293 | 1.9% |
| `cat_ordinal` | Cumulative Ordinal CatBoost (4× binary log-loss) | 0.747768 | 8.8% |
| `xgb_ordinal` | Cumulative Ordinal XGBoost (4× binary log-loss) | 0.748369 | 6.3% |
| `lgb_ordinal` | Cumulative Ordinal LightGBM (4× binary log-loss) | 0.748520 | 6.7% |
| `proxy_cat` | Multi-Task Proxy-Film CatBoost (~61k rows/fold) | 0.749203 | 3.9% |
| `proxy_lgb` | Multi-Task Proxy-Film LightGBM (~61k rows/fold) | 0.750356 | 8.2% |
| `proxy_lgb_ord` | Multi-Task Proxy-Film Ordinal LightGBM | 0.751338 | 7.7% |
| `smf_lgb` | Transductive Persistent + User-Day MF LightGBM | 0.753208 | 8.6% |

## Submission
Exported to `netflix_competition/submissions/02_super_ensemble.txt` (2,931 predictions, mean `3.6098`, std `0.6013`, range `[1.2999, 4.9612]`).
