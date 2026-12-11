# Results 03 – BellKor Exact-Day Super-Ensemble (Nested 10-Fold CV: `0.742817`)

Following our official hidden-test score of **`0.74019`** (`02_super_ensemble.txt`, 10-fold OOF `0.743865`), we ran a deep residual diagnostic audit (`07_error_diagnostics.py` – `07f_day_autocorr.py`) and uncovered three major domain & statistical improvements:

## Key Discoveries

1. **BellKor's Exact-Day Movie Effect (`p = 0.00189`, 10/10 folds):**
   - Zero-model ANOVA of raw *Miss Congeniality* ratings across 345 exact calendar days (`n >= 10`) gave **`F = 1.247, p = 0.00189`** (and on `02_super_ensemble` residuals: `F = 1.213, p = 0.0057`).
   - Pairwise residual autocorrelation spiked sharply at exact `lag = 0` (`rho = +0.01183` over 46,239 same-day pairs) and vanished by `lag >= 2`, matching Koren's (2009) Netflix Prize single-day movie bias $b_i(t)$.
   - **98.6% of test users** share an exact `y_date` with training users (median 8 training peers on the exact same day).
   - Adding the theory-derived exact-day random-effect kernel $\frac{\lambda}{M}\mathbb{I}(t_u = t_v)$ with $M = (1-\rho)/\rho \approx 80$ directly inside our clean un-diluted kernels immediately improved single-model OOF by **`+0.00071` to `+0.00090`** (9/10 folds + 1 tie).
   - On our final `Pure-BellKor-12` ensemble residuals, exact-day ANOVA dropped to **`F = 0.985, p = 0.5652`**, confirming the exact-day signal is cleanly absorbed without overfitting.

2. **Onboarding Regime Cliff (`0.784` vs `0.708` RMSE) & Huber Loss:**
   - **43.3% of users** rated *Miss Congeniality* on their Day-0 Netflix onboarding binge (`y_date == min_date`, RMSE `0.784`) vs. returning DVD watchers (`y_date > min_date`, RMSE `0.708`). Adding 27 onboarding, calendar, and movie-age features directly into our tree models plus a new **Huber-loss LightGBM** (`bk_kres_huber`, resistant to extreme 1-star outliers) delivered a **`0.744545`** single model (`+0.00049` better than MSE LightGBM!).

3. **Upgraded Multi-Task Proxy Transfer (100% coverage, ~90,000 rows/fold):**
   - Training on *Miss Congeniality* + the 10 most-correlated rom-coms with exact-day query biases and onboarding context pushed `bk_proxy_cat` down from `0.749203` → **`0.747168`** and added **Cumulative Ordinal Proxy CatBoost (`bk_proxy_cat_ord`, `0.747842`)**.

4. **Clean Pruned Stacking (`Pure-BellKor-12`):**
   - Removing redundant/diluting legacy models gave a smooth interior L2 optimum (`l2 = 0.005`) at **`0.742817`**.

---

## Progression & Official Benchmarks (Exact Same 10 Folds, `seed=42`)

| System | 10-Fold OOF RMSE | Gain vs Prev (`0.74019`) | Gain vs Tamir E1 (`0.74068`) | Official Test RMSE |
|---|---:|---:|---:|---:|
| Tamir Ensemble 1 (7 models) | 0.744871 | −0.001006 | — | 0.74068 |
| Tamir Ensemble 2 (10 models) | 0.744392 | −0.000527 | +0.000479 | 0.74074 |
| Tamir Ensemble 3 (bagged proxy) | 0.744270 | −0.000405 | +0.000601 | 0.74092 |
| Our `02_super_ensemble.txt` | 0.743865 | — | +0.001006 | **0.74019** |
| **Our `03_bellkor_super_ensemble.txt` (`Pure-BellKor-12`)** | **0.742817** | **+0.001048 (9/10 folds)** | **+0.002054 (10/10 folds)** | **Pending (projected ~0.7391)** |

---

## Final 12 Champion Models (`Pure-BellKor-12`, `l2 = 0.005`)

| Model | Family / Loss | 10-Fold OOF RMSE | Deployed Weight |
|---|---|---:|---:|
| `bk_kres_cat` | Exact-Day Kernel-Residual CatBoost (3 seeds, MSE) | **0.744452** | 7.53% |
| `bk_kres_huber` | Exact-Day Kernel-Residual LightGBM (2 seeds, **Huber loss**) | **0.744545** | **13.51%** |
| `bk_kres_xgb` | Exact-Day Kernel-Residual XGBoost (3 seeds, MSE) | **0.744869** | 5.11% |
| `bk_cat_ord` | BellKor Cumulative Ordinal CatBoost (4× binary log-loss) | **0.744938** | **12.99%** |
| `bk_kres_lgb` | Exact-Day Kernel-Residual LightGBM (3 seeds, MSE) | 0.745032 | 6.83% |
| `kernel_day_rbf` | Transductive Relational RBF+Poly2 + Exact-Day Kernel | 0.745184 | 1.94% |
| `bk_mlp_resid` | 5-Seed Regularized MLP Residual on Exact-Day Kernel | 0.745196 | 1.12% |
| `bk_lgb_ord` | BellKor Cumulative Ordinal LightGBM (4× binary log-loss) | 0.745926 | **13.47%** |
| `kernel_day_smf_mat` | Transductive Session-MF Matérn-3/2 + Exact-Day Kernel | 0.746111 | **8.74%** |
| `bk_proxy_cat` | BellKor Multi-Task Proxy CatBoost (~90k rows/fold) | 0.747168 | **15.27%** |
| `bk_proxy_cat_ord` | BellKor Multi-Task Cumulative Ordinal Proxy CatBoost | 0.747842 | **13.49%** |
| `bk_proxy_xgb` | BellKor Multi-Task Proxy XGBoost | 0.748640 | 0.00% |

## Submission
Exported to `netflix_competition/submissions/03_bellkor_super_ensemble.txt` (2,931 predictions, mean `3.6105`, std `0.6054`, range `[1.3332, 4.9427]`).
