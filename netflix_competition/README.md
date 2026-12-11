# Netflix Class Competition – Statistical Learning (TAU 2026-7)

Predict users' ratings of **"Miss Congeniality" (2000)** from their ratings (and rating dates) of 99 other movies.
Evaluation metric: **RMSE** on 2,931 test users.

| Benchmark | RMSE |
|---|---|
| Predict mean | ≈ 0.957 |
| Simple linear regression (course baseline) | 0.7769 |
| Bonus threshold | **< 0.76** |
| Double-bonus threshold | **< 0.745** |

## Structure
```
netflix_competition/
├── data/              # raw data (git-ignored; downloaded automatically)
├── src/
│   ├── data_loader.py # download + load data (0 → NaN), returns a NetflixData object
│   ├── cv.py          # shared 10-fold CV, RMSE
│   └── features.py    # imputation strategies + feature construction
├── models/
│   ├── 01_ridge_xgboost.py  # Ridge & XGBoost experiments
│   ├── results_01.md        # CV results table
│   └── oof/                 # out-of-fold predictions (for later stacking)
├── submissions/       # test predictions (2931 lines each)
└── eda/
    ├── eda.py         # exploratory data analysis script
    ├── eda_output.txt # printed statistics
    ├── figures/       # plots
    └── README.md      # EDA findings & takeaways
```

## Quick start
```bash
pip install -r requirements.txt
python netflix_competition/eda/eda.py     # downloads data on first run
```

```python
from data_loader import load_data
d = load_data()     # d.X_train, d.X_test, d.D_train, d.D_test, d.y_train, d.y_date_train, d.y_date_test, d.movies
```

## Progress log
- [x] **Step 1 – EDA** → see [eda/README.md](eda/README.md)
- [x] **Step 2 – CV framework + Ridge & XGBoost** → see [models/results_01.md](models/results_01.md)
  - 10-fold CV (fixed seed, shared by all models): [src/cv.py](src/cv.py)
  - Missing-data strategies (mean / user mean / baseline / soft-impute + missing indicators): [src/features.py](src/features.py)
  - Best so far: **Ridge 0.7535**, **XGBoost 0.7515**, **Blend 0.7490** (CV-RMSE)
- [x] **Step 3 – Super-Ensemble (Transductive Kernels, Kernel-Residual GBDTs, Proxy-Film Transfer & Cumulative Ordinal Models)** → see [models/results_02.md](models/results_02.md)
  - Best nested ensemble: **24-Model Nested Convex Blend (`0.743865` OOF)** → Official test RMSE: **`0.74019`** (`submissions/02_super_ensemble.txt`)
- [x] **Step 4 – BellKor Exact-Day Super-Ensemble (`Pure-BellKor-12`)** → see [models/results_03.md](models/results_03.md)
  - Discovered BellKor's exact-day movie effect (`p = 0.0019`), onboarding cliff (`0.784` vs `0.708`), Huber-loss kernel-residual boosting (`0.744545`), and 100%-coverage multi-task proxy ordinal models (~90k rows/fold)
  - Best single model: **`bk_kres_cat` (`0.744452` OOF)**
  - Final nested ensemble: **`Pure-BellKor-12` (`0.742817` OOF, `+0.001048` over our `0.74019` submission, `+0.002054` and 10/10 folds over `0.74068`)** — exported to `submissions/03_bellkor_super_ensemble.txt`

## How missing data is handled
1. **Missing indicators** are always added (in the EDA, missingness predicted the target).
2. Missing ratings are then filled using one of these strategies (compared in CV):
   | Strategy | Idea | Ridge CV-RMSE |
   |---|---|---|
   | `mean` | movie mean | 0.7574 |
   | `user_mean` | user's mean | 0.7558 |
   | `baseline` | μ + b_user + b_movie | 0.7557 |
   | `softimpute` (rank 5) | low-rank SVD matrix completion on baseline residuals | **0.7535** |
3. XGBoost can also take the NaNs as-is (native handling): 0.7534, vs 0.7515 with soft-impute.

Imputation uses only the movie ratings (never the target), so it is fitted on train+test ratings together without leaking the target.

## Submissions
`submissions/*.txt` contain 2931 predictions, one per line. Paste a file into column A of the group Google Sheet.
