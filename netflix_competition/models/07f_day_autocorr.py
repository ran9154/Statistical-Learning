"""
07f_day_autocorr.py
===================
Measure the exact correlation of residuals (and raw y - u14) between pairs of
users separated by |y_date_u - y_date_v| = 0, 1, 2, 3, 4, 5, 6, 7, 8-14, 15-30 days!
Also check:
  - What drives the exact-day effect? (check top anomalous exact days!)
  - Does subtracting transductive movie-day bias b_j(d_{u,j}) improve linear/SVD fit?
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_loader import load_data  # noqa: E402
from cv import rmse  # noqa: E402
from relational_features import get_shared_folds  # noqa: E402

STAGE_DIR = ROOT / "models" / "stage_s42"


def main():
    d = load_data()
    y = d.y_train.values
    X = d.X_train.values
    D = d.D_train.values
    yd = d.y_date_train.values
    u14 = np.nanmean(X[:, :14], axis=1)
    r0 = y - u14
    r0 = r0 - r0.mean()

    # Load kres_cat OOF (clean single model, 0.745044)
    p_kcat = np.load(STAGE_DIR / "oof_kres_cat.npy")
    err = y - p_kcat
    err = err - err.mean()

    # Group sums & counts per exact day for fast pairwise lag autocorrelation!
    df = pd.DataFrame({"d": yd, "r0": r0, "err": err})
    g = df.groupby("d").agg(n=("err", "size"), s_r0=("r0", "sum"), ss_r0=("r0", lambda x: (x**2).sum()),
                            s_e=("err", "sum"), ss_e=("err", lambda x: (x**2).sum()))
    d_min, d_max = int(yd.min()), int(yd.max())
    L = d_max - d_min + 1
    n_arr = np.zeros(L)
    se_arr = np.zeros(L)
    sse_arr = np.zeros(L)
    sr_arr = np.zeros(L)
    ssr_arr = np.zeros(L)
    idx = g.index.values.astype(int) - d_min
    n_arr[idx] = g["n"].values
    se_arr[idx] = g["s_e"].values
    sse_arr[idx] = g["ss_e"].values
    sr_arr[idx] = g["s_r0"].values
    ssr_arr[idx] = g["ss_r0"].values

    var_e = float(np.mean(err**2))
    var_r = float(np.mean(r0**2))

    print("Pairwise residual correlation by exact day separation |y_date_u - y_date_v|:")
    print(f"  {'Lag (days)':12s} | {'#pairs':10s} | {'corr(err_u,err_v)':17s} | {'corr(r0_u,r0_v)':15s}")
    for lag in range(0, 15):
        if lag == 0:
            pairs = np.sum(n_arr * (n_arr - 1)) / 2.0
            prod_e = np.sum(se_arr**2 - sse_arr) / 2.0
            prod_r = np.sum(sr_arr**2 - ssr_arr) / 2.0
        else:
            pairs = np.sum(n_arr[:-lag] * n_arr[lag:])
            prod_e = np.sum(se_arr[:-lag] * se_arr[lag:])
            prod_r = np.sum(sr_arr[:-lag] * sr_arr[lag:])
        ce = (prod_e / pairs) / var_e
        cr = (prod_r / pairs) / var_r
        print(f"  lag = {lag:2d}     | {int(pairs):10d} | {ce:+.5f}           | {cr:+.5f}")

    # Check lag 15..60 bucketed
    for lo, hi in [(15, 30), (31, 90), (91, 180)]:
        pairs = prod_e = prod_r = 0.0
        for lag in range(lo, hi + 1):
            pairs += np.sum(n_arr[:-lag] * n_arr[lag:])
            prod_e += np.sum(se_arr[:-lag] * se_arr[lag:])
            prod_r += np.sum(sr_arr[:-lag] * sr_arr[lag:])
        print(f"  lag = {lo:2d}-{hi:<3d} | {int(pairs):10d} | {(prod_e/pairs)/var_e:+.5f}           | {(prod_r/pairs)/var_r:+.5f}")

    # Inspect the top 12 highest-signal exact days (|z| largest)
    print("\nTop 12 anomalous exact days (largest |sum(err)| / sqrt(n)):")
    g["mean_err"] = g["s_e"] / g["n"]
    g["z"] = g["s_e"] / (np.sqrt(g["n"]) * np.sqrt(var_e))
    g["abs_z"] = g["z"].abs()
    top = g[g["n"] >= 5].sort_values("abs_z", ascending=False).head(12)
    for dv, row in top.iterrows():
        dt = pd.Timestamp("1997-01-01") + pd.Timedelta(days=int(dv))
        print(f"  day={int(dv)} ({dt:%Y-%m-%d}, {dt:%a}): n={int(row['n']):3d}, mean_err={row['mean_err']:+.3f}, z={row['z']:+.2f}")

    # Also check: do pairs of users on the EXACT SAME y_date have HIGHER error correlation
    # when they have SIMILAR ratings or DIFFERENT ratings?
    # And check EXACT SAME y_date in the AUXILIARY movies!
    print("\nCheck exact-day correlation on Miss Congeniality by year:")
    for yr in (2000, 2001, 2002, 2003, 2004):
        lo = (pd.Timestamp(f"{yr}-01-01") - pd.Timestamp("1997-01-01")).days
        hi = (pd.Timestamp(f"{yr+1}-01-01") - pd.Timestamp("1997-01-01")).days
        m = (yd >= lo) & (yd < hi)
        gm = pd.DataFrame({"d": yd[m], "e": err[m]}).groupby("d")["e"].agg(["size", "sum", lambda x: (x**2).sum()])
        gm.columns = ["n", "s", "ss"]
        pairs = np.sum(gm["n"] * (gm["n"] - 1)) / 2.0
        prod = np.sum(gm["s"]**2 - gm["ss"]) / 2.0
        ce = (prod / max(pairs, 1)) / float(np.mean(err[m]**2))
        print(f"  year {yr}: users={m.sum():4d}, same-day pairs={int(pairs):6d}, same-day corr(err_u,err_v)={ce:+.5f}")


if __name__ == "__main__":
    main()
