"""
cv.py
=====
Shared cross-validation utilities.

Every model in this project is evaluated with the SAME 10-fold split
(fixed seed), so their CV-RMSEs are directly comparable and their
out-of-fold (OOF) predictions can later be stacked/ensembled.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold

N_FOLDS = 10
SEED = 2027


def get_folds(n: int, n_folds: int = N_FOLDS, seed: int = SEED):
    """List of (train_idx, valid_idx) pairs, identical for every model."""
    return list(KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(np.arange(n)))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def cross_validate(make_model, X, y, folds, clip=(1.0, 5.0)):
    """
    Fit a fresh model (make_model()) on each fold and collect OOF predictions.

    Returns (cv_rmse, oof_predictions, per_fold_rmse).
    Predictions are clipped to the valid rating range [1, 5]
    (this can only reduce the error).
    """
    X = np.asarray(X)
    y = np.asarray(y)
    oof = np.zeros(len(y))
    fold_scores = []
    for tr, va in folds:
        model = make_model()
        model.fit(X[tr], y[tr])
        p = model.predict(X[va])
        if clip is not None:
            p = np.clip(p, *clip)
        oof[va] = p
        fold_scores.append(rmse(y[va], p))
    return rmse(y, oof), oof, fold_scores
