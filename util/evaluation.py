"""Cross-validation that mirrors the test set: only complete rows are scored."""

import time

import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

from . import config as cfg


def encode_target(df):
    """1 = indoor, 0 = outdoor."""
    return (df[cfg.TARGET] == "indoor").astype(int)


def scores(y_true, y_pred):
    """Precision, recall and F1 for each class and macro-averaged, plus accuracy."""
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[1, 0], average=None, zero_division=0)
    return {
        "f1": f.mean(), "precision": p.mean(), "recall": r.mean(),  # average of both classes
        "f1_macro": f.mean(),  # same as "f1"; name used in notebook 03
        "f1_indoor": f[0], "f1_outdoor": f[1],
        "precision_indoor": p[0], "recall_indoor": r[0],
        "precision_outdoor": p[1], "recall_outdoor": r[1],
        "accuracy": accuracy_score(y_true, y_pred),
    }


def make_folds(df, n_splits=5, seed=cfg.SEED):
    """Stratified (train, validation) positions; the same seed gives the same folds."""
    splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(df, encode_target(df)))


def scores_by_fold(name, y_pred, df, n_splits=5, seed=cfg.SEED):
    """Score existing out-of-fold predictions separately for each fold."""
    y, rows = encode_target(df), []
    for fold, (_, valid_idx) in enumerate(make_folds(df, n_splits, seed)):
        idx = df.index[valid_idx].intersection(y_pred.index)
        rows.append({"model": name, "seed": seed, "fold": fold} | scores(y[idx], y_pred[idx]))
    return pd.DataFrame(rows)


def _run_fold(name, model, X, y, fold, train_idx, valid_idx, proba):
    X_valid = X.iloc[valid_idx].dropna()
    y_valid = y.loc[X_valid.index]
    start = time.perf_counter()
    model = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
    seconds = time.perf_counter() - start
    pred = model.predict_proba(X_valid)[:, 1] if proba else model.predict(X_valid)
    pred = pd.Series(pred, index=X_valid.index)
    labels = (pred >= 0.5).astype(int) if proba else pred
    result = {"model": name, "fold": fold, "fit_seconds": seconds}
    return result | scores(y_valid, labels), pred


def cross_validate_models(models, df, n_splits=5, n_jobs=6, seed=cfg.SEED, proba=False):
    """Run every model on the same stratified folds.

    Returns one row of scores per model and fold, and the out-of-fold
    predictions (one column per model, complete rows only). With proba=True
    these are indoor probabilities instead of labels.
    """
    X, y = df[cfg.FEATURES], encode_target(df)
    folds = make_folds(df, n_splits, seed)
    jobs = [(name, model, fold, tr, va)
            for name, model in models.items() for fold, (tr, va) in enumerate(folds)]
    out = Parallel(n_jobs=n_jobs)(
        delayed(_run_fold)(name, model, X, y, fold, tr, va, proba)
        for name, model, fold, tr, va in jobs)
    preds = {name: [] for name in models}
    for (name, *_), (_, pred) in zip(jobs, out):
        preds[name].append(pred)
    oof = pd.DataFrame({name: pd.concat(p) for name, p in preds.items()}).sort_index()
    return pd.DataFrame([r for r, _ in out]), oof
