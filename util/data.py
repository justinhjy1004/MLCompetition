"""Loading and basic cleaning of the competition data."""

import pandas as pd

from . import config as cfg


def _load(path):
    # NR_Presence mixes '0' and 'X', so it must stay a string.
    return pd.read_csv(path, dtype={"NR_Presence": "string"}).set_index(cfg.ID)


def load_train():
    """Training set indexed by ID, with the target column."""
    return _load(cfg.TRAIN_CSV)


def load_test():
    """Unlabelled test set indexed by ID."""
    return _load(cfg.TEST_CSV)


def missing_summary(df, by=None):
    """Missing count and percentage per feature, optionally with the rate per class."""
    cols = [c for c in cfg.FEATURES if c in df]
    isna = df[cols].isna()
    out = pd.DataFrame({"missing": isna.sum(), "percent": 100 * isna.mean()})
    if by is not None:
        rates = 100 * isna.groupby(df[by]).mean().T
        out = out.join(rates.add_prefix("percent_"))
    return out.sort_values("missing", ascending=False)


def drop_empty_rows(df):
    """Drop rows where every radio measurement is missing."""
    return df.dropna(subset=cfg.RADIO, how="all")
