"""Single-feature comparison of two groups of rows."""

import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from . import config as cfg


def separation(df, features, group=cfg.TARGET, levels=tuple(cfg.CLASSES)):
    """How differently each feature is distributed in two groups (default: indoor, outdoor).

    ks:  largest gap between the two cumulative distributions (0 = identical, 1 = no overlap).
    at:  the feature value where that gap occurs.
    auc: chance that a random row from each group is ordered correctly by this
         feature alone (0.5 = coin flip, 1 = always).
    higher_when: the group that tends to have higher values.
    """
    first, second = levels
    rows = {}
    for col in features:
        d = df.loc[df[group].isin(levels), [col, group]].dropna()
        is_first = d[group] == first
        ks = ks_2samp(d.loc[is_first, col], d.loc[~is_first, col])
        auc = roc_auc_score(is_first, d[col])
        rows[col] = {"ks": ks.statistic, "at": ks.statistic_location,
                     "auc": max(auc, 1 - auc),  # below 0.5 only means that `first` is lower
                     "higher_when": first if auc > 0.5 else second}
    return pd.DataFrame.from_dict(rows, orient="index").sort_values("ks", ascending=False)
