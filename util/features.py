"""Preprocessing shared by all models. Uses only the original 12 features."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as cfg


def make_preprocessor(scale=False, features=None):
    """Impute, one-hot encode and optionally scale. Fit it on training rows only."""
    features = cfg.FEATURES if features is None else features
    numeric = [c for c in cfg.NUMERIC if c in features]
    categorical = [c for c in cfg.CATEGORICAL if c in features]
    num_steps = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else [])
    transformer = ColumnTransformer([
        ("num", make_pipeline(*num_steps), numeric),
        ("cat", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), categorical),
    ], verbose_feature_names_out=False)
    return transformer.set_output(transform="pandas")
