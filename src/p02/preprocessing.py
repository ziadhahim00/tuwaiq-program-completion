"""Encoding, imputation and scaling. Fit on the training records of one split only.

There is no target encoding. CatBoost receives raw categories, so it needs no fitted step here.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .registry import feature_names

MISSING = "__missing__"
MIN_CATEGORY_ROWS = 20


def select_inputs(features, feature_set):
    """Columns of one feature set, with missing categories as their own value."""
    X = features[feature_names(feature_set)].copy()
    for column in feature_names(feature_set, "categorical"):
        X[column] = X[column].where(X[column].notna(), MISSING).astype(object)
    return X


def make_preprocessor(feature_set, scale):
    """Unfitted transformer. `scale=True` for Logistic Regression, False for Random Forest."""
    numeric = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        numeric.append(("scale", StandardScaler()))
    encoder = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_CATEGORY_ROWS,
                            sparse_output=False)
    return ColumnTransformer([
        ("numeric", Pipeline(numeric), feature_names(feature_set, "numeric")),
        ("categorical", encoder, feature_names(feature_set, "categorical")),
    ], verbose_feature_names_out=False).set_output(transform="pandas")


def fit_on_training(features, roles, feature_set, scale):
    """Fit on the records whose role is `train`; return the transformer and the transformed train/evaluate sets."""
    X = select_inputs(features, feature_set)
    roles = roles.reindex(X.index)
    preprocessor = make_preprocessor(feature_set, scale)
    train = preprocessor.fit_transform(X[roles == "train"])
    evaluate = preprocessor.transform(X[roles == "evaluate"])
    return preprocessor, pd.DataFrame(train), pd.DataFrame(evaluate)
