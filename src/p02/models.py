"""The approved models. Grids and fixed parameters are read from the frozen protocol, never typed here."""

import itertools
import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from . import paths
from .preprocessing import make_preprocessor, select_inputs
from .registry import feature_names

PROTOCOL = json.loads(paths.PROTOCOL.read_text(encoding="utf-8"))
FAMILIES = PROTOCOL["selection"]["simplicity_order"]
SEED = PROTOCOL["seeds"]["main"]
NOT_COMPLETED = "لا"


def grid(family):
    """All parameter combinations of a family, in protocol order."""
    options = PROTOCOL["models"][family]["grid"]
    return [dict(zip(options, values)) for values in itertools.product(*options.values())]


def make_estimator(family, params, seed=SEED):
    params = {**PROTOCOL["models"][family]["fixed"], **params}
    if family == "logistic_regression":
        return LogisticRegression(random_state=seed, **params)
    if family == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=1, **params)
    if family == "catboost":
        # One thread keeps the result independent of the machine's core count.
        return CatBoostClassifier(random_seed=seed, thread_count=1, verbose=0, allow_writing_files=False, **params)
    raise ValueError(f"unknown family: {family}")


@dataclass
class FittedModel:
    """Preprocessing and estimator together, so a saved model scores the raw feature table."""

    family: str
    feature_set: str
    params: dict
    preprocessor: object
    estimator: object
    fit_seconds: float

    def score(self, features):
        X = select_inputs(features, self.feature_set)
        if self.preprocessor is not None:
            X = self.preprocessor.transform(X)
        return self.estimator.predict_proba(X)[:, 1]


def fit(family, params, feature_set, features, y, start_dates, seed=SEED):
    """Fit on exactly the records given; the caller passes training records only."""
    began = time.perf_counter()
    estimator = make_estimator(family, params, seed)
    if family == "catboost":
        order = pd.DataFrame({"start": start_dates.values, "record": features.index}).sort_values(
            ["start", "record"]).index.to_numpy()
        X = select_inputs(features, feature_set).iloc[order]
        estimator.fit(X, y.iloc[order], cat_features=feature_names(feature_set, "categorical"))
        preprocessor = None
    else:
        preprocessor = make_preprocessor(feature_set, scale=family == "logistic_regression")
        estimator.fit(preprocessor.fit_transform(select_inputs(features, feature_set)), y)
    return FittedModel(family, feature_set, params, preprocessor, estimator, time.perf_counter() - began)


def dummy_scores(y_train, n):
    return np.full(n, y_train.mean())


def degree_rule_scores(features):
    return (features["completed_degree"] == NOT_COMPLETED).astype(float).to_numpy()
