"""Acceptance of a local run (python -m p02.experiment): saved results follow from saved predictions, in the approved order."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from p02 import paths
from p02.evaluation import evaluate
from p02.experiment import DEVELOPMENT, OUT, Dataset, select
from p02.models import SEED
from p02.registry import FEATURE_SETS

if not (OUT / "final_results.json").exists():
    pytest.skip("no local run in runs/ (see REPRODUCE.md)", allow_module_level=True)


@pytest.fixture(scope="module")
def data():
    return Dataset()


@pytest.fixture(scope="module")
def validation():
    return pd.read_csv(OUT / "validation_predictions.csv", float_precision="round_trip")


@pytest.fixture(scope="module")
def selection():
    return json.loads((OUT / "selection.json").read_text(encoding="utf-8"))["selected"]


@pytest.fixture(scope="module")
def results():
    return json.loads((OUT / "final_results.json").read_text(encoding="utf-8"))


def test_development_never_scored_the_final_period(data, validation):
    assert not validation["record_id"].isin(data.records("final", "evaluate")).any()
    for window in DEVELOPMENT:
        scored = set(validation.loc[validation["window"] == window, "record_id"])
        assert scored == set(data.records(window, "evaluate"))


def test_every_approved_configuration_ran_once_and_nothing_else(validation):
    main = validation[validation["seed"] == SEED]
    runs = main[["feature_set", "family", "params", "window"]].drop_duplicates()
    assert len(runs) == 3 * (3 + 3 + 4) * 3
    assert not main.duplicated(["feature_set", "family", "params", "window", "record_id"]).any()


def test_selection_follows_from_the_validation_predictions(data, validation, selection):
    again = select(data, validation.assign(fit_seconds=0.0))   # timings are saved in validation_results.csv
    for feature_set in FEATURE_SETS:
        for key in ("family", "params", "threshold_records"):
            assert again[feature_set][key] == selection[feature_set][key]
        assert again[feature_set]["threshold"] == pytest.approx(selection[feature_set]["threshold"], abs=1e-12)
        assert selection[feature_set]["threshold_records"] == 3919


def test_final_results_used_the_frozen_selection(selection, results):
    assert results["selection_sha256"] == paths.sha256((OUT / "selection.json").read_bytes())
    assert all(results["results"][s]["threshold"] == selection[s]["threshold"] for s in FEATURE_SETS)


def test_final_metrics_follow_from_the_saved_predictions(data, results):
    saved = pd.read_csv(OUT / "final_predictions.csv", float_precision="round_trip")
    assert saved["record_id"].tolist() == data.records("final", "evaluate").tolist()
    assert (saved["y"].to_numpy() == data.y[saved["record_id"]].to_numpy()).all()
    for name, reported in results["results"].items():
        for metric, value in evaluate(saved["y"], saved[name], reported["threshold"]).items():
            assert value == pytest.approx(reported[metric]), (name, metric)


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_saved_model_reproduces_its_predictions_and_a_refit_matches_it(data, selection, feature_set):
    model = joblib.load(OUT / "models" / f"{feature_set}.joblib")
    saved = pd.read_csv(OUT / "final_predictions.csv", float_precision="round_trip")
    assert np.allclose(model.score(data.features.loc[saved["record_id"]]), saved[feature_set], rtol=0, atol=1e-12)
    chosen = selection[feature_set]
    with threadpool_limits(1):   # as in the original run: BLAS threads change the last digits
        refit = data.fit(chosen["family"], chosen["params"], feature_set, data.records("final", "train"))
    assert np.allclose(refit.estimator.coef_, model.estimator.coef_, rtol=0, atol=1e-12)
