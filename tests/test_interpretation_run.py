"""Acceptance of a local run (python -m p02.interpretation): the analysis describes the frozen models and changes nothing."""

import json
import re

import joblib
import numpy as np
import pandas as pd
import pytest

from p02 import paths
from p02.experiment import DEVELOPMENT, OUT as EVALUATION, Dataset
from p02.interpretation import GROUPS, MIN_CLASS, MIN_RECORDS, OUT, refit_validation_models
from p02.registry import FEATURE_SETS, feature_names

if not (OUT / "analysis.json").exists():
    pytest.skip("no local run in runs/ (see REPRODUCE.md)", allow_module_level=True)


@pytest.fixture(scope="module")
def selection():
    return json.loads((EVALUATION / "selection.json").read_text(encoding="utf-8"))["selected"]


@pytest.fixture(scope="module")
def slices():
    return pd.read_csv(OUT / "validation_slices.csv").set_index(["feature_set", "dimension", "value"])


def test_refitted_validation_models_reproduce_the_saved_scores(selection):
    models, scores, gap = refit_validation_models(Dataset(), selection)
    assert gap < 1e-9 and len(models) == len(FEATURE_SETS) * len(DEVELOPMENT) and len(scores) == 3 * 3919


def test_final_predictions_are_never_read():
    code = (paths.DEV_DIR / "src/p02/interpretation.py").read_text(encoding="utf-8")
    assert "final_predictions" not in code and "final_results" not in code
    assert 'records("final", "evaluate")' not in code


def test_coefficients_are_those_of_the_saved_models():
    table = pd.read_csv(OUT / "coefficients.csv")
    for name in FEATURE_SETS:
        model = joblib.load(EVALUATION / "models" / f"{name}.joblib")
        np.testing.assert_allclose(table.loc[table["feature_set"] == name, "coefficient"], model.estimator.coef_[0])


def test_every_feature_belongs_to_one_group():
    grouped = [f for features in GROUPS.values() for f in features]
    assert sorted(grouped) == sorted(feature_names("F3_profile_degree"))


def test_error_counts_match_the_frozen_validation_result(selection, slices):
    for name in FEATURE_SETS:
        row, frozen = slices.loc[(name, "All", "All validation")], selection[name]["pooled_validation"]
        assert [row[k] for k in ("tp", "fp", "fn", "tn")] == [frozen[k] for k in ("tp", "fp", "fn", "tn")]
        parts = slices.loc[name].loc["Completed degree"]
        assert parts[["tp", "fp", "fn", "tn"]].sum().tolist() == [row[k] for k in ("tp", "fp", "fn", "tn")]


def test_small_groups_are_not_written(slices):
    assert (slices["records"] >= MIN_RECORDS).all()
    assert (slices[["y1"]].assign(y0=slices["records"] - slices["y1"]).min(axis=1) >= MIN_CLASS).all()


def test_calibration_covers_all_decision_records():
    bins = pd.read_csv(OUT / "calibration_bins.csv")
    summary = pd.read_csv(OUT / "calibration_summary.csv").query("window == 'all'").set_index("feature_set")
    for name, part in bins.groupby("feature_set"):
        assert part["records"].sum() == 3919
        for column, total in (("mean_score", "mean_score"), ("observed_rate", "observed_rate")):
            assert np.average(part[column], weights=part["records"]) == pytest.approx(summary.loc[name, total])


def test_zero_late_share_is_the_approved_validation_result(selection):
    first = pd.read_csv(OUT / "degree_timing_scenarios.csv").iloc[0]
    assert first["mean_validation_ap"] == pytest.approx(selection["F3_profile_degree"]["mean_validation_ap"])
    assert first["f1"] == pytest.approx(selection["F3_profile_degree"]["pooled_validation"]["f1"])


def test_outputs_have_no_identifiers():
    for path in OUT.glob("*.csv"):
        columns = pd.read_csv(path, nrows=0).columns
        assert not [c for c in columns if re.search(r"record_id|student|cohort|program_id", c)], path.name
