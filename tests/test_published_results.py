"""The aggregated files in results/ agree with each other. Needs no enrollment data."""

import json

import pandas as pd
import pytest

from p02 import paths
from p02.interpretation import FROZEN_SELECTION
from p02.registry import FEATURE_SETS

EVALUATION, INTERPRETATION = paths.RESULTS / "evaluation", paths.RESULTS / "interpretation"
FINAL = json.loads((EVALUATION / "final_results.json").read_text(encoding="utf-8"))
SELECTED = json.loads((EVALUATION / "selection.json").read_text(encoding="utf-8"))


def test_the_selection_is_the_approved_one_and_came_before_the_final_scores():
    digest = paths.sha256((EVALUATION / "selection.json").read_bytes())
    assert digest == FROZEN_SELECTION == FINAL["selection_sha256"]
    assert SELECTED["protocol_sha256"] == paths.sha256(paths.PROTOCOL.read_bytes())


@pytest.mark.parametrize("system", [*FEATURE_SETS, "degree_rule", "dummy"])
def test_metrics_follow_from_the_confusion_matrix(system):
    r = FINAL["results"][system]
    assert r["tp"] + r["fn"] == 157 and r["tp"] + r["fp"] + r["fn"] + r["tn"] == 1020
    assert r["precision"] == pytest.approx(r["tp"] / (r["tp"] + r["fp"]))
    assert r["recall"] == pytest.approx(r["tp"] / 157)
    assert r["f1"] == pytest.approx(2 * r["tp"] / (2 * r["tp"] + r["fp"] + r["fn"]))
    if system in FEATURE_SETS:
        assert r["threshold"] == SELECTED["selected"][system]["threshold"]


def test_selected_scores_are_the_validation_means():
    table = pd.read_csv(EVALUATION / "validation_results.csv")
    table = table[(table["seed"] == 42)].groupby(["feature_set", "family", "params"])["ap"].mean()
    for name, chosen in SELECTED["selected"].items():
        params = ", ".join(f"{k}={v}" for k, v in chosen["params"].items())
        assert table[name, chosen["family"], params] == pytest.approx(chosen["mean_validation_ap"])


def test_no_small_groups_or_identifiers():
    slices = pd.read_csv(INTERPRETATION / "validation_slices.csv")
    assert (slices["records"] >= 30).all() and (slices["y1"] >= 5).all()
    assert (pd.read_csv(INTERPRETATION / "coefficients.csv")["training_records"] >= 30).all()
    for path in paths.RESULTS.rglob("*.csv"):
        assert not {"record_id", "Student ID", "Program ID", "cohort_id"} & set(pd.read_csv(path, nrows=0).columns)
