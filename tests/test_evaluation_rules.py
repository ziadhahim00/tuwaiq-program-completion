"""Sprint 2 rules, checked before any model is run."""

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from p02.evaluation import best_threshold, bootstrap, choose_family, evaluate
from p02.experiment import Dataset, score_window
from p02.models import FAMILIES, grid


def test_grids_are_the_approved_ones():
    assert grid("logistic_regression") == [{"C": 0.01}, {"C": 0.1}, {"C": 1.0}]
    assert grid("random_forest") == [{"min_samples_leaf": n} for n in (2, 5, 15)]
    assert grid("catboost") == [{"depth": d, "l2_leaf_reg": r} for d in (4, 6) for r in (3, 10)]
    assert FAMILIES == ["logistic_regression", "random_forest", "catboost"]


def test_threshold_matches_a_brute_force_search():
    rng = np.random.default_rng(0)
    for _ in range(50):
        y, scores = rng.integers(0, 2, 60), rng.integers(0, 15, 60) / 15
        f1 = {t: f1_score(y, scores >= t) for t in np.unique(scores)}
        best = max(f1.values())
        assert best_threshold(y, scores) == max(t for t, v in f1.items() if np.isclose(v, best))


def test_metrics_match_sklearn():
    rng = np.random.default_rng(1)
    y, scores = rng.integers(0, 2, 200), rng.random(200)
    result, flagged = evaluate(y, scores, 0.4), scores >= 0.4
    assert result["f1"] == pytest.approx(f1_score(y, flagged))
    assert result["precision"] == pytest.approx(precision_score(y, flagged))
    assert result["recall"] == pytest.approx(recall_score(y, flagged))
    assert result["accuracy"] == pytest.approx(accuracy_score(y, flagged))


def test_simpler_family_wins_inside_the_margin():
    lr, rf, cb = FAMILIES
    assert choose_family({lr: 0.495, rf: 0.50, cb: 0.504}) == lr
    assert choose_family({lr: 0.48, rf: 0.495, cb: 0.504}) == rf
    assert choose_family({lr: 0.40, rf: 0.45, cb: 0.50}) == cb


def test_bootstrap_resamples_whole_cohorts():
    # One value per cohort: resampling rows would give a much narrower interval than resampling cohorts.
    rng = np.random.default_rng(2)
    cohorts = np.repeat(np.arange(20), 50)
    y = np.tile([0, 1], 500)
    scores = np.where(np.isin(cohorts, np.arange(10)), y, 1 - y).astype(float)
    intervals, differences = bootstrap(y, cohorts, {"a": (scores, 0.5), "b": (scores, 0.5)}, [("a", "b")])
    low, high = intervals["a"]["accuracy"]
    assert low < 0.35 and high > 0.65
    assert differences["a - b"]["ap"] == {"difference": 0.0, "interval": [0.0, 0.0]}


@pytest.mark.parametrize("family", FAMILIES)
def test_records_outside_training_cannot_change_a_model(source, family):
    data = Dataset()
    train, evaluate_records = data.records("validation_1", "train"), data.records("validation_1", "evaluate")
    first = data.fit(family, grid(family)[0], "F1_strict", train).score(data.features.loc[evaluate_records])
    untouched = data.features.loc[evaluate_records].copy()
    outside = data.features.index.difference(train)
    data.y[outside] = 1 - data.y[outside]
    data.features.loc[outside, "program_days"] = 1e6
    data.features.loc[outside, "program_main_category"] = "never seen"
    again = data.fit(family, grid(family)[0], "F1_strict", train).score(untouched)
    assert np.array_equal(first, again)


def test_final_step_rehearsal_on_a_validation_window(source):
    """Exercise the final-step code without touching the final period."""
    data = Dataset()
    selection = {s: {"family": "logistic_regression", "params": {"C": 0.1}, "threshold": 0.2}
                 for s in ("F1_strict", "F2_profile", "F3_profile_degree")}
    records, models, systems, _ = score_window(data, selection, "validation_1")
    assert len(records) == 1596 and set(systems) == {*selection, "dummy", "degree_rule"}
    assert evaluate(data.y[records], *systems["dummy"])["recall"] == 1.0
    assert evaluate(data.y[records], *systems["dummy"])["ap"] == pytest.approx(data.y[records].mean())
