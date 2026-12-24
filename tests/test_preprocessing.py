"""Acceptance: encoding, imputation and scaling learn from the training records only."""

import numpy as np
import pytest
from pandas.testing import assert_frame_equal

from p02.preprocessing import fit_on_training
from p02.registry import FEATURE_SETS, feature_names
from p02.splits import WINDOWS


@pytest.mark.parametrize("scale", [True, False])
@pytest.mark.parametrize("feature_set", FEATURE_SETS)
@pytest.mark.parametrize("window", WINDOWS)
def test_non_training_records_do_not_affect_the_fit(features, splits, window, feature_set, scale):
    roles = splits[window]
    changed = features.copy()
    outside = roles[roles != "train"].index
    for column in feature_names(feature_set):
        changed.loc[outside, column] = "never seen" if column in feature_names(feature_set, "categorical") else 1e6

    original, train, evaluate = fit_on_training(features, roles, feature_set, scale)
    refitted, train_again, unseen = fit_on_training(changed, roles, feature_set, scale)
    assert_frame_equal(train, train_again)
    assert list(original.get_feature_names_out()) == list(refitted.get_feature_names_out())

    assert len(evaluate) == (roles == "evaluate").sum()
    assert list(train.columns) == list(evaluate.columns) == list(unseen.columns)
    assert np.isfinite(train.values).all() and np.isfinite(evaluate.values).all()
    if scale:
        assert abs(train["program_days"].mean()) < 1e-9
