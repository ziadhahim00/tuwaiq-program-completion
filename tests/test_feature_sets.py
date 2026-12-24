"""Acceptance: Y, identifiers, audit columns and unapproved features stay out of the model inputs."""

import re

from p02.registry import (AUDIT_COLUMNS, F1, F2, F3, FEATURES, FEATURE_SETS, PAST_OUTCOME_FEATURES, feature_names)

PROFILE = {"age", "education_level", "education_specialty", "college", "degree_score_ratio", "degree_score_system",
           "employment_status", "job_type", "still_working"}


def test_sets_are_nested_and_differ_as_approved():
    f1, f2, f3 = (set(feature_names(s)) for s in FEATURE_SETS)
    assert f2 - f1 == PROFILE and f1 < f2
    assert f3 - f2 == {"completed_degree"} and f2 < f3
    assert (len(f1), len(f2), len(f3)) == (17, 26, 27)


def test_sources_of_every_feature_are_allowed():
    for feature in FEATURES:
        source = feature["source"]
        if re.search(r"\bY\b", source):
            assert feature["name"] in PAST_OUTCOME_FEATURES
        if "Student ID" in source or "Program ID" in source:
            assert feature["name"].startswith(("prior_", "days_since_last_"))
        assert not any(column in source for column in AUDIT_COLUMNS.values())
        assert not any(word in source for word in ("Y Conflict", "Repeat", "Original", "Score Issue"))


def test_built_columns_match_the_registry(features):
    assert list(features.columns) == feature_names(F3)
    assert features.index.tolist() == list(range(1, 6501))


def test_no_identifier_value_reaches_the_inputs(source, features):
    identifiers = set(source["Student ID"]) | set(source["Program ID"])
    for column in feature_names(F3, "categorical"):
        assert not identifiers & set(features[column].dropna())


def test_past_outcomes_are_in_every_set():
    assert all(PAST_OUTCOME_FEATURES <= set(feature_names(s)) for s in (F1, F2, F3))
