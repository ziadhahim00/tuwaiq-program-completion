"""Acceptance: features never depend on future enrollments, unfinished outcomes, or the current cohort."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from p02.data import END, PROGRAM, RECORD, START, STUDENT, TARGET
from p02.features import build_features
from p02.registry import PAST_OUTCOME_FEATURES


def rewrite_the_future(df, day, seed=0):
    """Change everything that is unknown at the end of the day before `day`.

    Records starting on or after `day`: moved to another student's history, new program, dates and Y.
    Records already running on `day`: Y flipped. 300 extra future enrollments are added.
    """
    rng = np.random.default_rng(seed)
    changed = df.copy()
    unknown = changed[END] >= day
    changed.loc[unknown, TARGET] = 1 - changed.loc[unknown, TARGET]

    later = changed[START] > day
    changed.loc[later, STUDENT] = rng.choice(df[STUDENT], later.sum())
    changed.loc[later, PROGRAM] = rng.choice(df[PROGRAM], later.sum())
    shift = pd.to_timedelta(rng.integers(0, 90, later.sum()), unit="D")
    changed.loc[later, START] = changed.loc[later, START] + shift
    changed.loc[later, END] = changed.loc[later, END] + shift

    extra = df.sample(300, random_state=seed).copy()
    extra[RECORD] = range(len(df) + 1, len(df) + 301)
    extra[START] = day + pd.to_timedelta(rng.integers(1, 200, 300), unit="D")
    extra[END] = extra[START] + pd.Timedelta(days=5)
    return pd.concat([changed, extra], ignore_index=True)


def future_changes_features(df, builder, day):
    known = df.loc[df[START] <= day, RECORD]
    before = builder(df).loc[known]
    after = builder(rewrite_the_future(df, day)).loc[known]
    return not before.equals(after)


def test_future_records_never_change_earlier_features(source):
    days = sorted(source[START].unique())
    assert len(days) == 77
    leaking = [day for day in days if future_changes_features(source, build_features, pd.Timestamp(day))]
    assert leaking == []


def original_student_history(df):
    """The original project's `Student Programs Count` and `Days To Next Start`."""
    ordered = df.sort_values([STUDENT, START, END])
    following = ordered.groupby(STUDENT)[START].shift(-1)
    return pd.DataFrame({
        "count": ordered.groupby(STUDENT)[STUDENT].transform("size").values,
        "next": (following - ordered[START]).dt.days.values,
    }, index=ordered[RECORD].values).sort_index()


def test_the_check_catches_the_original_leak(source):
    """Negative control: the same check must fail on the original project's logic."""
    assert future_changes_features(source, original_student_history, pd.Timestamp("2023-06-11"))


def test_outcomes_of_unfinished_programs_are_not_used(source, features):
    """Recompute the outcome history one record at a time, by definition."""
    by_student = {s: g for s, g in source.groupby(STUDENT) if len(g) > 1}
    running = 0
    repeated = source[source[STUDENT].isin(by_student)]
    for record, student, start in zip(repeated[RECORD], repeated[STUDENT], repeated[START]):
        mine = by_student[student]
        started = mine[mine[START] < start]
        finished = started[started[END] < start]
        running += len(started) - len(finished)
        built = features.loc[record]
        assert built["prior_started_count"] == len(started)
        assert built["prior_finished_count"] == len(finished)
        assert built["prior_ongoing_count"] == len(started) - len(finished)
        assert built["prior_noncompletion_count"] == finished[TARGET].sum()
        if len(finished):
            assert built["prior_noncompletion_rate"] == pytest.approx(finished[TARGET].mean(), abs=1e-6)
            assert built["days_since_last_end"] == (start - finished[END].max()).days
        else:
            assert np.isnan(built["prior_noncompletion_rate"]) and np.isnan(built["days_since_last_end"])
    assert running > 0   # the case being tested does occur


def test_current_cohort_outcomes_are_not_used(source, features):
    """Flip Y for a whole cohort: no feature of that cohort may change."""
    for _, cohort in source.groupby([PROGRAM, START]):
        changed = source.copy()
        changed.loc[cohort.index, TARGET] = 1 - changed.loc[cohort.index, TARGET]
        assert_frame_equal(build_features(changed).loc[cohort[RECORD]], features.loc[cohort[RECORD]])


def test_only_the_declared_features_depend_on_y(source, features):
    changed = build_features(source.assign(**{TARGET: 1 - source[TARGET]}))
    differing = {c for c in features if not features[c].equals(changed[c])}
    assert differing == PAST_OUTCOME_FEATURES


def test_changing_a_past_finished_outcome_is_visible(source, features):
    """The past-outcome features do work: they react to an earlier, finished program."""
    has_past = features.index[features["prior_finished_count"] > 0]
    changed = build_features(source.assign(**{TARGET: 1 - source[TARGET]}))
    assert (features.loc[has_past, "prior_noncompletion_count"]
            + changed.loc[has_past, "prior_noncompletion_count"]).equals(features.loc[has_past, "prior_finished_count"])
