"""Acceptance: approved windows, no overlap, and only known outcomes in training."""

import pandas as pd
import pytest

from p02.data import END, RECORD, START
from p02.splits import WINDOWS

# (train, embargo, evaluate, Y=1 in train, Y=1 in evaluate) from the approved Sprint 0 report
APPROVED = {
    "validation_1": (1296, 119, 1596, 206, 286),
    "validation_2": (2872, 139, 1341, 472, 266),
    "validation_3": (4184, 168, 1128, 709, 110),
    "final": (5334, 146, 1020, 823, 157),
}


@pytest.mark.parametrize("window", WINDOWS)
def test_split_is_temporal_and_disjoint(source, splits, window):
    df = source.set_index(RECORD)
    groups = {role: set(splits.index[splits[window] == role]) for role in splits[window].unique()}
    assert sum(len(g) for g in groups.values()) == len(df) == len(set().union(*groups.values()))
    train, evaluate = df.loc[sorted(groups["train"])], df.loc[sorted(groups["evaluate"])]
    opens = pd.Timestamp(WINDOWS[window][0])
    assert train[END].max() < opens <= evaluate[START].min()


@pytest.mark.parametrize("window", WINDOWS)
def test_split_sizes_match_the_approved_report(source, splits, window):
    y = source.set_index(RECORD)["Y"]
    roles = splits[window]
    sizes = tuple(int((roles == r).sum()) for r in ("train", "embargo", "evaluate"))
    assert sizes + (int(y[roles == "train"].sum()), int(y[roles == "evaluate"].sum())) == APPROVED[window]


def test_evaluation_windows_do_not_overlap(splits):
    assert ((splits == "evaluate").sum(axis=1) <= 1).all()


def test_final_records_never_appear_in_development(splits):
    final = splits["final"] == "evaluate"
    assert (splits.loc[final, ["validation_1", "validation_2", "validation_3"]] == "unused_future").all().all()


def test_cohorts_are_never_divided(source, splits):
    roles = splits.assign(cohort=source.groupby(["Program ID", START]).ngroup().values)
    for window in WINDOWS:
        assert roles.groupby("cohort")[window].nunique().max() == 1
