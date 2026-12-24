"""Expanding temporal splits (decisions D2 and D3)."""

import pandas as pd

from .data import END, RECORD, START

# name -> (first start date evaluated, first start date after the window)
WINDOWS = {
    "validation_1": ("2023-01-01", "2023-04-01"),
    "validation_2": ("2023-04-01", "2023-07-01"),
    "validation_3": ("2023-07-01", "2023-10-01"),
    "final": ("2023-10-01", None),
}
TRAIN, EMBARGO, EVALUATE, UNUSED = "train", "embargo", "evaluate", "unused_future"


def assign_roles(df, window):
    """Role of every record in one split.

    train      the program ended before the window opens, so its Y is treated as known
    embargo    started before the window but had not ended: Y unknown, left out of this split
    evaluate   starts inside the window
    unused     starts after the window
    """
    opens, closes = WINDOWS[window]
    opens = pd.Timestamp(opens)
    closes = pd.Timestamp(closes) if closes else pd.Timestamp.max

    roles = pd.Series(UNUSED, index=pd.Index(df[RECORD], name=RECORD), name=window)
    start, end = df[START].values, df[END].values
    roles[(start >= opens) & (start < closes)] = EVALUATE
    roles[(start < opens) & (end >= opens)] = EMBARGO
    roles[(start < opens) & (end < opens)] = TRAIN
    return roles


def build_splits(df):
    """One row per record, one role column per split."""
    df = df.sort_values(RECORD)
    return pd.concat([assign_roles(df, window) for window in WINDOWS], axis=1)
