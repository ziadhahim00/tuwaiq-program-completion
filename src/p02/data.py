"""Load the cleaned enrollment table."""

import warnings

import pandas as pd

from . import paths

RECORD = "record_id"
STUDENT, PROGRAM = "Student ID", "Program ID"
START, END, TARGET = "Program Start Date", "Program End Date", "Y"


def load_source():
    """Return the 6,500 enrollments. `record_id` is the 1-based row number in train_clean_v2.csv."""
    if not paths.SOURCE.exists():
        raise FileNotFoundError(f"{paths.SOURCE} not found. The data is not distributed here: see DATA.md.")
    if paths.sha256(paths.SOURCE.read_bytes()) != paths.SOURCE_SHA256:
        warnings.warn("train_clean_v2.csv is not the file used in the study; results can differ (see REPRODUCE.md)")
    df = pd.read_csv(paths.SOURCE, encoding="utf-8-sig", parse_dates=[START, END])
    df.insert(0, RECORD, range(1, len(df) + 1))
    return df
