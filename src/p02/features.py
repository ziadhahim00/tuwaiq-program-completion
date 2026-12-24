"""Row-level features as they were knowable at the end of the day before the program started.

For an enrollment that starts on day S, the prediction moment is S - 1 (decision D1):
  * another enrollment of the same student counts only if it started before S;
  * its outcome counts only if its program ended before S (decision D3).
Enrollments that start on the same day S are not history. Nothing here is fitted, and no
statistic is taken across students, programs or cohorts.
"""

import numpy as np
import pandas as pd

from .data import END, PROGRAM, RECORD, START, STUDENT, TARGET
from .registry import AUDIT_COLUMNS, F3, FEATURES, feature_names

COPIED_COLUMNS = {
    "program_main_category": "Program Main Category Code",
    "program_sub_category": "Program Sub Category Code",
    "program_technology_type": "Technology Type",
    "program_skill_level": "Program Skill Level",
    "program_presentation_method": "Program Presentation Method",
    "program_days": "Program Days",
    "age": "Age",
    "education_level": "Level of Education",
    "education_specialty": "Education Speaciality",
    "college": "College",
    "employment_status": "Employment Status",
    "job_type": "Job Type",
    "still_working": "Still Working",
    "completed_degree": "Completed Degree",
}


def student_history(df):
    """Features from the student's earlier programs, indexed by record_id."""
    category = "Program Main Category Code"
    current = df[[RECORD, STUDENT, PROGRAM, category, START]]
    other = df[[STUDENT, PROGRAM, category, START, END, TARGET]]
    pairs = current.merge(other, on=STUDENT, suffixes=("", "_prior"))
    pairs = pairs[pairs[f"{START}_prior"] < pairs[START]]

    finished = pairs[END] < pairs[START]
    pairs = pd.DataFrame({
        RECORD: pairs[RECORD],
        "started": 1,
        "ongoing": (~finished).astype(int),
        "same_category": (pairs[category] == pairs[f"{category}_prior"]).astype(int),
        "same_program": (pairs[PROGRAM] == pairs[f"{PROGRAM}_prior"]).astype(int),
        "since_start": (pairs[START] - pairs[f"{START}_prior"]).dt.days,
        "finished": finished.astype(int),
        "since_end": (pairs[START] - pairs[END]).dt.days.where(finished),
        "noncompletion": pairs[TARGET].where(finished, 0),   # unfinished outcomes are never read
    })
    grouped = pairs.groupby(RECORD)
    counts = grouped[["started", "ongoing", "same_category", "same_program", "finished", "noncompletion"]].sum()
    counts = counts.reindex(df[RECORD], fill_value=0).astype(int)
    recency = grouped[["since_start", "since_end"]].min().reindex(df[RECORD]).astype(float)

    return pd.DataFrame({
        "prior_started_count": counts["started"],
        "prior_ongoing_count": counts["ongoing"],
        "prior_same_category_count": counts["same_category"],
        "prior_same_program_count": counts["same_program"],
        "days_since_last_start": recency["since_start"],
        "prior_finished_count": counts["finished"],
        "days_since_last_end": recency["since_end"],
        "prior_noncompletion_count": counts["noncompletion"],
        "prior_noncompletion_rate": counts["noncompletion"] / counts["finished"].where(counts["finished"] > 0),
    })


def build_features(df):
    """Return every registered feature, indexed and sorted by record_id. Select a set with `feature_names`."""
    df = df.sort_values(RECORD)
    features = df.set_index(RECORD)[list(COPIED_COLUMNS.values())]
    features.columns = list(COPIED_COLUMNS)

    month = df.set_index(RECORD)[START].dt.month
    features["start_month_sin"] = np.sin(2 * np.pi * month / 12).round(6)
    features["start_month_cos"] = np.cos(2 * np.pi * month / 12).round(6)

    score = df.set_index(RECORD)[["University Degree Score", "University Degree Score System"]]
    features["degree_score_ratio"] = (score.iloc[:, 0] / score.iloc[:, 1]).round(6)
    features["degree_score_system"] = score.iloc[:, 1].map({4.0: "4", 5.0: "5", 100.0: "100"})

    features = features.join(student_history(df).round(6))
    for feature in FEATURES:
        name = feature["name"]
        if feature["kind"] == "categorical":
            features[name] = features[name].astype(object).where(features[name].notna(), None)
        else:
            features[name] = features[name].astype(float)
    return features[feature_names(F3)]


def build_audit_table(df):
    """Slice columns and sensitivity flags. Never model inputs."""
    df = df.sort_values(RECORD)
    audit = df.set_index(RECORD)[list(AUDIT_COLUMNS.values())]
    audit.columns = list(AUDIT_COLUMNS)
    audit["returning_student"] = (student_history(df)["prior_started_count"] > 0).astype(int)
    audit["cohort_id"] = df.groupby([PROGRAM, START]).ngroup().values + 1

    # Decision D10: records identical in every original column except Y.
    original = [c for c in df.columns[1:24] if c != TARGET]
    audit["identical_except_y"] = df.duplicated(original, keep=False).astype(int).values
    audit["y_conflict_same_program"] = df["Y Conflict"].values
    return audit
