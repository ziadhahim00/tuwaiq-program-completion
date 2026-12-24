"""Turn the competition's train.csv into the cleaned table:  python -m p02.prepare   (run with PYTHONPATH=src)

These are the cleaning steps of the original project, unchanged. The value-by-value dictionary for field-of-study
names is not published, because the raw free text can contain personal remarks. Without it that one column keeps
its raw spellings: F1 Strict and both baselines do not use it, F2 and F3 do.
"""

import sys

import numpy as np
import pandas as pd

from . import paths

CITY_SPELLINGS = {"العاصمة المقدسة": "مكة المكرمة", "ابها": "أبها", "جيزان": "جازان", "محايل": "محايل عسير"}


def clean(raw, mapping=None):
    df = raw.drop_duplicates().reset_index(drop=True)
    df["Home City"] = df["Home City"].replace(CITY_SPELLINGS)

    specialty = df["Education Speaciality"].map(lambda v: " ".join(v.split()).casefold(), na_action="ignore")
    first, final = ({}, {}) if mapping is None else (
        dict(zip(mapping["original_value"], mapping[column])) for column in ("after_stage1", "cleaned_value"))
    df["Education Speaciality"] = specialty.map(lambda v: final.get(v, v), na_action="ignore")

    score, scale = df["University Degree Score"], df["University Degree Score System"]
    issue = pd.Series(np.nan, index=df.index, dtype=object)
    issue[score > scale] = "score_gt_scale"
    issue[score == 0] = "score_zero"
    issue[(scale == 100) & (score > 0) & (score <= 5)] = "score_scale_mismatch"

    df["Education Speciality Original"] = specialty.map(lambda v: first.get(v, v), na_action="ignore")
    df["University Degree Score Original"] = score
    df["University Degree Score"] = score.where(issue.isna())
    df["University Degree Score Normalized"] = (df["University Degree Score"] / scale).round(4)
    df["Score Issue"] = issue

    outcomes = df.groupby(["Student ID", "Program ID"])["Y"]
    df["Student Program Repeat"] = (outcomes.transform("size") > 1).astype(int)
    df["Y Conflict"] = (outcomes.transform("nunique") > 1).astype(int)
    return df


def main():
    if not paths.RAW.exists():
        sys.exit(f"{paths.RAW} not found. See DATA.md for the source of the data.")
    if paths.sha256(paths.RAW.read_bytes()) != paths.RAW_SHA256:
        print("Note: this train.csv is not the file used in the study, so the numbers can differ.")
    mapping = None
    if paths.SPECIALTY_MAPPING.exists():
        mapping = pd.read_csv(paths.SPECIALTY_MAPPING, encoding="utf-8-sig")
    cleaned = clean(pd.read_csv(paths.RAW), mapping)
    cleaned = cleaned.astype({"Age": "Int64", "University Degree Score System": "Int64"})   # written without ".0"
    cleaned.to_csv(paths.SOURCE, index=False, encoding="utf-8-sig", lineterminator="\r\n")
    print(f"written: {paths.SOURCE}" + ("" if mapping is not None else "  (field-of-study names not standardised)"))


if __name__ == "__main__":
    main()
