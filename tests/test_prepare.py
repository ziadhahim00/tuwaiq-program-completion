"""The cleaning steps, on made-up rows (no real data)."""

import pandas as pd

from p02.prepare import clean

ROW = {"Student ID": "s1", "Program ID": "p1", "Home City": "ابها", "Education Speaciality": "  Computer   Science ",
       "University Degree Score": 4.0, "University Degree Score System": 5, "Y": 0}


def table(*changes):
    return pd.DataFrame([{**ROW, **change} for change in changes])


def test_only_exact_duplicates_are_removed():
    cleaned = clean(table({}, {}, {"Y": 1}))
    assert len(cleaned) == 2 and cleaned["Y Conflict"].tolist() == [1, 1]


def test_unreliable_scores_become_missing_and_keep_the_original():
    cleaned = clean(table({}, {"University Degree Score": 0}, {"University Degree Score": 33},
                          {"University Degree Score": 4.5, "University Degree Score System": 100}))
    assert cleaned["University Degree Score"].isna().tolist() == [False, True, True, True]
    assert cleaned["University Degree Score Original"].tolist() == [4.0, 0, 33, 4.5]


def test_names_are_standardised_only_by_the_explicit_dictionary():
    mapping = pd.DataFrame({"original_value": ["computer science"], "after_stage1": ["CS"], "cleaned_value": ["Computing"]})
    assert clean(table({}))["Education Speaciality"].item() == "computer science"
    assert clean(table({}), mapping)["Education Speaciality"].item() == "Computing"
    assert clean(table({}))["Home City"].item() == "أبها"
