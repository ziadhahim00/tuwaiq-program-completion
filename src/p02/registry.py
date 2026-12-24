"""Single source of truth for features: sets, types, and the data dictionary text.

`sets` lists the feature sets a feature belongs to. F1 is contained in F2, and F2 in F3.
"""

F1, F2, F3 = "F1_strict", "F2_profile", "F3_profile_degree"
FEATURE_SETS = (F1, F2, F3)
_ALL, _PROFILE, _DEGREE = (F1, F2, F3), (F2, F3), (F3,)

_PROGRAM_TIME = "Before start: program description (constant within a program across the file)"
_COUNT_TIME = "Time-safe: programs that started before the current start date"
_OUTCOME_TIME = "Approximate (D3): programs that ended before the current start date"
_PROFILE_TIME = "Not confirmed: one value per student in all their enrollments"
_HISTORY_RISK = "Lower bound: the file may not hold every enrollment of the student"


def _f(name, kind, sets, source, calculation, availability, risk):
    return dict(name=name, kind=kind, sets=sets, source=source, calculation=calculation,
                availability=availability, risk=risk)


FEATURES = [
    # ---- program description and schedule
    _f("program_main_category", "categorical", _ALL, "Program Main Category Code", "As is", _PROGRAM_TIME,
       "Low. The mix of categories changes over time"),
    _f("program_sub_category", "categorical", _ALL, "Program Sub Category Code", "As is; missing is its own category",
       _PROGRAM_TIME, "Low. Missing in 14% (whole programs)"),
    _f("program_technology_type", "categorical", _ALL, "Technology Type", "As is; missing is its own category",
       _PROGRAM_TIME, "Low. Missing in 46% (whole programs)"),
    _f("program_skill_level", "categorical", _ALL, "Program Skill Level", "As is; missing is its own category",
       _PROGRAM_TIME, "Low. Missing in 25% (whole programs)"),
    _f("program_presentation_method", "categorical", _ALL, "Program Presentation Method", "As is",
       "Before start: recorded delivery method", "Low. Differs inside 11 cohorts; assumed not to change after the start"),
    _f("program_days", "numeric", _ALL, "Program Days", "As is (end − start + 1)",
       "Before start, assuming the schedule was planned (one length per cohort)",
       "Medium. If the end date is actual rather than planned, it may reflect a later extension"),
    _f("start_month_sin", "numeric", _ALL, "Program Start Date", "sin(2π × month / 12)", "Before start",
       "Low. Under two years of data, so not read as a seasonal effect"),
    _f("start_month_cos", "numeric", _ALL, "Program Start Date", "cos(2π × month / 12)", "Before start",
       "Low. As above"),
    # ---- the student's own past
    _f("prior_started_count", "numeric", _ALL, "Student ID + Program Start Date",
       "Student's enrollments that started before the current program", _COUNT_TIME, _HISTORY_RISK),
    _f("prior_ongoing_count", "numeric", _ALL, "Student ID + both dates",
       "Earlier programs started but not finished before the current start", _COUNT_TIME, _HISTORY_RISK),
    _f("prior_same_category_count", "numeric", _ALL, "Student ID + Program Main Category Code",
       "Earlier programs in the same main category", _COUNT_TIME, _HISTORY_RISK),
    _f("prior_same_program_count", "numeric", _ALL, "Student ID + Program ID",
       "Earlier starts of the same program. The ID is used for joining only", _COUNT_TIME, _HISTORY_RISK + ". Very rare"),
    _f("days_since_last_start", "numeric", _ALL, "Student ID + Program Start Date",
       "Days since the previous start. Missing without a previous program", _COUNT_TIME, _HISTORY_RISK),
    _f("prior_finished_count", "numeric", _ALL, "Student ID + both dates",
       "Programs that ended before the current start", _OUTCOME_TIME, _HISTORY_RISK),
    _f("days_since_last_end", "numeric", _ALL, "Student ID + Program End Date",
       "Days since the previous end. Missing without a finished program", _OUTCOME_TIME, _HISTORY_RISK),
    _f("prior_noncompletion_count", "numeric", _ALL, "Student ID + both dates + earlier Y",
       "Number of Y=1 among programs finished before the current start", _OUTCOME_TIME,
       "Medium. Derived from Y of earlier programs only; relies on D3"),
    _f("prior_noncompletion_rate", "numeric", _ALL, "Student ID + both dates + earlier Y",
       "prior_noncompletion_count ÷ prior_finished_count. Missing without a finished program", _OUTCOME_TIME,
       "Medium. As above"),
    # ---- profile, recorded at an unknown time
    _f("age", "numeric", _PROFILE, "Age", "As is", _PROFILE_TIME,
       "Medium. Never changed for any student over a year or more, so it is a snapshot"),
    _f("education_level", "categorical", _PROFILE, "Level of Education", "As is", _PROFILE_TIME,
       "Medium. May have been updated after the program"),
    _f("education_specialty", "categorical", _PROFILE, "Education Speaciality", "Standardised value from the original cleaning",
       _PROFILE_TIME, "Medium. 335 values; rare ones in training are grouped"),
    _f("college", "categorical", _PROFILE, "College", "As is; missing is its own category", _PROFILE_TIME,
       "High. Missingness fell from about 70% to 4% by the end of 2023, so it may act as a time marker"),
    _f("degree_score_ratio", "numeric", _PROFILE, "University Degree Score ÷ University Degree Score System",
       "Score ÷ its scale (0–1)", _PROFILE_TIME, "Medium. May have been updated after the program"),
    _f("degree_score_system", "categorical", _PROFILE, "University Degree Score System", "4, 5 or 100 as a category",
       _PROFILE_TIME, "Low"),
    _f("employment_status", "categorical", _PROFILE, "Employment Status", "As is; missing is its own category",
       _PROFILE_TIME, "High. Employment can change after the program"),
    _f("job_type", "categorical", _PROFILE, "Job Type", "As is; missing is its own category", _PROFILE_TIME,
       "High. As above; missingness also changes over time"),
    _f("still_working", "categorical", _PROFILE, "Still Working", "As is; missing is its own category", _PROFILE_TIME,
       "High. As above; missing in the same rows as Job Type"),
    # ---- degree status
    _f("completed_degree", "categorical", _DEGREE, "Completed Degree",
       "As is: whether the student completed their degree", _PROFILE_TIME,
       "Critical. Strongest feature of the original project; when it was recorded is not confirmed"),
]

# Features allowed to depend on Y, and only on Y of programs that ended before the current start.
PAST_OUTCOME_FEATURES = {"prior_noncompletion_count", "prior_noncompletion_rate"}

AUDIT_COLUMNS = {"gender": "Gender", "home_region": "Home Region", "home_city": "Home City"}

EXCLUDED = [
    ("Student ID, Program ID", "Identifiers (D5). Joining only"),
    ("Program Start Date (raw), Program End Date", "The raw date is always outside the training range; the end date repeats the length"),
    ("Gender, Home Region, Home City", "Audit and slice analysis only (D7)"),
    ("Target encoding: Program ID + Start Date, Program ID, and the other groups", "Uses outcomes of the current cohort (D5)"),
    ("Days To Next Start", "Uses a future enrollment"),
    ("Student Programs Count, Student Same Program Count, Student Distinct Categories, Overlapping Programs",
     "Include future enrollments. Replaced by the prior_* features"),
    ("Student Program Order, Days Since Previous Start/End",
     "Rebuilt: the old version treated same-day enrollments as earlier and counted end dates that had not happened yet"),
    ("Cohort Size, Cohort Share *, Start Date Size, Programs Starting Same Day",
     "The final cohort list is not shown to be available before the start (D6)"),
    ("Program Size, Program Cohorts, Program Mean/Std Age, Program Share *, Program Mean Score, and differences from them",
     "Computed over all periods (D6)"),
    ("Y Conflict, Student Program Repeat", "The first is derived from Y, the second includes future enrollments"),
    ("Education Speciality Original, University Degree Score Original, Score Issue", "Tracing columns from cleaning"),
]


def feature_names(feature_set, kind=None):
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature set: {feature_set}")
    return [f["name"] for f in FEATURES if feature_set in f["sets"] and kind in (None, f["kind"])]
