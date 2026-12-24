# Data dictionary

Generated from `src/p02/registry.py`; do not edit by hand. Prediction moment: the day before the program starts.

D1 to D10 are the design decisions listed in the [case study](CASE_STUDY.md#design-decisions).

## Model features

| Feature | Type | Sets | Source | Calculation | Availability | Risk |
|---|---|---|---|---|---|---|
| `program_main_category` | categorical | F1, F2, F3 | Program Main Category Code | As is | Before start: program description (constant within a program across the file) | Low. The mix of categories changes over time |
| `program_sub_category` | categorical | F1, F2, F3 | Program Sub Category Code | As is; missing is its own category | Before start: program description (constant within a program across the file) | Low. Missing in 14% (whole programs) |
| `program_technology_type` | categorical | F1, F2, F3 | Technology Type | As is; missing is its own category | Before start: program description (constant within a program across the file) | Low. Missing in 46% (whole programs) |
| `program_skill_level` | categorical | F1, F2, F3 | Program Skill Level | As is; missing is its own category | Before start: program description (constant within a program across the file) | Low. Missing in 25% (whole programs) |
| `program_presentation_method` | categorical | F1, F2, F3 | Program Presentation Method | As is | Before start: recorded delivery method | Low. Differs inside 11 cohorts; assumed not to change after the start |
| `program_days` | numeric | F1, F2, F3 | Program Days | As is (end − start + 1) | Before start, assuming the schedule was planned (one length per cohort) | Medium. If the end date is actual rather than planned, it may reflect a later extension |
| `start_month_sin` | numeric | F1, F2, F3 | Program Start Date | sin(2π × month / 12) | Before start | Low. Under two years of data, so not read as a seasonal effect |
| `start_month_cos` | numeric | F1, F2, F3 | Program Start Date | cos(2π × month / 12) | Before start | Low. As above |
| `prior_started_count` | numeric | F1, F2, F3 | Student ID + Program Start Date | Student's enrollments that started before the current program | Time-safe: programs that started before the current start date | Lower bound: the file may not hold every enrollment of the student |
| `prior_ongoing_count` | numeric | F1, F2, F3 | Student ID + both dates | Earlier programs started but not finished before the current start | Time-safe: programs that started before the current start date | Lower bound: the file may not hold every enrollment of the student |
| `prior_same_category_count` | numeric | F1, F2, F3 | Student ID + Program Main Category Code | Earlier programs in the same main category | Time-safe: programs that started before the current start date | Lower bound: the file may not hold every enrollment of the student |
| `prior_same_program_count` | numeric | F1, F2, F3 | Student ID + Program ID | Earlier starts of the same program. The ID is used for joining only | Time-safe: programs that started before the current start date | Lower bound: the file may not hold every enrollment of the student. Very rare |
| `days_since_last_start` | numeric | F1, F2, F3 | Student ID + Program Start Date | Days since the previous start. Missing without a previous program | Time-safe: programs that started before the current start date | Lower bound: the file may not hold every enrollment of the student |
| `prior_finished_count` | numeric | F1, F2, F3 | Student ID + both dates | Programs that ended before the current start | Approximate (D3): programs that ended before the current start date | Lower bound: the file may not hold every enrollment of the student |
| `days_since_last_end` | numeric | F1, F2, F3 | Student ID + Program End Date | Days since the previous end. Missing without a finished program | Approximate (D3): programs that ended before the current start date | Lower bound: the file may not hold every enrollment of the student |
| `prior_noncompletion_count` | numeric | F1, F2, F3 | Student ID + both dates + earlier Y | Number of Y=1 among programs finished before the current start | Approximate (D3): programs that ended before the current start date | Medium. Derived from Y of earlier programs only; relies on D3 |
| `prior_noncompletion_rate` | numeric | F1, F2, F3 | Student ID + both dates + earlier Y | prior_noncompletion_count ÷ prior_finished_count. Missing without a finished program | Approximate (D3): programs that ended before the current start date | Medium. As above |
| `age` | numeric | F2, F3 | Age | As is | Not confirmed: one value per student in all their enrollments | Medium. Never changed for any student over a year or more, so it is a snapshot |
| `education_level` | categorical | F2, F3 | Level of Education | As is | Not confirmed: one value per student in all their enrollments | Medium. May have been updated after the program |
| `education_specialty` | categorical | F2, F3 | Education Speaciality | Standardised value from the original cleaning | Not confirmed: one value per student in all their enrollments | Medium. 335 values; rare ones in training are grouped |
| `college` | categorical | F2, F3 | College | As is; missing is its own category | Not confirmed: one value per student in all their enrollments | High. Missingness fell from about 70% to 4% by the end of 2023, so it may act as a time marker |
| `degree_score_ratio` | numeric | F2, F3 | University Degree Score ÷ University Degree Score System | Score ÷ its scale (0–1) | Not confirmed: one value per student in all their enrollments | Medium. May have been updated after the program |
| `degree_score_system` | categorical | F2, F3 | University Degree Score System | 4, 5 or 100 as a category | Not confirmed: one value per student in all their enrollments | Low |
| `employment_status` | categorical | F2, F3 | Employment Status | As is; missing is its own category | Not confirmed: one value per student in all their enrollments | High. Employment can change after the program |
| `job_type` | categorical | F2, F3 | Job Type | As is; missing is its own category | Not confirmed: one value per student in all their enrollments | High. As above; missingness also changes over time |
| `still_working` | categorical | F2, F3 | Still Working | As is; missing is its own category | Not confirmed: one value per student in all their enrollments | High. As above; missing in the same rows as Job Type |
| `completed_degree` | categorical | F3 | Completed Degree | As is: whether the student completed their degree | Not confirmed: one value per student in all their enrollments | Critical. Strongest feature of the original project; when it was recorded is not confirmed |

## Audit columns (never model inputs)

| Column | Source | Use |
|---|---|---|
| `gender` | Gender | slice analysis (D7) |
| `home_region` | Home Region | slice analysis (D7) |
| `home_city` | Home City | slice analysis (D7) |
| `returning_student` | prior_started_count > 0 | new / returning slice |
| `cohort_id` | Program ID + Program Start Date | resampling unit for confidence intervals |
| `identical_except_y` | all original columns | sensitivity analysis D10 (derived from conflicting Y) |
| `y_conflict_same_program` | Y Conflict | tracing only (derived from Y) |

## Excluded features

| Feature | Reason |
|---|---|
| Student ID, Program ID | Identifiers (D5). Joining only |
| Program Start Date (raw), Program End Date | The raw date is always outside the training range; the end date repeats the length |
| Gender, Home Region, Home City | Audit and slice analysis only (D7) |
| Target encoding: Program ID + Start Date, Program ID, and the other groups | Uses outcomes of the current cohort (D5) |
| Days To Next Start | Uses a future enrollment |
| Student Programs Count, Student Same Program Count, Student Distinct Categories, Overlapping Programs | Include future enrollments. Replaced by the prior_* features |
| Student Program Order, Days Since Previous Start/End | Rebuilt: the old version treated same-day enrollments as earlier and counted end dates that had not happened yet |
| Cohort Size, Cohort Share *, Start Date Size, Programs Starting Same Day | The final cohort list is not shown to be available before the start (D6) |
| Program Size, Program Cohorts, Program Mean/Std Age, Program Share *, Program Mean Score, and differences from them | Computed over all periods (D6) |
| Y Conflict, Student Program Repeat | The first is derived from Y, the second includes future enrollments |
| Education Speciality Original, University Degree Score Original, Score Issue | Tracing columns from cleaning |
