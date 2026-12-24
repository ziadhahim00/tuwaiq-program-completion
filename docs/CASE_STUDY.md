# Case study: what was left after removing the leakage

**Question:** the day before a training program starts, can we tell which enrollments will not be completed?
**Short answer:** only slightly from program and history features. A much stronger answer depends on one field whose recording time is not confirmed.

## 1. Starting point

The original project, a team effort for a university course, predicted non-completion for 6,500 Tuwaiq Academy enrollments. Its test F1 ranged from 0.687 to 0.712 on a random 80/20 split. That method mixes past and future enrollments. Real use only has the past.

## 2. The audit

Correct cross-validation does not protect against leakage through **time**. The audit tested each feature against one criterion: was it known the day before the start?

**Same-cohort outcomes.** CatBoost used the average outcome per program and start date. Out-of-fold encoding stopped a row from seeing its own label, but not the labels of its cohort mates, who finish on the same day. The average of the other cohort members gives ROC AUC 0.724 on its own. Averages from earlier, finished cohorts of the same program give 0.471, no better than chance. The second figure rests on 892 rows, so it is only an indication.

**Future enrollments.** Features such as "days to next start" and "total programs" looked ahead in the student's own timeline. Removing the future changes 1,041 rows.

**Statistics over all periods.** Program averages included cohorts that had not started yet.

**An open suspicion.** `Completed Degree` was by far the strongest feature: 52% non-completion without a degree against 7% with one. Some combinations are odd: 178 rows are labelled "graduate" with no completed degree. The data alone can neither prove nor rule out late recording.

## 3. Design decisions

| # | Decision | Why |
|---|---|---|
| D1 | Predict at the end of the day before the start. Same-day enrollments are not history | One clear moment to test every feature against |
| D2 | Three expanding validation windows and a final period from October 2023 | Mirrors real use |
| D3 | An outcome counts as known once its program has ended | No outcome timestamp exists; stated as an assumption |
| D4 | `Completed Degree` appears only in F3 | Isolates the uncertain field |
| D5 | No identifiers and no target encoding | Removes the largest leak at its root |
| D6 | No cohort-level features | The final cohort list may not exist before the start |
| D7 | Gender, region and city are kept for auditing only | Sensitive attributes should not drive a prediction about a person |
| D8 | PR-AUC is the primary metric | The classes are imbalanced, and it needs no threshold |
| D9 | Small, fixed grids for three model families; the simpler one wins within 0.01 | Less room to overfit the validation data |
| D10 | Keep 58 rows that are identical except for the outcome, and test sensitivity | Deleting them would hide a real data problem |

Three practices supported these decisions:

- **The protocol was written before training.** Its hash is checked by the code, which refuses to run if the file changes.
- **The final period was scored once,** after the models and thresholds were saved. For the release, the same pipeline was run again only to confirm that it gives the same numbers.
- **The leakage test has a negative control.** It rewrites the future on each of the 77 start dates and checks that no feature changes. The same check fails on the original code.

## 4. Results

![Temporal results](images/temporal_results.png)

| Question | PR-AUC difference [95% interval] | Reading |
|---|---|---|
| Does F1 Strict beat chance? | +0.099 [+0.019, +0.206] | Yes, modestly |
| Do profile fields help? | +0.020 [−0.015, +0.057] | Not shown |
| Does `Completed Degree` help? | +0.280 [+0.188, +0.368] | Yes, if it is known in time |
| Does F3 beat the degree rule? | +0.167 [+0.087, +0.249] | Yes for ranking; for F1 the gap is unclear (+0.018 [−0.011, +0.051]) |

Intervals resample whole cohorts, because students in one cohort share a program and a period.

Random Forest and CatBoost did not justify their complexity: Logistic Regression was best or within 0.01 in all three sets.

## 5. Why the primary model is weak

Measured on 3,919 validation enrollments:

- **It cannot separate classmates.** 84% of the records belong to new students with no history, so new students in the same cohort get nearly the same score. ROC AUC within a cohort is 0.516.
- **The ceiling is low.** Even knowing each cohort's true non-completion rate would give a PR-AUC of only 0.21 to 0.44 per window. The model reached 0.19 to 0.27.
- **One threshold does not travel.** The frozen threshold flagged 32%, 38% and 12% of the validation windows, and 10% of the final period, while the real rate stayed between 10% and 18%.

A more complex model is unlikely to fix this. The missing ingredient is information about the individual that is known before the start.

## 6. How far to trust the strong model

F3 agrees with the plain rule "no completed degree means at risk" on 95% of records. It finds 89% of non-completions among students without a degree and 8% among those with one.

To see how much rides on timing, a stress test assumes that some "no degree" values of non-completers were written only after the program, and changes them:

| Assumed share recorded late | F3 PR-AUC (validation) |
|---:|---:|
| 0% | 0.509 |
| 25% | 0.405 |
| 50% | 0.310 |
| 75% | 0.220 |

F2, without the field, scores 0.237. F3 would lose its advantage at a share of roughly 70%. This is an assumption, not evidence that it happened.

**Calibration.** F1 and F2 scores are too extreme to read as probabilities (calibration slopes of 0.08 and 0.24, where 1 is ideal). F3 is better at 0.68. No recalibration was applied.

## 7. Next steps

1. Ask the data owner when `Completed Degree` and the profile fields are recorded. This matters more than any modeling step.
2. If the degree field is known at registration, start with the one-line rule. It is transparent and nearly as good at flagging.
3. Collect signals that differ between classmates and exist before the first day.
4. Test on a period collected after the models were frozen.

## 8. Lessons

- Encoding inside folds prevents one kind of leakage. Only a clear prediction moment prevents the other.
- A simple baseline belongs in the first results table. Here it showed that one field did most of the work.
- A weaker number from the right question is worth more than a stronger one from the wrong question.
