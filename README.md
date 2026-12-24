# Predicting Program Non-Completion Before the Program Starts

**Using only what is known the day before a training program starts, how well can we predict who will not complete it?**

An earlier model scored well on a random split of 6,500 Tuwaiq Academy enrollments, but its features used information from the future. This project audits that leakage, rebuilds the features and evaluates on later time periods.

![Results of the temporal evaluation](docs/images/temporal_results.png)

- **Program and history features alone are weak:** PR-AUC 0.252 against a base rate of 0.154.
- **One field carries most of the signal:** `Completed Degree` lifts PR-AUC to 0.553. This is **conditional**, because it is not confirmed that the field is known before the start.
- **A one-line rule on that field is nearly as good at flagging:** F1 0.573, against 0.591 for the full model.

No operational effect was measured. Predictions are meant to support students, never to accept or reject them.

## Leakage found and removed

| Leak in the original pipeline | Evidence | Fix |
|---|---|---|
| Outcomes of the same cohort, through target encoding | They alone give ROC AUC 0.724; earlier, finished cohorts give 0.471 | No target encoding, no IDs |
| The student's future enrollments | 1,041 rows affected | History uses earlier programs only |
| Program statistics over all periods | 895 rows affected | Removed |

An automated test rewrites everything unknown on each of the 77 start dates and checks that no feature changes. The same test fails on the original logic.

## Method

- **Feature sets:** F1 Strict (17 features: program and past history), F2 (+ student profile), F3 (+ `Completed Degree`). F2 and F3 are conditional, because their fields have no timestamps.
- **Validation:** three expanding time windows. Training uses only programs that had already ended.
- **Final period:** 1,020 enrollments from October 2023. It is a retrospective evaluation, not a sealed holdout, because the original project had used this data.
- **Models:** Logistic Regression, Random Forest and CatBoost. Logistic Regression was best or within 0.01 on validation in every set, so the simplest model was chosen.
- **Protocol:** metrics, grids and rules were frozen before training.

## Results

| System | PR-AUC [95% interval] | F1 | Precision | Recall | ROC AUC |
|---|---|---:|---:|---:|---:|
| **F1 Strict (primary)** | 0.252 [0.151, 0.360] | 0.212 | 0.276 | 0.172 | 0.568 |
| F2 Profile | 0.273 [0.165, 0.390] | 0.301 | 0.199 | 0.618 | 0.607 |
| F3 Profile + Degree (conditional) | 0.553 [0.414, 0.663] | 0.591 | 0.498 | 0.726 | 0.847 |
| Degree rule alone (conditional) | 0.387 [0.272, 0.520] | 0.573 | 0.454 | 0.777 | 0.803 |
| Flag everyone | 0.154 [0.104, 0.214] | 0.267 | 0.154 | 1.000 | 0.500 |

**Limits:** the final period has only 41 cohorts, so intervals are wide. A program's end date stands in for the date its outcome became known. Scores are not calibrated probabilities.

The [case study](docs/CASE_STUDY.md) covers the design decisions and error analysis.

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests     # works without the data; tests that need it are skipped
```

[REPRODUCE.md](REPRODUCE.md) has the full experiment, and [DATA.md](DATA.md) explains the source and why no enrollment records are included.

**Dashboard:** open `dashboard/P02_Completion_Dashboard.pbip` in Power BI Desktop and press Refresh. It holds aggregated data only.

**Stack:** Python, pandas, scikit-learn, CatBoost, pytest, Power BI (PBIP, DAX)

---

Not affiliated with or endorsed by Tuwaiq Academy or Kaggle.
