# Reproducing the experiments

Tested with Python 3.13 on Linux with 4 cores.

## 1. Without the data

```bash
pip install -r requirements.txt
python -m pytest tests
```

This checks that the published results agree with each other and with the frozen protocol, and tests the rules and the cleaning steps on made-up rows. Tests that need enrollment records are skipped.

## 2. With the data

Get `train.csv` from the [competition page](https://www.kaggle.com/competitions/measuring-student-persistence-and-completion-rate) under its rules, and place it in `data/`. Then:

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1   # one thread keeps the last digits identical

python -m p02.prepare              # cleaned table
python -m p02.build                # features, splits, data dictionary
python -m p02.experiment develop   # about 1 minute: 90 fits, then selection.json with frozen thresholds
python -m p02.experiment final     # about 40 seconds: scores the final period once
python -m p02.interpretation       # about 1 minute
python -m pytest tests
```

Outputs go to `runs/`, which Git ignores. `develop` and `final` refuse to overwrite an earlier run; delete `runs/` to start again.

## 3. What to expect

| Result | With `train.csv` only | With the field-of-study dictionary as well |
|---|---|---|
| F1 Strict, degree rule, dummy | Identical | Identical |
| F2 Profile | PR-AUC 0.264 instead of 0.273 | Identical |
| F3 Profile + Degree | PR-AUC 0.542 instead of 0.553 | Identical |

The dictionary standardises spellings in one free-text column. It is not published, for the reason given in [DATA.md](DATA.md). Without it:

- `prepare` says that the names were not standardised, and later steps warn that the file differs from the one in the study.
- The three selected model configurations stay the same.
- `test_reproducibility.py` reports a hash difference, because the input differs.

Compare `runs/evaluation/final_results.json` with `results/evaluation/final_results.json`. Only the timings should differ.

`tools/plot_results.py` redraws the README figure and also needs `matplotlib`.
