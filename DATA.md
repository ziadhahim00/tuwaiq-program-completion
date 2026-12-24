# Data

**Source:** Tuwaiq Academy, [Unlocking Potential for Elite Training Programs](https://www.kaggle.com/competitions/measuring-student-persistence-and-completion-rate), Kaggle competition. The data belongs to its provider and is governed by the competition's rules. This repository grants no rights to it.

**Size:** 6,548 raw rows; 6,500 enrollments after removing exact duplicates (5,196 students, 223 programs, 260 cohorts, June 2022 to January 2024). Target `Y = 1` means not completed: 1,039 rows (16.0%).

| File | SHA-256 |
|---|---|
| `train.csv` | `43a8fe0e37356bfc86fc2876c3c36e9ea777c21180d64a21d56d7d3f0956f42f` |
| `train_clean_v2.csv` (after cleaning) | `8e4b5b40f6a48d9ad5afe3e51afe71ebd03343b568bc993455ea12c4ef5d8288` |

**Not included:** enrollment records, individual scores, fitted models and the dictionary of free-text field-of-study spellings, because they describe or derive from individuals.

**Included:** aggregates only. Outcome rates cover groups of at least 30 enrollments with at least 5 of each outcome. Gender and region were kept out of every model.

**Related paper:** Alshahrani, A. (2025). SMOTE-Optimized Machine Learning Framework for Predicting Retention in Workforce Development Training. *Computers, Materials & Continua*, 85(2), 4067–4090. <https://doi.org/10.32604/cmc.2025.065211>. It uses a random split and class balancing, so its results are not compared with these.
