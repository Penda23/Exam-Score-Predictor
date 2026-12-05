# Predicting O-Level Mathematics Scores

A machine learning pipeline that predicts students' O-level mathematics scores so the
school can identify weaker students before the examination and give them extra support.

## Project structure

```
root/
├── data/
│   └── regression_bonus_practice_data.csv   # raw dataset
├── src/
│   ├── config.yaml                          # all settings (paths, thresholds, model parameters)
│   ├── data_preparation.py                  # load, clean, engineer features, encode, split
│   └── model_training.py                    # train, tune, evaluate, compare, save
├── output/                                  # created when the pipeline runs
│   ├── model.joblib                         # final trained model
│   ├── model_comparison.csv                 # accuracy of each model
│   ├── weak_student_detection.csv           # how well each model finds weak students
│   └── cutoff_comparison.csv                # recall / precision at different flagging cut-offs
├── eda.ipynb                                # exploratory data analysis
├── main.py                                  # runs the full pipeline
├── requirements.txt
└── README.md
```

## How to run

Requires Python 3.11.

```bash
pip install -r requirements.txt
python main.py
```

To use a different configuration file:

```bash
python main.py --config path/to/config.yaml
```

The full run takes about 30–40 seconds and prints every stage's results to the terminal.

### Changing settings

All parameters live in `src/config.yaml`, so experiments need no code changes:

| Setting | What it controls |
|---|---|
| `data.path` | Location of the dataset |
| `split.test_size`, `split.random_state` | Size of the held-out test set and reproducibility |
| `drop_columns` | Columns excluded from modelling |
| `evaluation.weak_threshold` | Score below which a student counts as weak (default 50) |
| `evaluation.flag_cutoff` | Predicted score below which a student is flagged for support (default 53) |
| `models.*` | Model hyperparameters and the tuning search space |
| `output.*` | Where the model and result tables are saved |

## Pipeline flow

```
 data_preparation.py                          model_training.py
┌─────────────────────────┐                 ┌──────────────────────────────────────┐
│ 1. Load CSV             │                 │ 6. Baseline (always predict mean)    │
│ 2. Clean                │                 │ 7. 5-fold cross-validation, 3 models │
│    - drop duplicates    │                 │ 8. Tune Gradient Boosting            │
│    - drop missing target│                 │ 9. Evaluate all models on test set   │
│    - fix labels / ages  │  ──X, y split──▶│ 10. Evaluate weak-student detection  │
│ 3. Engineer features    │                 │ 11. Compare flagging cut-offs        │
│ 4. One-hot encode       │                 │ 12. Select best model (CV RMSE)      │
│ 5. Train/test split     │                 │ 13. Retrain on all data and save     │
└─────────────────────────┘                 └──────────────────────────────────────┘
```

Missing `attendance_rate` values are filled with the median **inside each model's
pipeline**, so the median is learnt from the training data only and nothing from the
test set leaks into training.

## Key findings from the EDA

The dataset has 15,900 rows and 18 columns. Full analysis is in `eda.ipynb`.

**Data quality problems**

| Problem | Action |
|---|---|
| 900 students appear twice (rows differ only in `bag_color`) | Keep the first row per `student_id` |
| 495 rows have no `final_test` (the target) | Dropped |
| `CCA` has 3,829 missing values, plus mixed case (`Clubs` / `CLUBS`, `NONE`) | Standardised case; missing treated as `None`, because those students score the same as the `NONE` group (≈ 77) |
| `tuition` mixes `Yes`/`No` with `Y`/`N` | Mapped to `Yes`/`No` |
| `attendance_rate` has 778 missing values | Median imputation inside the model pipeline |
| `age` contains impossible values (-5, -4, 5, 6) | Corrected to 15 / 16 (sign errors and missing leading digit) |

After cleaning, 14,537 students remain.

**What relates to the score**

- **Class size** has the strongest link: smaller classes score higher (correlation −0.50).
- **Number of siblings**: students with no siblings average 76, compared with 62–64 for those with siblings.
- **Sleep** has a sharp cut-off: students with 8 hours' sleep average 68, while those with 6 hours or less average about 45.
- **Attendance rate** is positively related (+0.34).
- **Learning style** (Visual 72 vs Auditory 64), **direct admission** (72 vs 65), **tuition** (71 vs 63) and **no CCA** (77 vs 64) all go with higher scores.
- **Gender, mode of transport and bag colour** make no difference (all ≈ 67) and are excluded.

## Feature processing

| Feature | Processing |
|---|---|
| `number_of_siblings`, `hours_per_week`, `n_male`, `n_female` | Used as is |
| `attendance_rate` | Missing values filled with training-set median |
| `CCA`, `tuition`, `direct_admission`, `learning_style` | Cleaned, then one-hot encoded |
| `sleep_time`, `wake_time` | Converted to **`sleep_hours`** and **`late_sleeper`** (bedtime after 23:00), then dropped |
| `n_male`, `n_female` | Combined into **`class_size`** and **`male_ratio`** |
| `index`, `student_id` | Dropped (identifiers) |
| `age`, `gender`, `mode_of_transport`, `bag_color` | Dropped (no relationship with score) |

## Models

Three models were chosen to cover a range of complexity:

1. **Linear Regression.** A simple, interpretable baseline that assumes straight-line relationships.
2. **Random Forest.** An average of many decision trees. It captures non-linear effects and interactions and is robust to outliers.
3. **Gradient Boosting** (`HistGradientBoostingRegressor`). Trees are built one after another, each correcting the errors of the previous ones. It was tuned with a 25-combination randomised search over learning rate, number of trees, tree size, leaf size and regularisation.

The tree models were expected to do well because the EDA showed **step effects**, such
as the sibling and sleep cut-offs, that a straight line cannot represent.

## Evaluation

Two kinds of metric are used, because the school's real goal is not only accurate scores
but **finding weak students**.

**1. Score accuracy**

- **MAE**: the average number of marks a prediction is off by. Easy to explain to teachers.
- **RMSE**: like MAE but penalises large errors more. Used to select the model.
- **R²**: the share of variation in scores the model explains.

**2. Weak-student detection**

A student is *weak* if they score below 50, and *flagged* if their predicted score is below 53.

- **Recall**: the share of truly weak students who get flagged. This matters most, because a missed weak student gets no help.
- **Precision**: the share of flagged students who are truly weak. Low precision wastes teacher time.

The model is **selected on cross-validated RMSE** using training data only. The test set
is used once at the end, as an unbiased final check.

### Results (test set: 2,908 students, 354 of them weak)

Baseline (always predicting the average): RMSE 13.95

| Model | MAE | RMSE | R² | CV RMSE |
|---|---|---|---|---|
| Linear Regression | 7.33 | 9.24 | 0.561 | 9.05 |
| Random Forest | 3.83 | 5.55 | 0.842 | 5.53 |
| **Gradient Boosting (tuned)** | **3.84** | **5.42** | **0.849** | **5.42** |

Weak-student detection (flag if predicted < 53):

| Model | Recall | Precision | Weak students missed | Students flagged |
|---|---|---|---|---|
| Linear Regression | 0.410 | 0.612 | 209 | 237 |
| Random Forest | 0.881 | 0.637 | 42 | 490 |
| **Gradient Boosting (tuned)** | **0.876** | **0.671** | **44** | **462** |

Effect of the flagging cut-off (Gradient Boosting):

| Flag if predicted < | Recall | Precision | Students flagged |
|---|---|---|---|
| 50 | 0.698 | 0.925 | 267 |
| **53** | **0.876** | **0.671** | **462** |
| 55 | 0.924 | 0.612 | 534 |

## Which model is most suitable

**Recommended: tuned Gradient Boosting, flagging students predicted to score below 53.**

- **Most accurate overall.** It has the lowest RMSE on both cross-validation (5.42) and the test set (5.42), with predictions off by 3.8 marks on average. It explains 85% of the variation in scores.
- **Finds most weak students.** It catches 88% of them, missing 44 of 354.
- **Wastes less teacher time.** Random Forest finds almost the same number of weak students (42 missed), but flags 28 more students who do not need help (precision 0.637 vs 0.671). For the same recall, gradient boosting gives teachers a more accurate list.
- **Linear Regression is not suitable.** It misses 59% of weak students because it pulls predictions towards the average, and its error is nearly double that of the tree models.

**Why flag below 53 rather than 50?** Flagging at exactly 50 finds only 70% of weak
students. Raising the cut-off by 3 marks finds 88%. Missing a weak student costs more than
giving extra help to a borderline one, so a slightly generous cut-off suits the school's
goal. The school can move `flag_cutoff` in `config.yaml` to match how many students it can support.

## Limitations

- **Association, not cause.** Class size and number of siblings drive most predictions, but the model does not show that changing them would change scores.
- **The weak threshold (50) is an assumption.** It should be set to the school's actual pass mark in `config.yaml`.
- **Data errors were corrected by assumption.** For example, an age of 5 was taken to mean 15. These corrections are documented above.
- **Overlapping features.** Sleep, attendance and other features are related to each other, so individual feature importances should be read as rough.
