"""Load, clean and prepare the student dataset for modelling."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(path):
    """Read the raw CSV file."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows, {df.shape[1]} columns from {path}")
    return df


def clean_data(df, target):
    """Fix the data quality problems found during EDA.

    - drop the meaningless 'index' column
    - keep one row per student (900 students appear twice)
    - drop rows with no target score
    - standardise inconsistent labels in 'tuition' and 'CCA'
    - treat a missing CCA as 'None' (those students score like the NONE group)
    - correct impossible ages (-5, -4, 5, 6 -> 15 or 16)

    Missing attendance_rate is NOT filled here: it is imputed inside the
    model pipeline using training-set statistics only, to avoid leakage.
    """
    df = df.copy()
    n_start = len(df)

    df = df.drop(columns=['index'], errors='ignore')
    df = df.drop_duplicates(subset='student_id', keep='first')
    n_after_dupes = len(df)

    df = df.dropna(subset=[target])

    df['tuition'] = df['tuition'].replace({'Y': 'Yes', 'N': 'No'})
    df['CCA'] = df['CCA'].str.title().fillna('None')
    df['age'] = df['age'].abs().replace({4: 15, 5: 15, 6: 16})

    print(f"Removed {n_start - n_after_dupes} duplicate students, "
          f"{n_after_dupes - len(df)} rows with no {target}. {len(df)} rows remain.")
    return df


def _to_hours(time_str):
    """'22:30' -> 22.5"""
    hours, minutes = time_str.split(':')
    return int(hours) + int(minutes) / 60


def engineer_features(df):
    """Add sleep and class-size features."""
    df = df.copy()

    sleep = df['sleep_time'].apply(_to_hours)
    wake = df['wake_time'].apply(_to_hours)
    # Treat after-midnight bedtimes as 24+ so 1:00 am sorts after 23:00.
    sleep = np.where(sleep < 12, sleep + 24, sleep)

    df['sleep_hours'] = wake + 24 - sleep
    df['late_sleeper'] = (sleep > 23).astype(int)
    df['class_size'] = df['n_male'] + df['n_female']
    df['male_ratio'] = df['n_male'] / df['class_size']
    return df


def prepare_model_data(df, target, drop_columns):
    """Drop unused columns, one-hot encode categories, split into X and y."""
    df = df.drop(columns=drop_columns, errors='ignore')
    df = pd.get_dummies(df, drop_first=True, dtype=int)

    X = df.drop(columns=[target])
    y = df[target]
    return X, y


def split_data(X, y, test_size, random_state):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state)
    print(f"Train: {X_train.shape[0]} rows, Test: {X_test.shape[0]} rows, "
          f"{X_train.shape[1]} features")
    return X_train, X_test, y_train, y_test


def run_data_preparation(config):
    """Full data stage: load -> clean -> features -> encode -> split."""
    target = config['data']['target']

    df = load_data(config['data']['path'])
    df = clean_data(df, target)
    df = engineer_features(df)
    X, y = prepare_model_data(df, target, config['drop_columns'])

    X_train, X_test, y_train, y_test = split_data(
        X, y,
        test_size=config['split']['test_size'],
        random_state=config['split']['random_state'],
    )
    return X, y, X_train, X_test, y_train, y_test
