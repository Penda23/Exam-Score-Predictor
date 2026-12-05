"""Train, tune, compare and save the score-prediction models."""

import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_models(config):
    """The three candidate models.

    Each is wrapped in a pipeline that first fills missing values with the
    training-set median, so no information from the test set leaks in.
    """
    rs = config['split']['random_state']
    rf = config['models']['random_forest']

    return {
        'Linear Regression': make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
            LinearRegression(),
        ),
        'Random Forest': make_pipeline(
            SimpleImputer(strategy='median'),
            RandomForestRegressor(n_estimators=rf['n_estimators'],
                                  min_samples_leaf=rf['min_samples_leaf'],
                                  n_jobs=-1, random_state=rs),
        ),
        'Gradient Boosting': make_pipeline(
            SimpleImputer(strategy='median'),
            HistGradientBoostingRegressor(random_state=rs),
        ),
    }


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def baseline_rmse(y_train, y_test):
    """Error from always predicting the training-set average."""
    return rmse(y_test, np.full(len(y_test), y_train.mean()))


def cross_validate_models(models, X_train, y_train, cv):
    """5-fold cross-validated RMSE for each model (training data only)."""
    rows = []
    for name, model in models.items():
        scores = -cross_val_score(model, X_train, y_train, cv=cv,
                                  scoring='neg_root_mean_squared_error', n_jobs=-1)
        rows.append({'Model': name, 'CV RMSE': scores.mean(), 'CV RMSE std': scores.std()})
        print(f"  {name:20s} CV RMSE: {scores.mean():.2f} (+/- {scores.std():.2f})")
    return pd.DataFrame(rows).set_index('Model')


def tune_gradient_boosting(model, X_train, y_train, cv, config):
    """Randomised search over the gradient boosting settings in config."""
    gb = config['models']['gradient_boosting']
    # Parameters belong to the last pipeline step.
    param_dist = {f'histgradientboostingregressor__{k}': v
                  for k, v in gb['param_grid'].items()}

    search = RandomizedSearchCV(
        model, param_distributions=param_dist, n_iter=gb['n_iter'], cv=cv,
        scoring='neg_root_mean_squared_error', n_jobs=-1,
        random_state=config['split']['random_state'])
    search.fit(X_train, y_train)

    best_params = {k.split('__')[1]: v for k, v in search.best_params_.items()}
    print(f"  Best params: {best_params}")
    print(f"  Best CV RMSE: {-search.best_score_:.2f}")
    return search.best_estimator_, -search.best_score_


def evaluate_on_test(models, X_train, X_test, y_train, y_test):
    """Fit each model on the training set and score it on the test set."""
    predictions = {}
    rows = []
    for name, model in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start

        pred = model.predict(X_test)
        predictions[name] = pred
        rows.append({
            'Model': name,
            'MAE': mean_absolute_error(y_test, pred),
            'RMSE': rmse(y_test, pred),
            'R2': r2_score(y_test, pred),
            'Train time (s)': train_time,
        })
    return pd.DataFrame(rows).set_index('Model'), predictions


def evaluate_weak_detection(predictions, y_test, weak_threshold, flag_cutoff):
    """How well each model identifies students who score below the threshold.

    A student is flagged if their predicted score is below flag_cutoff.
    """
    y_true_weak = (y_test < weak_threshold).astype(int)
    weak_mask = (y_test < weak_threshold).values

    rows = []
    for name, pred in predictions.items():
        y_pred_weak = (pred < flag_cutoff).astype(int)
        rows.append({
            'Model': name,
            'Recall (weak found)': recall_score(y_true_weak, y_pred_weak),
            'Precision (flags correct)': precision_score(y_true_weak, y_pred_weak),
            'F1': f1_score(y_true_weak, y_pred_weak),
            'Weak missed': int(((y_true_weak == 1) & (y_pred_weak == 0)).sum()),
            'Flagged': int(y_pred_weak.sum()),
            'MAE on weak students': mean_absolute_error(y_test[weak_mask], pred[weak_mask]),
        })
    return pd.DataFrame(rows).set_index('Model')


def compare_cutoffs(predictions, y_test, weak_threshold, cutoffs):
    """Recall and precision for several flagging cut-offs, per model."""
    y_true_weak = (y_test < weak_threshold).astype(int)
    rows = []
    for name, pred in predictions.items():
        for cutoff in cutoffs:
            y_pred_weak = (pred < cutoff).astype(int)
            rows.append({
                'Model': name,
                'Flag if predicted <': cutoff,
                'Recall': recall_score(y_true_weak, y_pred_weak),
                'Precision': precision_score(y_true_weak, y_pred_weak),
                'Flagged': int(y_pred_weak.sum()),
            })
    return pd.DataFrame(rows)


def save_outputs(best_name, best_model, X, y, results, weak_results, cutoff_results, config):
    """Retrain the chosen model on all data and save it with the result tables."""
    out = config['output']
    os.makedirs(os.path.dirname(out['model_path']), exist_ok=True)

    best_model.fit(X, y)
    joblib.dump({
        'model_name': best_name,
        'model': best_model,
        'columns': list(X.columns),
        'weak_threshold': config['evaluation']['weak_threshold'],
        'flag_cutoff': config['evaluation']['flag_cutoff'],
    }, out['model_path'])

    results.to_csv(out['results_path'])
    weak_results.to_csv(out['weak_results_path'])
    cutoff_results.to_csv(out['cutoff_results_path'], index=False)

    print(f"Saved model to {out['model_path']}")
    print(f"Saved result tables to {os.path.dirname(out['results_path'])}/")


def run_model_training(config, X, y, X_train, X_test, y_train, y_test):
    """Full modelling stage: baseline -> CV -> tune -> test -> weak detection -> save."""
    ev = config['evaluation']
    cv = KFold(n_splits=config['cross_validation']['n_splits'], shuffle=True,
               random_state=config['split']['random_state'])

    print(f"\nBaseline RMSE (always predict the mean): {baseline_rmse(y_train, y_test):.2f}")

    print("\nCross-validation on training data:")
    models = build_models(config)
    cv_results = cross_validate_models(models, X_train, y_train, cv)

    if config['models']['gradient_boosting'].get('tune', False):
        print("\nTuning Gradient Boosting:")
        tuned_gb, tuned_cv_rmse = tune_gradient_boosting(
            models.pop('Gradient Boosting'), X_train, y_train, cv, config)
        models['Gradient Boosting (tuned)'] = tuned_gb
        cv_results.loc['Gradient Boosting (tuned)'] = [tuned_cv_rmse, np.nan]

    print("\nTest set results:")
    results, predictions = evaluate_on_test(models, X_train, X_test, y_train, y_test)
    results = results.join(cv_results['CV RMSE'])
    print(results.round(3).to_string())

    print(f"\nWeak student detection (weak = score < {ev['weak_threshold']}, "
          f"flag if predicted < {ev['flag_cutoff']}):")
    print(f"  Weak students in test set: {(y_test < ev['weak_threshold']).sum()} of {len(y_test)}")
    weak_results = evaluate_weak_detection(predictions, y_test,
                                           ev['weak_threshold'], ev['flag_cutoff'])
    print(weak_results.round(3).to_string())

    print("\nFlagging cut-off comparison:")
    cutoff_results = compare_cutoffs(predictions, y_test,
                                     ev['weak_threshold'], ev['cutoffs_to_compare'])
    print(cutoff_results.round(3).to_string(index=False))

    # The model is chosen on cross-validated RMSE (training data only),
    # so the test set stays an unbiased final check.
    best_name = results['CV RMSE'].idxmin()
    print(f"\nSelected model (lowest CV RMSE): {best_name}")

    save_outputs(best_name, models[best_name], X, y,
                 results, weak_results, cutoff_results, config)
    return results, weak_results, cutoff_results
