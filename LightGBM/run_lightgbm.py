import argparse
import time
import json
import os

import numpy as np
import optuna
from sklearn.metrics import roc_auc_score, accuracy_score, mean_squared_error
from lightgbm import LGBMClassifier, LGBMRegressor

import lib
import wandb

from sklearn.model_selection import StratifiedKFold, KFold
from utils import set_random_seed


parser = argparse.ArgumentParser(description="Train a model with specified parameters.")
parser.add_argument('--experiment_name', type=str, default='test',
                    help='The name of the experiment. Default is "test".')
parser.add_argument('--dataset', type=int, default=1590,
                    help='The dataset ID to use.')
parser.add_argument('--seed', type=int, default=0,
                    help='The random seed for reproducibility. Default is 0.')
parser.add_argument('--normalization', type=str, default='quantile', choices=['quantile', 'standard'],
                    help='The normalization to use for the numerical features. Default is "quantile".')
parser.add_argument('--cat_nan_policy', type=str, default='new', choices=['new', 'most_frequent'],
                    help='The policy to use for handling nan values in categorical features. Default is "new".')
parser.add_argument('--cat_policy', type=str, default='indices', choices=['indices', 'ohe'],
                    help='The policy to use for handling categorical features. Default is "indices".')
parser.add_argument('--outer_fold', type=int, default=0, help='The outer fold to use. Default is 0')
parser.add_argument('--n_trials', type=int, default=100,
                    help='The number of trials to use for HPO. Default is 100')
parser.add_argument('--tune', action='store_true', help='Whether to tune the hyperparameters using Optuna')
args = parser.parse_args()


class TimeLimitExceededError(Exception):
    pass


LOG_PATH = None
def wb_log(payload: dict):
    wandb.log(payload)
    if LOG_PATH is not None:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps(payload) + "\n")


def _sample_search_space(trial):
    feature_fraction = trial.suggest_float('feature_fraction', 0.5, 1.0)
    lambda_zero = trial.suggest_categorical('lambda_l2_zero', [0, 1])
    if lambda_zero == 1:
        reg_lambda = trial.suggest_float('reg_lambda', 0.1, 10.0, log=True)
    else:
        reg_lambda = 0.0
    learning_rate = trial.suggest_float('learning_rate', 1e-3, 1.0, log=True)
    num_leaves = trial.suggest_int('num_leaves', 4, 768)
    min_sum_hessian_in_leaf = trial.suggest_float('min_sum_hessian_in_leaf', 1e-4, 100.0, log=True)
    bagging_fraction = trial.suggest_float('bagging_fraction', 0.5, 1.0)
    iterations = trial.suggest_int('iterations', 100, 2000)
    n_estimators = iterations
    params = {
        'feature_fraction': feature_fraction,
        'reg_lambda': reg_lambda,
        'learning_rate': learning_rate,
        'num_leaves': num_leaves,
        'min_sum_hessian_in_leaf': min_sum_hessian_in_leaf,
        'bagging_fraction': bagging_fraction,
        'iterations': iterations,
        'n_estimators': n_estimators,
        'lambda_l2_zero': lambda_zero,
    }
    return params


def _normalize_best_params(best_params):
    reg_lambda = 0.0 if best_params.get('lambda_l2_zero', 0) == 0 else best_params.get('reg_lambda', 0.0)
    bagging_fraction = best_params['bagging_fraction']
    iters = best_params.get('iterations', best_params.get('n_estimators'))
    return {
        'feature_fraction': best_params['feature_fraction'],
        'reg_lambda': reg_lambda,
        'learning_rate': best_params['learning_rate'],
        'num_leaves': best_params['num_leaves'],
        'min_sum_hessian_in_leaf': best_params['min_sum_hessian_in_leaf'],
        'bagging_fraction': bagging_fraction,
        'n_estimators': iters,
    }


def _build_lgbm_classifier(params_or_none, nr_classes):
    obj_kwargs = {'num_class': nr_classes, 'objective': 'multiclass'} if nr_classes > 2 else {'objective': 'binary'}
    if params_or_none is None:
        return LGBMClassifier(random_state=args.seed, **obj_kwargs)
    else:
        return LGBMClassifier(random_state=args.seed, **obj_kwargs, **params_or_none)


def _build_lgbm_regressor(params_or_none):
    if params_or_none is None:
        return LGBMRegressor(random_state=args.seed)
    else:
        return LGBMRegressor(random_state=args.seed, **params_or_none)


def objective(trial, X_outer, Y_outer, start_time, time_limit, n_inner_folds=9):
    params = _sample_search_space(trial)
    wb_log(params)
    scores = []
    if D.is_regression:
        kfold = KFold(n_splits=n_inner_folds, shuffle=True, random_state=args.seed)
        split = kfold.split(X_outer)
    else:
        kfold = StratifiedKFold(n_splits=n_inner_folds, shuffle=True, random_state=args.seed)
        split = kfold.split(X_outer, Y_outer)
    for fold, (train_idx, test_idx) in enumerate(split):
        if time.time() - start_time > time_limit:
            raise TimeLimitExceededError("Global time limit exceeded. Terminating HPO.")
        print("Running inner fold", fold)
        X = D.build_X(
            normalization='quantile',
            num_nan_policy='mean',
            cat_nan_policy='new',
            cat_policy='ohe',
            seed=args.seed,
            X=X_outer,
            train_idx=train_idx,
            test_idx=test_idx,
        )
        set_random_seed(args.seed)
        y_policy = None
        Y, y_info = D.build_y(train_idx=train_idx, test_idx=test_idx, y=Y_outer, policy=y_policy)
        if isinstance(Y, dict):
            Y = {k: v.astype(float) for k, v in Y.items()}
            max_index = len(Y)
            Y_np_array = np.empty(max_index, dtype=np.float32)
            for i, idx in enumerate(Y):
                Y_np_array[i] = Y[idx].item()
            Y = Y_np_array
        if D.is_regression:
            model = _build_lgbm_regressor(params)
            model.fit(X[train_idx], Y[train_idx], verbose=False)
            preds = model.predict(X[test_idx])
            rmse = mean_squared_error(Y[test_idx], preds, squared=False)
            scores.append(rmse)
            print(f'Inner fold RMSE: {rmse:.6f}')
        else:
            unique_classes, _ = np.unique(Y[train_idx], return_counts=True)
            nr_classes = len(unique_classes)
            model = _build_lgbm_classifier(params, nr_classes)
            model.fit(X[train_idx], Y[train_idx], verbose=False)
            pred_labels = model.predict(X[test_idx])
            if nr_classes > 2:
                pred_proba = model.predict_proba(X[test_idx])
                auc = roc_auc_score(Y[test_idx], pred_proba, multi_class='ovo')
            else:
                pred_proba = model.predict_proba(X[test_idx])[:, 1]
                auc = roc_auc_score(Y[test_idx], pred_proba)
            acc = accuracy_score(Y[test_idx], pred_labels)
            scores.append(auc)
            print(f'Inner fold AUC: {auc:.6f}, accuracy: {acc:.6f}')
    print('Finished inner folds')
    avg_metric = float(np.mean(scores))
    if D.is_regression:
        print("Average RMSE across inner folds:", avg_metric)
        wb_log({'average_test_rmse': avg_metric})
        return avg_metric
    else:
        print("Average AUC across inner folds:", avg_metric)
        wb_log({'average_test_rocauc': avg_metric})
        return 1 - avg_metric


def run_single_outer_fold(outer_fold, D, outer_folds):
    outer_train_idx, outer_test_idx = outer_folds[outer_fold]
    time_limit = 23 * 60 * 60
    start_time = time.time()
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=args.seed))
    if args.tune:
        try:
            study.optimize(
                lambda trial: objective(trial, D.X.iloc[outer_train_idx], D.y[outer_train_idx],
                                        start_time, time_limit),
                n_trials=args.n_trials, timeout=23 * 60 * 60)
        except TimeLimitExceededError:
            print("Optimization stopped due to global time limit.")
        hyperparameters = _normalize_best_params(study.best_params)
        best_configuration = {f'best_{k}': v for k, v in hyperparameters.items()}
        wb_log(best_configuration)
    else:
        hyperparameters = None
    X_outer_preprocessed = D.build_X(
        normalization='quantile',
        num_nan_policy='mean',
        cat_nan_policy='new',
        cat_policy='ohe',
        seed=args.seed,
        train_idx=outer_train_idx,
        test_idx=outer_test_idx,
    )
    set_random_seed(args.seed)
    y_policy = None
    Y, y_info = D.build_y(train_idx=outer_train_idx, test_idx=outer_test_idx, policy=y_policy)
    if isinstance(Y, dict):
        Y = {k: v.astype(float) for k, v in Y.items()}
        max_index = len(Y)
        Y_np_array = np.empty(max_index, dtype=np.float32)
        for i, idx in enumerate(Y):
            Y_np_array[i] = Y[idx].item()
        Y = Y_np_array
    if D.is_regression:
        model = _build_lgbm_regressor(hyperparameters)
        model.fit(X_outer_preprocessed[outer_train_idx], Y[outer_train_idx], verbose=False)
        inference_time_start = time.time()
        preds = model.predict(X_outer_preprocessed[outer_test_idx])
        inference_time_end = time.time()
        wb_log({'inference_time': inference_time_end - inference_time_start})
        test_rmse = mean_squared_error(Y[outer_test_idx], preds, squared=False)
        print(f"Finished outer fold {outer_fold}")
        wb_log({f'best_test_rmse_outer_fold_{outer_fold}': test_rmse})
    else:
        unique_classes, _ = np.unique(Y[outer_train_idx], return_counts=True)
        nr_classes = len(unique_classes)
        model = _build_lgbm_classifier(hyperparameters, nr_classes)
        model.fit(X_outer_preprocessed[outer_train_idx], Y[outer_train_idx], verbose=False)
        inference_time_start = time.time()
        if nr_classes > 2:
            test_predictions_probabilities = model.predict_proba(X_outer_preprocessed[outer_test_idx])
            test_rocauc = roc_auc_score(Y[outer_test_idx], test_predictions_probabilities, multi_class='ovo')
        else:
            test_predictions_probabilities = model.predict_proba(X_outer_preprocessed[outer_test_idx])[:, 1]
            test_rocauc = roc_auc_score(Y[outer_test_idx], test_predictions_probabilities)
        inference_time_end = time.time()
        wb_log({'inference_time': inference_time_end - inference_time_start})
        print(f"Finished outer fold {outer_fold}")
        wb_log({f'best_test_rocauc_outer_fold_{outer_fold}': test_rocauc})
    wandb.finish()


if __name__ == "__main__":
    set_random_seed(args.seed)
    D = lib.Dataset.from_openml(args.dataset)
    run_name = f"{D.info['dataset_name']}_outerFold_{args.outer_fold}"
    wandb.init(project=args.experiment_name, name=run_name, config=args)
    LOG_PATH = os.path.join("results", f"{run_name}.json")
    if D.is_regression:
        outer_kfold = KFold(n_splits=10, shuffle=True, random_state=args.seed)
        outer_folds = list(outer_kfold.split(D.X))
    else:
        outer_kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=args.seed)
        outer_folds = list(outer_kfold.split(D.X, D.y))
    run_single_outer_fold(args.outer_fold, D, outer_folds)
