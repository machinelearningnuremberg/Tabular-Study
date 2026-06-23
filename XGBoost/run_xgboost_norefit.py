import os
os.environ['WANDB_INIT_TIMEOUT'] = '1000'
import argparse
import time
import numpy as np
import optuna
import scipy.special
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import roc_auc_score, accuracy_score, mean_squared_error
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split

import lib
import wandb
from utils import set_random_seed

# Argument parser
parser = argparse.ArgumentParser(description="Train a model with specified parameters.")
parser.add_argument('--experiment_name', type=str, default='test',
                    help='The name of the experiment. Default is "test".')
parser.add_argument('--dataset', type=int, default=1067,
                    help='The dataset ID to use.')
parser.add_argument('--seed', type=int, default=0,
                    help='The random seed for reproducibility. Default is 0.')
parser.add_argument('--normalization', type=str, default='quantile', choices=['quantile', 'standard'],
                    help='The normalization to use for the numerical features. Default is "quantile".')
parser.add_argument('--cat_nan_policy', type=str, default='new', choices=['new', 'most_frequent'],
                    help='The policy to use for handling nan values in categorical features. Default is "new".')
parser.add_argument('--cat_policy', type=str, default='indices', choices=['indices', 'ohe'],
                    help='The policy to use for handling categorical features. Default is "indices".')
parser.add_argument('--outer_fold', type=int, default=7,
                    help='The outer fold to use. Default is 0')
parser.add_argument('--n_trials', type=int, default=100,
                    help='The number of trials to use for HPO. Default is 100')
parser.add_argument('--tune', action='store_true',
                    help='Whether to tune the hyperparameters using Optuna')
args = parser.parse_args()

class TimeLimitExceededError(Exception):
    pass


def custom_auc_eval(y_pred, dtrain):
    y_true = dtrain.get_label()
    # Softmax and normalization
    probs = scipy.special.softmax(y_pred, axis=1)
    probs /= np.sum(probs, axis=1, keepdims=True)
    return 'auc', roc_auc_score(y_true, probs, multi_class='ovo')


def objective(trial, X_outer, Y_outer, start_time, time_limit):
    # Search space
    max_depth = trial.suggest_int('max_depth', 3, 10)
    min_child_weight = trial.suggest_float('min_child_weight', 1e-8, 1e5, log=True)
    subsample = trial.suggest_float('subsample', 0.5, 1.0)
    learning_rate = trial.suggest_float('learning_rate', 1e-5, 1.0, log=True)
    colsample_bylevel = trial.suggest_float('colsample_bylevel', 0.5, 1.0)
    colsample_bytree = trial.suggest_float('colsample_bytree', 0.5, 1.0)
    gamma = trial.suggest_float('gamma', 1e-8, 1e2, log=True)
    reg_lambda = trial.suggest_float('reg_lambda', 1e-8, 1e2, log=True)
    reg_alpha = trial.suggest_float('reg_alpha', 1e-8, 1e2, log=True)
    n_estimators = trial.suggest_int('n_estimators', 100, 2000)

    params = {
        'max_depth': max_depth,
        'min_child_weight': min_child_weight,
        'subsample': subsample,
        'learning_rate': learning_rate,
        'colsample_bylevel': colsample_bylevel,
        'colsample_bytree': colsample_bytree,
        'gamma': gamma,
        'reg_lambda': reg_lambda,
        'reg_alpha': reg_alpha,
        'n_estimators': n_estimators,
        'booster': 'gbtree',
        'tree_method': 'gpu_hist',
        'disable_default_eval_metric': True,
        'use_label_encoder': False,
        'random_state': args.seed
    }
    wandb.log(params)

    # Inner hold-out split
    idx = np.arange(len(X_outer))
    train_idx, val_idx = train_test_split(idx, test_size=0.3,
                                         stratify=Y_outer, random_state=0)

    # Preprocess
    X = D.build_X(
        normalization='quantile',
        num_nan_policy='mean',
        cat_nan_policy='new',
        cat_policy='ohe',
        seed=args.seed,
        X=X_outer,
        train_idx=train_idx,
        test_idx=val_idx
    )
    set_random_seed(args.seed)
    Y, _ = D.build_y(train_idx=train_idx, test_idx=val_idx,
                     y=Y_outer, policy=None)
    if isinstance(Y, dict):
        Y = np.array([v.astype(float).item() for v in Y.values()], dtype=np.float32)

    # Train on inner train
    model = XGBClassifier(**params)
    model.fit(
        X[train_idx], Y[train_idx],
        eval_metric=custom_auc_eval if D.is_multiclass else 'auc',
        verbose=False
    )

    # Validate
    if D.is_multiclass:
        preds = model.predict_proba(X[val_idx])
    else:
        preds = model.predict_proba(X[val_idx])[:, 1]
    val_score = roc_auc_score(Y[val_idx], preds,
                              multi_class='ovo' if D.is_multiclass else 'raise')

    # Save inner model
    trial.set_user_attr('model', model)
    wandb.log({'val_rocauc': val_score})
    return 1 - val_score


def run_single_outer_fold(outer_fold, D, outer_folds):
    train_idx, test_idx = outer_folds[outer_fold]
    time_limit = 23 * 60 * 60
    start_time = time.time()

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=args.seed))
    if args.tune:
        try:
            study.optimize(
                lambda t: objective(t, D.X.iloc[train_idx], D.y[train_idx], start_time, time_limit),
                n_trials=args.n_trials,
                timeout=time_limit
            )
        except TimeLimitExceededError:
            print("Stopped HPO: time limit reached.")

        best_model = study.best_trial.user_attrs['model']
        wandb.log({f'best_{k}': v for k, v in study.best_params.items()})

    # Preprocess full outer
    X_full = D.build_X(
        normalization='quantile',
        num_nan_policy='mean',
        cat_nan_policy='new',
        cat_policy='ohe',
        seed=args.seed,
        train_idx=train_idx,
        test_idx=test_idx
    )
    set_random_seed(args.seed)
    Y_full, _ = D.build_y(train_idx=train_idx, test_idx=test_idx, policy=None)
    if isinstance(Y_full, dict):
        Y_full = np.array([v.astype(float).item() for v in Y_full.values()], dtype=np.float32)

    # Choose model: best inner or fresh
    if args.tune:
        model = best_model
    else:
        model = XGBClassifier(
            booster='gbtree',
            tree_method='gpu_hist',
            disable_default_eval_metric=True,
            use_label_encoder=False,
            random_state=args.seed,
            **study.best_params if args.tune else {}
        )
        model.fit(
            X_full[train_idx], Y_full[train_idx],
            eval_metric=custom_auc_eval if D.is_multiclass else 'auc',
            verbose=False
        )

    start_inf = time.time()
    if D.is_multiclass:
        out_preds = model.predict_proba(X_full[test_idx])
    else:
        out_preds = model.predict_proba(X_full[test_idx])[:, 1]
    test_score = roc_auc_score(Y_full[test_idx], out_preds,
                               multi_class='ovo' if D.is_multiclass else 'raise')
    wandb.log({'inference_time': time.time() - start_inf,
               f'best_test_rocauc_outer_fold_{outer_fold}': test_score})
    print(f"Finished outer fold {outer_fold}")
    wandb.finish()


if __name__ == '__main__':
    set_random_seed(args.seed)
    D = lib.Dataset.from_openml(args.dataset)
    run_name = f"{D.info['dataset_name']}_outerFold_{args.outer_fold}"
    wandb.init(project=args.experiment_name,
               name=run_name,
               config=args)

    if D.is_regression:
        folds = list(KFold(n_splits=10, shuffle=True, random_state=args.seed).split(D.X))
    else:
        folds = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=args.seed)
                     .split(D.X, D.y))
    run_single_outer_fold(args.outer_fold, D, folds)
