import argparse
import os
import random
import time
from pathlib import Path

import openml
import optuna
import torch
import wandb
from sklearn.preprocessing import LabelEncoder

os.chdir(Path().cwd().parent)

import json
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold
from sklearn.metrics import r2_score, roc_auc_score
from src.carte_table_to_graph import Table2GraphTransformer
from src.carte_estimator import CARTERegressor, CARTEClassifier
from configs.directory import config_directory

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=int, default=31)
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--weight_decay", type=float, default=1e-3)
parser.add_argument('--outer_fold', type=int, default=0)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--experiment_name', type=str, default='test',
                    help='The name of the experiment. Default is "test".')
parser.add_argument('--tune', action='store_true', help='Whether to perform hyperparameter tuning.')
parser.add_argument('--n_trials', type=int, default=100, help='Number of trials for hyperparameter tuning.')
args = parser.parse_args()


def set_random_seed(seed):
    """
    Set the seed for random number generation in Python, NumPy, and PyTorch.

    Args:
    seed (int): The seed value to use for all random number generators.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _load_data(dataset_id):
    dataset = openml.datasets.get_dataset(dataset_id)
    X, y, _, _ = dataset.get_data(
        dataset_format='dataframe',
        target=dataset.default_target_attribute
    )
    return X, y, dataset


def perform_hpo(X, y, batch_size, args, start_time, time_limit, n_inner_folds=9):
    def objective(trial: optuna.Trial):
        lr = trial.suggest_float('lr', 1e-5, 1e-2, log=True)
        weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
        epochs = trial.suggest_int('epochs', 10, 500)
        hyperparameters = {
            'lr': lr,
            'weight_decay': weight_decay,
            'epochs': epochs
        }
        wandb.log(hyperparameters)
        fixed_params = dict()
        fixed_params["num_model"] = 1  
        fixed_params["disable_pbar"] = True  # True if you want cleanness
        fixed_params["random_state"] = args.seed
        fixed_params["device"] = "cuda"
        fixed_params["n_jobs"] = 1
        fixed_params["do_early_stopping"] = False
        fixed_params["batch_size"] = batch_size
        fixed_params["max_epoch"] = epochs
        fixed_params["learning_rate"] = lr
        fixed_params["weight_decay"] = weight_decay
        if len(np.unique(y)) > 2:
            fixed_params['loss'] = "categorical_crossentropy"
        else:
            fixed_params['loss'] = "binary_crossentropy"

        y_array = np.array(y)
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y_array)
        kfold = StratifiedKFold(n_splits=n_inner_folds, shuffle=True, random_state=args.seed)
        split = kfold.split(X, y_encoded)

        rocauc_across_inner_folds = []
        for fold, (train_idx, val_idx) in enumerate(split):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y_encoded[train_idx], y_encoded[val_idx]

            preprocessor = Table2GraphTransformer()
            X_train = preprocessor.fit_transform(X_train, y=y_train)
            X_val = preprocessor.transform(X_val)

            estimator = CARTEClassifier(**fixed_params)
            result = estimator.fit(X=X_train, y=y_train, start_time=start_time, time_limit=time_limit)
            if result is None:
                raise optuna.exceptions.OptunaError("Time limit exceeded, terminating the HPO process.")
            y_pred = estimator.predict_proba(X_val)

            score = roc_auc_score(y_val, y_pred, multi_class='ovo' if len(np.unique(y_val)) > 2 else "raise")
            rocauc_across_inner_folds.append(score)

        avg_test_rocauc = sum(rocauc_across_inner_folds) / len(rocauc_across_inner_folds)
        print("Average rocauc across inner folds:", avg_test_rocauc)
        optuna_metric = 1 - avg_test_rocauc
        wandb.log({"avg_test_rocauc": avg_test_rocauc})

        return optuna_metric

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=args.seed))
    if args.tune:
        try:
            study.optimize(objective, n_trials=args.n_trials)
        except optuna.exceptions.OptunaError as e:
            print(f"Optimization stopped: {e}")
        return study.best_params
    else:
        return {
            'lr': args.lr,
            'weight_decay': args.weight_decay,
            'epochs': args.epochs
        }

def retrain_and_evaluate(best_params, X, y, outer_train_idx, outer_test_idx, batch_size, start_time, time_limit, args):
    fixed_params = dict()
    fixed_params["num_model"] = 1
    fixed_params["disable_pbar"] = True  # True if you want cleanness
    fixed_params["random_state"] = args.seed
    fixed_params["device"] = "cuda"
    fixed_params["n_jobs"] = 1
    fixed_params["do_early_stopping"] = False
    fixed_params["batch_size"] = batch_size
    if args.tune:
        fixed_params["max_epoch"] = best_params['epochs']
        fixed_params["learning_rate"] = best_params['lr']
        fixed_params["weight_decay"] = best_params['weight_decay']
        best_configuration = {
            "best_lr": best_params['lr'],
            "best_weight_decay": best_params['weight_decay'],
            "best_epochs": best_params['epochs']
        }
        wandb.log(best_configuration)
    else:
        fixed_params["max_epoch"] = args.epochs
        fixed_params["weight_decay"] = args.weight_decay
        fixed_params["learning_rate"] = args.lr
    if len(np.unique(y)) > 2:
        fixed_params['loss'] = "categorical_crossentropy"
    else:
        fixed_params['loss'] = "binary_crossentropy"

    y_array = np.array(y)
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_array)

    X_train, X_test = X.iloc[outer_train_idx], X.iloc[outer_test_idx]
    y_train, y_test = y_encoded[outer_train_idx], y_encoded[outer_test_idx]

    preprocessor = Table2GraphTransformer()
    X_train = preprocessor.fit_transform(X_train, y=y_train)
    X_test = preprocessor.transform(X_test)

    estimator = CARTEClassifier(**fixed_params)
    estimator.fit(X=X_train, y=y_train, start_time=start_time, time_limit=time_limit, refit=True)
    inference_time = time.time()
    y_pred = estimator.predict_proba(X_test)
    score = roc_auc_score(y_test, y_pred, multi_class='ovo' if len(np.unique(y_test)) > 2 else "raise")
    end_inference_time = time.time()
    wandb.log({"inference_time": end_inference_time - inference_time})
    best_test_rocauc = score
    wandb.log({f'best_test_rocauc_outer_fold_{args.outer_fold}': best_test_rocauc})


if __name__ == "__main__":
    set_random_seed(seed=args.seed)
    start_time = time.time()

    X, y, dataset = _load_data(args.dataset)
    n_features = len(dataset.features)
    if n_features <= 32:
        batch_size = 512
    elif n_features <= 100:
        batch_size = 128
    elif n_features <= 1000:
        batch_size = 32
    else:
        batch_size = 16
    run_name = f"{dataset.name}_outerFold_{args.outer_fold}"
    wandb.init(project=args.experiment_name,
               name=run_name,
               config=args)

    outer_kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=args.seed)
    outer_folds = list(outer_kfold.split(X, y))

    outer_train_idx, outer_test_idx = outer_folds[args.outer_fold]

    time_limit = 23 * 60 * 60  # 23 hours
    best_params = perform_hpo(X.iloc[outer_train_idx], y[outer_train_idx], batch_size, args, start_time, time_limit,
                              n_inner_folds=9)
    retrain_and_evaluate(best_params, X, y, outer_train_idx, outer_test_idx, batch_size, start_time, time_limit, args)
    end_time = time.time()
    wandb.log({"total_time": end_time - start_time})
    wandb.finish()
