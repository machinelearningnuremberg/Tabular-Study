import argparse
import time

import numpy as np
import optuna
import pandas as pd
import scipy
import torch.optim
from sklearn.metrics import roc_auc_score, accuracy_score, mean_squared_error

from tab_model import TabNetClassifier, TabNetRegressor

import lib
import wandb

from sklearn.model_selection import StratifiedKFold, KFold
from utils import set_random_seed

# Create the parser
parser = argparse.ArgumentParser(description="Train a model with specified parameters.")

# Add the arguments
parser.add_argument('--experiment_name', type=str, default='test',
                    help='The name of the experiment. Default is "test".')
parser.add_argument('--dataset', type=int, default=3,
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


def objective(trial, X_outer, Y_outer, batch_size, start_time, time_limit, n_inner_folds=9):
    # Search space
    n_a = trial.suggest_int('n_a', 8, 64)
    n_d = n_a
    gamma = trial.suggest_float('gamma', 1.0, 2.0)
    n_steps = trial.suggest_int('n_steps', 3, 10)
    cat_emb_dim = trial.suggest_int('cat_emb_dim', 1, 3)
    n_independent = trial.suggest_int('n_independent', 1, 5)
    n_shared = trial.suggest_int('n_shared', 1, 5)
    momentum = trial.suggest_float("momentum", 0.001, 0.4, log=True)
    mask_type = trial.suggest_categorical('mask_type', ['entmax', 'sparsemax'])
    epochs = trial.suggest_int('epochs', 10, 500)

    hyperparameters = {
        'n_a': n_a,
        'n_d': n_d,
        'gamma': gamma,
        'n_steps': n_steps,
        'cat_emb_dim': cat_emb_dim,
        'n_independent': n_independent,
        'n_shared': n_shared,
        'momentum': momentum,
        'mask_type': mask_type,
        'epochs': epochs
    }
    wandb.log(hyperparameters)

    average_test_rocaucs = []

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
            cat_policy='indices',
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
        N, C = X
        n_num_features = 0 if N is None else N[train_idx].shape[1]
        n_cat_features = 0 if C is None else C[train_idx].shape[1]
        n_features = n_num_features + n_cat_features
        if N is None:
            assert C is not None
            X = pd.DataFrame(C, columns=range(n_features))
        elif C is None:
            assert N is not None
            X = pd.DataFrame(N, columns=range(n_features))
        else:
            X = pd.concat(
                [
                    pd.DataFrame(N, columns=range(n_num_features)),
                    pd.DataFrame(C, columns=range(n_num_features, n_features)),
                ],
                axis=1
            )
        cat_features = list(range(n_num_features, n_features))
        categorical_counts = [len(np.unique(X.iloc[train_idx, i])) for i in cat_features]

        unique_classes, class_counts = np.unique(Y[train_idx], axis=0, return_counts=True)
        nr_classes = len(unique_classes)
        batch_size = min(batch_size, len(train_idx))
        virtual_batch_size = 128
        if virtual_batch_size > batch_size:
            virtual_batch_size = batch_size / 2
        tabnet_params = {
            "cat_idxs": cat_features,
            "cat_dims": categorical_counts,
            "seed": args.seed,
            "device_name": "cuda",
        }

        model = TabNetClassifier(n_a=n_a, n_d=n_d,
                                 gamma=gamma, n_steps=n_steps,
                                 optimizer_fn=torch.optim.AdamW, momentum=momentum,
                                 mask_type=mask_type,
                                 cat_emb_dim=cat_emb_dim,
                                 n_independent=n_independent,
                                 n_shared=n_shared,
                                 verbose=0,
                                 **tabnet_params)

        model.fit(X.values, Y,
                  eval_metric=['auc'],
                  batch_size=batch_size,
                  virtual_batch_size=virtual_batch_size,
                  max_epochs=epochs)
        train_predictions_labels = model.predict(X.iloc[train_idx].values)
        test_predictions_labels = model.predict(X.iloc[test_idx].values)

        if D.is_multiclass:
            train_predictions_probabilities = model.predict_proba(X.iloc[train_idx].values)
            test_predictions_probabilities = model.predict_proba(X.iloc[test_idx].values)
        elif D.is_binclass:
            train_predictions_probabilities = model.predict_proba(X.iloc[train_idx].values)[:, 1]
            test_predictions_probabilities = model.predict_proba(X.iloc[test_idx].values)[:, 1]

        train_rocauc = roc_auc_score(Y[train_idx], train_predictions_probabilities,
                                     multi_class='raise' if nr_classes == 2 else 'ovo')
        train_accuracy = accuracy_score(Y[train_idx], train_predictions_labels)
        test_rocauc = roc_auc_score(Y[test_idx], test_predictions_probabilities,
                                    multi_class='raise' if nr_classes == 2 else 'ovo')
        average_test_rocaucs.append(test_rocauc)
        test_accuracy = accuracy_score(Y[test_idx], test_predictions_labels)
        print(f'Train rocauc: {train_rocauc}, test rocauc: {test_rocauc}')
        print(f'Train accuracy: {train_accuracy}, test accuracy: {test_accuracy}')

    print('Finished inner folds')
    average_test_rocauc_across_folds = np.mean(average_test_rocaucs)
    print("Average test rocauc across inner folds:", average_test_rocauc_across_folds)
    optuna_metric = 1 - average_test_rocauc_across_folds
    wandb.log({'average_test_rocauc': average_test_rocauc_across_folds})
    return optuna_metric


def run_single_outer_fold(outer_fold, D, outer_folds):
    outer_train_idx, outer_test_idx = outer_folds[outer_fold]
    if D.n_features <= 32:
        batch_size = 512
        eval_batch_size = 8192
    elif D.n_features <= 100:
        batch_size = 128
        eval_batch_size = 512
    elif D.n_features <= 1000:
        batch_size = 32
        eval_batch_size = 64
    else:
        batch_size = 16
        eval_batch_size = 16
    time_limit = 23 * 60 * 60
    start_time = time.time()
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=args.seed))
    if args.tune:
        try:
            study.optimize(
                lambda trial: objective(trial, D.X.iloc[outer_train_idx], D.y[outer_train_idx], batch_size,
                                        start_time, time_limit),
                n_trials=args.n_trials, timeout=23 * 60 * 60)
        except TimeLimitExceededError:
            print("Optimization stopped due to global time limit.")
        best_params = study.best_params
        best_configuration = {
            'best_n_a': best_params['n_a'],
            'best_n_d': best_params['n_a'],  # n_d is equal to n_a
            'best_gamma': best_params['gamma'],
            'best_n_steps': best_params['n_steps'],
            'best_momentum': best_params['momentum'],
            'best_mask_type': best_params['mask_type'],
            'best_cat_emb_dim': best_params['cat_emb_dim'],
            'best_n_independent': best_params['n_independent'],
            'best_n_shared': best_params['n_shared'],
            'best_epochs': best_params['epochs']
        }
        wandb.log(best_configuration)
    else:
        best_configuration = {}

    X_outer_preprocessed = D.build_X(
        normalization='quantile',
        num_nan_policy='mean',
        cat_nan_policy='new',
        cat_policy='indices',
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
    N, C = X_outer_preprocessed
    n_num_features = 0 if N is None else N[outer_train_idx].shape[1]
    n_cat_features = 0 if C is None else C[outer_train_idx].shape[1]
    n_features = n_num_features + n_cat_features
    if N is None:
        assert C is not None
        X_outer_preprocessed = pd.DataFrame(C, columns=range(n_features))
    elif C is None:
        assert N is not None
        X_outer_preprocessed = pd.DataFrame(N, columns=range(n_features))
    else:
        X_outer_preprocessed = pd.concat(
            [
                pd.DataFrame(N, columns=range(n_num_features)),
                pd.DataFrame(C, columns=range(n_num_features, n_features)),
            ],
            axis=1
        )
    cat_features = list(range(n_num_features, n_features))
    categorical_counts = [len(np.unique(X_outer_preprocessed.iloc[outer_train_idx, i])) for i in cat_features]
    unique_classes, class_counts = np.unique(Y[outer_train_idx], axis=0, return_counts=True)
    nr_classes = len(unique_classes)
    tabnet_params = {
        "cat_idxs": cat_features,
        "cat_dims": categorical_counts,
        "seed": args.seed,
        "device_name": "cuda",
    }
    if best_configuration:
        model = TabNetClassifier(n_a=best_configuration['best_n_a'], n_d=best_configuration['best_n_d'],
                                 gamma=best_configuration['best_gamma'],
                                 n_steps=best_configuration['best_n_steps'],
                                 optimizer_fn=torch.optim.AdamW,
                                 momentum=best_configuration['best_momentum'],
                                 mask_type=best_configuration['best_mask_type'],
                                 cat_emb_dim=best_configuration['best_cat_emb_dim'],
                                 n_independent=best_configuration['best_n_independent'],
                                 n_shared=best_configuration['best_n_shared'],
                                 **tabnet_params)
        batch_size = min(batch_size, len(outer_train_idx))
        virtual_batch_size = 128
        if virtual_batch_size > batch_size:
            virtual_batch_size = batch_size / 2
        model.fit(X_outer_preprocessed.iloc[outer_train_idx].values, Y[outer_train_idx],
                  eval_metric=['auc'],
                  batch_size=batch_size,
                  virtual_batch_size=virtual_batch_size,
                  max_epochs=best_configuration['best_epochs'])
    else:
        model = TabNetClassifier(**tabnet_params)
        model.fit(X_outer_preprocessed.iloc[outer_train_idx].values, Y[outer_train_idx],
                  eval_metric=['auc'],
                  batch_size=min(1024, len(outer_train_idx)),
                  virtual_batch_size=min(128, len(outer_train_idx)),
                  max_epochs=100)

    start_inference_time = time.time()

    if D.is_multiclass:
        train_predictions_probabilities = model.predict_proba(X_outer_preprocessed.iloc[outer_train_idx].values)
        test_predictions_probabilities = model.predict_proba(X_outer_preprocessed.iloc[outer_test_idx].values)
    elif D.is_binclass:
        train_predictions_probabilities = model.predict_proba(X_outer_preprocessed.iloc[outer_train_idx].values)[:, 1]
        test_predictions_probabilities = model.predict_proba(X_outer_preprocessed.iloc[outer_test_idx].values)[:, 1]

    train_rocauc = roc_auc_score(Y[outer_train_idx], train_predictions_probabilities,
                                 multi_class='raise' if nr_classes == 2 else 'ovo')
    test_rocauc = roc_auc_score(Y[outer_test_idx], test_predictions_probabilities,
                                multi_class='raise' if nr_classes == 2 else 'ovo')

    inference_time = time.time() - start_inference_time

    print(f"Finished outer fold {outer_fold}")

    output_info = {
        'train_rocauc': train_rocauc,
        'test_rocauc': test_rocauc,
        'inference_time': inference_time,
    }

    print(output_info)
    wandb.log(output_info)
    wandb.finish()


if __name__ == "__main__":
    # %%
    set_random_seed(args.seed)
    D = lib.Dataset.from_openml(args.dataset)
    run_name = f"{D.info['dataset_name']}_outerFold_{args.outer_fold}"
    wandb.init(project=args.experiment_name,
               name=run_name,
               config=args)
    outer_kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=args.seed)
    outer_folds = list(outer_kfold.split(D.X, D.y))
    run_single_outer_fold(args.outer_fold, D, outer_folds)
