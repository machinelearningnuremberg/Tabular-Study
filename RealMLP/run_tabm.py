import argparse
import time
import numpy as np
import openml
import optuna
import pandas as pd
import wandb

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score

from pytabkit import TabM_D_Classifier


class TimeLimitExceededError(Exception):
    pass


def impute_numerical_mean(X, train_idx, val_idx):

    X_train = X.iloc[train_idx].copy()
    X_val = X.iloc[val_idx].copy()

    numerical_cols = X.select_dtypes(include=[np.number]).columns

    if len(numerical_cols) > 0:
        means = X_train[numerical_cols].mean()

        X_train[numerical_cols] = X_train[numerical_cols].fillna(means)

        X_val[numerical_cols] = X_val[numerical_cols].fillna(means)
    else:
        print("No numerical columns found. Skipping numerical imputation.")


    return X_train, X_val


def objective(trial, X_outer, y_outer, batch_size, eval_batch_size, start_time, time_limit, n_inner_folds=9):

    num_layers = trial.suggest_int('num_layers', 1, 5)
    hidden_size = trial.suggest_int('hidden_size', 64, 1024)
    dropout = trial.suggest_float('dropout', 0.0, 0.5)
    lr = trial.suggest_float('lr', 1e-4, 5e-3, log=True)
    wd = trial.suggest_float('wd', 1e-4, 1e-1, log=True)
    n_epochs = trial.suggest_int('n_epochs', 10, 500)

    hyperparameters = {
        'num_layers': num_layers,
        'hidden_size': hidden_size,
        'dropout': dropout,
        'lr': lr,
        'wd': wd,
        'n_epochs': n_epochs,
    }
    wandb.log(hyperparameters)


    average_val_rocaucs = []
    kfold = StratifiedKFold(n_splits=n_inner_folds, shuffle=True, random_state=args.seed)
    for fold, (train_idx, val_idx) in enumerate(kfold.split(X_outer, y_outer)):

        if time.time() - start_time > time_limit:
            raise TimeLimitExceededError("Global time limit exceeded. Terminating HPO.")

        print(f"Running inner fold {fold}")

        # Split and impute data for this fold
        X_train, X_val = impute_numerical_mean(X_outer, train_idx, val_idx)
        y_train = y_outer.iloc[train_idx]
        y_val = y_outer.iloc[val_idx]

        unique_classes = np.unique(y_train)
        nr_classes = len(unique_classes)

        model = TabM_D_Classifier(
            tabm_k=32,
            n_blocks=num_layers,
            d_block=hidden_size,
            dropout=dropout,
            lr=lr,
            weight_decay=wd,
            n_epochs=n_epochs,
            patience=None,
            n_cv=1,
            n_refit=0,
            val_fraction=0.0,
            batch_size=batch_size,
            verbosity=0,
            random_state=args.seed
        )

        model.fit(X_train, y_train)


        if nr_classes == 2:
            val_proba = model.predict_proba(X_val)[:, 1]
        else:
            val_proba = model.predict_proba(X_val)

        test_rocauc = roc_auc_score(
            y_val,
            val_proba,
            multi_class=('raise' if nr_classes == 2 else 'ovo')
        )
        average_val_rocaucs.append(test_rocauc)

        print(f"Inner fold {fold} ROC AUC = {test_rocauc:.4f}")

    avg_rocauc = np.mean(average_val_rocaucs)
    print("Average test ROC AUC across inner folds:", avg_rocauc)
    wandb.log({'average_val_rocauc': avg_rocauc})

    return 1 - avg_rocauc


def run_single_outer_fold(outer_fold, X, y, outer_folds, args):

    outer_train_idx, outer_test_idx = outer_folds[outer_fold]
    if X.shape[1] <= 32:
        batch_size = 512
        eval_batch_size = 8192
    elif X.shape[1] <= 100:
        batch_size = 128
        eval_batch_size = 512
    elif X.shape[1] <= 1000:
        batch_size = 32
        eval_batch_size = 64
    else:
        batch_size = 16
        eval_batch_size = 16

    X_train_outer, X_test_outer = impute_numerical_mean(X, outer_train_idx, outer_test_idx)

    y_train_outer = y.iloc[outer_train_idx]
    y_test_outer = y.iloc[outer_test_idx]


    time_limit = 23 * 60 * 60  # 23 hours
    start_time = time.time()

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=args.seed))

    best_configuration = None
    if args.tune:
        try:
            study.optimize(
                lambda trial: objective(
                    trial,
                    X_outer=X_train_outer,
                    y_outer=y_train_outer,
                    batch_size=batch_size,
                    eval_batch_size=eval_batch_size,
                    start_time=start_time,
                    time_limit=time_limit,
                    n_inner_folds=9
                ),
                n_trials=args.n_trials,
                timeout=time_limit
            )
        except TimeLimitExceededError:
            print("Optimization stopped due to global time limit.")

        # Retrieve best hyperparams
        best_params = study.best_params
        best_configuration = best_params
        wandb.log({f"best_{k}": v for k, v in best_params.items()})

    if best_configuration is None:
        best_configuration = {
            'num_layers': 'auto',
            'hidden_size': 512,
            'dropout': 0.1,
            'wd': 0.0,
            'lr': 2e-3,
            'n_epochs': 100,
        }


    final_model = TabM_D_Classifier(
        tabm_k=32,
        n_blocks=best_configuration['num_layers'],
        d_block=best_configuration['hidden_size'],
        dropout=best_configuration['dropout'],
        weight_decay=best_configuration['wd'],
        lr=best_configuration['lr'],
        n_epochs=best_configuration['n_epochs'],
        patience=None,
        n_cv=1,
        n_refit=0,
        val_fraction=0.0,
        batch_size=batch_size,
        verbosity=0,
        random_state=args.seed
    )
    final_model.fit(X_train_outer, y_train_outer)

    inf_start = time.time()
    unique_classes = np.unique(y_train_outer)
    nr_classes = len(unique_classes)

    if nr_classes == 2:
        test_proba = final_model.predict_proba(X_test_outer)[:, 1]
    else:
        test_proba = final_model.predict_proba(X_test_outer)

    test_rocauc = roc_auc_score(
        y_test_outer,
        test_proba,
        multi_class=('raise' if nr_classes == 2 else 'ovo')
    )
    test_pred = final_model.predict(X_test_outer)
    test_accuracy = accuracy_score(y_test_outer, test_pred)
    inf_end = time.time()
    inference_time = inf_end - inf_start

    # Log final results
    results = {
        "test_rocauc": test_rocauc,
        "test_accuracy": test_accuracy,
        "outer_fold": outer_fold,
        "inference_time": inference_time,
    }
    print(f"Finished outer fold {outer_fold} with {results}")
    wandb.log(results)
    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment_name', type=str, default='test')
    parser.add_argument('--dataset', type=int, default=11)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--outer_fold', type=int, default=0)
    parser.add_argument('--n_trials', type=int, default=100)
    parser.add_argument('--tune', action='store_true')
    args = parser.parse_args()


    print(f"Loading dataset with ID {args.dataset} from OpenML...")
    dataset = openml.datasets.get_dataset(args.dataset, download_data=False)
    X, y, categorical_indicator, attribute_names = dataset.get_data(
        dataset_format='dataframe',
        target=dataset.default_target_attribute
    )

    print(f"Dataset loaded with {X.shape[0]} samples and {X.shape[1]} features.")

    run_name = f"{dataset.name}_outerFold_{args.outer_fold}"
    wandb.init(project=args.experiment_name, name=run_name, config=vars(args))
    print(f"W&B run '{run_name}' initialized.")

    outer_kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=args.seed)
    outer_folds = list(outer_kfold.split(X, y))

    if args.outer_fold >= len(outer_folds) or args.outer_fold < 0:
        raise ValueError(f"outer_fold {args.outer_fold} is out of range. Must be between 0 and {len(outer_folds) - 1}.")

    run_single_outer_fold(args.outer_fold, X, y, outer_folds, args)
