import argparse
import time
import numpy as np
import openml
import optuna
import pandas as pd
import wandb

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score


# RealMLP from pytabkit
from pytabkit import RealMLP_TD_Classifier, RealMLP_HPO_Classifier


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

    num_emb_type = trial.suggest_categorical('num_emb_type', [None, 'pbld', 'pl', 'plr'])
    add_front_scale = trial.suggest_categorical('add_front_scale', [True, False])
    lr = trial.suggest_float('lr', 2e-2, 3e-1, log=True)
    p_drop = trial.suggest_categorical('p_drop', [0.0, 0.15, 0.3])
    act = trial.suggest_categorical('act', ['relu', 'selu', 'mish'])
    hidden_sizes = list(trial.suggest_categorical(
        'hidden_sizes', [(256, 256, 256), (64, 64, 64, 64, 64), (512,)]
    ))

    wd = trial.suggest_categorical('wd', [0.0, 0.02])
    plr_sigma = trial.suggest_float('plr_sigma', 0.05, 1e1, log=True)
    ls_eps = trial.suggest_categorical('ls_eps', [0.0, 0.1])
    embedding_size = trial.suggest_int('embedding_size', 1, 64)
    n_epochs = trial.suggest_int('n_epochs', 10, 500)

    hyperparameters = {
        'num_emb_type': num_emb_type,
        'add_front_scale': add_front_scale,
        'lr': lr,
        'p_drop': p_drop,
        'act': act,
        'hidden_sizes': hidden_sizes,
        'wd': wd,
        'plr_sigma': plr_sigma,
        'ls_eps': ls_eps,
        'embedding_size': embedding_size,
        'n_epochs': n_epochs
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

        model = RealMLP_TD_Classifier(
            num_emb_type=num_emb_type,
            add_front_scale=add_front_scale,
            lr=lr,
            p_drop=p_drop,
            act=act,
            hidden_sizes=hidden_sizes,
            wd=wd,
            plr_sigma=plr_sigma,
            ls_eps=ls_eps,
            embedding_size=embedding_size,
            n_epochs=n_epochs,
            use_early_stopping=False,
            n_cv=1,
            n_refit=0,
            val_fraction=0.0,
            batch_size=batch_size,
            predict_batch_size=eval_batch_size,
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
            'num_emb_type': 'pbld',
            'add_front_scale': True,
            'lr': 0.04,
            'p_drop': 0.15,
            'act': 'selu',
            'hidden_sizes': [256, 256, 256],
            'wd': 0.02,
            'plr_sigma': 0.1,
            'ls_eps': 0.1,
            'embedding_size': 8,
            'n_epochs': 100,
        }


    final_model = RealMLP_TD_Classifier(
        num_emb_type=best_configuration['num_emb_type'],
        add_front_scale=best_configuration['add_front_scale'],
        lr=best_configuration['lr'],
        p_drop=best_configuration['p_drop'],
        act=best_configuration['act'],
        hidden_sizes=list(best_configuration['hidden_sizes']),
        wd=best_configuration['wd'],
        plr_sigma=best_configuration['plr_sigma'],
        ls_eps=best_configuration['ls_eps'],
        embedding_size=best_configuration['embedding_size'],
        n_epochs=best_configuration['n_epochs'],
        use_early_stopping=False,
        n_cv=1,
        n_refit=0,
        val_fraction=0.0,
        batch_size=batch_size,
        predict_batch_size=eval_batch_size,
        verbosity=0,
        random_state=args.seed
    )
    final_model.fit(X_train_outer, y_train_outer)

    unique_classes = np.unique(y_train_outer)
    nr_classes = len(unique_classes)

    inf_start = time.time()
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
    parser.add_argument('--dataset', type=int, default=31)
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
