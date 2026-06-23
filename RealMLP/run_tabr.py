import argparse
import time
import numpy as np
import openml
import optuna
import pandas as pd
import wandb

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score

from pytabkit import RealTabR_D_Classifier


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

    d_main = trial.suggest_int('d_main', 96, 384)
    context_dropout = trial.suggest_float('context_dropout', 0.0, 0.6)
    dropout0 = trial.suggest_float('dropout0', 0.0, 0.6)
    lr = trial.suggest_float('lr', 3e-5, 0.001, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 0.0001, log=True)
    encoder_n_blocks = trial.suggest_int('encoder_n_blocks', 0, 1)
    predictor_n_blocks = trial.suggest_int('predictor_n_blocks', 1, 2)
    n_frequencies = trial.suggest_int('n_frequencies', 16, 96)
    d_embedding = trial.suggest_int('d_embedding', 16, 65)
    frequency_scale = trial.suggest_float('frequency_scale', 1e-2, 1e2, log=True)
    n_epochs = trial.suggest_int('n_epochs', 10, 500)

    hyperparameters = {
        'd_main': d_main,
        'context_dropout': context_dropout,
        'dropout0': dropout0,
        'lr': lr,
        'weight_decay': weight_decay,
        'encoder_n_blocks': encoder_n_blocks,
        'predictor_n_blocks': predictor_n_blocks,
        'n_frequencies': n_frequencies,
        'd_embedding': d_embedding,
        'frequency_scale': frequency_scale,
        'n_epochs': n_epochs,
    }
    wandb.log(hyperparameters)


    average_test_rocaucs = []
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

        model = RealTabR_D_Classifier(
            d_main=d_main,
            context_dropout=context_dropout,
            dropout0=dropout0,
            encoder_n_blocks=encoder_n_blocks,
            predictor_n_blocks=predictor_n_blocks,
            optimizer={
                'type': 'AdamW',
                'lr': lr,
                'weight_decay': weight_decay,
            },
            num_embeddings={
                'type': 'PLREmbeddings',
                'n_frequencies': n_frequencies,
                'd_embedding': d_embedding,
                'frequency_scale': frequency_scale,
                'lite': True
            },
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
        average_test_rocaucs.append(test_rocauc)

        print(f"Inner fold {fold} ROC AUC = {test_rocauc:.4f}")

    avg_rocauc = np.mean(average_test_rocaucs)
    print("Average test ROC AUC across inner folds:", avg_rocauc)
    wandb.log({'average_test_rocauc': avg_rocauc})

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
            'd_main': 265,
            'context_dropout': 0.38920071545944357,
            'dropout0': 0.38852797479169876,
            'lr': 0.0003121273641315169,
            'weight_decay': 1.2260352006404615e-06,
            'encoder_n_blocks': 0,
            'predictor_n_blocks': 1,
            'n_frequencies': 8,
            'd_embedding': 4,
            'frequency_scale': 0.1,
            'type': 'PBLDEmbeddings',
            'n_epochs': 100,
        }
    else:
        best_configuration['type'] = 'PLREmbeddings'

    final_model = RealTabR_D_Classifier(
        d_main=best_configuration['d_main'],
        context_dropout=best_configuration['context_dropout'],
        dropout0=best_configuration['dropout0'],
        optimizer={
            'type': 'AdamW',
            'lr': best_configuration['lr'],
            'weight_decay': best_configuration['weight_decay'],
        },
        num_embeddings={
            'type': best_configuration['type'],
            'n_frequencies': best_configuration['n_frequencies'],
            'd_embedding': best_configuration['d_embedding'],
            'frequency_scale': best_configuration['frequency_scale'],
             **({'lite': True} if best_configuration['type'] == 'PLREmbeddings' else {})
        },
        encoder_n_blocks=best_configuration['encoder_n_blocks'],
        predictor_n_blocks=best_configuration['predictor_n_blocks'],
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

    unique_classes = np.unique(y_train_outer)
    nr_classes = len(unique_classes)

    if nr_classes == 2:
        test_proba = final_model.predict_proba(X_test_outer)[:, 1]
    else:
        test_proba = final_model.predict_proba(X_test_outer)

    if nr_classes == 2:
        test_rocauc = roc_auc_score(y_test_outer, test_proba)
    else:
        test_rocauc = roc_auc_score(y_test_outer, test_proba, multi_class='ovo')

    test_pred = final_model.predict(X_test_outer)
    test_accuracy = accuracy_score(y_test_outer, test_pred)

    # Log final results
    results = {
        "test_rocauc": test_rocauc,
        "test_accuracy": test_accuracy,
        "outer_fold": outer_fold,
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
    wandb.init(project=args.experiment_name, name=run_name, config=vars(args),
               dir='/hnvme/workspace/b250be11-tabr')
    print(f"W&B run '{run_name}' initialized.")

    outer_kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=args.seed)
    outer_folds = list(outer_kfold.split(X, y))

    if args.outer_fold >= len(outer_folds) or args.outer_fold < 0:
        raise ValueError(f"outer_fold {args.outer_fold} is out of range. Must be between 0 and {len(outer_folds) - 1}.")

    run_single_outer_fold(args.outer_fold, X, y, outer_folds, args)

