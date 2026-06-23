import argparse
import json
import os
import time
import types

import numpy as np
import openml
import optuna
import torch
import wandb

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from TALENT.model.utils import get_method, set_seeds


parser = argparse.ArgumentParser(description="ModernNCA with nested CV + Optuna on OpenML")
parser.add_argument('--experiment_name', type=str, default='test',
                    help='wandb project name')
parser.add_argument('--dataset', type=int, default=11,
                    help='OpenML dataset ID')
parser.add_argument('--seed', type=int, default=0,
                    help='Random seed')
parser.add_argument('--outer_fold', type=int, default=0,
                    help='Which outer fold index (0-9) to run')
parser.add_argument('--n_trials', type=int, default=100,
                    help='Optuna trials for HPO')
parser.add_argument('--tune', action='store_true',
                    help='If set, run HPO with Optuna')
parser.add_argument('--model_type', type=str, default='modernNCA',
                    help='TALENT model_type string (e.g. \"modernNCA\")')
args = parser.parse_args()


class TimeLimitExceededError(Exception):
    pass


LOG_PATH = None


def choose_batch_size(n_features: int) -> int:
    if n_features <= 32:
        batch_size = 512
        eval_batch_size = 8192
    elif n_features <= 100:
        batch_size = 128
        eval_batch_size = 512
    elif n_features <= 1000:
        batch_size = 32
        eval_batch_size = 64
    else:
        batch_size = 16
        eval_batch_size = 16

    return batch_size


def wb_log(payload: dict):
    wandb.log(payload)
    if LOG_PATH is not None:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps(payload) + "\n")


def load_openml_classification_dataset(dataset_id: int):
    dataset = openml.datasets.get_dataset(dataset_id)
    X, y, categorical_indicator, attribute_names = dataset.get_data(
        dataset_format="dataframe",
        target=dataset.default_target_attribute,
    )

    y = np.asarray(y)
    le = LabelEncoder()
    y = le.fit_transform(y)

    categorical_indicator = np.array(categorical_indicator, dtype=bool)
    return dataset.name, X, y, categorical_indicator


def split_num_cat(X_df, categorical_indicator):
    cat_mask = categorical_indicator.astype(bool)
    num_mask = ~cat_mask

    X_num = X_df.loc[:, num_mask].to_numpy() if num_mask.any() else None
    X_cat = X_df.loc[:, cat_mask].to_numpy() if cat_mask.any() else None
    return X_num, X_cat


def build_info_dict(X_num, X_cat, y):
    n_num = 0 if X_num is None else X_num.shape[1]
    n_cat = 0 if X_cat is None else X_cat.shape[1]
    n_classes = len(np.unique(y))
    task_type = 'binclass' if n_classes == 2 else 'multiclass'
    return {
        'task_type': task_type,
        'n_num_features': n_num,
        'n_cat_features': n_cat,
        'n_classes': n_classes,
    }

def build_trainval_data(X_num, X_cat, y, train_idx):
    N = C = None
    if X_num is not None:
        N = {
            'train': X_num[train_idx],
            'val':   X_num[train_idx],
        }
    if X_cat is not None:
        C = {
            'train': X_cat[train_idx],
            'val':   X_cat[train_idx],
        }
    y_dict = {
        'train': y[train_idx],
        'val':   y[train_idx],
    }
    return N, C, y_dict


def build_test_data(X_num, X_cat, y, test_idx):
    N = C = None
    if X_num is not None:
        N = {
            'test': X_num[test_idx],
        }
    if X_cat is not None:
        C = {
            'test': X_cat[test_idx],
        }
    y_dict = {
        'test': y[test_idx],
    }
    return N, C, y_dict


def build_talent_args(hpo_config):
    from types import SimpleNamespace

    config = {
        'model': {
            'dim': 128,
            'dropout': 0.1,
            'd_block': 512,
            'n_blocks': 0,
            'temperature': 1,
            'num_embeddings': {
                'type': 'PLREmbeddings',
                'n_frequencies': 77,
                'frequency_scale': 0.04431360576139521,
                'd_embedding': 34,
                'lite': True,
            },
            'sample_rate': 0.5,
        },
        'training': {
            'lr': 0.01,
            'weight_decay': 0.0002,
        },
    }
    max_epoch = 100

    if hpo_config is not None:
        if 'model' in hpo_config:
            config['model'].update(hpo_config['model'])
        if 'training' in hpo_config:
            config['training'].update(hpo_config['training'])
        if 'general' in hpo_config and 'max_epoch' in hpo_config['general']:
            max_epoch = hpo_config['general']['max_epoch']

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    talent_args = SimpleNamespace(
        model_type=args.model_type,
        config=config,
        device=device,
        use_float=True,

        cat_policy='tabr_ohe',
        num_policy='none',
        num_nan_policy='mean',
        cat_nan_policy='new',
        normalization='quantile',

        batch_size=None,
        max_epoch=max_epoch,
        seed=args.seed,
        evaluate_option='epoch-last',  # load epoch-last-* (not best-val-*)

        dataset=None,
        dataset_path=None,
    )
    return talent_args


def _sample_search_space(trial):
    dropout = trial.suggest_float("dropout", 0.0, 0.5)
    d_block = trial.suggest_int("d_block", 64, 1024)
    dim = trial.suggest_int("dim", 64, 1024)
    n_blocks = trial.suggest_int("n_blocks", 0, 2)
    n_frequencies = trial.suggest_int("num_embeddings__n_frequencies", 16, 96)
    frequency_scale = trial.suggest_float(
        "num_embeddings__frequency_scale",
        0.005,
        10.0,
        log=True,
    )
    d_embedding = trial.suggest_int("num_embeddings__d_embedding", 16, 64)
    sample_rate = trial.suggest_float("sample_rate", 0.05, 0.6)
    lr = trial.suggest_float("lr", 1e-5, 0.1, log=True)
    if trial.suggest_categorical("weight_decay_is_zero", [True, False]):
        weight_decay = 0.0
    else:
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    max_epoch = trial.suggest_int("max_epoch", 10, 500)

    params = {
        "dropout": dropout,
        "d_block": d_block,
        "dim": dim,
        "n_blocks": n_blocks,
        "num_embeddings__n_frequencies": n_frequencies,
        "num_embeddings__frequency_scale": frequency_scale,
        "num_embeddings__d_embedding": d_embedding,
        "sample_rate": sample_rate,
        "lr": lr,
        "weight_decay": weight_decay,
        "max_epoch": max_epoch,
    }

    return params



def _normalize_best_params(best_params):
    model_cfg = {
        'dropout': best_params['dropout'],
        'd_block': best_params['d_block'],
        'n_blocks': best_params['n_blocks'],
        'dim': best_params['dim'],
        'num_embeddings': {
            'type': 'PLREmbeddings',
            'n_frequencies': best_params['num_embeddings__n_frequencies'],
            'frequency_scale': best_params['num_embeddings__frequency_scale'],
            'd_embedding': best_params['num_embeddings__d_embedding'],
            'lite': True,
        },
        'sample_rate': best_params['sample_rate'],
    }

    training_cfg = {
        'lr': best_params['lr'],
        'weight_decay': best_params.get('weight_decay', 0.0),
    }
    general_cfg = {
        'max_epoch': best_params['max_epoch'],
    }

    return {'model': model_cfg, 'training': training_cfg, 'general': general_cfg}


def objective(
    trial,
    X_num,
    X_cat,
    y,
    info,
    outer_train_idx,
    outer_fold,
    start_time,
    time_limit,
):
    params = _sample_search_space(trial)
    wb_log(params)

    n_features = info['n_num_features'] + info['n_cat_features']
    batch_size = choose_batch_size(n_features)

    scores = []

    skf_inner = StratifiedKFold(
        n_splits=9, shuffle=True, random_state=args.seed
    )

    for inner_fold, (inner_tr_mask, inner_va_mask) in enumerate(
        skf_inner.split(outer_train_idx, y[outer_train_idx])
    ):
        if time.time() - start_time > time_limit:
            raise TimeLimitExceededError("Global time limit exceeded. Terminating HPO.")

        inner_train_idx = outer_train_idx[inner_tr_mask]
        inner_val_idx = outer_train_idx[inner_va_mask]

        N_train, C_train, y_train = build_trainval_data(
            X_num, X_cat, y, inner_train_idx
        )
        N_val, C_val, y_val = build_test_data(
            X_num, X_cat, y, inner_val_idx
        )

        nested_cfg = _normalize_best_params(params)
        talent_args = build_talent_args(nested_cfg)
        talent_args.batch_size = batch_size

        set_seeds(talent_args.seed)

        method_cls = get_method(args.model_type)
        method = method_cls(talent_args, is_regression=False)

        method.fit((N_train, C_train, y_train), info)

        vl, vres, metric_name, logits = method.predict(
            (N_val, C_val, y_val),
            info,
            model_name=talent_args.evaluate_option,
        )

        logits_np = logits.detach().cpu()
        n_classes = info['n_classes']
        if n_classes > 2:
            prob = torch.softmax(logits_np, dim=1).numpy()
            auc = roc_auc_score(y[inner_val_idx], prob, multi_class='ovo')
        else:
            if logits_np.ndim == 1 or logits_np.shape[1] == 1:
                prob = torch.sigmoid(logits_np).numpy().ravel()
            else:
                prob = torch.softmax(logits_np, dim=1).numpy()[:, 1]
            auc = roc_auc_score(y[inner_val_idx], prob)

        scores.append(float(auc))
        # wb_log({
        #     'inner_fold': inner_fold,
        #     'inner_val_auc': float(auc),
        #     'inner_val_loss': float(vl),
        # })

    avg_auc = float(np.mean(scores))
    print("Average AUC across inner folds:", avg_auc)
    wb_log({'average_test_rocauc': avg_auc})

    return 1.0 - avg_auc


def run_single_outer_fold(outer_fold, X_num, X_cat, y, info, outer_folds, dataset_name):
    outer_train_idx, outer_test_idx = outer_folds[outer_fold]

    n_features = info['n_num_features'] + info['n_cat_features']
    batch_size = choose_batch_size(n_features)
    time_limit = 23 * 60 * 60
    start_time = time.time()

    if args.tune:
        study = optuna.create_study(
            direction='minimize',
            sampler=optuna.samplers.TPESampler(seed=args.seed),
        )
        try:
            study.optimize(
                lambda trial: objective(
                    trial,
                    X_num,
                    X_cat,
                    y,
                    info,
                    outer_train_idx,
                    outer_fold,
                    start_time,
                    time_limit,
                ),
                n_trials=args.n_trials,
                timeout=time_limit,
            )
        except TimeLimitExceededError:
            print("Optimization stopped due to global time limit.")

        hyperparameters = _normalize_best_params(study.best_params)
        best_configuration = {f"best_{k}": v for k, v in study.best_params.items()}
        wb_log(best_configuration)
    else:
        hyperparameters = None

    talent_args = build_talent_args(hyperparameters)
    talent_args.batch_size = batch_size

    set_seeds(talent_args.seed)

    method_cls = get_method(args.model_type)
    method = method_cls(talent_args, is_regression=False)

    N_train, C_train, y_train = build_trainval_data(X_num, X_cat, y, outer_train_idx)
    N_test, C_test, y_test = build_test_data(X_num, X_cat, y, outer_test_idx)

    fit_start = time.time()
    method.fit((N_train, C_train, y_train), info)
    fit_end = time.time()
    wb_log({'fit_time': fit_end - fit_start})

    pred_start = time.time()
    vl, vres, metric_name, logits = method.predict(
        (N_test, C_test, y_test),
        info,
        model_name=talent_args.evaluate_option,
    )
    pred_end = time.time()
    wb_log({'inference_time': pred_end - pred_start})

    logits_np = logits.detach().cpu()
    n_classes = info['n_classes']
    if n_classes > 2:
        prob = torch.softmax(logits_np, dim=1).numpy()
        test_auc = roc_auc_score(y[outer_test_idx], prob, multi_class='ovo')
    else:
        if logits_np.ndim == 1 or logits_np.shape[1] == 1:
            prob = torch.sigmoid(logits_np).numpy().ravel()
        else:
            prob = torch.softmax(logits_np, dim=1).numpy()[:, 1]
        test_auc = roc_auc_score(y[outer_test_idx], prob)

    print(f"[ModernNCA] Finished outer fold {outer_fold}, test AUC={test_auc:.6f}")
    wb_log({f'best_test_rocauc_outer_fold_{outer_fold}': test_auc})

    wandb.finish()


if __name__ == "__main__":
    set_seeds(args.seed)

    dataset_name, X_df, y, categorical_indicator = load_openml_classification_dataset(
        args.dataset
    )
    X_num, X_cat = split_num_cat(X_df, categorical_indicator)
    info = build_info_dict(X_num, X_cat, y)

    run_name = f"{dataset_name}_outerFold_{args.outer_fold}"
    wandb.init(project=args.experiment_name, name=run_name, config=vars(args),
               dir='/anvme/workspace/b250be11-modernnca')
    LOG_PATH = os.path.join("results", f"{run_name}.json")

    outer_kfold = StratifiedKFold(
        n_splits=10, shuffle=True, random_state=args.seed
    )
    outer_folds = list(outer_kfold.split(X_df, y))

    run_single_outer_fold(
        args.outer_fold,
        X_num,
        X_cat,
        y,
        info,
        outer_folds,
        dataset_name,
    )
