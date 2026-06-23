from dataclasses import replace
import time

import numpy as np
import optuna
import torch
import os
import sys
import random
import argparse

import wandb
from optuna import Trial
from optuna.samplers import TPESampler
from torch import nn
from tqdm import trange, tqdm
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
import json

sys.path.append(os.getcwd())  # to correctly import bin & lib

from bin import build_default_model
from lib import DataConfig, Regulator, prepare_tpberta_loaders, magnitude_regloss, calculate_metrics, \
    make_tpberta_optimizer, data_preproc, TensorDictDataset, Dataset2


def load_single_dataset(dataset_name, data_config, task_type):
    data_loader, dataset = prepare_tpberta_loaders([dataset_name], data_config, tt=task_type)
    return data_loader[0], dataset[0]


def save_result(args, tr_losses, reg_losses, test_metrics, suffix):
    saved_results = {
        'args': vars(args),
        'device': torch.cuda.get_device_name(),
        'tr_loss': tr_losses,
        'test_metric': test_metrics
    }
    if args.lamb > 0:
        saved_results['reg_loss'] = reg_losses
    with open(Path(args.result_dir) / f'{suffix}.json', 'w') as f:
        json.dump(saved_results, f, indent=4)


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


parser = argparse.ArgumentParser()
parser.add_argument("--result_dir", type=str, default='finetune_outputs')
parser.add_argument("--model_suffix", type=str, default='pytorch_models/best')
parser.add_argument("--dataset", type=str, default='HR Employee Attrition')
parser.add_argument("--task", type=str, choices=['binclass', 'regression', 'multiclass'], required=True)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--weight_decay", type=float, default=0.)
parser.add_argument("--max_epochs", type=int, default=100)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--lamb", type=float, default=0.)
parser.add_argument('--outer_fold', type=int, required=True)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--experiment_name', type=str, default='test',
                    help='The name of the experiment. Default is "test".')
parser.add_argument('--tune', action='store_true', help='Whether to perform hyperparameter tuning.')
parser.add_argument('--n_trials', type=int, default=100, help='Number of trials for hyperparameter tuning.')
args = parser.parse_args()

args.result_dir = f'{args.result_dir}/{args.task}/TPBerta-default/{args.dataset}'
if not os.path.exists(args.result_dir):
    os.makedirs(args.result_dir)

if args.task == 'binclass':
    from lib import FINETUNE_BIN_DATA as FINETUNE_DATA
    from lib import BIN_CHECKPOINT as CHECKPOINT_DIR
elif args.task == 'regression':
    from lib import FINETUNE_REG_DATA as FINETUNE_DATA
    from lib import REG_CHECKPOINT as CHECKPOINT_DIR
elif args.task == 'multiclass':
    from lib import FINETUNE_MUL_DATA as FINETUNE_DATA
    from lib import BIN_CHECKPOINT as CHECKPOINT_DIR


def perform_hpo(outer_train_idx, data_config, n_classes, D, args, batch_size, eval_batch_size, start_time, time_limit,
                n_inner_folds=9):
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
        kfold = StratifiedKFold(n_splits=n_inner_folds, shuffle=True, random_state=args.seed)
        split = kfold.split(D.X.iloc[outer_train_idx].values, D.X.iloc[:, -1].values[outer_train_idx])

        rocauc_across_inner_folds = []

        for fold, (train_idx, val_idx) in enumerate(split):
            print(f"Fold {fold}: Train dataset length: {len(train_idx)}, Val dataset length: {len(val_idx)}")

            data_loader, dataset = prepare_tpberta_loaders(args.dataset, data_config, train_idx, val_idx, batch_size,
                                                           eval_batch_size, tt=args.task)

            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            args.pretrain_dir = str(CHECKPOINT_DIR)
            model_config, model = build_default_model(args, data_config, n_classes, device, pretrain=True)
            optimizer = make_tpberta_optimizer(model, lr=lr, weight_decay=weight_decay)

            tot_step = 0
            tr_task_losses, tr_reg_losses = [], []
            ev_task_losses, ev_metrics = [], []
            metric_key = {
                'regression': 'rmse',
                'binclass': 'roc_auc',
                'multiclass': 'roc_auc'
            }[dataset.task_type.value]

            for epoch in trange(epochs, desc='Finetuning'):
                if time.time() - start_time > time_limit:
                    raise optuna.exceptions.OptunaError("Time limit exceeded, terminating the HPO process.")
                cur_step = 0
                tr_loss = 0.0  # train loss
                reg_loss = 0.0  # regularization loss (used in pre-training but not used in finetune)
                model.train()
                for batch in tqdm(data_loader[0]['train'], desc=f'epoch-{epoch}'):
                    batch = {k: v.to(device) for k, v in batch.items()}
                    labels = batch.pop('labels')

                    optimizer.zero_grad()
                    logits, _ = model(**batch)
                    loss = Regulator.compute_loss(logits, labels, dataset.task_type.value)
                    tr_loss += loss.cpu().item()
                    if args.lamb > 0:  # triplet loss used in pre-training
                        reg = magnitude_regloss(labels.shape[0], data_config.num_encoder, model)
                        reg_loss += reg.cpu().item()
                        loss = loss + args.lamb * reg

                    loss.backward()
                    optimizer.step()

                    cur_step += 1
                    tot_step += 1

                if epoch % 10 == 0:
                    print(
                        f'\repoch [{epoch + 1}/{epochs}] | step {cur_step + 1} | avg tr loss: {tr_loss / (cur_step + 1)} | avg reg loss: {reg_loss / (cur_step + 1)}',
                        end=''
                    )
                tr_task_losses.append(tr_loss / cur_step)
                tr_reg_losses.append(reg_loss / cur_step)

            torch.cuda.empty_cache()

            preds, golds, ev_loss = [], [], []
            model.eval()
            with torch.no_grad():  # Ensure no gradients are computed during evaluation
                for batch in tqdm(data_loader[0]['val'], desc='evaluate'):
                    batch = {k: v.to(device) for k, v in batch.items()}
                    labels = batch.pop('labels')
                    logits, _ = model(**batch)
                    loss = Regulator.compute_loss(logits, labels, dataset.task_type.value)
                    preds.append(logits.cpu())
                    golds.append(labels.cpu())
                    ev_loss.append(loss.cpu().item())

            ev_task_losses.append(sum(ev_loss) / len(ev_loss))
            score = calculate_metrics(
                torch.cat(golds).numpy(),
                torch.cat(preds).numpy(),
                dataset.task_type.value,
                'logits' if not dataset.is_regression else None,
            )[metric_key]
            ev_metrics.append(score)
            rocauc_across_inner_folds.append(score)
            print()
            print(f'[Eval] {metric_key}: {score}')

        avg_test_rocauc = sum(rocauc_across_inner_folds) / len(rocauc_across_inner_folds)
        optuna_metric = 1 - avg_test_rocauc
        wandb.log({'avg_test_rocauc': avg_test_rocauc})

        return optuna_metric

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=args.seed))
    if args.tune:
        try:
            study.optimize(objective, n_trials=args.n_trials)  # You can adjust the number of trials
        except optuna.exceptions.OptunaError as e:
            print(f"Optimization stopped: {e}")
        return study.best_params
    else:
        return {
            'lr': args.lr,
            'weight_decay': args.weight_decay,
            'epochs': args.max_epochs
        }


def retrain_and_evaluate(best_params, outer_train_idx, outer_test_idx, data_config, batch_size, eval_batch_size, args):
    if args.tune:
        lr = best_params['lr']
        weight_decay = best_params['weight_decay']
        epochs = best_params['epochs']
        best_configuration = {
            'best_lr': lr,
            'best_weight_decay': weight_decay,
            'best_epochs': epochs
        }
        wandb.log(best_configuration)
    else:
        lr = args.lr
        weight_decay = args.weight_decay
        epochs = args.max_epochs

    outer_data_loader, outer_dataset = prepare_tpberta_loaders(args.dataset, data_config, outer_train_idx,
                                                               outer_test_idx, batch_size, eval_batch_size,
                                                               tt=args.task)

    device = torch.device('cuda')
    args.pretrain_dir = str(CHECKPOINT_DIR)
    model_config, model = build_default_model(args, data_config, outer_dataset.n_classes, device, pretrain=True)
    optimizer = make_tpberta_optimizer(model, lr=lr, weight_decay=weight_decay)

    tot_step = 0
    tr_task_losses, tr_reg_losses = [], []
    test_metrics = []
    metric_key = {
        'regression': 'rmse',
        'binclass': 'roc_auc',
        'multiclass': 'accuracy'
    }[outer_dataset.task_type.value]

    start_train_time = time.time()

    for epoch in trange(epochs, desc='Finetuning'):
        cur_step = 0
        tr_loss = 0.
        reg_loss = 0.
        epoch_losses = []
        model.train()

        for batch in tqdm(outer_data_loader[0]['train'], desc=f'epoch-{epoch}'):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop('labels')

            optimizer.zero_grad()
            logits, _ = model(**batch)
            loss = Regulator.compute_loss(logits, labels, outer_dataset.task_type.value)
            tr_loss += loss.cpu().item()
            if args.lamb > 0:
                reg = magnitude_regloss(labels.shape[0], data_config.num_encoder, model)
                reg_loss += reg.cpu().item()
                loss = loss + args.lamb * reg

            loss.backward()
            optimizer.step()

            cur_step += 1
            tot_step += 1
            epoch_losses.append(loss.detach())
        if epoch % 10 == 0:
            print(
                f'\repoch [{epoch + 1}/{best_params["epochs"]}] | step {cur_step + 1} | avg tr loss: {tr_loss / (cur_step + 1)} | avg reg loss: {reg_loss / (cur_step + 1)}',
                end=''
            )
        epoch_losses = torch.stack(epoch_losses).tolist()
        tr_task_losses.append(tr_loss / cur_step)
        tr_reg_losses.append(reg_loss / cur_step)
        wandb.log({f'training_loss_outer_fold_{args.outer_fold}': round(sum(epoch_losses) / len(epoch_losses), 3)})

    end_train_time = time.time()
    train_duration = end_train_time - start_train_time
    wandb.log({f'training_time_outer_fold_{args.outer_fold}': train_duration})

    torch.cuda.empty_cache()
    start_inference_time = time.time()

    preds, golds, test_loss = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(outer_data_loader[0]['val'], desc='testing'):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop('labels')
            logits, _ = model(**batch)
            loss = Regulator.compute_loss(logits, labels, outer_dataset.task_type.value)
            preds.append(logits.cpu())
            golds.append(labels.cpu())
            test_loss.append(loss.cpu().item())

    end_inference_time = time.time()
    inference_duration = end_inference_time - start_inference_time
    wandb.log({f'inference_time_outer_fold_{args.outer_fold}': inference_duration})

    test_score = calculate_metrics(
        torch.cat(golds).numpy(),
        torch.cat(preds).numpy(),
        outer_dataset.task_type.value,
        'logits' if not outer_dataset.is_regression else None,
    )[metric_key]
    test_metrics.append(test_score)

    print()
    print(f'[Test] {metric_key}: {test_score}')
    best_test_rocauc = test_score
    wandb.log({f'best_test_rocauc_outer_fold_{args.outer_fold}': best_test_rocauc})


if __name__ == "__main__":
    set_random_seed(seed=args.seed)
    start_time = time.time()

    data_config = DataConfig.from_pretrained(
        CHECKPOINT_DIR, data_dir=FINETUNE_DATA,
        batch_size=args.batch_size, train_ratio=0.8,
        preproc_type='lm', pre_train=False
    )
    D = Dataset2.from_csv(data_config.data_dir, args.dataset, max_cat_num=data_config.num_cat_token, no_str=False,
                          tt=args.task)
    run_name = f"{D.openml_name}_outerFold_{args.outer_fold}"
    wandb.init(project=args.experiment_name,
               name=run_name,
               config=args)

    outer_kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=args.seed)
    outer_folds = list(outer_kfold.split(D.X, D.X.iloc[:, -1].values))

    outer_train_idx, outer_test_idx = outer_folds[args.outer_fold]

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
    time_limit = 23 * 60 * 60  # 23 hours
    best_params = perform_hpo(outer_train_idx, data_config, D.n_classes, D, args, batch_size, eval_batch_size,
                              start_time, time_limit)
    retrain_and_evaluate(best_params, outer_train_idx, outer_test_idx, data_config, batch_size, eval_batch_size, args)
    end_time = time.time()
    wandb.log({"total_time": end_time - start_time})
    wandb.finish()

