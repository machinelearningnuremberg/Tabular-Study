import argparse
import random
import time

import openml
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import label_binarize

from autogluon.tabular import TabularDataset, TabularPredictor
import wandb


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


def main(args: argparse.Namespace):
    start_time = time.time()
    seed = args.seed
    set_random_seed(seed)
    outer_fold = args.outer_fold

    dataset = openml.datasets.get_dataset(args.dataset, download_data=True)
    dataset_name = dataset.name
    target_name = dataset.default_target_attribute

    run_name = f"{dataset_name}_outerFold_{outer_fold}"
    wandb.init(project=args.experiment_name, name=run_name, config=vars(args),
               dir='/anvme/workspace/b250be11-mitra')

    X, y, _, _ = dataset.get_data(
        dataset_format='dataframe',
        target=target_name,
    )

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    splits = list(skf.split(X, y))
    train_idx, test_idx = splits[outer_fold]

    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    class_names = np.unique(y_train)
    nr_classes = len(class_names)

    train_df = X_train.copy()
    test_df = X_test.copy()
    train_df[target_name] = y_train
    test_df[target_name] = y_test

    train_data = TabularDataset(train_df)
    test_data = TabularDataset(test_df)

    mitra_predictor = TabularPredictor(label=target_name, path='/anvme/workspace/b250be11-mitra/',)

    mitra_predictor.fit(
        train_data,
        hyperparameters={
            'MITRA': {'fine_tune': False}
        },
    )

    start_inference_time = time.time()
    proba_df = mitra_predictor.predict_proba(test_data)
    pred_labels = mitra_predictor.predict(test_data)
    end_inference_time = time.time()
    inference_time = end_inference_time - start_inference_time

    class_names = np.array(sorted(proba_df.columns))

    if nr_classes == 2:
        positive_class = class_names[1]
        p_eval = proba_df[positive_class].to_numpy()

        y_binary = (y_test.to_numpy() == positive_class).astype(int)
        auroc_test_value = roc_auc_score(y_binary, p_eval)
    else:
        y_bin = label_binarize(y_test.to_numpy(), classes=class_names)
        proba_array = proba_df[class_names].to_numpy()
        auroc_test_value = roc_auc_score(y_bin, proba_array, multi_class='ovo')

    test_accuracy = accuracy_score(y_test, pred_labels)

    print(f"Finished outer fold {outer_fold}")
    print(f"Test AUROC: {auroc_test_value:.6f}, Test Accuracy: {test_accuracy:.6f}")
    print(f"Inference time (s): {inference_time:.6f}")

    wandb.log({
        f'best_test_rocauc_outer_fold_{outer_fold}': auroc_test_value,
        'inference_time': inference_time,
        f'test_accuracy_outer_fold_{outer_fold}': test_accuracy,
    })

    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MITRA with outer CV on an OpenML dataset.")

    parser.add_argument('--experiment_name', type=str, default='test',
                        help='The name of the experiment. Default is \"mitra_experiment\".')
    parser.add_argument('--dataset', type=int, default=11,
                        help='The OpenML dataset ID to use.')
    parser.add_argument('--seed', type=int, default=0,
                        help='The random seed for reproducibility. Default is 0.')
    parser.add_argument('--outer_fold', type=int, default=0,
                        help='The outer fold to use (0-based index). Default is 0.')

    args = parser.parse_args()
    main(args)
