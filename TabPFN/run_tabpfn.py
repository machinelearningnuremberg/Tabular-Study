import argparse
import json
import os
import time

import openml
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

from tabpfn import TabPFNClassifier
from utils import set_random_seed
import torch
import numpy as np
import pandas as pd


def main(args: argparse.Namespace):
    start_time = time.time()
    seed = args.seed
    set_random_seed(seed)
    outer_fold = args.outer_fold
    dataset_id = args.dataset_id
    dataset = openml.datasets.get_dataset(dataset_id, download_data=False)

    X, y, categorical_indicator, attribute_names = dataset.get_data(
        dataset_format='dataframe',
        target=dataset.default_target_attribute,
    )

    categorical_column_names = X.columns[categorical_indicator]

    label_encoder = LabelEncoder()
    label_encoder.fit(y)

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    splits = list(skf.split(X, y))
    train_idx, test_idx = splits[outer_fold]
    nr_classes = len(np.unique(y))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    y_train = label_encoder.transform(y_train)
    y_test = label_encoder.transform(y_test)

    ordinal_encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    ordinal_encoder.fit(X_train[categorical_column_names])

    X_train.loc[:, categorical_column_names] = ordinal_encoder.transform(X_train[categorical_column_names])
    X_test.loc[:, categorical_column_names] = ordinal_encoder.transform(X_test[categorical_column_names])

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    classifier = TabPFNClassifier(device=device, seed=seed, N_ensemble_configurations=32)

    classifier.fit(X_train, y_train)
    start_inference_start_time = time.time()
    p_eval = classifier.predict_proba(X_test)
    if nr_classes == 2:
        p_eval = p_eval[:, 1]

    auroc_test_value = roc_auc_score(y_test, p_eval, multi_class='ovo')
    end_inference_time = time.time()
    inference_time = end_inference_time - start_inference_start_time

    result_path = "tabpfn_results"
    end_time = time.time()
    total_time = end_time - start_time
    os.makedirs(result_path, exist_ok=True)
    result_dict = {
        f'best_test_rocauc_outer_fold_{outer_fold}': auroc_test_value,
        f'inference_time_outer_fold_{outer_fold}': inference_time,
        'total_time': total_time,
    }
    file_name = f"{dataset.name}_outerFold_{outer_fold}.json"
    with open(os.path.join(result_path, file_name), 'w') as f:
        json.dump(result_dict, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument(
        '--seed',
        type=int,
        default=0,
        help='Random seed',
    )
    parser.add_argument(
        '--outer_fold',
        type=int,
        default=2,
        help='Outer fold iteration.',
    )
    parser.add_argument(
        '--dataset_id',
        type=int,
        default=6332,
        help='Dataset id',
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='.',
        help='Directory to save the results',
    )

    args = parser.parse_args()

    main(args)
