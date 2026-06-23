import argparse
import time

import openml
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

from tabicl import TabICLClassifier
from utils import set_random_seed
import torch
import numpy as np
import wandb


def main(args: argparse.Namespace):
    start_time = time.time()
    seed = args.seed
    set_random_seed(seed)
    outer_fold = args.outer_fold

    dataset = openml.datasets.get_dataset(args.dataset, download_data=True)
    dataset_name = dataset.name

    run_name = f"{dataset_name}_outerFold_{outer_fold}"
    wandb.init(project=args.experiment_name, name=run_name, config=args)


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
    if len(categorical_column_names) > 0:
        ordinal_encoder.fit(X_train[categorical_column_names])
        X_train.loc[:, categorical_column_names] = ordinal_encoder.transform(X_train[categorical_column_names])
        X_test.loc[:, categorical_column_names] = ordinal_encoder.transform(X_test[categorical_column_names])

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    classifier = TabICLClassifier(device=device)

    classifier.fit(X_train, y_train)
    start_inference_time = time.time()
    p_eval = classifier.predict_proba(X_test)

    nr_classes = len(np.unique(y))
    if nr_classes == 2:
        p_eval = p_eval[:, 1]
        y_pred_labels = (p_eval >= 0.5).astype(int)
        auroc_test_value = roc_auc_score(y_test, p_eval)
    else:
        y_pred_labels = np.argmax(p_eval, axis=1)
        auroc_test_value = roc_auc_score(y_test, p_eval, multi_class='ovo')

    end_inference_time = time.time()
    inference_time = end_inference_time - start_inference_time
    test_accuracy = accuracy_score(y_test, y_pred_labels)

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
    parser = argparse.ArgumentParser(description="Train a model with specified parameters.")

    parser.add_argument('--experiment_name', type=str, default='test',
                        help='The name of the experiment. Default is "test".')
    parser.add_argument('--dataset', type=int, default=11,
                        help='The dataset ID to use.')
    parser.add_argument('--seed', type=int, default=0,
                        help='The random seed for reproducibility. Default is 0.')
    parser.add_argument('--outer_fold', type=int, default=0,
                        help='The outer fold to use. Default is 0')

    args = parser.parse_args()
    main(args)
