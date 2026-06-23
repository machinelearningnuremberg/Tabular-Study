import argparse
import time
import openml
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from tabpfn import TabPFNClassifier
from utils import set_random_seed
import torch
import numpy as np
import wandb

def main(args: argparse.Namespace):
    dataset = openml.datasets.get_dataset(args.dataset_id, download_data=False)
    run_name = f"{dataset.name}_outerFold_{args.outer_fold}"
    wandb.init(project=args.experiment_name, name=run_name, config=vars(args))
    # initialize run
    start_time = time.time()
    set_random_seed(args.seed)

    # load dataset
    X, y, categorical_indicator, _ = dataset.get_data(
        dataset_format='dataframe',
        target=dataset.default_target_attribute
    )

    # encode labels
    label_encoder = LabelEncoder().fit(y)
    y_encoded = label_encoder.transform(y)

    # prepare outer fold
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=args.seed)
    splits = list(skf.split(X, y_encoded))
    train_idx, test_idx = splits[args.outer_fold]
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]

    # categorical features
    cat_indices = [i for i, flag in enumerate(categorical_indicator) if flag]

    # train
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    clf = TabPFNClassifier(
        device=device,
        categorical_features_indices=cat_indices,
        random_state=args.seed
    )
    clf.fit(X_train, y_train)

    # inference & evaluation
    inf_start = time.time()
    p = clf.predict_proba(X_test)
    if p.shape[1] == 2:
        p = p[:, 1]
    auroc = roc_auc_score(y_test, p, multi_class='ovo')
    inference_time = time.time() - inf_start
    test_logloss = log_loss(y_test, p if p.ndim == 1 else p)
    print(f"LogLoss: {test_logloss}")

    total_time = time.time() - start_time

    # log results
    metrics = {
        'test_rocauc': auroc,
        'log_loss': test_logloss,
        'inference_time': inference_time,
        'total_time': total_time,
        'outer_fold': args.outer_fold,
    }
    print(f"Results: {metrics}")
    wandb.log(metrics)
    wandb.finish()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment_name', type=str, default='test')
    parser.add_argument('--dataset_id', type=int, default=469)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--outer_fold', type=int, default=9)
    args = parser.parse_args()

    main(args)
