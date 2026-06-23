import argparse
import os

import openml
import wandb
import time
import json
from autogluon.tabular import TabularPredictor
from sklearn.model_selection import StratifiedKFold


def load_openml_dataset(dataset_id):
    dataset = openml.datasets.get_dataset(dataset_id)
    X, y, _, _ = dataset.get_data(target=dataset.default_target_attribute)
    dataset_name = dataset.name
    return X, y, dataset_name


def determine_metric(y):
    unique_classes = len(y.unique())
    if unique_classes > 2:
        return "roc_auc_ovo_macro"  # For multiclass
    else:
        return "roc_auc"  # For binary


def run_autogluon_fold(X, y, train_index, test_index, args, save_path):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    train_data = X_train.copy()
    train_data['target'] = y_train
    test_data = X_test.copy()
    test_data['target'] = y_test
    train_time_start = time.time()
    eval_metric = determine_metric(y_train)

    if args.do_hpo:
        searcher = 'auto'
        scheduler = 'local'
        hyperparameter_tune_kwargs = {
            'num_trials': args.hpo_trials,
            'scheduler': scheduler,
            'searcher': searcher,
        }
        predictor = TabularPredictor(label='target', eval_metric=eval_metric, path=save_path).fit(
            train_data, time_limit=args.time_limit, hyperparameter_tune_kwargs=hyperparameter_tune_kwargs, verbosity=2
        )
    elif args.use_best_quality:
        predictor = TabularPredictor(label='target', eval_metric=eval_metric, path=save_path).fit(
            train_data, presets="best_quality", verbosity=2
        )
    else:
        predictor = TabularPredictor(label='target', eval_metric=eval_metric, path=save_path).fit(
            train_data, presets=None, verbosity=2
        )
    train_time_end = time.time()
    train_time = train_time_end - train_time_start

    metrics = {'train_time': train_time}
    if args.use_wandb:
        wandb.log({'train_time': train_time})

    test_time_start = time.time()
    performance = predictor.evaluate(test_data)
    test_time_end = time.time()
    test_time = test_time_end - test_time_start
    metrics.update({'inference_time': test_time, 'roc_auc': performance[eval_metric]})

    if args.use_wandb:
        wandb.log({'inference_time': test_time})
        wandb.log({'roc_auc': performance[eval_metric]})

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description='Run AutoGluon on a single fold of an OpenML dataset with stratified cross-validation.')
    parser.add_argument('--dataset_id', type=int, default=11, help='The OpenML dataset ID')
    parser.add_argument('--n_splits', type=int, default=10, help='Number of splits for cross-validation')
    parser.add_argument('--outer_fold', type=int, default=0, help='The specific fold to run')
    parser.add_argument('--hpo_trials', type=int, default=100, help='Number of HPO trials')
    parser.add_argument('--do_hpo', action='store_true', help='Whether to perform HPO')
    parser.add_argument('--use_best_quality', action='store_true', help='Whether to use the best quality preset')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--time_limit', type=int, default=82800,
                        help='Time limit for AutoGluon training in seconds (default: 82800 seconds = 23 hours)')
    parser.add_argument('--experiment_name', type=str, default='test',
                        help='The name of the experiment. Default is "test".')
    parser.add_argument('--use_wandb', action='store_true', help='Whether to use wandb for logging')

    args = parser.parse_args()

    X, y, dataset_name = load_openml_dataset(args.dataset_id)
    run_name = f"{dataset_name}_outerFold_{args.outer_fold}"

    results_dir = "results_default"
    os.makedirs(results_dir, exist_ok=True)

    if args.use_wandb:
        wandb_dir = ""
        wandb.init(project=args.experiment_name,
                   name=run_name,
                   config=args,
                   dir=wandb_dir)

    total_time_start = time.time()
    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    folds = list(skf.split(X, y))

    if args.outer_fold < 0 or args.outer_fold >= args.n_splits:
        raise ValueError(f'outer_fold should be between 0 and {args.n_splits - 1}')

    train_index, test_index = folds[args.outer_fold]
    base_path = ''
    save_path = os.path.join(base_path, run_name)
    os.makedirs(save_path, exist_ok=True)
    metrics = run_autogluon_fold(X, y, train_index, test_index, args, save_path)

    print(f'Fold {args.outer_fold}, ROC-AUC: {metrics["roc_auc"]}')

    if args.use_wandb:
        wandb.log({f'best_test_rocauc_outer_fold_{args.outer_fold}': metrics['roc_auc']})
        total_time_end = time.time()
        total_time = total_time_end - total_time_start
        wandb.log({'total_time': total_time})
        wandb.finish()
    else:
        total_time_end = time.time()
        total_time = total_time_end - total_time_start
        metrics['total_time'] = total_time

        output_file = os.path.join(results_dir, f"{run_name}.json")
        with open(output_file, 'w') as f:
            json.dump(metrics, f)


if __name__ == '__main__':
    main()
