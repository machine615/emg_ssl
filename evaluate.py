"""
Evaluation script for 1D ResNet model
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report,
    roc_auc_score, average_precision_score
)

from model.resnet1d import ResNet1D
from utils import (
    load_subject_data, predict, aggregate_by_task, get_task_labels,
    get_checkpoint_dir
)


def parse_args():
    parser = argparse.ArgumentParser(description='1D ResNet Evaluation')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--gpu', type=str, default='0', help='GPU device ID')
    parser.add_argument('--fold', type=int, default=None, help='Evaluate specific fold')
    return parser.parse_args()


def evaluate_model(config, model_path, subject_id, device):
    """Evaluate model on a specific subject"""
    # Load model
    model = ResNet1D(
        in_channels=config['model']['input_channels'],
        num_classes=config['model']['num_classes'],
        dropout=config['model']['dropout']
    ).to(device)
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Load test data (both sessions)
    test_X_list = []
    test_Y_list = []
    test_ids_list = []

    for session in [1, 2]:
        X, Y, task_ids = load_subject_data(config['paths']['data'], subject_id, session)
        if X is not None:
            test_X_list.append(X)
            test_Y_list.append(Y)
            test_ids_list.append(task_ids)

    if len(test_X_list) == 0:
        print(f"No data found for subject {subject_id}")
        return None

    test_X = np.concatenate(test_X_list, axis=0)
    test_Y = np.concatenate(test_Y_list, axis=0)
    test_ids = np.concatenate(test_ids_list, axis=0)

    # Get predictions
    test_probs = predict(model, test_X, device)

    # Window-level predictions
    window_preds = np.argmax(test_probs, axis=1)
    window_acc = accuracy_score(test_Y, window_preds)

    # Task-level predictions (majority voting)
    task_probs = aggregate_by_task(test_probs, test_ids)
    task_labels = get_task_labels(test_Y, test_ids)

    task_preds = {}
    for task in task_probs.keys():
        task_preds[task] = np.argmax(task_probs[task])

    # Calculate task-level metrics
    sorted_tasks = sorted(task_preds.keys())
    task_pred_list = [task_preds[t] for t in sorted_tasks]
    task_label_list = [task_labels[t] for t in sorted_tasks]

    task_acc = accuracy_score(task_label_list, task_pred_list)

    # Precision, Recall, F1
    precision, recall, f1, _ = precision_recall_fscore_support(
        task_label_list, task_pred_list, average='macro', zero_division=0
    )

    # AUC and AUPRC
    try:
        task_probs_array = np.array([task_probs[t] for t in sorted_tasks])
        auc = roc_auc_score(task_probs_array, pd.get_dummies(task_label_list).values)
        auprc = average_precision_score(pd.get_dummies(task_label_list).values, task_probs_array)
    except:
        auc = 0.0
        auprc = 0.0

    # Confusion matrix
    conf_matrix = confusion_matrix(task_label_list, task_pred_list, labels=list(range(10)))

    # Classification report
    report = classification_report(task_label_list, task_pred_list, zero_division=0)

    results = {
        'subject_id': subject_id,
        'model_path': model_path,
        'window_acc': float(window_acc),
        'task_acc': float(task_acc),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'auc': float(auc),
        'auprc': float(auprc),
        'confusion_matrix': conf_matrix.tolist(),
        'num_samples': len(test_Y),
        'num_tasks': len(sorted_tasks)
    }

    return results, report


def main():
    args = parse_args()

    # Load configuration
    with open(args.config, 'r') as f:
        config = json.load(f)

    # Set device
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Determine folds to evaluate
    if args.fold is not None:
        folds_to_run = [args.fold]
    else:
        folds_to_run = range(1, config['training']['num_subjects'] + 1)

    results_list = []

    for subject_id in folds_to_run:
        model_path = os.path.join(
            get_checkpoint_dir(config),
            f'ckpt_fold-{subject_id:02d}.pth'
        )

        if not os.path.exists(model_path):
            print(f"Model not found for fold {subject_id}: {model_path}")
            continue

        print(f"\n=== Evaluating Fold {subject_id}: Subject {subject_id:02d} ===")

        results, report = evaluate_model(config, model_path, subject_id, device)

        if results is not None:
            print(f"Window-level Accuracy: {results['window_acc']:.4f}")
            print(f"Task-level Accuracy: {results['task_acc']:.4f}")
            print(f"Precision: {results['precision']:.4f}")
            print(f"Recall: {results['recall']:.4f}")
            print(f"F1 Score: {results['f1']:.4f}")
            print(f"AUC: {results['auc']:.4f}, AUPRC: {results['auprc']:.4f}")
            print(f"\nClassification Report:\n{report}")

            results_list.append(results)

    # Save results
    if results_list:
        result_dir = os.path.join(config['paths']['result'], config['name'])
        os.makedirs(result_dir, exist_ok=True)

        # Save as JSON
        with open(os.path.join(result_dir, 'evaluation_results.json'), 'w') as f:
            json.dump(results_list, f, indent=2)

        # Calculate overall metrics
        window_accs = [r['window_acc'] for r in results_list]
        task_accs = [r['task_acc'] for r in results_list]
        precisions = [r['precision'] for r in results_list]
        recalls = [r['recall'] for r in results_list]
        f1s = [r['f1'] for r in results_list]
        aucs = [r['auc'] for r in results_list]
        auprcs = [r['auprc'] for r in results_list]

        print("\n" + "="*50)
        print("Overall Evaluation Results")
        print("="*50)
        print(f"Window-level Accuracy: {np.mean(window_accs):.4f} ± {np.std(window_accs):.4f}")
        print(f"Task-level Accuracy: {np.mean(task_accs):.4f} ± {np.std(task_accs):.4f}")
        print(f"Precision: {np.mean(precisions):.4f} ± {np.std(precisions):.4f}")
        print(f"Recall: {np.mean(recalls):.4f} ± {np.std(recalls):.4f}")
        print(f"F1 Score: {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
        print(f"AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
        print(f"AUPRC: {np.mean(auprcs):.4f} ± {np.std(auprcs):.4f}")

        print(f"\nResults saved to {result_dir}/")


if __name__ == "__main__":
    main()
