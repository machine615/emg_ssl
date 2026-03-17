"""
Training script for 1D ResNet with Leave-One-Subject-Out (LOSO) cross-validation
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, roc_auc_score, average_precision_score
)

from model.resnet1d import ResNet1D
from utils import (
    load_subject_data, load_all_subject_data,
    create_dataloader, predict, aggregate_by_task, get_task_labels,
    AverageMeter, compute_metrics, get_checkpoint_dir, save_checkpoint,
    setup_logger
)


def parse_args():
    parser = argparse.ArgumentParser(description='1D ResNet LOSO Training')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--gpu', type=str, default='0', help='GPU device ID')
    parser.add_argument('--resume', action='store_true', help='Resume from checkpoint')
    parser.add_argument('--fold', type=int, default=None, help='Run specific fold (default: run all folds)')
    return parser.parse_args()


def train_epoch(model, dataloader, criterion, optimizer, device, writer=None, global_step=0):
    """Train for one epoch"""
    model.train()
    losses = AverageMeter()
    correct = 0
    total = 0

    for X_batch, Y_batch in dataloader:
        X_batch = X_batch.to(device)
        Y_batch = Y_batch.to(device)

        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, Y_batch)
        loss.backward()
        optimizer.step()

        losses.update(loss.item(), X_batch.size(0))
        preds = outputs.argmax(dim=1)
        correct += preds.eq(Y_batch).sum().item()
        total += Y_batch.size(0)
        global_step += 1

        if writer:
            writer.add_scalar('train/loss_step', loss.item(), global_step)

    return losses.avg, correct / total * 100, global_step


def train_loso_fold(config, all_data, test_subject, device, fold, resume=False, logger=None, writer=None):
    """Train one LOSO fold"""
    # Prepare training data (all subjects except test_subject)
    train_X_list = []
    train_Y_list = []
    train_ids_list = []

    for subject_id in range(1, config['training']['num_subjects'] + 1):
        if subject_id == test_subject:
            continue
        subject_data = all_data[subject_id]
        train_X_list.append(subject_data['X'])
        train_Y_list.append(subject_data['Y'])
        train_ids_list.append(subject_data['task_ids'])

    train_X = np.concatenate(train_X_list, axis=0)
    train_Y = np.concatenate(train_Y_list, axis=0)

    # Prepare test data
    test_subject_data = all_data[test_subject]
    test_X = test_subject_data['X']
    test_Y = test_subject_data['Y']
    test_ids = test_subject_data['task_ids']

    # Create data loaders (no validation set)
    train_loader = create_dataloader(
        train_X, train_Y,
        config['training']['batch_size'], shuffle=True
    )

    # Initialize model
    model = ResNet1D(
        in_channels=config['model']['input_channels'],
        num_classes=config['model']['num_classes'],
        dropout=config['model']['dropout']
    ).to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
        betas=(
            config['training']['adam_beta1'],
            config['training']['adam_beta2']
        )
    )

    # Learning rate scheduler
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config['training']['epochs'],
        eta_min=config['training']['learning_rate'] * 0.01
    )

    # Checkpoint path
    checkpoint_dir = get_checkpoint_dir(config)
    checkpoint_path = os.path.join(checkpoint_dir, f'ckpt_fold-{fold:02d}.pth')

    start_epoch = 0

    # Resume from checkpoint
    if resume and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint.get('epoch', 0)
        logger.info(f"Resumed from epoch {start_epoch}")

    # Training loop
    global_step = 0
    for epoch in range(start_epoch, config['training']['epochs']):
        train_loss, train_acc, global_step = train_epoch(
            model, train_loader, criterion, optimizer, device,
            writer=writer, global_step=global_step
        )
        scheduler.step()

        # Tensorboard: per-epoch metrics
        if writer:
            writer.add_scalar('train/loss_epoch', train_loss, epoch + 1)
            writer.add_scalar('train/acc_epoch', train_acc, epoch + 1)
            writer.add_scalar('train/lr', scheduler.get_last_lr()[0], epoch + 1)

        logger.info(f"  Epoch {epoch + 1}/{config['training']['epochs']} done | "
                   f"Loss: {train_loss:.4f} | Acc: {train_acc:.2f}% | LR: {scheduler.get_last_lr()[0]:.6f}")

        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            save_checkpoint(model, optimizer, epoch + 1, train_loss, config, fold,
                          scheduler_state_dict=scheduler.state_dict())

    # Save final model
    save_checkpoint(model, optimizer, config['training']['epochs'], train_loss, config, fold,
                   scheduler_state_dict=scheduler.state_dict())

    # Test predictions
    test_probs = predict(model, test_X, device)

    # Aggregate by task (majority voting)
    task_probs = aggregate_by_task(test_probs, test_ids)
    task_labels = get_task_labels(test_Y, test_ids)

    # Calculate task-level predictions
    task_preds = {}
    for task in task_probs.keys():
        task_preds[task] = np.argmax(task_probs[task])

    # Calculate metrics at task level
    sorted_tasks = sorted(task_preds.keys())
    task_pred_list = [task_preds[t] for t in sorted_tasks]
    task_label_list = [task_labels[t] for t in sorted_tasks]

    task_acc = accuracy_score(task_label_list, task_pred_list)

    # Window-level accuracy
    test_preds = np.argmax(test_probs, axis=1)
    window_acc = accuracy_score(test_Y, test_preds)

    # Precision, Recall, F1
    precision, recall, f1, _ = precision_recall_fscore_support(
        task_label_list, task_pred_list, average='macro', zero_division=0
    )

    # AUC and AUPRC - compute at window level
    try:
        n_classes = test_probs.shape[1]
        if len(np.unique(test_Y)) > 1:
            # One-hot encode labels for multi-class
            from sklearn.preprocessing import label_binarize
            test_Y_onehot = label_binarize(test_Y, classes=list(range(n_classes)))
            auc = roc_auc_score(test_Y_onehot, test_probs, multi_class='ovr')
            auprc = average_precision_score(test_Y_onehot, test_probs, average='macro')
        else:
            auc = 0.0
            auprc = 0.0
    except:
        auc = 0.0
        auprc = 0.0

    # Confusion matrix
    conf_matrix = confusion_matrix(task_label_list, task_pred_list, labels=list(range(10)))

    results = {
        'test_subject': test_subject,
        'task_acc': task_acc,
        'window_acc': window_acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'auprc': auprc,
        'confusion_matrix': conf_matrix.tolist()
    }

    # Tensorboard: test metrics
    if writer:
        writer.add_scalar('test/task_acc', task_acc, fold)
        writer.add_scalar('test/window_acc', window_acc, fold)
        writer.add_scalar('test/precision', precision, fold)
        writer.add_scalar('test/recall', recall, fold)
        writer.add_scalar('test/f1', f1, fold)

    return results


def main():
    args = parse_args()

    # Load configuration
    with open(args.config, 'r') as f:
        config = json.load(f)

    # Setup logger
    logger, log_file = setup_logger('train')

    # Set GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    logger.info(f"Config: {config['name']}")
    logger.info(f"Device: {device}")
    logger.info(f"Batch size: {config['training']['batch_size']}, LR: {config['training']['learning_rate']}, Epochs: {config['training']['epochs']}")

    # Load all data
    logger.info("Loading data...")
    all_data = load_all_subject_data(
        config['paths']['data'],
        num_subjects=config['training']['num_subjects']
    )
    logger.info(f"Loaded data for {len(all_data)} subjects")

    # Determine folds to run
    if args.fold is not None:
        folds_to_run = [args.fold]
        logger.info(f"Running single fold: {args.fold}")
    else:
        folds_to_run = range(1, config['training']['num_subjects'] + 1)
        logger.info(f"Running all {config['training']['num_subjects']} folds")

    # Initialize results file
    results_dir = os.path.join(config['paths']['result'], config['name'])
    os.makedirs(results_dir, exist_ok=True)
    fold_results_path = os.path.join(results_dir, 'fold_results.txt')
    if not os.path.exists(fold_results_path):
        with open(fold_results_path, 'w') as f:
            f.write("fold\ttask_acc\twindow_acc\tprecision\trecall\tf1\tauc\tauprc\n")

    # Tensorboard base directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    tb_base_dir = os.path.join('/home/maxinyi/EMG_ssl/logs/tensorboard', config['name'], timestamp)
    logger.info(f"Tensorboard log dir: {tb_base_dir}")

    all_results = []

    # LOSO cross-validation
    for test_subject in folds_to_run:
        fold = test_subject
        logger.info(f"{'='*50}")
        logger.info(f"Training Fold {fold}: Test Subject {test_subject:02d}")
        logger.info(f"{'='*50}")

        # Create tensorboard writer for this fold
        writer = SummaryWriter(log_dir=os.path.join(tb_base_dir, f'fold_{fold:02d}'))

        results = train_loso_fold(config, all_data, test_subject, device, fold, resume=args.resume, logger=logger, writer=writer)

        writer.close()

        logger.info(f"  Task-level Accuracy: {results['task_acc']:.4f}")
        logger.info(f"  Window-level Accuracy: {results['window_acc']:.4f}")
        logger.info(f"  Precision: {results['precision']:.4f}")
        logger.info(f"  Recall: {results['recall']:.4f}")
        logger.info(f"  F1 Score: {results['f1']:.4f}")
        logger.info(f"  AUC: {results['auc']:.4f}, AUPRC: {results['auprc']:.4f}")

        all_results.append(results)

        # Save fold result immediately
        with open(fold_results_path, 'a') as f:
            f.write(f"{fold}\t{results['task_acc']:.4f}\t{results['window_acc']:.4f}\t"
                   f"{results['precision']:.4f}\t{results['recall']:.4f}\t{results['f1']:.4f}\t"
                   f"{results['auc']:.4f}\t{results['auprc']:.4f}\n")

    # Save all results as JSON
    with open(os.path.join(results_dir, 'all_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)

    # Calculate and print overall metrics
    task_accs = [r['task_acc'] for r in all_results]
    window_accs = [r['window_acc'] for r in all_results]
    precisions = [r['precision'] for r in all_results]
    recalls = [r['recall'] for r in all_results]
    f1s = [r['f1'] for r in all_results]
    aucs = [r['auc'] for r in all_results]
    auprcs = [r['auprc'] for r in all_results]

    logger.info("="*50)
    logger.info("Overall Results (LOSO Cross-Validation)")
    logger.info("="*50)
    logger.info(f"Task-level Accuracy: {np.mean(task_accs):.4f} ± {np.std(task_accs):.4f}")
    logger.info(f"Window-level Accuracy: {np.mean(window_accs):.4f} ± {np.std(window_accs):.4f}")
    logger.info(f"Precision: {np.mean(precisions):.4f} ± {np.std(precisions):.4f}")
    logger.info(f"Recall: {np.mean(recalls):.4f} ± {np.std(recalls):.4f}")
    logger.info(f"F1 Score: {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
    logger.info(f"AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    logger.info(f"AUPRC: {np.mean(auprcs):.4f} ± {np.std(auprcs):.4f}")

    # Save summary
    summary = {
        'task_acc': f"{np.mean(task_accs):.4f} ± {np.std(task_accs):.4f}",
        'window_acc': f"{np.mean(window_accs):.4f} ± {np.std(window_accs):.4f}",
        'precision': f"{np.mean(precisions):.4f} ± {np.std(precisions):.4f}",
        'recall': f"{np.mean(recalls):.4f} ± {np.std(recalls):.4f}",
        'f1': f"{np.mean(f1s):.4f} ± {np.std(f1s):.4f}",
        'auc': f"{np.mean(aucs):.4f} ± {np.std(aucs):.4f}",
        'auprc': f"{np.mean(auprcs):.4f} ± {np.std(auprcs):.4f}"
    }
    with open(os.path.join(results_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Results saved to {results_dir}/")


if __name__ == "__main__":
    main()
