"""
Utility functions for training and evaluation
"""

import os
import sys
import logging
from datetime import datetime
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix


class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def get_log_dir(log_base_dir='/home/maxinyi/EMG_ssl/logs'):
    """Get log directory and create if not exists"""
    os.makedirs(log_base_dir, exist_ok=True)
    return log_base_dir


def setup_logger(name, log_base_dir='/home/maxinyi/EMG_ssl/logs'):
    """Setup logger with file handler and console handler"""
    log_dir = get_log_dir(log_base_dir)

    # Create log file with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'{timestamp}.log')

    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Clear existing handlers
    logger.handlers.clear()

    # File handler
    file_handler = logging.FileHandler(log_file, mode='a')
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(levelname)s - %(message)s')
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    logger.info(f"Log file: {log_file}")

    return logger, log_file


def get_checkpoint_dir(config):
    """Get checkpoint directory path"""
    return os.path.join(config['paths']['checkpoint'], config['name'])


def save_checkpoint(model, optimizer, epoch, loss, config, fold, scheduler_state_dict=None):
    """Save model checkpoint"""
    ckpt_dir = get_checkpoint_dir(config)
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f'ckpt_fold-{fold:02d}.pth')

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'config': config
    }
    if scheduler_state_dict is not None:
        checkpoint['scheduler_state_dict'] = scheduler_state_dict

    torch.save(checkpoint, ckpt_path)


def load_subject_data(data_dir, subject_id, session):
    """Load data for a specific subject and session"""
    filename = f"subject{subject_id:02d}_session{session}.npy"
    filepath = os.path.join(data_dir, filename)
    if os.path.exists(filepath):
        data = np.load(filepath, allow_pickle=True).item()
        return data['X'], data['Y'], data['task_ids']
    return None, None, None


def load_all_subject_data(data_dir, num_subjects=20):
    """Load all subjects data"""
    all_data = {}
    for subject_id in range(1, num_subjects + 1):
        subject_data = {}
        for session in [1, 2]:
            X, Y, task_ids = load_subject_data(data_dir, subject_id, session)
            if X is not None:
                if 'X' not in subject_data:
                    subject_data['X'] = X
                    subject_data['Y'] = Y
                    subject_data['task_ids'] = task_ids
                else:
                    subject_data['X'] = np.concatenate([subject_data['X'], X], axis=0)
                    subject_data['Y'] = np.concatenate([subject_data['Y'], Y], axis=0)
                    subject_data['task_ids'] = np.concatenate([subject_data['task_ids'], task_ids], axis=0)
        all_data[subject_id] = subject_data
    return all_data


def create_dataloader(X, Y, batch_size, shuffle=True, num_workers=0):
    """Create DataLoader from numpy arrays"""
    X_tensor = torch.FloatTensor(X)
    Y_tensor = torch.LongTensor(Y)

    dataset = TensorDataset(X_tensor, Y_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)

    return loader


def predict(model, X, device, batch_size=512):
    """Get predictions and probabilities"""
    model.eval()
    X_tensor = torch.FloatTensor(X)
    dataset = TensorDataset(X_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_probs = []

    with torch.no_grad():
        for (X_batch,) in loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            probs = outputs.cpu().numpy()
            all_probs.append(probs)

    return np.concatenate(all_probs, axis=0)


def aggregate_by_task(probabilities, task_ids):
    """Aggregate predictions by task using majority voting (average probabilities)"""
    unique_tasks = np.unique(task_ids)
    task_probs = {}

    for task in unique_tasks:
        mask = task_ids == task
        task_probs[task] = probabilities[mask].mean(axis=0)

    return task_probs


def get_task_labels(Y, task_ids):
    """Get the ground truth label for each task"""
    unique_tasks = np.unique(task_ids)
    task_labels = {}

    for task in unique_tasks:
        mask = task_ids == task
        labels = Y[mask]
        task_labels[task] = labels[0]

    return task_labels


def compute_metrics(labels, preds, probs=None):
    """Compute classification metrics"""
    metrics = {
        'accuracy': accuracy_score(labels, preds)
    }

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average='macro', zero_division=0
    )
    metrics['precision'] = precision
    metrics['recall'] = recall
    metrics['f1'] = f1

    return metrics
