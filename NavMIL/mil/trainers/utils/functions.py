import glob
import json
import math
import os
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import yaml
from skimage import exposure, io, img_as_ubyte, transform
from sklearn.metrics import precision_score, recall_score, confusion_matrix
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score, f1_score, accuracy_score
from tabulate import tabulate


def get_train_valid_hook_dict(hook, split, metrics):
    BAG_METRICS = [
        'loss',
        'aucs_0',
        'accuracy',
        'f1s_0',
        'loss',
        'thresholds_optimal_0',
    ]
    PATCH_METRICS = [
        'feat_aucs_0',
        'feat_f1s_0',
        'feats_thresholds_optimal_0',
    ]
    if split == 'train':
        BAG_METRICS.remove('thresholds_optimal_0')
        PATCH_METRICS.remove('feats_thresholds_optimal_0')

    splits_with_stages = [split, f'{split}*macro', f'{split}*micro', f'{split}*itc']

    new_metrics = {}
    for metric in [*BAG_METRICS, *PATCH_METRICS]:
        for cur_split in splits_with_stages:
            old_name = f'{cur_split}/epoch_{metric}'
            new_name = f'tmp1/{cur_split}/{hook}_{metric}'
            try:
                new_metrics[new_name] = metrics[old_name]
            except KeyError:
                continue
    return new_metrics


def pretty_print(d: dict):
    print(yaml.dump(d, allow_unicode=True, default_flow_style=False))


def print_table(data_dict):
    table_data = [(key, value) for key, value in data_dict.items()]
    table = tabulate(table_data, headers=["Attribute", "Value"], tablefmt="grid")
    print(table)


def init_with(init_fn):
    def weight_init(m):
        if isinstance(m, (nn.Linear, nn.Conv1d)):
            init_fn(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    return weight_init


WEIGHT_INITS = {
    'xavier_uniform': init_with(nn.init.xavier_uniform_),
    'trunc_normal': init_with(nn.init.trunc_normal_),
    'orthogonal': init_with(nn.init.orthogonal_),
}


def init_with_constant(val):
    def weight_init(m):
        if isinstance(m, nn.Linear):
            nn.init.constant_(m.weight, val)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    return weight_init


def init_with_inverse_sqrt_fan_in():
    def weight_init(m):
        if isinstance(m, nn.Linear):
            fan_in = m.in_features
            nn.init.constant_(m.weight, 1.0 / math.sqrt(fan_in))
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    return weight_init


def multi_label_accuracy(pred: np.ndarray, label: np.ndarray) -> float:
    assert pred.shape == label.shape and pred.shape[1] == 3, "Input arrays must have shape (N, 3)"

    pred_class_4 = (pred.sum(axis=1) == 0)
    label_class_4 = (label.sum(axis=1) == 0)

    correct = (pred == label).sum(axis=1)
    correct += (pred_class_4 == label_class_4)

    accuracy = correct.mean() / 4.0
    return accuracy


def multi_label_roc(
        labels,
        predictions,
        num_classes,
        for_feats=False,
        optimal_threshold='0.5',
):
    thresholds_optimal = []
    aucs = []
    f1_scores = []
    accuracy_scores = []

    if len(predictions.shape) == 1 and not for_feats:
        predictions = predictions[:, None]

    for c in range(0, num_classes):
        if for_feats:
            label = labels
            prediction = predictions
        else:
            label = labels[:, c]
            prediction = predictions[:, c]
        try:
            fpr, tpr, threshold = roc_curve(label, prediction, pos_label=1)

            if optimal_threshold == 'dsmil':
                _, _, threshold_optimal = optimal_thresh(fpr, tpr, threshold)
            elif optimal_threshold == '0.5':
                threshold_optimal = 0.5
            else:
                raise NotImplementedError()

            c_auc = roc_auc_score(label, prediction)
            binary_feat_prediction = np.where(prediction >= threshold_optimal, 1, 0)
            f1 = f1_score(label, np.where(prediction >= optimal_thresh(fpr, tpr, threshold)[2], 1, 0))
            acc = accuracy_score(label, binary_feat_prediction)

            aucs.append(c_auc)
            f1_scores.append(f1)
            accuracy_scores.append(acc)
            thresholds_optimal.append(threshold_optimal)

        except ValueError as e:
            # Debugging: Catch and log the error with context
            print(f"Error in class {c}: {e}")
            print(f"  Labels: {label}")
            print(f"  Predictions: {prediction}")
            if for_feats:
                print(f"\n\nClass {c}:")
                print(f"  Label shape: {label.shape}, Prediction shape: {prediction.shape}")
                print(f"  Labels (unique): {np.unique(label)}")
                print(f"  Predictions (min, max): {prediction.min()}, {prediction.max()}")
            unique_predictions = np.unique(predictions)
            for pred in unique_predictions:
                label_subset = labels[predictions == pred]
                if len(np.unique(label_subset)) > 1:
                    print(f"Tied score {pred} has conflicting labels: {np.unique(label_subset)}")
            print(f"Number of positives: {np.sum(labels == 1)}")
            print(f"Number of negatives: {np.sum(labels == 0)}")
            fpr, tpr, thresholds_dbg = roc_curve(labels, predictions)
            for i in range(1, len(fpr)):
                if fpr[i] < fpr[i - 1]:  # Check if FPR decreases
                    print(f"Non-monotonic FPR at index {i}: {fpr[i - 1]} -> {fpr[i]}")
                    print(f"Thresholds: {thresholds_dbg[i - 1]} -> {thresholds_dbg[i]}")
                    break
            raise

    return aucs, thresholds_optimal, f1_scores, accuracy_scores


def optimal_thresh(fpr, tpr, thresholds, p=0):
    loss = (fpr - tpr) - p * tpr / (fpr + tpr + 1)
    idx = np.argmin(loss, axis=0)
    return fpr[idx], tpr[idx], thresholds[idx]


def acc_optimal_thresh(fpr, tpr, thresholds, p=0.5):
    # p = 0.5 -> balanced dataset
    accuracies = []
    for i in range(len(thresholds)):
        tn_rate = 1 - fpr[i]
        tp_rate = tpr[i]
        accuracy = p * tp_rate + (1 - p) * tn_rate
        accuracies.append(accuracy)

    max_index = accuracies.index(max(accuracies))
    best_threshold = thresholds[max_index]
    return best_threshold


def replace_key_names(d: dict, old_term: str, new_term: str):
    """
    Returns a new dict, where all the occurrences of the `old_term` is replaced with `new_term`
    """
    new_d = {}
    for old_key, value in d.items():
        new_key = old_key.replace(old_term, new_term)
        new_d[new_key] = value
    return new_d


def delete_files_for_epoch(base_dir, epoch):
    try:
        os.remove(os.path.join(base_dir, f'{epoch}.pth'))
    except FileNotFoundError as e:
        pass
    try:
        os.remove(os.path.join(base_dir, f'lambda_parameter_{epoch}'))
    except FileNotFoundError as e:
        pass
    try:
        os.remove(os.path.join(base_dir, f'thresholds_{epoch}.txt'))
    except FileNotFoundError as e:
        pass


class NumpyFloatValuesEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.float32):
            return str(obj)
        return json.JSONEncoder.default(self, obj)


def compute_pos_weight(labels):
    """
    A utility function to use a weighted version of BinaryCrossEntropy loss
    for unbalanced datasets (Musk1, Musk2, Elephant, Tiger, Fox).
    """
    pos_count = 0
    for label in labels:
        pos_count = pos_count + np.clip(label, 0, 1)
    return (len(labels) - pos_count) / pos_count


def pairwise_sum_fast(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    next_pow2 = 1 << (n - 1).bit_length()
    if n != next_pow2:
        pad = next_pow2 - n
        x = torch.cat([x, x.new_zeros(pad, dtype=x.dtype, device=x.device)], dim=0)

    while x.numel() > 1:
        x = x.view(-1, 2).sum(dim=1)
    return x.squeeze(0)


def fast_stable_smooth_max_with_pairwise_sum(ins_prediction: torch.Tensor, beta: float) -> torch.Tensor:
    """
    Computes a numerically stable smooth max using softmax and pairwise summation.

    Args:
        ins_prediction (torch.Tensor): Input tensor (1D).
        beta (float): Smoothness parameter.

    Returns:
        torch.Tensor: Smooth maximum value (scalar).
    """
    ins_prediction = ins_prediction.squeeze(1)

    device = ins_prediction.device
    dtype = ins_prediction.dtype

    # Stabilize softmax by subtracting max
    max_val = ins_prediction.max()
    shifted = ins_prediction - max_val
    weights = torch.softmax(beta * shifted, dim=0)

    weighted_values = ins_prediction * weights
    smooth_max = pairwise_sum_fast(weighted_values)

    return smooth_max


def generalized_mean_stable(x, p):
    """
    Fully PyTorch implementation of the generalized (power) mean using logsumexp for stability.
    """
    x = x.view(-1)
    p_tensor = torch.as_tensor(p, dtype=x.dtype, device=x.device)
    # Ensure x > 0 to avoid log-domain error
    if torch.any(x <= 0):
        raise ValueError("All elements of x must be positive for generalized mean.")

    plogx = p_tensor * torch.log(x)
    log_sum_exp = torch.logsumexp(plogx, dim=0)
    log_n = torch.log(torch.tensor(x.numel(), dtype=x.dtype, device=x.device))
    log_mean = log_sum_exp - log_n

    return torch.exp(log_mean / p_tensor)
