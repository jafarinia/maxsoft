# import cProfile
import copy
import multiprocessing as mp
import os
# import pstats
import sys
from collections import defaultdict
from typing import Tuple, Optional
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
# from lightly.utils.scheduler import CosineWarmupScheduler
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score, recall_score
from torch.nn.modules.loss import _Loss
from torch.utils.data import DataLoader
from .utils import metrics
from .utils.constants import (
    DATASETS_PATH,
    ROC_PATH,
    MIL_DATASETS
)
from .utils.functions import (
    WEIGHT_INITS,
    init_with_constant,
    init_with_inverse_sqrt_fan_in,
    replace_key_names, compute_pos_weight,
    multi_label_roc,
    multi_label_accuracy,
)
from ..data import HistoDataset



def feat_metrics_available(dataloader, args=None):
    if args is not None:
        if args.dataset == 'sicap-mil':
            return False
        if args.dataset in MIL_DATASETS:
            return False
        if args.dataset == 'tcga':
            return False
    dataset: HistoDataset = dataloader.dataset
    return dataset.feat_labels_available


class Trainer:
    def __init__(self, args):
        self.args = args
        self.milnet = self._get_milnet()
        self._load_init_weights()
        self.__is_criterion_set = False
        self.criterion = self._get_criterion()
        self.optimizer = self._get_optimizer()
        self.scheduler = self._get_scheduler()
        self.train_metrics_disabled = False,

    def _get_milnet(self) -> nn.Module:
        raise NotImplementedError

    def _get_criterion(self) -> Optional[_Loss]:
        self.__is_criterion_set = not (
                self.args.dataset in MIL_DATASETS and
                self.args.arch not in ['abmil-gated']
        )
        if self.args.criterion == 'cross_entropy_no_sigmoid':
            return nn.BCELoss()
        return nn.BCEWithLogitsLoss()

    def _get_optimizer(self) -> optim.Optimizer:
        print(
            f'Optimizer {self.args.optimizer} '
            f'with lr={self.args.lr}, wd={self.args.weight_decay}'
        )

        if self.args.optimizer == 'adamw':
            print(f'AdamW betas: {self.args.betas[0], self.args.betas[1]}')
            return torch.optim.AdamW(
                params=self.milnet.parameters(),
                lr=self.args.lr,
                betas=(self.args.betas[0], self.args.betas[1]),
                weight_decay=self.args.weight_decay
            )

    def _get_scheduler(self):
        if self.args.scheduler == 'cosine':
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer=self.optimizer,
                T_max=self.args.num_epochs,
                eta_min=self.args.eta_min
            )
        else:
            print(f'Scheduler set to None')
            return None

    def _load_init_weights(self):
        if self.args.weight_init_file is not None:
            self.milnet.load_state_dict(torch.load(self.args.weight_init_file), strict=True)
            print(f'Loaded weights from {self.args.weight_init_file}')
            print(
                f'Ignored --weight_init__weight_init_i__weight_init_b={self.args.weight_init__weight_init_i__weight_init_b}')
            return

        if all(weight == 'none' for weight in self.args.weight_init__weight_init_i__weight_init_b):
            return

        try:
            specified_archs = [
                'dsmil',
            ]
            if self.args.arch in specified_archs:
                weight_init_i_part = WEIGHT_INITS[self.args.weight_init__weight_init_i__weight_init_b[1]]
                weight_init_b_part = WEIGHT_INITS[self.args.weight_init__weight_init_i__weight_init_b[2]]
                # ------------------------------
                self.milnet.i_classifier.apply(weight_init_i_part)
                self.milnet.b_classifier.apply(weight_init_b_part)
                # ------------------------------
            else:
                if self.args.arch not in []:
                    self.milnet.apply(WEIGHT_INITS[self.args.weight_init__weight_init_i__weight_init_b[0]])

        except KeyError:
            weight_init = self.args.weight_init__weight_init_i__weight_init_b[0]
            if weight_init.startswith('constant_'):
                value_str = weight_init.split('constant_')[1]
                if value_str.replace('.', '').isdigit():
                    val = float(value_str)
                    self.milnet.apply(init_with_constant(val=val))
                elif value_str == 'inverse_sqrt_fan_in':
                    self.milnet.apply(init_with_inverse_sqrt_fan_in())

            elif weight_init is not None:
                raise Exception(
                    f'Weight init not found. '
                    f'Given: {self.args.weight_init__weight_init_i__weight_init_b[0]}, '
                    f'Have: {WEIGHT_INITS.keys()} '
                )

    # @profile
    def valid(
            self,
            dataloader: DataLoader,
            predefined_thresholds_optimal=None,
            predefined_feats_thresholds_optimal=None,
            mode='valid',
    ):
        isTest = (mode != 'valid')
        self.milnet.eval()

        num_bags = len(dataloader)

        group_indices = defaultdict(list)

        losses = []
        total_loss = 0

        bag_labels = []
        bag_predictions = []
        patch_labels = []
        patch_predictions = []

        # for calibration metrics
        if isTest and self.args.dataset in ['camelyon16', 'camelyon17', 'sicap-mil', 'tcga']:
            self._calibration_cal(dataloader)

        with torch.no_grad():
            all_slide_names = []
            for i, [batch] in enumerate(dataloader):

                bag_label, bag_feats, bag_patch_labels, bag_patch_positions, slide_name = batch

                all_slide_names.append(slide_name)
                bag_labels.append(bag_label.numpy())
                patch_labels.append(bag_patch_labels)

                bag_label = bag_label.cuda().unsqueeze(0)
                bag_feats = bag_feats.cuda().unsqueeze(0)

                bag_prediction, loss, attentions = self._run_model(bag_feats, bag_label)

                total_loss = total_loss + loss.item()
                step_validation_metrics = {
                    'step_valid_bag_loss': loss.item()
                }
                losses.append(loss.item())

                sys.stdout.write('\r Testing bag [%d/%d] bag loss: %.4f' % (i, num_bags, loss.item()))

                bag_predictions.extend([bag_prediction])
                if feat_metrics_available(dataloader, self.args):
                    patch_predictions.append(attentions)  # +

        bag_labels = np.array(bag_labels)
        bag_predictions = np.array(bag_predictions)
        accuracy, auc_scores, thresholds_optimal, f1_scores, accuracy_scores = \
            self._calc_metrics(bag_labels, bag_predictions, predefined_thresholds_optimal)

        feats_accuracy, feats_auc_scores, feats_thresholds_optimal, feats_f1_scores = None, None, None, None
        if feat_metrics_available(dataloader, self.args):
            patch_labels = np.array(patch_labels, dtype=object)  # convert a list of lists to a flat list
            patch_predictions = np.array(patch_predictions, dtype=object)

            patch_labels_flat = np.concatenate(patch_labels)
            patch_predictions_flat = np.concatenate(patch_predictions)

            feats_accuracy, feats_auc_scores, feats_thresholds_optimal, feats_f1_scores = \
                self._calc_feats_metrics(patch_labels_flat, patch_predictions_flat, predefined_feats_thresholds_optimal)

        res = {
            'epoch_valid_loss': total_loss / num_bags,
            'epoch_valid_accuracy': accuracy,
            'epoch_valid_aucs': auc_scores,
            'epoch_valid_f1s': f1_scores,
            'epoch_valid_feat_aucs': feats_auc_scores,
            'epoch_valid_feat_f1s': feats_f1_scores,
            'epoch_valid_thresholds_optimal': thresholds_optimal,
            'epoch_valid_feats_thresholds_optimal': feats_thresholds_optimal,
        }
        return res

    def train(
            self,
            dataloader: DataLoader,
            cur_epoch=None,
            valid_threshold=None,
            valid_feat_threshold=None,
    ):
        if hasattr(dataloader.sampler, 'set_epoch'):
            dataloader.sampler.set_epoch(cur_epoch)

        should_calc_feat_metrics = (
                self.args.log_train_patch_metrics and feat_metrics_available(dataloader, self.args)
        )

        self.milnet.train()
        num_bags = len(dataloader)

        dataloader.dataset: HistoDataset

        group_indices = defaultdict(list)

        losses = []
        total_loss = 0

        bag_labels = []
        bag_predictions = []
        patch_labels = []
        patch_predictions = []

        if not self.__is_criterion_set:
            pos_weight = torch.tensor(compute_pos_weight(dataloader.dataset.all_labels), device='cuda')
            self.criterion = nn.BCEWithLogitsLoss(pos_weight)
            self.__is_criterion_set = True

        for i, [batch] in enumerate(dataloader):

            bag_label, bag_feats, bag_patch_labels, bag_patch_positions, slide_name = batch

            bag_labels.append(bag_label.numpy())
            patch_labels.append(bag_patch_labels)

            # ------------------------
            bag_label = bag_label.cuda().unsqueeze(0)
            bag_feats = bag_feats.cuda().unsqueeze(0)
            # ------------------------

            bag_prediction, loss, attentions = self._run_model(bag_feats, bag_label)
            loss /= self.args.accum_iter  # for accum
            loss.backward()
            # -------------------------
            step = num_bags * (cur_epoch - 1) + i
            self._after_run_model_in_training_mode(step=step, num_bags=num_bags, batch_idx=i)
            # -------------------------
            total_loss = total_loss + loss.item() * self.args.accum_iter  # * self.args.accum_iter is for accum
            # -------------------------
            step_train_metrics = {
                'step_train_bag_loss': loss.item() * self.args.accum_iter
            }  # * self.args.accum_iter is for accum
            losses.append(loss.item() * self.args.accum_iter)

            sys.stdout.write(
                '\r Training bag [%d/%d] bag loss: %.4f' % (i, num_bags, loss.item() * self.args.accum_iter)
            )  # * self.args.accum_iter is for accum

            with torch.no_grad():
                bag_predictions.extend([bag_prediction])
                if feat_metrics_available(dataloader, self.args):
                    patch_predictions.append(attentions)

        bag_labels = np.array(bag_labels)
        bag_predictions = np.array(bag_predictions)

        if self.train_metrics_disabled:
            return {
                'epoch_train_loss': total_loss / num_bags,
            }
        else:
            accuracy, auc_scores, thresholds_optimal, f1_scores, accuracy_scores = self._calc_metrics(
                bag_labels, bag_predictions)

            feats_accuracy, feats_auc_scores, feats_f1_scores = None, None, None
            if should_calc_feat_metrics:
                patch_labels = np.array(patch_labels, dtype=object)
                patch_predictions = np.array(patch_predictions, dtype=object)

                patch_labels_flat = np.concatenate(patch_labels)
                patch_predictions_flat = np.concatenate(patch_predictions)

                feats_accuracy, feats_auc_scores, feats_thresholds_optimal, feats_f1_scores = self._calc_feats_metrics(
                    patch_labels_flat, patch_predictions_flat)

            res = {
                'epoch_train_loss': total_loss / num_bags,
                'epoch_train_accuracy': accuracy,
                'epoch_train_aucs': auc_scores,
                'epoch_train_f1s': f1_scores,
                'epoch_train_feat_aucs': feats_auc_scores,
                'epoch_train_feat_f1s': feats_f1_scores,
            }

            return res

    def _calibration_cal(self, dataloader: DataLoader):
        self.milnet.eval()
        num_bags = len(dataloader)

        bag_labels = []
        patch_labels = []
        # ------------------
        softmaxes = np.zeros((num_bags, self.args.num_classes))
        with torch.no_grad():
            for i, [batch] in enumerate(dataloader):

                bag_label, bag_feats, bag_patch_labels, bag_patch_positions, slide_name = batch

                bag_labels.append(bag_label.numpy())
                patch_labels.append(bag_patch_labels)

                bag_label = bag_label.cuda().unsqueeze(0)
                bag_feats = bag_feats.cuda().unsqueeze(0)

                bag_prediction, loss, attentions = self._run_model(bag_feats, bag_label)

                if self.args.num_classes == 1:
                    softmaxes[i] = bag_prediction
                else:
                    for j in range(self.args.num_classes):
                        softmaxes[i, j] = bag_prediction[j]

        bag_labels = np.array(bag_labels)
        # --------------------------
        ece_criterion = metrics.ECELoss()
        # --------------------------
        ece_error = ece_criterion.loss(softmaxes, bag_labels, 0.5, n_bins=self.args.bins, logits=False)

    def test(
            self,
            data,
            thresholds_optimal,
            feats_thresholds_optimal,
    ):
        res = self.valid(data, predefined_thresholds_optimal=thresholds_optimal,
                         predefined_feats_thresholds_optimal=feats_thresholds_optimal,
                         mode='test')  # solved
        res = replace_key_names(d=res, old_term='valid', new_term='test')
        return res

    def _run_model(self, bag_feats, bag_label) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def _after_run_model_in_training_mode(self, step, num_bags, batch_idx):
        if self.args.clip_grad is not None:
            torch.nn.utils.clip_grad_norm_(self.milnet.parameters(), max_norm=self.args.clip_grad)

        if ((batch_idx + 1) % self.args.accum_iter == 0) or (batch_idx + 1 == num_bags):
            self.optimizer.step()
            self.optimizer.zero_grad()

    def _calc_metrics(self, labels, predictions, predefined_thresh=None):
        assert len(labels) == len(predictions), \
            f"Number of predictions ({len(predictions)}) and labels ({len(labels)}) do not match"

        num_bags = len(labels)
        labels = np.array(labels)
        predictions = np.array(predictions)
        (
            auc_scores,
            thresholds_optimal,
            f1_scores,
            accuracy_scores
        ) = multi_label_roc(labels, predictions, self.args.num_classes, optimal_threshold=self.args.optimal_threshold)
        if self.args.dataset == 'sicap-mil':
            auc_scores = [sum(auc_scores) / len(auc_scores)]
            f1_scores = [sum(f1_scores) / len(f1_scores)]

            print(f'thresholds_optimal: {thresholds_optimal}')

        if predefined_thresh is not None and self.args.optimal_threshold == 'dsmil':
            thresholds_optimal = predefined_thresh

        if self.args.num_classes == 1:
            class_prediction_bag = copy.deepcopy(predictions)
            class_prediction_bag[predictions >= thresholds_optimal[0]] = 1
            class_prediction_bag[predictions < thresholds_optimal[0]] = 0
            predictions = class_prediction_bag
            labels = np.squeeze(labels)
        else:
            for i in range(self.args.num_classes):
                class_prediction_bag = copy.deepcopy(predictions[:, i])
                class_prediction_bag[predictions[:, i] >= thresholds_optimal[i]] = 1
                class_prediction_bag[predictions[:, i] < thresholds_optimal[i]] = 0
                predictions[:, i] = class_prediction_bag

        if self.args.dataset == 'sicap-mil':
            accuracy = multi_label_accuracy(predictions, labels)
        else:
            bag_score = 0
            for i in range(num_bags):
                bag_score += np.array_equal(labels[i], predictions[i])
            accuracy = bag_score / num_bags

        return accuracy, auc_scores, thresholds_optimal, f1_scores, accuracy_scores

    # @profile
    def _calc_feats_metrics(self, feats_labels, feats_predictions, predefined_thresh=None):
        auc_scores, thresholds_optimal, f1_scores, _ = multi_label_roc(feats_labels, feats_predictions,
                                                                       self.args.num_classes, for_feats=True,
                                                                       optimal_threshold=self.args.optimal_threshold)

        if predefined_thresh is not None and self.args.optimal_threshold == 'dsmil':
            thresholds_optimal = predefined_thresh

        accuracy = accuracy_score(
            feats_labels,
            (feats_predictions >= thresholds_optimal[0]).astype(int)
        )

        return accuracy, auc_scores, thresholds_optimal, f1_scores
