import json
import os
import time
import datetime
import numpy as np
import torch
from torchvision.transforms import Compose

from .data import (
    NavMILDataset,
    AugmentPerSlideDataset,
    AugmentPerPatchDataset,
    MILDataset,
    HistoDataLoaderFactory,
)
from .trainers import Trainer
from .trainers.utils.constants import (
    HISTOPATHOLOGY_DATASETS, MIL_DATASETS,
    SAVE_PATH
)
from .trainers.utils.functions import (
    print_table, replace_key_names, delete_files_for_epoch, get_train_valid_hook_dict,
    NumpyFloatValuesEncoder,
)


class Runner:
    def __init__(self, args, trainer: Trainer):
        self.args = args
        self.trainer = trainer
        self._set_dirs()

        self.train_data, self.valid_data, self.test_datas = self._get_dataloaders()

    def _set_dirs(self):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.save_path = os.path.join(SAVE_PATH, self.args.dataset, timestamp)
        os.makedirs(self.save_path, exist_ok=True)

    def _get_dataloaders(self):
        if self.args.dataset in HISTOPATHOLOGY_DATASETS:
            if self.args.additional_embeddings is not None:
                if self.args.aug == 'per_slide':
                    train_dataset_cls = AugmentPerSlideDataset
                elif self.args.aug == 'per_patch':
                    train_dataset_cls = AugmentPerPatchDataset
                else:
                    raise ValueError('Aug type unknown')
                valid_test_dataset_cls = NavMILDataset
            else:
                train_dataset_cls = NavMILDataset
                valid_test_dataset_cls = NavMILDataset

            transforms = None
            train_dataset = train_dataset_cls(
                self.args.dataset, self.args.embedding, 'train', self.args, transforms=transforms
            )
            valid_dataset = valid_test_dataset_cls(
                self.args.dataset, self.args.embedding, 'valid', self.args
            )

            test_datasets = [valid_test_dataset_cls(
                self.args.dataset, self.args.embedding, 'test', self.args)]

            if self.args.additional_embeddings is None:
                train_dataset.summarize()
                valid_dataset.summarize()
                test_datasets[0].summarize()

            print(
                f'Dataset Len'
                f' (Train: {len(train_dataset)})'
                f' (Valid: {len(valid_dataset)})'
                f' (Test: {len(test_datasets[0])})'
            )
            print(
                f'Dataset NumSlides'
                f' (Train: NumSlides: {train_dataset.num_slides})'
                f' (Valid: NumSlides: {valid_dataset.num_slides})'
                f' (Test: NumSlides: {test_datasets[0].num_slides})'
            )

        elif self.args.dataset in MIL_DATASETS:
            train_dataset = MILDataset(
                self.args.dataset,
                self.args.embedding,
                'train',
                self.args
            )
            valid_dataset = MILDataset(
                self.args.dataset,
                self.args.embedding,
                'valid',
                self.args
            )
            test_dataset = MILDataset(
                self.args.dataset,
                self.args.embedding,
                'test',
                self.args
            )
        else:
            raise ValueError(f'{self.args.dataset} not in [Histo{HISTOPATHOLOGY_DATASETS}, MIL{MIL_DATASETS}] datasets')

        train_dataloader = HistoDataLoaderFactory.create_dataloader(train_dataset, self.args.shuffle_slides,)
        valid_dataloader = HistoDataLoaderFactory.create_dataloader(valid_dataset, shuffle=False)

        test_dataloaders = []
        for test_dataset in test_datasets:
            test_dataloaders.append(HistoDataLoaderFactory.create_dataloader(test_dataset, shuffle=False))

        return train_dataloader, valid_dataloader, test_dataloaders

    def _log_initial_metrics(self):
        # print('self.valid_data:', self.valid_data)
        # raise Exception('vvvv')
        initial_metrics = self.trainer.valid(self.valid_data)  # solved
        print(f'\nInitial Metrics')
        print_table(initial_metrics)
        initial_metrics_file_path = os.path.join(self.save_path, f'initial_results.txt')
        with open(initial_metrics_file_path, 'w') as f:
            json.dump(initial_metrics, f, cls=NumpyFloatValuesEncoder)

    def _load_epoch_model(self, epoch: int):
        model_save_path = os.path.join(self.save_path, f'{epoch}.pth')
        log_save_path = os.path.join(self.save_path, f'thresholds_{epoch}.txt')
        lambda_parameter_save_path = os.path.join(self.save_path, f'lambda_parameter_{epoch}')

        self.trainer.milnet.load_state_dict(torch.load(model_save_path), strict=True)

        with open(log_save_path, 'r') as f:
            epoch_valid_metrics = json.load(f)
        thresholds_optimal = np.asarray(a=eval(epoch_valid_metrics['thresholds_optimal']), dtype=np.float32)
        report = f'Using thresholds_optimal: {thresholds_optimal}'

        feats_thresholds_optimal = epoch_valid_metrics['feats_thresholds_optimal']
        if feats_thresholds_optimal is not None:
            feats_thresholds_optimal = np.asarray(a=eval(feats_thresholds_optimal), dtype=np.float32)
            report += f' feats_thresholds_optimal: {feats_thresholds_optimal}'

        if hasattr(self.trainer, 'lambda_parameter'):
            report += f' lambda_parameter: {self.trainer.lambda_parameter}'
            self.trainer.lambda_parameter = torch.load(lambda_parameter_save_path)
        print(report)
        return thresholds_optimal, feats_thresholds_optimal

    def _save_epoch_model(
            self,
            thresholds_optimal: list,
            epoch: int,
            auc: float,
            feats_thresholds_optimal=None,
            report_prefix: str = None,
    ):
        model_save_path = os.path.join(self.save_path, f'{epoch}.pth')
        log_save_path = os.path.join(self.save_path, f'thresholds_{epoch}.txt')
        lambda_parameter_save_path = os.path.join(self.save_path, f'lambda_parameter_{epoch}')

        model_report = f'model saved at: {model_save_path}'
        torch.save(self.trainer.milnet.state_dict(), model_save_path)

        thresholds_report = f'threshold: {str(thresholds_optimal)}'
        with open(log_save_path, 'w') as f:
            json.dump({
                'auc': auc,
                'thresholds_optimal': str(thresholds_optimal),
                'feats_thresholds_optimal': str(
                    feats_thresholds_optimal
                ) if feats_thresholds_optimal is not None else None
            }, f)

        lambda_parameter_report = ''
        if hasattr(self.trainer, 'lambda_parameter'):
            lambda_parameter_report = f'lambda_parameter: {self.trainer.lambda_parameter}'
            torch.save(self.trainer.lambda_parameter, lambda_parameter_save_path)

        should_log_report = report_prefix is not None
        if should_log_report:
            print(f'\t[{report_prefix}] {model_report} {thresholds_report} {lambda_parameter_report}')

    def run(self):
        self.run_normal()

    def run_normal(self):
        self.run_train()
        self.run_test()
        self.clean_up()

    def run_train(self):
        best_auc = 0

        least_loss = None

        lowest_error_plus_loss = None

        best_acc = 0

        best_feat_auc = 0  # For stopping the runs that are not going well.

        best_worst_class_acc = 0

        thresholds_optimal = [0.5]
        feats_thresholds_optimal = [0.5]

        self._save_epoch_model(thresholds_optimal=[], epoch=0, auc=0)
        self._log_initial_metrics()
        for epoch in range(1, self.args.num_epochs + 1):
            start_train_epoch_time = time.time()
            epoch_train_metrics = self.trainer.train(self.train_data, epoch, valid_threshold=thresholds_optimal,
                                                     valid_feat_threshold=feats_thresholds_optimal)
            start_valid_epoch_time = time.time()
            epoch_valid_metrics = self.trainer.valid(self.valid_data)
            end_valid_epoch_time = time.time()

            valid_aucs = epoch_valid_metrics['epoch_valid_aucs']
            thresholds_optimal = epoch_valid_metrics['epoch_valid_thresholds_optimal']
            feats_thresholds_optimal = epoch_valid_metrics['epoch_valid_feats_thresholds_optimal']
            epoch_train_time = round(start_valid_epoch_time - start_train_epoch_time, 2)
            epoch_valid_time = round(end_valid_epoch_time - start_valid_epoch_time, 2)

            print(
                '\rEpoch [%d/%d] time %.1fs train loss: %.4f val loss: %.4f,'
                ' accuracy: %.4f, AUC: ' % (
                    epoch,
                    self.args.num_epochs,
                    epoch_train_time + epoch_valid_time,
                    epoch_train_metrics['epoch_train_loss'],
                    epoch_valid_metrics['epoch_valid_loss'],
                    epoch_valid_metrics['epoch_valid_accuracy']
                ) +
                '|'.join('class-{0}>>{1:.4f}'.format(*k) for k in enumerate(valid_aucs))
            )

            if self.trainer.scheduler is not None:
                self.trainer.scheduler.step()

            current_auc = valid_aucs[0]
            current_loss = epoch_valid_metrics['epoch_valid_loss']
            current_error_plus_loss = (current_loss + (1 - epoch_valid_metrics['epoch_valid_accuracy']))
            current_acc = epoch_valid_metrics['epoch_valid_accuracy']

            report_prefix = ''

            if epoch == self.args.num_epochs:
                last_epoch_train_metrics = epoch_train_metrics
                last_epoch_valid_metrics = epoch_valid_metrics

            self._save_epoch_model(
                thresholds_optimal, epoch, current_auc, feats_thresholds_optimal, report_prefix=report_prefix
            )  # +

            if epoch_valid_metrics['epoch_valid_feat_aucs'] is not None:
                current_feat_auc = epoch_valid_metrics['epoch_valid_feat_aucs'][0]
                best_feat_auc = max(best_feat_auc, current_feat_auc)

        if hasattr(self.train_data.sampler, 'save'):
            self.train_data.sampler.save()

    def run_test(self):
        for idx, test_data in enumerate(self.test_datas):
            start_test_epoch_time = time.time()
            thresholds_optimal, feats_thresholds_optimal = self._load_epoch_model(self.args.num_epochs)
            epoch_test_metrics = self.trainer.test(
                test_data,
                thresholds_optimal=thresholds_optimal,
                feats_thresholds_optimal=feats_thresholds_optimal,
            )

            epoch_test_time = int(time.time() - start_test_epoch_time)

            print('\r', end='')
            print_table({
                'epoch_test_time': epoch_test_time,
                **epoch_test_metrics
            })
            print()

    def clean_up(
            self,
    ):
        mil = self.trainer.milnet
        num_trainable_params = sum(p.numel() for p in mil.parameters() if p.requires_grad)

        print(f"trainable_params: {num_trainable_params}")

        special_epochs = [self.args.num_epochs]

        wanted_epochs = []
        for epoch in special_epochs:
            wanted_epochs.extend(list(range(epoch - 0, epoch + 1)))

        for epoch in range(1, self.args.num_epochs + 1):
            if epoch not in wanted_epochs:
                delete_files_for_epoch(self.save_path, epoch)
