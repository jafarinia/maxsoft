import itertools
import os
import pickle
from copy import deepcopy
from typing import Tuple, List

import numpy as np
import torch


def convert_dsmil_mil_dataset_format_to_our_format(bag_ins_list, args) -> Tuple[
    List[np.ndarray], List[np.ndarray], None, None]:
    """
        bag_ins_list [
                [bag_0_label (int), np.array([np.array(instance_0_embeddings), np.array(instance_0_embeddings), ...])]
                [bag_1_label (int), np.array([np.array(instance_0_embeddings), np.array(instance_0_embeddings), ...])]
                ...
            ]

        output ([bag_0_label, bag_1_label, bag_2_label, ...],
                [np.array(bag_0_embeddings), np.array(bag_1_embeddings), ...]
            )
    """
    all_labels = []
    all_feats = []
    for bag_label, bag_vector in bag_ins_list:
        bag_label_converted = torch.tensor(
            [int(np.clip(bag_label, 0, 1))], dtype=torch.float32
        )
        # Convert bag embeddings to a PyTorch tensor
        bag_vector_converted = torch.tensor(
            np.stack(bag_vector)[:, 0:args.feats_size], dtype=torch.float32
        )

        all_labels.append(bag_label_converted)
        all_feats.append(bag_vector_converted)

    return all_labels, all_feats, None, None


def cross_validation_set(bag_ins_list, num_folds: int, current_fold: int, valid_ratio: float):
    """
        copied from datasets/mil_dataset/mil_cross_validation
    """
    csv_list = deepcopy(bag_ins_list)
    n = int(len(csv_list) / num_folds)

    chunked = [csv_list[i:i + n] for i in range(0, len(csv_list), n)]

    test_list = chunked.pop(current_fold)
    train_valid_list = list(itertools.chain.from_iterable(chunked))  # this should be after the popping!

    train_list = train_valid_list[0:int(len(train_valid_list) * (1 - valid_ratio))]
    valid_list = train_valid_list[int(len(train_valid_list) * (1 - valid_ratio)):]
    return train_list, valid_list, test_list


def load_mil_data(args, mil_datasets_base_path='./datasets/mil_dataset'):
    dataset_file_name_mapping = {
        'musk1': 'musk1norm',
        'musk2': 'musk2norm',
        'elephant': 'data_100x100',
        'fox': 'data_100x100',
        'tiger': 'data_100x100',
    }
    dataset_folder_name_mapping = {
        'musk1': 'Musk',
        'musk2': 'Musk',
        'elephant': 'Elephant',
        'fox': 'Fox',
        'tiger': 'Tiger',
    }
    dataset_file_name = dataset_file_name_mapping[args.dataset]
    dataset_folder_name = dataset_folder_name_mapping[args.dataset]
    bag_ins_list_file_name = f'{dataset_file_name}_{args.cv_num_folds}folds_{args.cv_valid_ratio}split.pkl'
    with open(os.path.join(mil_datasets_base_path, dataset_folder_name, bag_ins_list_file_name), 'rb') as f:
        bag_ins_list = pickle.load(f)

    train_ins_list, valid_ins_list, test_ins_list = cross_validation_set(
        bag_ins_list, args.cv_num_folds, args.cv_current_fold, args.cv_valid_ratio
    )
    train_data = convert_dsmil_mil_dataset_format_to_our_format(train_ins_list, args)
    valid_data = convert_dsmil_mil_dataset_format_to_our_format(valid_ins_list, args)
    test_data = convert_dsmil_mil_dataset_format_to_our_format(test_ins_list, args)
    return train_data, valid_data, test_data
