import multiprocessing as mp
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .constants import EMBEDDINGS_PATH, DATASETS_PATH


@dataclass
class SlideData:
    name: str
    label: np.ndarray  # int (1,)
    feats: np.ndarray  # (num_patches, embedding_size)
    feats_labels: np.ndarray  # (num_patches,)
    positions: np.ndarray  # (num_patches, 2)


def convert_positions_to_int(slide_positions):
    """Convert string positions to integer tuples for a single slide.

    Args:
        slide_positions: List of position strings of patches for one slide
            e.g., ['x_123_y_456', 'x_789_y_012']

    Returns:
        List of tuples containing integer coordinates
            e.g., [(123, 456), (789, 12)]

    Example:
        >>> positions = ['x_123_y_456', 'x_789_y_012']
        >>> convert_positions_to_int(positions)
        [(123, 456), (789, 12)]
    """
    reg = r'[^\d]*(\d+)[^\d]*(\d+)[^\d]*'
    positions_int = [
        tuple(map(int, re.search(reg, positions).group(1, 2)))
        for positions in slide_positions
    ]
    return positions_int


def get_bag_feats(
        bag_df,
        embedding,
        args
):
    """
    bag_df:         [column_0]                  [column_1]
                    path_to_bag_feats_csv       label

    bag_feats_df:   [column_0]                   ...     [column_511] [label (optional)]  [position (optional)]
                    feat_0_for_patch_1 (float)   ...     feat_511     label_for_patch_1   position_for_patch_1
                    .
                    .
                    .
                    feat_0_for_patch_n (float)   ...     feat_511     label_for_patch_1   position_for_patch_1
    """
    save_path = os.path.join(EMBEDDINGS_PATH, args.dataset, embedding)
    feats_csv_path = bag_df.iloc[0]
    if not feats_csv_path.startswith(save_path):
        feats_csv_path = os.path.join(save_path, feats_csv_path)
    feats_csv_path = feats_csv_path.replace("datasets/Camelyon16",
                                            "embeddings/camelyon16/official/")  # Only affects official feats
    bag_feats_df = pd.read_csv(feats_csv_path)

    feat_labels_available = 'position' in bag_feats_df and 'label' in bag_feats_df
    
    # alireza march
    if feat_labels_available and args.dataset == 'tcga':
        feat_labels_available = not (np.isnan(bag_feats_df['position']).any() or np.isnan(bag_feats_df['label']).any())
    
    # get bag feats
    feats = bag_feats_df.copy()
    for col in ['label', 'position']:
        if col in feats.columns:
            feats = feats.drop(columns=[col])
    feats = feats.to_numpy()

    # get bag label
    label = np.zeros(args.num_classes)
    if args.dataset == 'sicap-mil':
        labels_csv = pd.read_csv(f'./{DATASETS_PATH}/sicap-mil/slide_labels.csv')

        # Get slide_name from bag_path
        bag_path = str(bag_df.iloc[0])
        bag_name = bag_path.split('/')[-1].replace('.csv', '')

        # Get the row for this slide
        slide_row = labels_csv[labels_csv['slide_name'] == bag_name]

        # Create label array for NC, G3, G4, G5
        label = np.array([
            # slide_row['NC'].iloc[0],
            slide_row['G3'].iloc[0],
            slide_row['G4'].iloc[0],
            slide_row['G5'].iloc[0]
        ], dtype=np.float32
        )

        # if args.num_classes < label.size().item():
        #     label = label[:args.num_classes]

        # is_nc = np.any(label[:1])
        # is_gg = np.any(label[1:])
        # if is_nc and is_gg:
        #     print(f'NC and GG classes are not mutually exclusive for bag {bag_path}')

    else:
        if args.num_classes == 1:
            label[0] = bag_df.iloc[1]
        else:
            if int(bag_df.iloc[1]) <= (len(label) - 1):
                label[int(bag_df.iloc[1])] = 1

    # get bag feats labels and their positions (if available)
    positions = None
    feats_labels = None
    if feat_labels_available:
        feats_labels = bag_feats_df['label'].to_numpy()    
        positions = np.array(convert_positions_to_int(list(bag_feats_df['position'])))

    if args.dataset=='camelyon17' and 'full' in args.embedding:
        feats_labels = None
    
    label = label.astype('float32')
    feats = feats.astype('float32')

    if args.l2normed_embeddings == 1:
        feats = feats / np.linalg.norm(feats, axis=1, keepdims=True)


    # some issue with pytorch multiprocessing in this version of python and pytorch i think
    # so converting them to torch tensor outside the worker
    if args.dataset != 'tcga':
        label = torch.from_numpy(label)
        feats = torch.from_numpy(feats)

    return label, feats, feats_labels, positions


def _load_data_sp(
        bags_df,
        embedding,
        args,
):
    all_labels = []
    all_feats = []
    all_feats_labels = []
    all_positions = []
    all_slide_names = []

    feats_labels_available = True

    for i in tqdm(range(len(bags_df))):
        label, feats, feats_labels, positions = get_bag_feats(
            bags_df.iloc[i],
            embedding,
            args,
        )
        all_labels.append(label)
        all_feats.append(feats)

        if feats_labels is None:
            feats_labels_available = False
        if feats_labels_available:
            all_feats_labels.append(feats_labels)
            all_positions.append(positions)
        slide_name = bags_df.iloc[i]['0'].split('/')[-1].split('.')[0]
        all_slide_names.append(slide_name)

    if not feats_labels_available:
        all_feats_labels = None
        all_positions = None
        
    if args.dataset=='camelyon17' and 'full' in args.embedding:
        feats_labels = None
    
    # converting to torch here
    if args.dataset == 'tcga':
        all_labels = [torch.from_numpy(l) for l in all_labels]
        all_feats = [torch.from_numpy(f) for f in all_feats]

    return all_labels, all_feats, all_feats_labels, all_positions, all_slide_names


def _load_data_mp_worker(args):
    i, row, embedding, args = args
    label, feats, feats_labels, positions = get_bag_feats(row, embedding, args)
    slide_name = row['0'].split('/')[-1].split('.')[0]
    return label, feats, feats_labels, positions, slide_name


def _load_data_mp(bags_df, embedding, args):
    with mp.Pool(processes=args.num_processes) as pool:
        all_labels, all_feats, all_feats_labels, all_positions, all_slide_names = zip(
            *pool.map(
                _load_data_mp_worker,
                [(i, bags_df.iloc[i], embedding, args) for i in range(len(bags_df))]
            )
        )
    ## converting to torch here
    if args.dataset == 'tcga':
        all_labels = [torch.from_numpy(l) for l in all_labels]
        all_feats = [torch.from_numpy(f) for f in all_feats]

    all_labels, all_feats, all_feats_labels, all_positions, all_slide_names = (
        list(all_labels), list(all_feats), list(all_feats_labels), list(all_positions), list(all_slide_names)
    )

    feats_labels_available = all_feats_labels[0] is not None
    if not feats_labels_available:
        all_feats_labels = None
        all_positions = None
    return all_labels, all_feats, all_feats_labels, all_positions, all_slide_names


def load_data(
        dataframe,
        embedding,
        args
):
    if args.use_mp:
        data = _load_data_mp(dataframe, embedding, args)
    else:
        data = _load_data_sp(dataframe, embedding, args)
    return data
