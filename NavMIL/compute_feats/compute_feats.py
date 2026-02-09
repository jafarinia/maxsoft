import argparse
import glob
import os
import time
import warnings
from typing import List, Optional, Dict, Callable
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.utils import shuffle
from tqdm import tqdm

from augmentations import get_patch_augmentations
from constants import (
    DATASETS_PATH,
    EMBEDDINGS_PATH
)
from dataloader_h5 import get_dataloader as get_h5_dataloader
from dataloader_jpeg import get_dataloader as get_jpeg_dataloader
from helpers import get_git_commit_hash, seed_everything
from model import get_embedder_backbone, get_embedder
from transforms import get_transforms


def get_args_parser():
    parser = argparse.ArgumentParser(description='WSI Patch Embedder')
    parser.add_argument("--config", type=str, help="Path to YAML config file")
    parser.add_argument('--embedder', default='DINO', type=str,
                        choices=['DINO', 'provgiga', 'DinoV1_orig',
                                 'UNI'],
                        help='Embedder to be used for feature computation')
    parser.add_argument('--num_classes', default=2, type=int, help='Number of output classes [2]')
    parser.add_argument('--batch_size', default=128, type=int, help='Batch size of dataloader [128]')
    parser.add_argument('--num_workers', default=8, type=int, help='Number of threads for dataloader')
    parser.add_argument('--gpu_index', type=int, nargs='+', default=(0,), help='GPU ID(s) [0]')
    parser.add_argument('--backbone', default='resnet18', type=str,
                        choices=['vit_small', 'provgiga_tile_encoder', 'DINO_vits16', 'UNI_encoder'],
                        help='Embedder backbone - vit_small and vit_base for DINO , vit_large_patch16 for MAE, vit_base_patch16 for MSN')
    parser.add_argument('--norm_layer', default='instance', type=str, choices=['instance', 'batch'],
                        help='Normalization layer [instance]')
    parser.add_argument('--weights', default=None, type=str, help='Path to the pretrained embedder weights')
    parser.add_argument('--version_name', default='', type=str, help='version of embedder for extracting embeding')

    parser.add_argument('--dataset', default='camelyon16', type=str,
                        help='Dataset folder name [DATASET_PATH/args.dataset]')
    parser.add_argument('--num_processes', default=1, type=int,
                        help='[Not yet implemented] Number of processes for parallel feature computation.')
    parser.add_argument('--adapter_ffn_scalar', default=4, type=float, help='the amount adapter side has effect')
    parser.add_argument('--ffn_num', default=64, type=int, help='bottleneck middle dimension')
    parser.add_argument('--drop_path_rate', default=0.0, type=float, help='')

    parser.add_argument('--patch_size', default=16, type=int, help="""Size in pixels
        of input square patches - default 16 (for 16x16 patches). Using smaller
        values leads to better performance but requires more memory. Applies only
        for ViTs (vit_tiny, vit_small and vit_base). If <16, we recommend disabling
        mixed precision training (--use_fp16 false) to avoid unstabilities.""")

    parser.add_argument('--use_adapter', default=False, action='store_true', help='Bool type')

    parser.add_argument('--imagenet_normalize', default=0, type=int,
                        help='use imagenet mean and std to normalize or not')
    parser.add_argument('--droped', default=0, type=int, help='using transform or not')
    parser.add_argument('--fold', default='fold1', type=str, help='fold + number')
    # Augmentation
    parser.add_argument('--aug', default=None, type=str,
                        choices=['rotation', 'elastic', 'affine', 'gaussian_blur', 'color_jitter', 'gaussian_blur'],
                        help='perform augmentation before computing feats')
    parser.add_argument('--aug_group_size', default=None, type=int, help='perform augmentation in groups')
    parser.add_argument('--random_seed', default=42, type=int,
                        help='Set random see to reproduce randomized augmentations,'
                             'This arg doesnt have any effect when augmentation is disabled.')
    parser.add_argument(
        '--aug_scope',
        default='patch_wise',
        choices=['patch_wise'],
        help='Defines how augmentations are applied across patches: patch_wise (independent)'
    )

    # CLAM Style Patching
    parser.add_argument(
        '--bags_path',
        default=None,
        type=str,
        help='Path to the directory containing pre-extracted patches. '
             'If not provided, path to deepzoom tiler patches will be used instead.'
    )
    parser.add_argument(
        '--fold_name',
        default=None,
        type=str,
        help='Path to the directory containing pre-extracted patches. '
             'If not provided, path to deepzoom tiler patches will be used instead.'
    )
    parser.add_argument(
        '--use_h5',
        default=None,
        type=str,
        help='Path to the directory containing pre-extracted patches. '
             'If not provided, path to deepzoom tiler patches will be used instead.'
    )

    parser.add_argument(
        '--split',
        default=None,
        type=str,
        choices=['train', 'test', 'validation'],
        help='Select split to compute'
    )
    parser.add_argument(
        '--noise_severity',
        default="0.0_0.0",
        type=str,
        help='Severity of guassian noise -> mean_std'
    )
    parser.add_argument(
        '--radius',
        default=(0,1),
        type=str,
        help='radiuos range of guassian Blur'
    )

    return parser


def validate_args(args):      
    if args.noise_severity is not None: 
        mean_str, std_str = args.noise_severity.split('_')
        args.noise_mean = float(mean_str)
        args.noise_std = float(std_str)

    if 'ImageNet' in [args.weights] and args.norm_layer != 'batch':
        raise ValueError('Please use batch normalization for ImageNet feature')

    if (args.norm_layer == 'instance' and
            'simclr' not in args.embedder.lower() and
            'imagenet' not in args.embedder.lower()
    ):
        warnings.warn(
            'norm_layer is set to InstanceNorm2D (by default) (As it is used by DSMIL SimCLR implementation).\n'
            'Are you sure that your pretrained model is also using InstanceNorm2D? '
        )

    if ('simclr' not in args.embedder.lower() and
            args.norm_layer != 'batch'
    ):
        warnings.warn(
            'DSMIL official embedder weights require Instance2D Norm Layer'
        )



def get_dataloader(args, bag_path, patch_labels, transforms):
    if args.use_h5 is not None:
        return get_h5_dataloader(args, bag_path, transforms)
    else:
        return get_jpeg_dataloader(args, bag_path, patch_labels, transforms)

def get_bag_info(args, bag_path):
    if 'sicap' in args.dataset:
        split_name, bag_name = bag_path.split(os.path.sep)[-2:]
        return split_name, bag_name
    elif 'tcga' == args.dataset:
        class_name, _ , bag_name = bag_path.split(os.path.sep)[-3:]
        split_name = ""
        return split_name, class_name, bag_name
    else:
        split_name, class_name, bag_name = bag_path.split(os.path.sep)[-3:]
        return split_name, class_name, bag_name

def save_feats(df, args, bag_path, save_path):
    if 'sicap' in args.dataset:
        split_name, bag_name = get_bag_info(args, bag_path)
        csv_directory = os.path.join(save_path, split_name)
        csv_file = os.path.join(csv_directory, bag_name)
        os.makedirs(csv_directory, exist_ok=True)
        df_save_path = os.path.join(csv_file + '.csv')
        df.to_csv(df_save_path, index=False, float_format='%.4f')

    else:
        split_name, class_name, bag_name = get_bag_info(args, bag_path)
        csv_directory = os.path.join(save_path, split_name, class_name)
        csv_file = os.path.join(csv_directory, bag_name)
        os.makedirs(csv_directory, exist_ok=True)
        df_save_path = os.path.join(csv_file + '.csv')
        df.to_csv(df_save_path, index=False, float_format='%.4f')


def compute_feats(
        args,
        bags_list: List[str],
        embedder: nn.Module,
        save_path: str,
        patch_labels: Dict[str, int] = None,
        patch_augmentations: Dict[str, Callable] = None,
):
    """
    Compute features for bag data using the provided embedder.

    This function takes bag data in the form of a list of bags and computes features for every patch of each bag using
     the specified embedder. For each bag, a file named
      bag_name.csv [feature_1, ..., feature_511, position, label] will be saved.
      Each row is for a patch of that bag.

    Args:
        args (object): An object containing additional arguments or configuration for the feature computation.
        bags_list (list): A list of bags, where each bag is represented as a path to a directory,
                            where any jpg/jpeg file in this path is treated as a patch for this bag.
        embedder (Callable): A function that takes a patch (instance of a bag) as input and returns its corresponding
        feature vector.
       save_path (str): The path to save the computed features.
        patch_labels_dict (dict): A dictionary in the format {patch_address: patch_label}, for c16.

    Returns:
        None
    """
    print('embedder:', embedder)
    num_bags = len(bags_list)

    transforms = get_transforms(args, patch_augmentations)
    for i in tqdm(range(num_bags)):
        bag_path = bags_list[i]
        # bag_name = os.path.basename(bag_path)
        # if bag_name != 'patient_011_node_1':
        #     continue

        dataloader, bag_size = get_dataloader(
            args,
            bag_path,
            patch_labels,
            transforms
        )
        feats_list = []
        feats_labels = []
        feats_positions = []
        embedder.eval()
        with torch.no_grad():
            for iteration, batch in enumerate(dataloader):
                patches = batch['input'].float().cuda()
                feats, classes = embedder(patches)
                feats = feats.cpu().numpy()
                # feats = np.ones((patches.shape[0], 384), dtype=np.float32)
                feats_list.extend(feats)
                batch_labels = batch['label']
                feats_labels.extend(np.atleast_1d(batch_labels.squeeze().tolist()).tolist())
                # if 'sicap' not in args.dataset: 
                feats_positions.extend(batch['position'])

                tqdm.write(
                    '\r Computed: {}/{} -- {}/{}'.format(i + 1, num_bags, iteration + 1, len(dataloader)), end=''
                )

        if len(feats_list) == 0:
            print('No valid patch extracted from: ' + bags_list[i])
        else:
            df = pd.DataFrame(feats_list, dtype=np.float32)
            if args.dataset in ['camelyon16', 'camelyon17']:
                df['label'] = feats_labels if patch_labels is not None else np.nan
                df['position'] = feats_positions if patch_labels is not None else None
            elif 'sicap' in args.dataset:
                df['position'] = feats_positions
        
            save_feats(df, args, bag_path, save_path)


def save_class_features(args, save_path):
    """
    Saves a csv [bag_feats_path, bag_label] for each class in each split
     at EMBEDDING_PATH/args.dataset/args.embedder/split/class_name.csv
    Saves a csv [bag_feats_path, bag_label] for the whole dataset
     at EMBEDDING_PATH/args.dataset/args.embedder/args.dataset.csv
    """
    if args.dataset != 'tcga':
        path_to_split_classes = glob.glob(os.path.join(
            save_path,
            '*',  # train/test/val split
            '*' + os.path.sep
        ))
    else:
        path_to_split_classes = glob.glob(os.path.join(
            save_path,
            '*' + os.path.sep,  
        ))

    classes = [item.split(os.path.sep)[-2] for item in path_to_split_classes]
    classes = sorted(list(set(classes)))
    print(f'Classes: {classes}')
    class_df_ls = []
    for path_to_split_class in path_to_split_classes:  # len(path_to_split_classes) = num_splits * num_classes
        bag_csvs = glob.glob(os.path.join(path_to_split_class, '*.csv'))
        bag_csvs = [os.path.relpath(path, save_path) for path in bag_csvs]
        class_df = pd.DataFrame(bag_csvs)
        split_name, class_name = path_to_split_class.split(os.path.sep)[-3:-1]
        split_name = "" if args.dataset == 'tcga' else split_name

        class_number = classes.index(class_name)
        class_df['label'] = class_number
        class_df_path = os.path.join(save_path, split_name, class_name + '.csv')
        class_df.to_csv(class_df_path, index=False)
        class_df_ls.append(class_df)
        print(f'Saved class {class_name, class_number} csv [bag_path, bags_label] at {class_df_path}')

    all_df = pd.concat(class_df_ls, axis=0, ignore_index=True)
    all_df = shuffle(all_df)
    all_df_path = os.path.join(save_path, args.dataset + '.csv')
    all_df.to_csv(all_df_path, index=False)
    print(f'Saved dataset csv [bag_path, bags_label] at {all_df_path}')


def get_bags_path(args):
    # refer to "CAMELYON 17 Inconsistency" on Notion
    split = '*' if args.split is None else args.split
    if args.dataset == 'camelyon17':
        middle_path = 'single/images' if args.bags_path is None else f'{args.bags_path}/{args.fold_name}'
        bags_path = os.path.join(
            DATASETS_PATH,
            args.dataset,
            middle_path,
            f'{args.fold}',
            split,  # train/test/val
            '*',  # classes: 0_normal 1_tumor
            '*',  # bag name
        )
    elif args.dataset == 'camelyon16':
        middle_path = 'single' if args.bags_path is None else f'single/{args.bags_path}'
        bags_path = os.path.join(
            DATASETS_PATH, args.dataset, middle_path,
            f'{args.fold}',
            split,  # train/test/val
            '*',  # classes: 0_normal 1_tumor
            '*',  # bag name
        )
    elif 'sicap' in args.dataset:
        bags_path = os.path.join(
            DATASETS_PATH, args.dataset, 
            f'{args.fold}',
            split,  # train/test/val
            '*',  # bag name
        )
    
    elif 'tcga' in args.dataset:
        bags_path = os.path.join(
            DATASETS_PATH, args.dataset,
            'clam',
            'level_1',
            'sp',
            '*',
            'patches',
            '*',  # bag name
        )
    return bags_path


def get_patch_labels_dict(args) -> Optional[Dict[str, int]]:
    # refer to datasets/camelyon17/inconsistency.md
    if args.dataset == 'camelyon16':
        target_csv = 'tile_label_new.csv'
        target_csv = os.path.join('single', args.bags_path, args.fold, target_csv) if args.bags_path != None else target_csv
        patch_labels_path = os.path.join(DATASETS_PATH, args.dataset, target_csv)
        patch_column = 'slide_name'
        label_column = 'label'
        duplicates = 'not_allowed'
    elif args.dataset == 'camelyon17':
        if args.bags_path is not None:
            # if 'full' in args.bags_path:
            #     return None
            target_csv = 'tile_label.csv'
            patch_column = 'Tile'
            label_column = 'Label'
            duplicates = 'keep_last'
            patch_labels_path = os.path.join(DATASETS_PATH, args.dataset, args.bags_path, target_csv)
        else:
            target_csv = 'tile_label_new.csv'
            patch_column = 'slide_name'
            label_column = 'label'
            duplicates = 'not_allowed'
            patch_labels_path = os.path.join(DATASETS_PATH, args.dataset, target_csv)
    elif 'sicap' in args.dataset:
        # target_csv = 'paths_extended.csv' if 'extended' in args.fold else 'paths.csv'
        # there is no duplicate names, all names are unique
        # df = pd.read_csv(os.path.join(DATASETS_PATH, args.dataset, target_csv))
        # patch_column = 'patch_path'
        # return dict.fromkeys(df['path_path'], 0)
        return None
    elif args.dataset == 'tcga':
        # target_csv = 'no_dash_tile_label.csv'
        # patch_labels_path = os.path.join(DATASETS_PATH, args.dataset, target_csv)
        # patch_column = 'slide_name'
        # label_column = 'label'
        # duplicates = 'not_allowed'

        # the above are for alireza but I'm returning None
        return None 
    else:
        raise NotImplementedError()

    try:
        labels_df = pd.read_csv(patch_labels_path)
        print(f'Using patch_labels csv file at {patch_labels_path}')

        if duplicates == 'not_allowed':
            duplicated = labels_df[patch_column].duplicated()
            assert not any(duplicated), f"There are duplicate patch_names in the {patch_labels_path} file."
        else:  # duplicates == 'keep_last'
            duplicated = labels_df[patch_column].duplicated(keep=False)
            num_duplicates = duplicated.sum() // 2

            conflicts = labels_df[duplicated].groupby(patch_column).agg({
                label_column: lambda x: x.nunique() > 1
            })[label_column]
            num_conflicts = conflicts.sum()

            if num_duplicates > 0:
                print(f"WARNING: Found {num_duplicates} duplicate patch names")
                if num_conflicts > 0:
                    print(f"WARNING: {num_conflicts} duplicates have conflicting labels!")

            labels_df = labels_df.drop_duplicates(subset=[patch_column], keep='last')

        return labels_df.set_index(patch_column)[label_column].to_dict()

    except FileNotFoundError:
        print(f'No patch_labels csv file at {patch_labels_path}')
        return None

from types import SimpleNamespace

def load_config(args, config_path):
    """Loads a YAML config file and updates args with its values if the attribute exists."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    for key, value in config.items():
        if hasattr(args, key):
            setattr(args, key, value)
        else:
            raise AttributeError(f"Attribute '{key}' not found in args.")

    return args



def get_feats_save_path(args):
    # TODO add fold here?

    base_path = os.path.join(EMBEDDINGS_PATH, args.dataset)

    if args.bags_path is not None and args.dataset != 'tcga':
        if args.dataset == 'camelyon16':
            base_path = os.path.join(base_path, 'single')
        base_path = os.path.join(base_path, args.bags_path, args.fold_name, args.fold)

    base_name = args.embedder
    if 'Supervised' not in args.embedder:
        base_name = f'{base_name}_{args.version_name}'

    if not args.imagenet_normalize:
        base_name += '_NotImagenetNormized'

    if args.aug is not None:
        base_name += f'_{args.aug}'

        if args.aug_scope != 'patch_wise':
            if args.aug_scope == 'randomness_fixed':
                scope_short = 'rf'
            elif args.aug_scope == 'context_aware':
                scope_short = 'ca'
            else:
                raise ValueError('')
            base_name += f'_{scope_short}'


    count = 0
    feats_path = os.path.join(base_path, f'{base_name}_{count}')
    while os.path.exists(feats_path):
        count += 1
        feats_path = os.path.join(base_path, f'{base_name}_{count}')

    return str(feats_path)


def save_config(args, save_path):
    # TODO set up logger, and save program's output to the log file as well
    commit_hash = get_git_commit_hash()

    output_path = os.path.join(save_path, 'config.yaml')

    data_to_save = {
        'args': vars(args),
        'git_commit_hash': commit_hash
    }

    with open(output_path, 'w') as f:
        yaml.dump(data_to_save, f, default_flow_style=False)

    print(f"Config saved to {output_path}")



def main():
    """
    Input:
        - Weights of the embedder model (args.weights, args.weights_low, args.weights_high)
        - Dataset at
    Output:
        - Saves the [cleaned] embedder weights to be reused at test file, when we compute features for the test set
            at EMBEDDINGS_PATH/args.embedder/args.dataset/embedder-{args.mag}.pth
        - Saves a csv [feature_0, ..., feature_511, position, label] for each bag
            at EMBEDDINGS_PATH/args.dataset/args.embedder/
        - Saves a csv [bag_path, bag_label] for each class
            at EMBEDDING_PATH/args.dataset/args.embedder/split/class_name.csv
        - Saves a csv [bag_path, bag_label] for the whole dataset
            at EMBEDDING_PATH/args.dataset/args.embedder/args.dataset.csv
    """
    print(f'====================== Compute Feats ======================')
    parser = argparse.ArgumentParser(parents=[get_args_parser()], add_help=False)
    args = parser.parse_args()
    if args.config:
        args = load_config(args, args.config)

    validate_args(args)

    if args.aug is not None:
        seed_everything(args.random_seed)
        patch_augmentations = get_patch_augmentations(
            args,
        )
    else:
        patch_augmentations = None

    gpu_ids = tuple(args.gpu_index)
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(str(x) for x in gpu_ids)

    backbone, num_feats = get_embedder_backbone(args)

    bags_path = get_bags_path(args)
    print(f'Using bags at {bags_path}')
    bags_list = sorted(glob.glob(bags_path))

    print(f'Number of bags: {len(bags_list)} | Sample Bag: {bags_list[0]}')
    feats_path = get_feats_save_path(args)
    os.makedirs(feats_path, exist_ok=True)
    args.feats_path = feats_path
    print(f'Saving feats to {feats_path}')

    patch_labels_dict = get_patch_labels_dict(args)

    save_config(args, feats_path)

    start_time = time.time()
    embedder = get_embedder(args, backbone, num_feats)
    compute_feats(
        args,
        bags_list,
        embedder,
        feats_path,
        patch_labels_dict,
        patch_augmentations
    )
    print(f'Took {time.time() - start_time} seconds to compute feats')

    if 'sicap' not in args.dataset:
        save_class_features(args, feats_path)
    else:
        print(f'embeddings saved at {feats_path}')
if __name__ == '__main__':
    main()
