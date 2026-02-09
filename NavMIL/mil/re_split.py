import argparse
import os
import random
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATASETS_PATH = '../../datasets'
EMBEDDINGS_PATH = '../embeddings/'
SPLITS_PATH = '../splits'


def get_stages_dict(dataset_name) -> Dict[str, str]:
    stages_path = os.path.join(DATASETS_PATH, dataset_name, 'stages.csv')
    stages_df = pd.read_csv(stages_path)

    stages_df['patient'] = stages_df['patient']. \
        str.replace('.zip', '', regex=False). \
        str.replace('.tif', '', regex=False)

    return stages_df.set_index('patient')['stage'].to_dict()


def get_dataset_df(dataset_name):
    dataset_df_path = os.path.join(
        EMBEDDINGS_PATH, dataset_name, 'DINO_dino_scratch_0', f'{dataset_name}.csv'
    )
    return pd.read_csv(dataset_df_path)

def add_stages_to_dataset_df(dataset_df, stages):
    def get_stage(row):
        slide_name = row[0].split('/')[-1].replace('.csv', '')
        return stages[slide_name]

    dataset_df['stage'] = dataset_df.apply(get_stage, axis=1)
    return dataset_df

def re_split_dataset(dataset_df):
    total_size = len(dataset_df)
    train_prop = len(dataset_df[dataset_df['0'].str.startswith('train')]) / total_size
    valid_prop = len(dataset_df[dataset_df['0'].str.startswith('valid')]) / total_size
    test_prop = len(dataset_df[dataset_df['0'].str.startswith('test')]) / total_size

    train_size = train_prop
    X_train, X_temp = train_test_split(
        dataset_df,
        train_size=train_size,
        stratify=dataset_df[['label', 'stage']],
    )

    valid_size = valid_prop / (valid_prop + test_prop)  # Adjust proportion for remaining data
    X_valid, X_test = train_test_split(
        X_temp,
        train_size=valid_size,
        stratify=X_temp[['label', 'stage']],
    )

    def update_paths(df, split_name):
        df = df.copy()
        df['new_split'] = df['0'].apply(lambda x: split_name)
        return df

    X_train = update_paths(X_train, 'train')
    X_valid = update_paths(X_valid, 'valid')
    X_test = update_paths(X_test, 'test')

    result_df = pd.concat([X_train, X_valid, X_test], axis=0).reset_index(drop=True)

    return result_df


def print_stats(df, title="Dataset Statistics", use_new_split=False):
    """Print dataset statistics using either legacy split extraction or new_split column

    Args:
        df: DataFrame to analyze
        title: Title for the statistics output
        use_new_split: If True, use 'new_split' column. If False, extract split from path
    """
    df = df.copy()

    if not use_new_split:
        df['split_temp'] = df['0'].str.split('/').str[0]
    else:
        if 'new_split' not in df.columns:
            raise ValueError("new_split column not found in DataFrame")
        df['split_temp'] = df['new_split']

    print(f"\n{title}")
    print("=" * len(title))

    print()
    split_sizes = df.groupby('split_temp').size()
    for split, size in split_sizes.items():
        print(f"Split: {split} -> Size: {size}")

    print()
    split_sizes = df.groupby('label').size()
    for label, size in split_sizes.items():
        print(f"Label: {label} -> Size: {size}")

    print()
    split_sizes = df.groupby('stage').size()
    for stage, size in split_sizes.items():
        print(f"Stage: {stage} -> Size: {size}")

    print()
    split_label_sizes = df.groupby(['split_temp', 'label']).size()
    for (split, label), size in split_label_sizes.items():
        print(f"Split: {split}, Label: {label} -> Size: {size}")

    print()
    split_label_stage_sizes = df.groupby(['split_temp', 'label', 'stage']).size()
    for (split, label, stage), size in split_label_stage_sizes.items():
        print(f"Split: {split}, Label: {label}, Stage: {stage} -> Size: {size}")

    df.drop(columns=['split_temp'], inplace=True)


def change_itc_labels(dataset_df):
    """Change ITC slides labels from 1_tumor to 0_normal"""
    dataset_df = dataset_df.copy()
    mask = (dataset_df['stage'] == 'itc') & (dataset_df['label'] == 1)

    # Count and print relabeling statistics
    total_itc = len(dataset_df[dataset_df['stage'] == 'itc'])
    itc_to_relabel = mask.sum()

    print("\nITC Relabeling Statistics:")
    print("=" * 23)
    print(f"Total ITC slides: {total_itc}")
    print(f"ITC slides relabeled from 1_tumor to 0_normal: {itc_to_relabel}")
    print(f"ITC slides already labeled as 0_normal: {total_itc - itc_to_relabel}")
    print()

    # Perform the relabeling
    dataset_df.loc[mask, 'label'] = 0
    return dataset_df


if __name__ == '__main__':
    """
    Redistributes dataset into train/valid/test splits using stratified sampling.
    
    Uses sklearn's train_test_split to maintain:
    - Original split sizes and class distributions 
    - Stratification on 'label' and 'stage' columns
    - Original paths in new 'original_path' column
    
    Input:
        Loads dataset from {EMBEDDINGS_PATH}/{dataset_name}/DINO_dino_scratch_0/{dataset_name}.csv
        Contains columns:
            - '0': File paths with split prefixes (train/, valid/, test/)
            - 'label': Class labels
            - 'stage': Stage information (Added by this script, by reading stages.csv)
            - Additional metadata columns preserved as-is
    
    Output:
        Saves redistributed dataset to 'resplit_{seed}.csv' with:
            - Same structure and size as input
            - Unchanged slide paths in '0' column 
            - New 'new_split' column, specifying the new split for each slide
    
    Command line arguments:
        --dataset_name: Name of dataset (default: 'camelyon17')
        --seed: Random seed for reproducibility (default: 42)
    """
    parser = argparse.ArgumentParser(description="Process dataset with optional label changes and splits.")
    parser.add_argument('--dataset_name', default='camelyon17', type=str, help="Dataset name")
    parser.add_argument('--seed', default=42, type=int, help="Random Seed")
    parser.add_argument('--mode', type=str, choices=['label_only', 'label_and_split', 'split_only', ],
                        required=True,
                        help="Processing mode: change labels only, change labels and create splits, or create splits only")
    parser.add_argument('--output_suffix', type=str, help="Additional suffix for output filename")

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # Load and prepare dataset
    stages = get_stages_dict(args.dataset_name)
    dataset_df = get_dataset_df(args.dataset_name)
    dataset_df = add_stages_to_dataset_df(dataset_df, stages)
    dataset_df['split'] = dataset_df['0'].str.split('/').str[0]

    print_stats(dataset_df, 'Original Dataset', use_new_split=False)

    if args.mode == 'label_only':
        processed_df = change_itc_labels(dataset_df)
        output_suffix = f'relabeled'
    elif args.mode == 'label_and_split':
        processed_df = change_itc_labels(dataset_df)
        processed_df = re_split_dataset(processed_df)
        output_suffix = f'relabeled_split_{args.seed}'
    elif args.mode == 'split_only':
        processed_df = re_split_dataset(dataset_df)
        output_suffix = f'split_{args.seed}'

    # Add custom suffix if provided
    if args.output_suffix:
        output_suffix = f'{output_suffix}_{args.output_suffix}'

    # Save results
    output_path = os.path.join(SPLITS_PATH, args.dataset_name, f'{output_suffix}.csv')
    processed_df.to_csv(output_path)

    # Print final statistics
    print_stats(processed_df, 'Processed Dataset', use_new_split=args.mode in ['split_only', 'label_and_split'])

    print(f'\n')
    print(f'Saved to {output_path}')
    print(f'You can now pass `--splits {output_suffix}.csv` to train.py')
