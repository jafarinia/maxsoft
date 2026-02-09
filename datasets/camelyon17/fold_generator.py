# """
# Modes:
#     Legacy Mode:
#         Ensures slides from the same patient stay in the same split.
#         However, this is no longer necessary for Camelyon17 since its "patients"
#         are artificial constructs created by mixing slides from real patients.

#     Stratified Mode:
#         Creates splits while maintaining similar distributions of both labels and stages
#         across all splits.

# Note on Output Format:
#     Current output CSV format (needs improvement):
#         train,validation,test
#         patient_067_node_4,patient_025_node_0,patient_022_node_4
#         patient_041_node_0,,patient_070_node_2
#         patient_015_node_1,,

#     Recommended output CSV format:
#         slide,split
#         patient_067_node_4,train
#         patient_041_node_0,train
#         patient_025_node_0,validation
#         patient_022_node_4,test
#         patient_070_node_2,test
#         patient_015_node_1,test

# TODO:
#     - Modify the output format to use the recommended two-column structure

# Usage:
#     Legacy:
#         python fold_generator.py \
#             --legacy 1 \
#             --n_splits 4 \
#             --random_state 42

#     Stratified:
#         python fold_generator.py \
#             --stratified 1 \
#             --train_ratio 0.6 \
#             --valid_ratio 0.2 \
#             --test_ratio 0.2 \
#             --random_state 42
# """
# from typing import List, Dict
# import argparse
# import glob
# import os

# import numpy as np
# import pandas as pd
# from sklearn.model_selection import KFold, train_test_split, StratifiedKFold


# def create_reference_csv():
#     # This works if the deepzoom tiler is run, and the splitting is not applied yet.
#     #  However, the correct approach would be if the patching step created this itself.

#     paths = ['single/images/0_normal', 'single/images/1_tumor']
#     slide_names = []

#     for path in paths:
#         for name in os.listdir(path):
#             if os.path.isdir(os.path.join(path, name)):
#                 slide_names.append(name)

#     df = pd.DataFrame(slide_names, columns=['slide'])
#     df = df.sort_values(by=['slide'])
#     df.to_csv('danial_generated_reference.csv', index=False)


# def get_patient_data_legacy():
#     # This only works if the slides are at not distributed
#     # into multiple folders based on their split i.e.
#     # before running `train_validation_test_splitter_cam17_newfolds.py`

#     IMAGES_PATH = '/app/Research/datasets/camelyon17/single/images/*'

#     images_folders = glob.glob(IMAGES_PATH)
#     df = pd.DataFrame({
#         'slide': list(map(lambda x: x.split('/')[-1], images_folders)),
#         'patient': list(map(lambda x: '_'.join(x.split('/')[-1].split('_')[:2]), images_folders))
#     })
#     return df


# def 
# :
#     df = pd.read_csv('./danial_generated_reference.csv')

#     df['patient'] = df['slide'].str.split('_node').str[0]

#     df = df.sort_values(by='slide')  # For consistency
#     return df


# def add_stage_data(patients_df):
#     stage_df = pd.read_csv('stages.csv')
#     stage_df['slide'] = stage_df['patient']. \
#         str.replace('.tif', '', regex=True). \
#         str.replace('.zip', '', regex=True)

#     merged_df = patients_df.merge(
#         stage_df[['slide', 'stage']],
#         on='slide',
#         how='left'
#     )
#     merged_df = merged_df.set_index(patients_df.index)

#     return merged_df


# def add_label_data(patients_df):
#     label_df = pd.read_csv('labels.csv')

#     merged_df = patients_df.merge(
#         label_df[['slide', 'label']],
#         on='slide',
#         how='left'
#     )
#     merged_df = merged_df.set_index(patients_df.index)

#     return merged_df


# # Legacy was run with n_splits = 4!
# def create_folds_legacy(patients_df, n_splits=4, random_state=42):
#     unique_patients = np.unique(patients_df['patient'].values)
#     kf = KFold(n_splits=n_splits, random_state=random_state, shuffle=True)
#     get_patients = lambda x: unique_patients[x]

#     folds_patients = []
#     for train_index, test_index in kf.split(unique_patients):
#         train_index, validation_index = train_test_split(
#             train_index,
#             test_size=0.2,
#             random_state=random_state
#         )

#         folds_patients.append({
#             'train': get_patients(train_index),
#             'validation': get_patients(validation_index),
#             'test': get_patients(test_index)
#         })

#     return folds_patients


# def create_folds_stratified(
#         dataset_df,
#         train_ratio,
#         valid_ratio,
#         test_ratio,
#         random_state=42
# ):
#     """
#     dataset_df: slide,label,stage
#     """
#     dataset_df['stratification_label'] = dataset_df['label'].astype(str) + '_' + dataset_df['stage'].astype(str)

#     n_splits = round(1 / test_ratio)
#     valid_split = valid_ratio / (train_ratio + valid_ratio)

#     skf = StratifiedKFold(n_splits=n_splits, random_state=random_state, shuffle=True)
#     split_data = skf.split(dataset_df, dataset_df['stratification_label'])

#     folds_patients = []
#     for train_index, test_index in split_data:
#         train_df = dataset_df.iloc[train_index]
#         test_df = dataset_df.iloc[test_index]

#         train_df, valid_df = train_test_split(
#             train_df,
#             test_size=valid_split,  # 0.25 of 80% is 20% of the total
#             stratify=train_df['stratification_label'],
#             random_state=random_state
#         )

#         folds_patients.append({
#             'train': train_df['slide'].values,
#             'validation': valid_df['slide'].values,
#             'test': test_df['slide'].values
#         })

#     return folds_patients


# def save_folds(
#         fold_to_slides: List[Dict[str, List[str]]],
#         save_path
# ):
#     os.makedirs(save_path, exist_ok=True)

#     num_slides = len(fold_to_slides[0]['train']) + len(fold_to_slides[0]['validation']) + len(fold_to_slides[0]['test'])
#     for i, fold in enumerate(fold_to_slides):
#         train = fold['train']
#         validation = fold['validation']
#         test = fold['test']

#         print(f'fold {i}')
#         print(f'\ttrain {len(train) / num_slides:.2f}')
#         print(f'\tvalidation {len(validation) / num_slides:.2f}')
#         print(f'\ttest {len(test) / num_slides:.2f}')
#         print(
#             f'\ttotal {(len(train) + len(validation) + len(test)) / num_slides:.2f}, {num_slides}'
#         )

#         fold_df = pd.DataFrame({
#             'train': pd.Series(train),
#             'validation': pd.Series(validation),
#             'test': pd.Series(test)
#         })
#         fold_df.to_csv(os.path.join(save_path, f'fold_{i}.csv'), index=False)


# def main_stratified(
#         fold_save_path,
#         train_ratio,
#         valid_ratio,
#         test_ratio,
#         random_state=42
# ):
#     dataset_df = get_dataset_df()
#     dataset_df = add_stage_data(dataset_df)
#     dataset_df = add_label_data(dataset_df)

#     fold_to_slides = create_folds_stratified(
#         dataset_df,
#         train_ratio,
#         valid_ratio,
#         test_ratio,
#         random_state=random_state
#     )

#     save_folds(fold_to_slides, fold_save_path)


# def main_legacy(
#         fold_save_path,
#         n_splits,
#         random_state
# ):
#     dataset_df = get_patient_data_legacy()

#     fold_to_slides = create_folds_legacy(
#         dataset_df,
#         n_splits=n_splits,
#         random_state=random_state
#     )

#     save_folds(fold_to_slides, fold_save_path)


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description='Camelyon17 Fold Generator')
#     parser.add_argument('--stratified', default=0, type=int, help='')
#     parser.add_argument('--legacy', default=0, type=int, help='')

#     # Legacy arg
#     parser.add_argument('--n_splits', default=5, type=int, help='')

#     # Stratified arg
#     parser.add_argument('--train_ratio', default=0.6, type=float, help='')
#     parser.add_argument('--valid_ratio', default=0.2, type=float, help='')
#     parser.add_argument('--test_ratio', default=0.2, type=float, help='')

#     parser.add_argument('--random_state', default=42, type=int, help='')
#     args = parser.parse_args()

#     args.stratified = bool(args.stratified)
#     args.legacy = bool(args.legacy)

#     FOLDS_BASE_PATH = './folds'
#     FOLDS_DIR = ''
#     if args.stratified:
#         FOLDS_DIR += 'stratified'
#         FOLDS_DIR += f'_{int(args.train_ratio * 100)}_{int(args.valid_ratio * 100)}_{int(args.test_ratio * 100)}_rand{args.random_state}'
#     elif args.legacy:
#         FOLDS_DIR += 'legacy'
#         FOLDS_DIR += f'_k{args.n_splits}_rand{args.random_state}'

#     FOLD_SAVE_PATH = os.path.join(FOLDS_BASE_PATH, FOLDS_DIR)

#     if args.stratified:
#         assert args.train_ratio + args.valid_ratio + args.test_ratio == 1.0
#         main_stratified(
#             FOLD_SAVE_PATH,
#             train_ratio=args.train_ratio,
#             valid_ratio=args.valid_ratio,
#             test_ratio=args.test_ratio,
#             random_state=args.random_state
#         )
#     elif args.legacy:
#         main_legacy(
#             FOLD_SAVE_PATH,
#             n_splits=args.n_splits,
#             random_state=args.random_state
#         )
#     else:
#         raise ValueError('Either use the stratified mode or the legacy mode')



"""
Add --full flag:
    --full 0  -> use danial_generated_reference.csv, save under ./folds
    --full 1  -> use danial_generated_reference_full.csv, save under ./folds_full
"""

from typing import List, Dict
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split, StratifiedKFold


def create_reference_csv():
    # Unchanged helper
    paths = ['single/images/0_normal', 'single/images/1_tumor']
    slide_names = []
    for path in paths:
        for name in os.listdir(path):
            if os.path.isdir(os.path.join(path, name)):
                slide_names.append(name)
    df = pd.DataFrame(slide_names, columns=['slide'])
    df = df.sort_values(by=['slide'])
    df.to_csv('danial_generated_reference.csv', index=False)


def get_patient_data_legacy():
    IMAGES_PATH = '/app/Research/datasets/camelyon17/single/images/*'
    images_folders = glob.glob(IMAGES_PATH)
    df = pd.DataFrame({
        'slide': list(map(lambda x: x.split('/')[-1], images_folders)),
        'patient': list(map(lambda x: '_'.join(x.split('/')[-1].split('_')[:2]), images_folders))
    })
    return df


def get_dataset_df(reference_csv_path: str):
    df = pd.read_csv(reference_csv_path)
    df['patient'] = df['slide'].str.split('_node').str[0]
    df = df.sort_values(by='slide')
    return df


def add_stage_data(patients_df):
    stage_df = pd.read_csv('stages.csv')
    stage_df['slide'] = stage_df['patient']. \
        str.replace('.tif', '', regex=True). \
        str.replace('.zip', '', regex=True)

    merged_df = patients_df.merge(
        stage_df[['slide', 'stage']],
        on='slide',
        how='left'
    )
    merged_df = merged_df.set_index(patients_df.index)
    return merged_df


def add_label_data(patients_df):
    label_df = pd.read_csv('labels.csv')
    merged_df = patients_df.merge(
        label_df[['slide', 'label']],
        on='slide',
        how='left'
    )
    merged_df = merged_df.set_index(patients_df.index)
    return merged_df


def create_folds_legacy(patients_df, n_splits=4, random_state=42):
    unique_patients = np.unique(patients_df['patient'].values)
    kf = KFold(n_splits=n_splits, random_state=random_state, shuffle=True)
    get_patients = lambda x: unique_patients[x]

    folds_patients = []
    for train_index, test_index in kf.split(unique_patients):
        train_index, validation_index = train_test_split(
            train_index,
            test_size=0.2,
            random_state=random_state
        )
        folds_patients.append({
            'train': get_patients(train_index),
            'validation': get_patients(validation_index),
            'test': get_patients(test_index)
        })
    return folds_patients


def create_folds_stratified(
        dataset_df,
        train_ratio,
        valid_ratio,
        test_ratio,
        random_state=42
):
    dataset_df['stratification_label'] = (
        dataset_df['label'].astype(str) + '_' + dataset_df['stage'].astype(str)
    )

    n_splits = round(1 / test_ratio)
    valid_split = valid_ratio / (train_ratio + valid_ratio)

    skf = StratifiedKFold(n_splits=n_splits, random_state=random_state, shuffle=True)
    split_data = skf.split(dataset_df, dataset_df['stratification_label'])

    folds_patients = []
    for train_index, test_index in split_data:
        train_df = dataset_df.iloc[train_index]
        test_df = dataset_df.iloc[test_index]

        train_df, valid_df = train_test_split(
            train_df,
            test_size=valid_split,
            stratify=train_df['stratification_label'],
            random_state=random_state
        )

        folds_patients.append({
            'train': train_df['slide'].values,
            'validation': valid_df['slide'].values,
            'test': test_df['slide'].values
        })

    return folds_patients


def save_folds(
        fold_to_slides: List[Dict[str, List[str]]],
        save_path
):
    os.makedirs(save_path, exist_ok=True)

    num_slides = len(fold_to_slides[0]['train']) + len(fold_to_slides[0]['validation']) + len(fold_to_slides[0]['test'])
    for i, fold in enumerate(fold_to_slides):
        train = fold['train']
        validation = fold['validation']
        test = fold['test']

        print(f'fold {i}')
        print(f'\ttrain {len(train) / num_slides:.2f}')
        print(f'\tvalidation {len(validation) / num_slides:.2f}')
        print(f'\ttest {len(test) / num_slides:.2f}')
        print(f'\ttotal {(len(train) + len(validation) + len(test)) / num_slides:.2f}, {num_slides}')

        fold_df = pd.DataFrame({
            'train': pd.Series(train),
            'validation': pd.Series(validation),
            'test': pd.Series(test)
        })
        fold_df.to_csv(os.path.join(save_path, f'fold_{i}.csv'), index=False)


def main_stratified(
        fold_save_path,
        train_ratio,
        valid_ratio,
        test_ratio,
        reference_csv_path,
        random_state=42
):
    dataset_df = get_dataset_df(reference_csv_path)
    dataset_df = add_stage_data(dataset_df)
    dataset_df = add_label_data(dataset_df)

    fold_to_slides = create_folds_stratified(
        dataset_df,
        train_ratio,
        valid_ratio,
        test_ratio,
        random_state=random_state
    )

    save_folds(fold_to_slides, fold_save_path)


def main_legacy(
        fold_save_path,
        n_splits,
        random_state
):
    dataset_df = get_patient_data_legacy()
    fold_to_slides = create_folds_legacy(
        dataset_df,
        n_splits=n_splits,
        random_state=random_state
    )
    save_folds(fold_to_slides, fold_save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Camelyon17 Fold Generator')
    parser.add_argument('--stratified', default=0, type=int, help='')
    parser.add_argument('--legacy', default=0, type=int, help='')
    parser.add_argument('--full', default=0, type=int, help='Use *_full.csv and save to folds_full')

    # Legacy args
    parser.add_argument('--n_splits', default=5, type=int, help='')

    # Stratified args
    parser.add_argument('--train_ratio', default=0.6, type=float, help='')
    parser.add_argument('--valid_ratio', default=0.2, type=float, help='')
    parser.add_argument('--test_ratio', default=0.2, type=float, help='')

    parser.add_argument('--random_state', default=42, type=int, help='')
    args = parser.parse_args()

    args.stratified = bool(args.stratified)
    args.legacy = bool(args.legacy)
    args.full = bool(args.full)

    # Choose reference file & base folder
    reference_csv = './reference_full.csv' if args.full else './reference.csv'
    FOLDS_BASE_PATH = './folds_full' if args.full else './folds'

    FOLDS_DIR = ''
    if args.stratified:
        FOLDS_DIR += 'stratified'
        FOLDS_DIR += f'_{int(args.train_ratio * 100)}_{int(args.valid_ratio * 100)}_{int(args.test_ratio * 100)}_rand{args.random_state}'
    elif args.legacy:
        FOLDS_DIR += 'legacy'
        FOLDS_DIR += f'_k{args.n_splits}_rand{args.random_state}'

    FOLD_SAVE_PATH = os.path.join(FOLDS_BASE_PATH, FOLDS_DIR)

    if args.stratified:
        # Allow small FP rounding tolerance
        assert abs(args.train_ratio + args.valid_ratio + args.test_ratio - 1.0) < 1e-8, \
            "train_ratio + valid_ratio + test_ratio must equal 1.0"
        main_stratified(
            FOLD_SAVE_PATH,
            train_ratio=args.train_ratio,
            valid_ratio=args.valid_ratio,
            test_ratio=args.test_ratio,
            reference_csv_path=reference_csv,
            random_state=args.random_state
        )
    elif args.legacy:
        main_legacy(
            FOLD_SAVE_PATH,
            n_splits=args.n_splits,
            random_state=args.random_state
        )
    else:
        raise ValueError('Either use the stratified mode or the legacy mode')
