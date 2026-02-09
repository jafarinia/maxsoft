"""
Organizes whole slide images into train/validation/test splits based on fold assignments.

Supports two different patching outputs:

- DeepZoom: Images are pre-organized in label folders (0_normal/1_tumor) and need to maintain
           this structure in the target splits
- CLAM: Images are in a flat directory structure and need to be sorted into label folders
        based on the dataset labels (labels.csv)

New in this version
-------------------
The script now accepts a flag ``--full`` (integer, ``0`` or ``1``).  
- ``--full 1`` → use the *folds_full* directory.  
- ``--full 0`` (default) → use the original *folds* directory.

Usage examples
--------------
DeepZoom
^^^^^^^^
.. code-block:: bash

    python fold_pack.py \
        --fold_dir legacy_k5_rand42 \
        --fold_number 0 \
        --base_path single/images/ \
        --target_dir single/images/ \
        --patching deepzoom            # original behaviour

    python fold_pack.py \
        --fold_dir legacy_k5_rand42 \
        --fold_number 0 \
        --base_path single/images/ \
        --target_dir single/images/ \
        --patching deepzoom \
        --full 1                      # use folds_full

CLAM
^^^^
.. code-block:: bash

    python fold_pack.py \
        --fold_dir stratified_60_20_20_rand42 \
        --fold_number 0 \
        --base_path clam/level_1/sp/no_otsu/patches/ \
        --target_dir clam/level_1/sp/no_otsu/patches/ \
        --patching clam

    python fold_pack.py \
        --fold_dir stratified_60_20_20_rand42 \
        --fold_number 0 \
        --base_path clam/level_1/sp/no_otsu/patches/ \
        --target_dir clam/level_1/sp/no_otsu/patches/ \
        --patching clam \
        --full 1
"""
import argparse
import os
import shutil
from typing import Dict, List

import pandas as pd
import yaml

from fold_generator import get_dataset_df, add_label_data

# -----------------------------------------------------------------------------
# These constants are *defaults* and may be overwritten at runtime depending on
# the value of the ``--full`` flag.  They are defined at module level so that
# helper functions can access the current setting without having to thread the
# path through every call.
# -----------------------------------------------------------------------------

FOLDS_PATH = "./folds"  # will be reassigned to "./folds_full" if --full 1

# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------

def load_fold_data(fold_dir: str, fold_number: int) -> Dict[str, List[str]]:
    """Load fold-specific data and split into train/validation/test sets."""
    fold_csv = os.path.join(FOLDS_PATH, fold_dir, f"fold_{fold_number}.csv")
    fold_df = pd.read_csv(fold_csv)

    return {
        "train": fold_df["train"].dropna().values,
        "validation": fold_df["validation"].dropna().values,
        "test": fold_df["test"].dropna().values,
    }


def create_split_directories(
    fold_dir: str,
    fold_number: int,
    target_dir: str,
) -> Dict[str, str]:
    """Create necessary directories for train/validation/test splits."""
    target_dir_base = os.path.join(target_dir, fold_dir, f"fold_{fold_number}")

    directories: Dict[str, str] = {}
    for split in ["train", "validation", "test"]:
        split_dir = os.path.join(target_dir_base, split)
        os.makedirs(split_dir, exist_ok=True)
        directories[split] = split_dir

    with open(f"{target_dir_base}/fold_info.yaml", "w") as f:
        yaml.dump(
            {
                "fold_dir": fold_dir,
                "fold_number": fold_number,
                "folds_path": FOLDS_PATH,
            },
            f,
            default_flow_style=False,
        )

    return directories


def organize_slides_deepzoom(
    base_path: str,
    split_directories: Dict[str, str],
    fold_data: Dict[str, List[str]],
):
    """Organize images for DeepZoom tiler output."""
    for label in ["0_normal", "1_tumor"]:
        for split, slides in fold_data.items():
            split_dir = split_directories[split]

            target_split_label_folder = os.path.join(split_dir, label)
            os.makedirs(target_split_label_folder, exist_ok=True)

            for slide in slides:
                src = os.path.join(base_path, label, slide)
                if os.path.exists(src):
                    dst = os.path.join(target_split_label_folder, slide)
                    shutil.move(src, dst)


def organize_slides_clam(
    base_path: str,
    split_directories: Dict[str, str],
    fold_data: Dict[str, List[str]],
    dataset_df: pd.DataFrame,
):
    """Organize images for CLAM patch extraction."""
    for label in ["0_normal", "1_tumor"]:
        for split, slides in fold_data.items():
            split_dir = split_directories[split]

            target_split_label_folder = os.path.join(split_dir, label)
            os.makedirs(target_split_label_folder, exist_ok=True)

            for slide in slides:
                slide_label = dataset_df[dataset_df["slide"] == slide]["label"].iloc[0]
                # print('slide: ', slide, 'slide label: ', slide_label,'actuall label: ', label)
                if slide_label == label:
                    src = os.path.join(base_path, slide)
                    dst = os.path.join(target_split_label_folder, slide)
                    shutil.move(src, dst)


# -----------------------------------------------------------------------------
# CLI entry points
# -----------------------------------------------------------------------------

def main_deepzoom(
    fold_dir: str,
    fold_number: int,
    base_path: str,
    target_dir: str,
):
    fold_data = load_fold_data(fold_dir, fold_number)
    split_directories = create_split_directories(fold_dir, fold_number, target_dir)

    organize_slides_deepzoom(base_path, split_directories, fold_data)


def main_clam(
    fold_dir: str,
    fold_number: int,
    base_path: str,
    target_dir: str,
):
    if args.full == 1: 
        dataset_df = get_dataset_df('./reference_full.csv')
    else:
        dataset_df = get_dataset_df('./reference.csv')
    dataset_df = add_label_data(dataset_df)

    fold_data = load_fold_data(fold_dir, fold_number)
    split_directories = create_split_directories(fold_dir, fold_number, target_dir)

    organize_slides_clam(base_path, split_directories, fold_data, dataset_df)


# -----------------------------------------------------------------------------
# Main script
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Organize images into train/validation/test folders",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--fold_dir", type=str, required=True, help="Directory containing fold CSV files"
    )
    parser.add_argument("--fold_number", type=int, required=True, help="Fold number to process")
    parser.add_argument("--base_path", type=str, required=True, help="Base path where source images are located")
    parser.add_argument("--target_dir", type=str, required=True, help="Target directory for organized folders")
    parser.add_argument(
        "--patching",
        type=str,
        choices=["deepzoom", "clam"],
        required=True,
        help="Patching method that determines how images are organised",
    )
    parser.add_argument(
        "--full",
        type=int,
        choices=[0, 1],
        default=0,
        help="Set to 1 to use the folds_full directory instead of folds",
    )

    args = parser.parse_args()

    # ---------------------------------------------------------------------
    # Select the appropriate folds directory based on the --full flag.
    # This assignment happens *before* any helper function that relies on
    # FOLDS_PATH is called, so those functions will see the correct path.
    # ---------------------------------------------------------------------

    FOLDS_PATH = "./folds_full" if args.full == 1 else "./folds"

    if args.patching == "deepzoom":
        main_deepzoom(args.fold_dir, args.fold_number, args.base_path, args.target_dir)
    elif args.patching == "clam":
        main_clam(args.fold_dir, args.fold_number, args.base_path, args.target_dir)
