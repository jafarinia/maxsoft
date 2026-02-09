import glob
import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Callable, Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from enum import Enum

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Position(Enum):
    TOP_LEFT = 0
    TOP = 1
    TOP_RIGHT = 2
    RIGHT = 3
    BOTTOM_RIGHT = 4
    BOTTOM = 5
    BOTTOM_LEFT = 6
    LEFT = 7


class BagDataset:
    def __init__(
            self,
            patch_paths: List[str],
            transform: Optional[Callable] = None,
            patch_labels: Dict[str, int] = None,
            args=None,
    ):
        self.patch_paths = patch_paths
        self.slide_name = self._get_slide_name()
        self.transform = transform
        self.patch_labels = patch_labels or {}
        self.args = args
        if 'sicap' not in args.dataset:
            self.patch_mapping = self._get_patch_mapping()

    def _get_patch_mapping(self):
        """
        Create a mapping from (col, row) coordinates to patch paths.
        This allows for quick lookup of neighboring patches.

        :return: Dictionary mapping (col, row) -> patch_path.
        """
        patch_mapping = {}
        for path in self.patch_paths:
            patch_name = Path(path).stem
            col, row = map(int, patch_name.split('-')[0].split('_'))
            patch_mapping[(col, row)] = path
        return patch_mapping

    def _get_slide_name(self) -> str:
        """
        Get the slide name from the first patch file path.

        :return: Slide name.
        """
        temp_path = self.patch_paths[0]
        slide_name = temp_path.split(os.path.sep)[-2]
        return slide_name

    def _get_patch_neighbors(self, position) -> Dict[Position, Optional[Dict[str, Any]]]:
        """
        Get neighboring patches for a given (col, row) position.

        :param col: Column index of the current patch.
        :param row: Row index of the current patch.
        :return: Dictionary with neighbors at each position.
                 Each neighbor is represented as a dictionary with 'input' and 'label'.
                 If a neighbor does not exist, its value is None.
        """
        col, row = position
        neighbors = {}

        neighbor_offsets = {
            Position.TOP_LEFT: (-1, -1),
            Position.TOP: (0, -1),
            Position.TOP_RIGHT: (1, -1),
            Position.RIGHT: (1, 0),
            Position.BOTTOM_RIGHT: (1, 1),
            Position.BOTTOM: (0, 1),
            Position.BOTTOM_LEFT: (-1, 1),
            Position.LEFT: (-1, 0)
        }

        for position, (dx, dy) in neighbor_offsets.items():
            neighbor_coords = (col + dx, row + dy)
            if neighbor_coords in self.patch_mapping:
                neighbor_path = self.patch_mapping[neighbor_coords]
                neighbor_img = Image.open(neighbor_path)
                # neighbor_label = self.patch_labels.get(
                #     os.path.join(*neighbor_path.split(os.path.sep)[-3:]), -1
                # )
                neighbors[position] = {
                    'input': neighbor_img,
                    # 'label': neighbor_label
                }
            else:
                neighbors[position] = None

        return neighbors

    def __len__(self) -> int:
        return len(self.patch_paths)

    def __getitem__(self, idx):
        img_path = self.patch_paths[idx]
        img = Image.open(img_path)

        patch_name = Path(img_path).stem

        # Camelyon16 Patch Name Convention: {col}_{row}-17.jpeg > 116_228-17.jpeg
        # TCGA       Patch Name Convention: {col}_{row}.jpeg    > 116_228-17.jpeg
        # sicap                             {slide_id}_{region}_{col}_{row}_{subpatch} -> subpatch is TR TL BR BL, so this should be converted
        # First comes col (x-coordinate), then row (y-coordinate)
        if 'sicap' not in self.args.dataset:
            col, row = patch_name.split('-')[0].split('_')
            position = np.asarray([int(col), int(row)])
            patch_address = os.path.join(*img_path.split(os.path.sep)[-3:])  # class/bag_name/patch_name.jpeg
            bag_name = self.slide_name

        else:
            position = '_'.join(patch_name.split('_')[1:])
            patch_address = os.path.join(*img_path.split(os.path.sep)[-2:])  # /bag_name/patch_name.jpeg
            # bag_name = img_path.split(os.path.sep)[-2]
            bag_name = self.slide_name
            


        # patch_address = os.path.join(*img_path.split(os.path.sep)[-3:])  # class_name/bag_name/patch_name.jpeg
        class_name, bag_name = img_path.split(os.path.sep)[-3], img_path.split(os.path.sep)[-2]
        # if self.args.dataset == 'camelyon16':
        #     patch_address = os.path.join(class_name, bag_name, f'{col}_{row}.jpeg')
        # class_name, bag_name = img_path.split(os.path.sep)[-3], img_path.split(os.path.sep)[-2]
        # patch_address = os.path.join(class_name, bag_name, patch_name)
        label = self.patch_labels.get(patch_address, -1)  # TCGA doesn't have patch labels, set -1 to ignore

        # TODO CLAM Patches, clean this up later
        # TODO this is will not affect sicap, thus the logic may not be applicable in future
        if self.args.bags_path is not None:
            if self.args.dataset == 'camelyon17':
                sample_key = next(iter(self.patch_labels))
                if sample_key.startswith('patient_'):
                    patch_address = os.path.join(*img_path.split(os.path.sep)[-2:])  # bag_name/patch_name.jpeg
                    label = self.patch_labels.get(patch_address, -1)

        if self.args and self.args.dataset in ['camelyon16', 'camelyon17']:
            assert label != -1, f"Label not found for {patch_address}, | sample key: {list(self.patch_labels.keys())[0]}'"

        sample = {
            'input': img,
            'label': torch.tensor(label),
            'position': position,
            # 'patch_name': patch_name,
            'slide_name': self.slide_name,
        }

        if self.args.aug_scope == 'context_aware':
            if 'sicap' in self.args.dataset:
                raise NotImplementedError()
            sample['neighbors'] = self._get_patch_neighbors(position)

        if self.transform:
            sample = self.transform(sample)
        
        return sample


def get_dataloader(
        args,
        bag_path: str,
        patch_labels: Dict[str, int] = None,
        transforms: Optional[Callable] = None,
) -> Tuple[DataLoader, int]:
    """
    Create a bag dataset and its corresponding data loader.

    This function creates a bag dataset from the provided list of patch file paths and prepares a data loader to access
    the data in batches. The bag dataset is expected to contain bag-level data, where each bag is represented as a
    collection of instances.

    Args:
        args (object): An object containing arguments or configurations for the data loader setup.
        patches (List[str]): A list of file paths representing patches.
        patch_labels (dict): A dict in the form {patch_name: patch_label}

    Returns:
        tuple: A tuple containing two elements:
            - dataloader (torch.utils.data.DataLoader): The data loader to access the bag dataset in batches.
            - dataset_size (int): The total number of bags (patches) in the dataset.
    """
    
    patches = sorted(
        glob.glob(os.path.join(bag_path, '*.jpg')) + \
        glob.glob(os.path.join(bag_path, '*.jpeg'))
    )

    transformed_dataset = BagDataset(
        patch_paths=patches,
        transform=transforms,
        patch_labels=patch_labels,
        args=args
    )

    dataloader = DataLoader(
        transformed_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False
    )
    return dataloader, len(transformed_dataset)
