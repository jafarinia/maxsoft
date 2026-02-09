# Some parts taken from https://github.com/olgarithmics/ICLR_CAMIL!

from __future__ import print_function, division

import os
import sys
from typing import Callable, Optional

import h5py
import numpy as np
import openslide
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Dataset

sys.path.append('/opt/ASAP/bin')

import multiresolutionimageinterface as mir


class WholeSlideBagFP(Dataset):
    def __init__(
            self,
            file_path,
            transform=None,
            custom_downsample=1,
            target_patch_size=-1,
            args=None,
    ):
        """
        Args:
            file_path (string): Path to the .h5 file containing patched data.
            custom_transforms (callable, optional): Optional transform to be applied on a sample
            custom_downsample (int): Custom defined downscale factor (overruled by target_patch_size)
            target_patch_size (int): Custom defined image size before embedding
        """
        self.file_path = file_path
        self.slide_name = os.path.splitext(os.path.basename(self.file_path))[0]
        self.args = args

        self.wsi = self._get_wsi()
        self.mask = self._get_mask()
        self.transform = transform

        self.patch_level = None
        self.patch_size = None
        self.length = None
        self.target_patch_size = None
        self._get_wsi_metadata(custom_downsample, target_patch_size)

        self.summary()

    def _get_wsi(self):
        slide_path = get_slide_path(self.args, self.slide_name)
        wsi = openslide.open_slide(slide_path)
        return wsi

    def _get_mask(self):
        mask_path = get_mask_path(self.args, self.slide_name)
        # mask = openslide.open_slide(mask_path)

        reader = mir.MultiResolutionImageReader()
        mask = reader.open(mask_path)

        return mask

    def _get_wsi_metadata(self, custom_downsample, target_patch_size):
        with h5py.File(self.file_path, "r") as f:
            dset = f['coords']
            self.patch_level = f['coords'].attrs['patch_level']
            self.patch_size = f['coords'].attrs['patch_size']
            self.length = len(dset)
            if target_patch_size > 0:
                self.target_patch_size = (target_patch_size,) * 2
            elif custom_downsample > 1:
                self.target_patch_size = (self.patch_size // custom_downsample,) * 2
            else:
                self.target_patch_size = None

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        with h5py.File(self.file_path, 'r') as hdf5_file:
            coord = hdf5_file['coords'][idx]
        img = self.wsi.read_region(coord, self.patch_level, (self.patch_size, self.patch_size)).convert('RGB')

        # TODO I believe the coords are in level `patch_level`, not level 0.
        #  (https://github.com/mahmoodlab/CLAM/issues/289)
        # mask = self.mask.read_region(coord, self.patch_level, (self.patch_size, self.patch_size)).convert('L')
        img_mask = self.mask.getUCharPatch(
            int(coord[0]),  # startX
            int(coord[1]),  # startY
            int(self.patch_size),  # width
            int(self.patch_size),  # height
            int(self.patch_level)  # level
        )

        # TODO double check the condition
        # Unofficial reference: https://academictorrents.com/details/fedc1a6b331fb8d9e56001ebad8429621bbf2379
        # (Peter Bandi is a PhD student in the Computational Pathology group of the Pathology Department of the Radboud University Medical Center)
        #  "1. Generated mask files were added for each annotated WSI and 50 additional WSI without tumor with
        #       value 1 for normal tissue,
        #       and 2 for tumor areas in the corresponding WSI."
        # In Camelyon17 masks > (Background == 0) (Normal == 1) (Tumor == 2)
        label = 1 if np.any(img_mask == 2) else 0

        # TODO double check the order
        position = np.asarray([coord[0], coord[1]])

        if self.target_patch_size is not None:
            img = img.resize(self.target_patch_size)

        sample = {
            'input': img,
            'label': torch.tensor(label),
            'position': position,
            # 'patch_name': patch_name,
            'slide_name': self.slide_name,
        }

        if self.transform:
            sample = self.transform(sample)

        return sample

    def summary(self):
        hdf5_file = h5py.File(self.file_path, "r")
        dset = hdf5_file['coords']
        for name, value in dset.attrs.items():
            print(name, value)

        print('\nfeature extraction settings')
        print('target patch size: ', self.target_patch_size)


def get_slide_path(args, slide_name):
    dataset_dirs = {
        'camelyon17': os.path.join('/', 'external_hd', 'CAMELYON17', 'images')
    }
    dataset_slides_path = dataset_dirs[args.dataset]
    slide_path = os.path.join(dataset_slides_path, f'{slide_name}.tif')
    return slide_path


def get_mask_path(args, slide_name):
    dataset_dirs = {
        'camelyon17': os.path.join('/', 'external_hd', 'CAMELYON17', 'masks')
    }
    dataset_slides_path = dataset_dirs[args.dataset]
    slide_path = os.path.join(dataset_slides_path, f'{slide_name}_mask.tif')
    return slide_path


def get_dataloader(
        args,
        bag_path: str,
        transforms: Optional[Callable] = None,
):
    dataset = WholeSlideBagFP(
        file_path=bag_path,
        transform=transforms,
        args=args
    )
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False
    )
    return dataloader, len(dataset)
