import json
import os
import random

import numpy as np
import torch
from PIL import Image

# AugDiff uses transforms from https://github.com/gatsby2016/Augmentation-PyTorch-Transforms
import transforms_gatsby as gatsby_transforms


def get_patch_augmentations(
        args,
):
    """
    This function has to be called after `seed_everything` function,
    so that the classes are instantiated with the a set of random parameters according to the seed.
    """

    augmentations = {
        # Hyperparams here are exactly the same as described in AugDiff appendix (Section 7.1)
        'rotation': gatsby_transforms.RandomChoice([
            # 'augdiff_rotation': gatsby_transforms.DanialRandomChoice([
            gatsby_transforms.RandomHorizontalFlip(p=1),
            gatsby_transforms.RandomVerticalFlip(p=1),
            gatsby_transforms.AutoRandomRotation()
        ]),
        'elastic': gatsby_transforms.RandomElastic(alpha=2, sigma=0.06),
        'affine': gatsby_transforms.RandomAffineCV2(alpha=0.1),
        'gaussian_blur': gatsby_transforms.RandomGaussBlur(radius=[0.5, 1.5]),
        'color_jitter': gatsby_transforms.ColorJitter(brightness=(0.65, 1.35), contrast=(0.5, 1.5)),
        'hed': gatsby_transforms.HEDJitter(theta=0.05),
    }

    return augmentations


class Wrap:
    def __init__(self, transform):
        self.transform = transform
        # self.whole_sample = whole_sample

    def __call__(self, sample):
        sample['input'] = self.transform(sample['input'])
        return sample

