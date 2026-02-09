import random
from typing import Dict, Callable

from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torchvision.transforms import Compose, ToTensor, Resize, Normalize

from augmentations import Wrap
from constants import specified_archs

PLIP_IMAGENET_DEFAULT_MEAN = (0.48145466, 0.4578275, 0.40821073)
PLIP_IMAGENET_DEFAULT_STD = (0.26862954, 0.26130258, 0.27577711)


def get_transforms(
        args,
        patch_augmentations: Dict[str, Callable] = None
):
    transforms = [
        Wrap(Resize(224)),
    ]

    if args.aug is not None:
        if args.aug_scope == 'patch_wise':
            augmentation = Wrap(patch_augmentations[args.aug])
        transforms.append(augmentation)

    transforms.append(
        Wrap(ToTensor())
    )
    
    if args.imagenet_normalize and (args.backbone in [*specified_archs, 'vitbasetimm']):
        if args.imagenet_normalize==1:
            transforms.append(
                Wrap(Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
            )
        elif args.imagenet_normalize==2:
            # PLIP has different values for IMAGENET MEAN & STD
            transforms.append(
                Wrap(Normalize(PLIP_IMAGENET_DEFAULT_MEAN, PLIP_IMAGENET_DEFAULT_STD))
            )
    
    return Compose(transforms)
