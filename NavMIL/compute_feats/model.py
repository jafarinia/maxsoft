import importlib.util
import os
from transformers import CLIPVisionModelWithProjection
from collections import OrderedDict
from pprint import pprint
from typing import Tuple, Optional
import torchvision.models as models
from huggingface_hub import login, hf_hub_download
import timm
import torch
import torch.nn as nn
import torchvision.models as models
from huggingface_hub import hf_hub_download
from torchvision.models import (
    ResNet18_Weights, ResNet34_Weights, ResNet50_Weights, ResNet101_Weights
)

spec = importlib.util.spec_from_file_location(
    "dsmil",
    "../mil/models/classifiers.py"
)
mil = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mil)

from helpers import check_layers
from utils_compute_feats import (
    vision_transformer_dino as vits_dino,
)
from constants import specified_archs


def dino_normal_model(args):
    if args.backbone in vits_dino.__dict__.keys():
        model = vits_dino.__dict__[args.backbone](patch_size=args.patch_size, num_classes=0)
        embed_dim = model.embed_dim
    else:
        print(f"Unknow architecture: {args.backbone}")

    return model, embed_dim


def get_embedder_backbone(args):
    pretrain = None
    norm = None
    if args.norm_layer == 'instance':
        norm = nn.InstanceNorm2d
        pretrain = False
    elif args.norm_layer == 'batch':
        norm = nn.BatchNorm2d
        pretrain = args.weights == 'ImageNet'


    if args.backbone in specified_archs and args.embedder == 'DINO':
        model, num_feats = dino_normal_model(args)
    elif args.backbone == 'provgiga_tile_encoder':
        ## add API token for provgiga to your environment
        raise NotImplementedError('ensure you have api token in your environment, then you can remove this line')
        model = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=True)
        num_feats = 1536
    elif args.backbone == 'DINO_vits16':
        model = torch.hub.load('facebookresearch/dino:main', 'dino_vits16')
        num_feats = 384
    elif args.backbone == "UNI_encoder":
        ## add your API token for uni hugging face here
        api_token=None  
        raise NotImplementedError('ensure to add api token above, then you can remove this line')

        model = timm.create_model(
            "vit_large_patch16_224", # Model architecture
            pretrained=True, # Load pretrained weights
            img_size=224, # Image size is 224x224
            num_classes=0, # No classification head (feature extractor mode)
            init_values=1.0, # Layer scale initialization value
            global_pool="token", # Use token pooling (default for ViT)
            # dynamic_img_size=True # Allow dynamic image size
        )
        model_weights_path = hf_hub_download(repo_id="MahmoodLab/UNI", filename="pytorch_model.bin", use_auth_token=api_token)

        model.load_state_dict(torch.load(model_weights_path))
        num_feats = 1024
    else:
        raise Exception('wrong backbone choice')

    print('model', model)

    for param in model.parameters():
        param.requires_grad = False
    if isinstance(model, models.ResNet):
        model.fc = nn.Identity()
    return model, num_feats


def get_embedder(args, backbone: nn.Module, num_feats: int) -> Tuple[nn.Module, Optional[nn.Module]]:
    embedder = mil.IClassifier(backbone, num_feats, output_class=args.num_classes).cuda()
    print('Using pretrained features.')
    _load_model_weights(args, embedder)
    return embedder


def _load_model_weights(args, embedder: mil.IClassifier):
    weights = args.weights

    if 'DINO' == args.embedder:
        state_dict_weights = _get_dino_weight(args, weights)
    else:
        print('Didnt load any weights for the embedder!')
        return

    check_layers(
        model_state_dict=embedder.state_dict(),
        weights_state_dict=state_dict_weights,
        header='Emebedder',
        align=False
    )
    print('state_dict_weights:')

    state_dict_init = embedder.state_dict()
    new_state_dict = OrderedDict()
    print(f'Assigning new layer names...')
    for (loaded_key_i, loaded_val_i), (init_key_i, init_val_i) in zip(
            state_dict_weights.items(), state_dict_init.items()
    ):
        print(f'Weight key {loaded_key_i} > {init_key_i}')
        new_state_dict[init_key_i] = loaded_val_i


    msg = embedder.load_state_dict(new_state_dict, strict=False)
    print(f'Loaded the embedder weights...')
    print('msg:', msg)

    os.makedirs(os.path.join('embedders', args.embedder, args.dataset), exist_ok=True)
    embedder_name = 'embedder.pth'
    embedder_path = os.path.join('embedders', args.embedder, args.dataset, embedder_name)
    torch.save(new_state_dict, embedder_path)
    print(f'Saved the embedder being used at {embedder_path}')


def _get_dino_weight(args, weights_path: str):
    full_checkpoint = torch.load(weights_path)
    state_dict_weights = full_checkpoint['teacher']

    return state_dict_weights

