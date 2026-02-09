import argparse
import ast
import os
import re
import random
import numpy as np
import torch


from mil.runner import Runner
from mil.trainers import (
    InvertedSoftMaxPoolingTrainer,
)
from mil.trainers.utils.constants import SAVE_PATH
from mil.trainers.utils.functions import pretty_print

print('Imports Finished.')

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu":
    raise Exception("WE ONLY WANT GPU")


class ParseNArgs(argparse.Action):
    """
    Custom argparse.Action to handle cases where arguments with spaces are passed
    as a single quoted string

    For example:
        --additional_embeddings="emb_1 emb_2"

    Useful for args that are of type nargs='+'
    """

    def __call__(self, parser, namespace, values, option_string=None):
        # Check if the first value is a single string that looks like a list
        if isinstance(values, list) and len(values) == 1 and values[0].startswith("[") and values[0].endswith("]"):
            try:
                # Safely evaluate the string as a Python literal (e.g., convert "['128', '64']" to ['128', '64'])
                values = ast.literal_eval(values[0])
                if not isinstance(values, list):
                    raise ValueError("Parsed value is not a list")
            except Exception as e:
                raise argparse.ArgumentTypeError(f"Failed to parse argument {values[0]} as a list: {e}")
        else:
            # Handle regular space-separated strings
            values = values[0].split() if isinstance(values, list) and len(values) == 1 else values

        setattr(namespace, self.dest, values)


def get_args_parser():
    parser = argparse.ArgumentParser(description='Train MIL Models on patch features learned by the SSL method')
    parser.add_argument('--num_classes', default=1, type=int, help='Number of output classes [2]')
    parser.add_argument('--hidden_size', default=128, type=int)
    parser.add_argument('--lr', default=2e-4, type=float, help='Initial learning rate [0.0002]')
    parser.add_argument('--num_epochs', default=200, type=int, help='Number of total training epochs [40|200]')
    parser.add_argument('--gpu_index', type=int, nargs='+', default=(0,), help='GPU ID(s) [0]')
    parser.add_argument('--weight_decay', default=5e-3, type=float, help='Weight decay [5e-3]')
    parser.add_argument('--eta_min', default=5e-06, type=float)
    parser.add_argument('--dataset', default='camelyon16', type=str, help='Dataset folder name')
    parser.add_argument('--embedding', default='SimCLR', type=str, help='Embeddings to be used for feature computation')
    parser.add_argument('--split', default=0.2, type=float, help='Training/Validation split [0.2]')
    parser.add_argument('--dropout_node', default=0, type=float, help='Bag classifier dropout rate [0]')
    parser.add_argument('--non_linearity', default=1, type=float, help='Additional nonlinear operation [0]')
    parser.add_argument('--average', type=bool, default=True,
                        help='Average the score of max-pooling and bag aggregating')

    parser.add_argument('--dropout_inverted', default=0, type=float,
                        help='dropout for inverted bottleneck in maxpooling')

    parser.add_argument(
        '--weight_init__weight_init_i__weight_init_b',
        default='[\'xavier_normal\', \'xavier_normal\', \'xavier_normal\']',
        help='weight initialization'
    )

    parser.add_argument(
        '--optimizer',
        default='adamw',
        type=str,
        choices=['adamw'],
        help='optimizer'
    )
    parser.add_argument(
        '--scheduler',
        default='cosine',
        type=str,
        choices=['cosine'],
        help='scheduler'
    )
    parser.add_argument('--num_processes', default=8, type=int,
                        help='number of processes for multiprocessing of data loading')


    # Data Loading
    parser.add_argument(
        '--use_mp',
        default=0,
        choices=[0, 1],
        type=int,
        help='use multiprocessing for dataloading or not'
    )
    parser.add_argument(
        '--preload_memory',
        default=1,
        choices=[0, 1],
        type=int,
        help='Whether to preload all input data to main memory or not'
    )

    # Architecture and Calibration
    parser.add_argument('--arch', default='inverted-softmax-pooling', type=str, help='architecture')
    parser.add_argument('--bins', default=10, type=int, help='number of bins for calibration diagrams')

    # For MIL datasets (Musk1, Musk2, Fox, Tiger, Elephant)
    parser.add_argument('--cv_num_folds', default=10, type=int, help='Number of cross validation fold [10]')
    parser.add_argument('--cv_current_fold', default=0, type=int, help='Current fold for cross validation')
    parser.add_argument('--cv_valid_ratio', default=0.2, type=float, help='Current fold for cross validation')

    # For LambdaTrainer (and its subclasses)
    parser.add_argument('--soft_average', default=0, choices=[0, 1], type=int)
    parser.add_argument('--lambda_lr_multiplier', default=0.1, type=float,
                        help='intial lr multiplied by this number for lambda')

    parser.add_argument('--num_heads', default=6, type=int)
    parser.add_argument('--k', default=200, type=int, help='top k')

    parser.add_argument('--activation', default='relu', type=str, help='activation function used in semi transforer')
    parser.add_argument('--clip_grad', default=None, type=float, help='gradient clipping or not and the way to do it')

    parser.add_argument(
        '--depth', default=1, type=int,
        help="depth of transformer = number of encoder blocks"
    )
    parser.add_argument(
        '--betas', default='[0.9, 0.999]', help='betas of adamw optimizer'
    )

    parser.add_argument(
        '--seed', default=33, choices=list(range(1, 50)), type=int,)

    # For Optimization
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations (for increasing the effective batch size')
    parser.add_argument('--l2normed_embeddings', default=0, type=int,
                        help='whether to l2 norm embeddings before feed forward or not')

    # Augmentation
    parser.add_argument(
        '--additional_embeddings',
        nargs='+',
        type=str,
        help='List of embedding names to use for patch augmentation',
        default=None,
        action=ParseNArgs
    )
    parser.add_argument(
        '--aug',
        default='per_slide',
        type=str, choices=['per_slide', 'per_patch'],
        help='augmentation type',
    )

    parser.add_argument(
        '--shuffle_slides',
        default=1,
        type=int,
        choices=[0, 1],
        help='',
    )
    parser.add_argument(
        '--sampling',
        default='mixed',
        type=str,
        help='',
    )
    # For SoftMaxPoolingTrainer
    parser.add_argument(
        '--softmax_beta',
        default=5,
        type=float,
        help='Controls the sharpness of the softmax distribution.'
    )

    # For CAMELYON17 `patient_086_node_0` and others that might occur in the future
    parser.add_argument(
        '--drop_corrupted',
        default=0,
        type=int,
        help='Set to 1 to drop corrupted slides (e.g., slides with label 1 but no tumorous patches), '
             'or 0 to keep them. Default is 0.'
    )

    # Reference for ITC handling: https://github.com/mahmoodlab/CLAM/issues/52#issuecomment-835536471
    parser.add_argument(
        '--itc',
        default='default',
        type=str,
        choices=['default', 'normal', 'normal_and_drop_tumor_patches'],
        help='How to handle ITC (Isolated Tumor Cells) slides: '
             'keep original labels, '
             'relabel as normal, or '
             'relabel as normal and remove tumor patches'
    )
    parser.add_argument(
        '--weight_init_file',
        default=None,
        type=str,
        help='Path to weight init pth file, overrides the `weight_init__weight_init_i__weight_init_b` arg'
    )

    parser.add_argument(
        '--instance_norm',
        default=0,
        type=int,
        help='Instance Normalization, only for MaxPooling'
    )

    parser.add_argument(
        '--criterion',
        type=str,
        default='cross_entropy',
        choices=['cross_entropy', 'cross_entropy_no_sigmoid']
    )

    # Thresholds
    parser.add_argument(
        '--optimal_threshold',
        type=str,
        default='0.5',
        choices=['0.5', 'dsmil']
    )

    parser.add_argument(
        '--log_train_patch_metrics',
        type=int,
        default=0,
        help='Should we log patch metrics for the train split? '
             'Not doing so significantly speeds up training, especially for augmentation runs where the train set length is essentially multiplied'
    )

    parser.add_argument(
        '--aug_fixed_num_iterations',
        type=int,
        default=0,
    )

    parser.add_argument(
        '--test_dataset',
        type=str,
        default=None,
        help="target test dataset where the additional test embeddings are for",
    )

    parser.add_argument(
        '--noisy_and_init_thresholds',
        type=float,
        default=0.5,
        help="NoisyAND threshold for each class (b in the paper)",
    )
    
    parser.add_argument(
        '--noisy_and_sharpness',
        type=float,
        default=10.0,
        help="NoisyAND sharpness (a in the paper)",
    )

    return parser


def get_run_name(args, trainer):
    base_run_name = f'{args.embedding}_{str(trainer)}'
    save_path_base = os.path.join(SAVE_PATH, args.dataset)

    previous_run_dirs = [d for d in os.listdir(save_path_base) if os.path.isdir(os.path.join(save_path_base, d))]
    filtered_dirs = [dir for dir in previous_run_dirs if re.match(rf'^{base_run_name}_\d+$', dir)]
    run_numbers = [int(re.findall(r'\d+$', dir)[0]) for dir in filtered_dirs]

    last_run_number = max(run_numbers) if run_numbers else 0
    run_number = last_run_number + 1

    run_name = f'{base_run_name}_{run_number}'
    return run_name


def validate_args(args):
    seed_everything(args.seed)
    args.use_mp = bool(args.use_mp)
    assert args.use_mp == False, "multi process loading is not ensured to work consistently across all datasets"
    emb = args.embedding.lower()


    args.preload_memory = bool(args.preload_memory)
    args.soft_average = bool(args.soft_average)
    args.shuffle_slides = bool(args.shuffle_slides)

    mil_dataset_to_num_feats_mapping = {
        'musk1': 166,
        'musk2': 166,
        'elephant': 230,
        'fox': 230,
        'tiger': 230
    }

    if args.dataset in mil_dataset_to_num_feats_mapping.keys():
        args.feats_size = mil_dataset_to_num_feats_mapping[args.dataset]
        print(f'Setting feats_size to {args.feats_size} for {args.dataset}')
    else:
        args.embedding, args.feats_size = args.embedding.split('|')
        args.feats_size = int(args.feats_size)

    if 'uni' in emb:
        assert args.feats_size == 1024, f"feats_size must be 1024 for embedding '{args.embedding}', got {args.feats_size}"
    elif 'prov' in emb:
        assert args.feats_size == 1536, f"feats_size must be 1536 for embedding '{args.embedding}', got {args.feats_size}"

    if args.scheduler == 'disabled':
        args.scheduler = 'none'

    args.drop_corrupted = bool(args.drop_corrupted)

    if not args.weight_init_file:
        args.weight_init_file = None

    args.instance_norm = bool(args.instance_norm)
    args.log_train_patch_metrics = bool(args.log_train_patch_metrics)

    return args

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)     
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

    print(f"[INFO] Random seed set to {seed}")

def main():
    parser = argparse.ArgumentParser('MILFormer Trainer', parents=[get_args_parser()], add_help=False)
    args = parser.parse_args()
    args = validate_args(args)
    args.betas = ast.literal_eval(''.join(args.betas))  # for sweep
    args.weight_init__weight_init_i__weight_init_b = ast.literal_eval(
        ''.join(args.weight_init__weight_init_i__weight_init_b)
    )
    gpu_ids = tuple(args.gpu_index)
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(str(x) for x in gpu_ids)

    arch_registry = {
        'inverted-softmax-pooling': InvertedSoftMaxPoolingTrainer,
    }
    try:
        trainer = arch_registry[args.arch](args)
    except KeyError as e:
        raise Exception(f'Invalid Architecture: {args.arch} | Choose from: {arch_registry.keys()}')

    print(f'*** Run Config *** ')
    pretty_print({**vars(args)})

    runner = Runner(args, trainer)
    runner.run()


if __name__ == '__main__':
    main()