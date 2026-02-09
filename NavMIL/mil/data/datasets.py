import glob
import os
import time
from typing import List, Callable, Optional
from tqdm import tqdm
import multiprocessing as mp
import os
import torch
import numpy as np
from typing import Optional, Callable
from tqdm import tqdm
import multiprocessing as mp
import os
from typing import Optional, Callable
import numpy as np
import torch
from tqdm import tqdm
import numpy as np
import pandas as pd
import torch
from sklearn.utils import shuffle
from torch.utils.data import Dataset

from .constants import DATASETS_PATH, EMBEDDINGS_PATH, SPLITS_PATH
from .load_histo import load_data, get_bag_feats
from .load_mil import load_mil_data

DEBUG_ENABLED = os.environ.get('DEBUG_ENABLED', '').lower() == 'true'


class HistoDataset(Dataset):
    def __init__(
            self,
            dataset_name: str,
            embedding_name: str,
            split_name: str,
            args,
            transforms: Optional[Callable] = None
    ):
        self.dataset_name = dataset_name
        self.embedding_name = embedding_name
        self.split_name = split_name
        self.split = split_name
        self.args = args

        self.bags_df = self._get_bags_df()
        self.preload = self.args.preload_memory

        if self.preload:
            print(f'Loading {str(self)}... (mp={self.args.use_mp})...', end='')
            tmp = self.args.dataset 
            self.args.dataset = self.dataset_name
            start_time = time.time()
            (
                self._all_labels,
                self._all_feats,
                self._all_feats_labels,
                self._all_positions,
                self._all_slide_names
            ) = load_data(self.bags_df, self.embedding_name, self.args)
            self.args.dataset = tmp
            print(f'DONE (Took {(time.time() - start_time):.1f}s)')

        self._stages = self._get_stages()

        if self.args.drop_corrupted:
            self._find_and_drop_corrupted_slides()

        if self.args.itc == 'normal':
            self._relabel_itc_slides_as_normal()
        elif self.args.itc == 'normal_and_drop_tumor_patches':
            self._relabel_itc_slides_as_normal()
            self._find_and_drop_itc_tumor_patches()

        self.transforms = transforms

    def _get_bags_df(self):
        raise NotImplementedError

    def _find_and_drop_corrupted_slides(self):
        """
        A slide is considered corrupted if it has a label of 1 (tumorous) but none
         of its patches have a label of 1, e.g., `patient_086_node_0`, where tumorous
         patches were dropped during the tiling process.
        """
        if self._all_feats_labels is None:
            return

        slides_to_drop = []
        for idx in range(len(self)):
            bag_label = self._all_labels[idx]
            is_slide_tumorous = bag_label == 1
            if is_slide_tumorous:
                patch_labels = self._all_feats_labels[idx]
                are_any_patches_tumorous = np.any(patch_labels == 1)
                if not are_any_patches_tumorous:
                    slides_to_drop.append(idx)

        for idx in sorted(slides_to_drop, reverse=True):
            slide_name = self._all_slide_names[idx]
            print(f'\t\tDropping corrupted slide: {slide_name}')

            del self._all_labels[idx]
            del self._all_feats[idx]
            del self._all_feats_labels[idx]
            del self._all_positions[idx]
            del self._all_slide_names[idx]
            self.bags_df = self.bags_df.drop(self.bags_df.index[idx])

        self.bags_df = self.bags_df.reset_index(drop=True)

    def _relabel_itc_slides_as_normal(self):
        for idx in range(len(self)):
            slide_stage = self.get_slide_stage_by_idx(idx)
            if slide_stage == 'itc':
                self._all_labels[idx] = torch.tensor([0], dtype=torch.float)
                print(f'Relabeled Slide #{idx} ({self._all_slide_names[idx]}) as normal')

    def _find_and_drop_itc_tumor_patches(self):
        for idx in range(len(self)):
            slide_stage = self.get_slide_stage_by_idx(idx)
            if slide_stage == 'itc':
                tumor_indices = np.where(self._all_feats_labels[idx] == 1)[0]

                self._all_feats[idx] = np.delete(self._all_feats[idx], tumor_indices, axis=0)
                self._all_feats_labels[idx] = np.delete(self._all_feats_labels[idx], tumor_indices)
                self._all_positions[idx] = np.delete(self._all_positions[idx], tumor_indices, axis=0)

                print(f'Dropped {len(tumor_indices)} tumorous patches from '
                      f'itc slide #{idx} ({self._all_slide_names[idx]})')

    def _get_stages(self):
        if self.dataset_name != 'camelyon17':
            return None
        else:
            stages_path = os.path.join(DATASETS_PATH, self.dataset_name, 'stages.csv')
            stages_df = pd.read_csv(stages_path)
            stages_df['patient'] = stages_df['patient'].str.replace('.zip', '', regex=False).str.replace('.tif', '', regex=False)
            return stages_df.set_index('patient')['stage'].to_dict()

    def __len__(self):
        return len(self.bags_df)

    def __getitem__(self, idx):
        if self.preload:
            bag_label = self._all_labels[idx]
            bag_feats = self._all_feats[idx]  # (num_patches, 384)
            patch_labels = self._all_feats_labels[idx] if self._all_feats_labels is not None else None
            patch_positions = self._all_positions[idx] if self._all_positions is not None else None
            bag_slide_name = self._all_slide_names[idx]
        else:
            bag_label, bag_feats, patch_labels, patch_positions = get_bag_feats(
                self.bags_df.iloc[idx],
                self.embedding_name,
                self.args
            )
            bag_slide_name = ''

        if self.transforms is not None:
            bag_feats = self.transforms(bag_feats)

        return (
            bag_label,
            bag_feats,
            patch_labels,
            patch_positions,
            bag_slide_name
        )

    def __repr__(self):
        return (
            f'{self.__class__.__name__}('
            f'{self.embedding_name}, '
            f'{self.split_name}, '
            f'preload={self.preload}, '
            f'len={len(self)}'
            f')'
        )

    def summarize(self):
        if self.dataset_name == 'sicap-mil':
            return
        if self.dataset_name == 'camelyon16':
            return
        if self.dataset_name =='tcga':
            return
        if self.dataset_name =='camelyon17' and self.args.preload_memory==0:
            return
        if self.dataset_name =='camelyon17' and 'full' in self.args.embedding:
            return
        
        slide_labels = np.array([label.numpy() for label in self._all_labels]).flatten()
        num_normal_slides = np.count_nonzero(slide_labels == 0)
        num_tumor_slides = np.count_nonzero(slide_labels == 1)

        stage_counts = {}
        for slide_name in self._all_slide_names:
            stage = self._stages[slide_name]
            stage_counts[stage] = stage_counts.get(stage, 0) + 1

        patch_labels = np.concatenate(np.array(self._all_feats_labels, dtype=object))
        num_normal_patches = np.count_nonzero(patch_labels == 0)
        num_tumor_patches = np.count_nonzero(patch_labels == 1)

        stage_summary = ' | '.join([f"Stage {stage}: {count}" for stage, count in sorted(stage_counts.items())])

        print(
            f'Split {self.split_name}\n'
            f'Slide-Level-> Normal: {num_normal_slides} | Tumor: {num_tumor_slides}\n'
            f'Stage-Level-> {stage_summary}\n'
            f'Patch-Level-> Normal: {num_normal_patches} | Tumor: {num_tumor_patches}\n'
        )

    def summarize_sicap(self):
        all_slide_labels = [slide_label.tolist() for slide_label in self._all_labels]
        num_nc_slides = 0
        num_gg3_slides = 0
        num_gg4_slides = 0
        num_gg5_slides = 0

        for slide_labels in all_slide_labels:
            if all([label == 0 for label in slide_labels]):
                num_nc_slides += 1

            if slide_labels[0] == 1:
                num_gg3_slides += 1

            if slide_labels[1] == 1:
                num_gg4_slides += 1

            if slide_labels[2] == 1:
                num_gg5_slides += 1

        print(
            f'Split {self.split_name}\n'
            f'Slide-Level-> NC: {num_nc_slides} | GG3: {num_gg3_slides} | GG4: {num_gg4_slides} | GG5: {num_gg5_slides}\n'
        )

    @property
    def num_slides(self) -> int:
        return len(self.bags_df)

    @property
    def feat_labels_available(self) -> bool:
        if  self.dataset_name == 'camelyon17' and 'full' in self.args.embedding:
            return False
        return self.dataset_name in ['camelyon16', 'camelyon17']

    @property
    def all_labels(self) -> List[List[float]]:
        # is not aware of shuffle!
        return np.array(self._all_labels, dtype=object).tolist()

    def get_slide_stage_by_idx(self, idx):
        return self._stages[self._all_slide_names[idx]]

    def get_slide_stage_by_name(self, name):
        return self._stages[name]


class NavMILDataset(HistoDataset):
    def _get_bags_df(self):
        if self.dataset_name == 'sicap-mil':
            return self._get_bags_df_sicap()

        if self.dataset_name == 'tcga':
            return self._get_bags_df_tcga_tmp()
        else:
            print(f'Using default splits')
            return self._get_bags_df_default()

    def _get_bags_df_sicap(self):
        split_name_mapping = {'valid': 'validation'}
        path_prefix = os.path.join(EMBEDDINGS_PATH, self.dataset_name, self.embedding_name)

        split_dir = os.path.join(path_prefix, split_name_mapping.get(self.split_name, self.split_name))
        bag_paths = glob.glob(os.path.join(split_dir, "*.csv"))

        bags_df = pd.DataFrame(bag_paths, columns=['0'])

        # added for same order in aug settings
        bags_df.sort_values(by='0', inplace=True)
        bags_df = bags_df.reset_index(drop=True)
        return bags_df

    def _get_bags_df_tcga_tmp(self):
        df = pd.read_csv('../datasets/tcga/fold_0.csv')
        self.split_name = 'validation' if self.split_name=='valid' else self.split_name
        splits_df = df[self.split_name].dropna().astype(str).tolist()  
        path_prefix = os.path.join(EMBEDDINGS_PATH, self.dataset_name, self.embedding_name)
        bags_csv = os.path.join(path_prefix, f'{self.dataset_name}.csv')
        
        bags_df = pd.read_csv(bags_csv)
        bags_df = bags_df['0'].astype(str)
        bags_df_clean = bags_df.str.split('.', n=2, expand=True)[[0, 2]].agg('.'.join, axis=1)

        # Step 1: Filter bags_df to keep rows where any value in splits_df is a substring
        filtered_bags = bags_df[bags_df_clean.apply(lambda bag: any(split in bag for split in splits_df))]

        result_df = pd.DataFrame(filtered_bags)
        result_df.columns = ['0']

        result_df['label'] = result_df['0'].apply(
            lambda x: 0 if x.split('/')[0] == '0_luad' else 1
        )
        # Sort the result by bag name
        result_df.sort_values(by='0', inplace=True)
        result_df.reset_index(drop=True, inplace=True)

        print(result_df.tail())
        return result_df

    def _get_bags_df_default(self):
        path_prefix = os.path.join(EMBEDDINGS_PATH, self.dataset_name, self.embedding_name)
        bags_csv = os.path.join(path_prefix, f'{self.dataset_name}.csv')
        bags_df = pd.read_csv(bags_csv)

        # Change compute_feats so that it doesn't include path_prefix in df!
        bags_df = bags_df[
            bags_df['0'].str.startswith(f'{self.split_name}') |
            bags_df['0'].str.startswith(f'./{path_prefix}/{self.split_name}') |
            bags_df['0'].str.startswith(f'{path_prefix}/{self.split_name}')
            ]

        if DEBUG_ENABLED:
            bags_df = bags_df.head()

        # Sort so that we are sure indexing is consistent when augmenting
        bags_df.sort_values(by='0', inplace=True)
        bags_df = bags_df.reset_index(drop=True)
        # print(bags_df.head())
        return bags_df


class MILDataset(Dataset):
    def __init__(
        self,
        dataset_name: str,
        embedding_name: str,
        split_name: str,
        args,
        transforms: Optional[Callable] = None
    ):
        self.dataset_name = dataset_name
        self.embedding_name = embedding_name
        self.split_name = split_name.lower()
        self.args = args
        self.transforms = transforms

        train_data, valid_data, test_data = load_mil_data(
            args,
            mil_datasets_base_path=f'{DATASETS_PATH}/mil_dataset'
        )

        if self.split_name == 'train':
            data = train_data
        elif self.split_name in ['valid', 'val']:
            data = valid_data
        elif self.split_name == 'test':
            data = test_data
        else:
            raise ValueError(f"Unknown split {split_name}. Should be one of: 'train', 'valid' (or 'val'), or 'test'.")

        self.bag_labels, self.bag_feats, _, _ = data

    def __len__(self):
        return len(self.bag_labels)

    def __getitem__(self, idx):
        bag_label = self.bag_labels[idx]
        bag_feats = self.bag_feats[idx]

        if self.transforms is not None:
            bag_feats = self.transforms(bag_feats)

        return bag_label, bag_feats, None, None, ""

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"dataset_name={self.dataset_name}, "
            f"embedding_name={self.embedding_name}, "
            f"split={self.split_name}, "
            f"num_bags={len(self)}"
            f")"
    )

    @property
    def all_labels(self) -> List[List[float]]:
        # is not aware of shuffle!
        return np.array(self.bag_labels, dtype=object).tolist()

    def feat_labels_available(self) -> bool:
        return False
