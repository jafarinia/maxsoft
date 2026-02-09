import random
from typing import List, Callable, Optional

import numpy as np
import torch

from .datasets import NavMILDataset


class AugmentDataset:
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
        self.args = args
        self.transforms = transforms
        self.split = split_name

        self.datasets: List[NavMILDataset] = self._get_datasets()
        self._verify_slides_order_consistency()
        self._verify_patches_order_consistency()


    def _get_datasets(self) -> List[NavMILDataset]:
        datasets = []
        embeddings = [self.embedding_name, *self.args.additional_embeddings]
        for embedding in embeddings:
            datasets.append(
                NavMILDataset(self.args.dataset, embedding, self.split_name, self.args, self.transforms)
            )

        return datasets

    def _sicap_cleaner(self, col):
        if self.args.dataset == 'sicap-mil':
            def clean(x):
                return x.split('/')[-1]
            col = col.copy()
            col['0'] = col['0'].apply(clean)
 
        return col

    def _verify_slides_order_consistency(self) -> None:
        """Verify that all datasets have slides in the same order."""
        reference_slides = self._sicap_cleaner(self.datasets[0].bags_df)['0']
        for idx, dataset in enumerate(self.datasets[1:], 1):
            assert reference_slides.equals(self._sicap_cleaner(dataset.bags_df)['0']), (
                f"Slides order mismatch between {self.datasets[0]} and {self.datasets[idx]}"
            )

    def _fix_patch_order(self, reference_ids, dataset, slide_idx) -> None:
        """Reorder _all_feats, _all_feats_labels, and _all_positions based on reference_ids.
        Each item in _all_positions[slide_idx] is treated as a unique patch ID."""
        
        current_ids = dataset._all_positions[slide_idx]
        id_to_index = {f'{patch_id[0]}_{patch_id[1]}': idx for idx, patch_id in enumerate(current_ids)}
        
        reorder_indices = [id_to_index[f'{ref_id[0]}_{ref_id[1]}'] for ref_id in reference_ids]
        
        dataset._all_feats[slide_idx] = [
            dataset._all_feats[slide_idx][i] for i in reorder_indices
        ]
        
        dataset._all_feats_labels[slide_idx] = [
            dataset._all_feats_labels[slide_idx][i] for i in reorder_indices
        ]
        
        dataset._all_positions[slide_idx] = [
            dataset._all_positions[slide_idx][i] for i in reorder_indices
        ]

    def _verify_patches_order_consistency(self) -> None:
        """Verify that patches within each slide are in the same order across all datasets."""
        reference_dataset = self.datasets[0]

        for slide_idx in range(self.num_slides):
            reference_patches = reference_dataset[slide_idx][3]

            for dataset_idx in range(1, len(self.datasets)):
                current_dataset = self.datasets[dataset_idx]
                current_patches = current_dataset[slide_idx][3]

                # if not np.array_equal(reference_patches, current_patches):
                #     self._fix_patch_order(reference_patches, current_dataset, slide_idx)
                
                assert np.array_equal(reference_patches, current_patches), (
                    f"Patch order mismatch for slide {slide_idx} between "
                    f"dataset 0 ({reference_dataset}) and "
                    f"dataset {dataset_idx} ({current_dataset})"
                )

    def __len__(self):
        # AugDiff sets the length of dataset as num_slides * num_embeddings
        #  https://github.com/szc19990412/AugDiff/blob/abfdfe25c6373019d71bf3323cf59be799203563/MIL/datasets/unitoaug_data.py#L32
        #  https://github.com/szc19990412/AugDiff/blob/abfdfe25c6373019d71bf3323cf59be799203563/MIL/datasets/unitoaug_data.py#L43
        if self.args.aug_fixed_num_iterations:
            return self.num_slides
        
        num_datasets = len(self.datasets)
        return num_datasets * self.num_slides

    @property
    def num_slides(self):
        return self.datasets[0].num_slides

    @property
    def feat_labels_available(self) -> bool:
        return self.datasets[0].feat_labels_available

    @property
    def all_labels(self):  # Important to be a property, due to shuffle
        return np.array(self.datasets[0].all_labels, dtype=object).tolist()

    def get_slide_stage_by_idx(self, idx):
        return self.datasets[0].get_slide_stage_by_idx(idx % self.num_slides)

    def get_slide_stage_by_name(self, name):
        return self.datasets[0].get_slide_stage_by_name(name)


class AugmentPerSlideDataset(AugmentDataset):
    def __getitem__(self, idx):
        idx = idx % self.num_slides

        selected_dataset = random.choice(self.datasets)
        bag_label, bag_feats, patch_labels, patch_positions, bag_name = selected_dataset[idx]

        return (
            bag_label,
            bag_feats,
            patch_labels,
            patch_positions,
            bag_name
        )


class AugmentPerPatchDataset(AugmentDataset):
    def __getitem__(self, idx):
        idx = idx % self.num_slides

        reference_dataset = self.datasets[0]
        bag_label, reference_bag_feats, patch_labels, patch_positions, bag_name = reference_dataset[idx]
        num_datasets = len(self.datasets)
        ## it used to use len(patch_labels) for this, I changed it to the len of embeddings,
        ## to prevent bug on tcga and sicap which lack bag_labels and their value is None
        ## I hope it doesn't ruin anything
        num_patches = len(reference_bag_feats)
        patches_mask = np.random.randint(0, num_datasets, size=num_patches)

        all_datasets_feats = np.stack([dataset[idx][1] for dataset in self.datasets])

        augmented_feats = all_datasets_feats[patches_mask, np.arange(num_patches)]
        augmented_feats = torch.from_numpy(augmented_feats)

        return (
            bag_label,
            augmented_feats,
            patch_labels,
            patch_positions,
            bag_name
        )

