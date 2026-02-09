import re
import json
import os
import random
from typing import Optional, List, Dict, Tuple

from torch.utils.data import DataLoader
from torch.utils.data import Sampler, RandomSampler, SequentialSampler

from .datasets import HistoDataset


class HistoDataLoaderFactory:
    @staticmethod
    def create_dataloader(
            dataset: HistoDataset,
            shuffle: bool,
            **kwargs
    ) -> DataLoader:
        batch_size = 1
        num_workers = 0

        print(type(dataset))
        print(len(dataset))
        sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)

        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            collate_fn=lambda batch: batch,  # Disables batching, tensor conversion, etc
            **kwargs
        )
