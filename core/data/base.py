import torch
import hydra
import os
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from pytorch_lightning.utilities.types import TRAIN_DATALOADERS, EVAL_DATALOADERS
from torch_geometric.loader import DataLoader as GraphDataLoader


class DataBase(pl.LightningDataModule):
    def __init__(self, cfg, **kwargs):
        super().__init__()
        # print("############Config############")
        # print(cfg)
        # print("############Config############")
        self.cfg = cfg
        self.batch_size = getattr(cfg, 'batch_size', 32)
        self.val_batch_size = getattr(cfg, 'val_batch_size', self.batch_size)
        self.test_batch_size = getattr(cfg, 'test_batch_size', self.batch_size)
        self.num_workers = getattr(cfg, 'num_workers', 1)

    def prepare_data(self):
        pass

    @property
    def train_dataset(self):
        raise NotImplementedError

    @property
    def val_dataset(self):
        raise NotImplementedError

    @property
    def test_dataset(self):
        raise NotImplementedError


    def train_dataloader(self) -> TRAIN_DATALOADERS:
        return DataLoader(self.train_dataset, batch_size=self.batch_size,
                          num_workers=self.num_workers, shuffle=True, drop_last=True, pin_memory=False, persistent_workers=True)

    def val_dataloader(self) -> EVAL_DATALOADERS:
        return DataLoader(self.val_dataset, batch_size=self.val_batch_size, num_workers=self.num_workers, shuffle=False, persistent_workers=True)

    def test_dataloader(self) -> EVAL_DATALOADERS:
        return DataLoader(self.test_dataset, batch_size=self.test_batch_size, num_workers=self.num_workers, shuffle=False, persistent_workers=True)

class GraphDataBase(pl.LightningDataModule):
    def __init__(self, cfg, **kwargs):
        super().__init__()
        # print("############Config############")
        # print(cfg)
        # print("############Config############")
        self.cfg = cfg
        self.batch_size = getattr(cfg, 'batch_size', 32)
        self.num_workers = getattr(cfg, 'num_workers', 0)

    def prepare_data(self):
        pass

    @property
    def train_dataset(self):
        raise NotImplementedError

    @property
    def val_dataset(self):
        raise NotImplementedError

    @property
    def test_dataset(self):
        raise NotImplementedError


    def train_dataloader(self):
        print(self.batch_size)
        return GraphDataLoader(self.train_dataset, batch_size=self.batch_size,
                          num_workers=self.num_workers, shuffle=True, drop_last=True, pin_memory=True, persistent_workers=True)

    def val_dataloader(self):
        return GraphDataLoader(self.val_dataset, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False, persistent_workers=True)

    def test_dataloader(self):
        return GraphDataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False, persistent_workers=True)