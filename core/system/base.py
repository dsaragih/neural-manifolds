import pdb

import pytorch_lightning as pl
import abc
import hydra
import torch.optim.lr_scheduler
import warnings
from typing import Optional, Union, List, Dict, Any, Sequence
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint
import types
from core.tasks import tasks

class BaseSystem(pl.LightningModule, abc.ABC):
    def __init__(self, cfg):
        super(BaseSystem, self).__init__()
        # when save  hyperparameters, the self.task will be ignored
        self.save_hyperparameters()
        self.task_cfg = cfg.task
        self.eval_task = self.task_cfg.get("eval_task", "model_retrieval")
        self.automatic_optimization = False
        self.config = cfg.system
        self.train_cfg = self.config.train
        self.model_cfg = self.config.model
        self.model = self.build_model()
        self.loss_func = self.build_loss_func()
        self.data_transform = self.build_data_transform()
        self.build_task(cfg)

    def build_task(self, cfg, **kwargs):
        # self.task = tasks[task_cfg.name](task_cfg) # ONLY CHANGED FOR MFM
        self.task = tasks[cfg.task.name](cfg)

    def get_task(self):
        return self.task

    def build_data_transform(self):
        if 'data_transform' in self.config and self.config.data_transform is not None:
            return hydra.utils.instantiate(self.config.data_transform)
        else:
            return None

    def build_trainer(self):
        trainer = hydra.utils.instantiate(self.train_cfg.trainer)
        return trainer

    def task_func(self, input, dataset_name=None, use_train_data=False):
        return self.task.test_g_model(input) if dataset_name is None else self.task.test_g_model(input, dataset_name=dataset_name, use_train_data=use_train_data)
    
    def fine_tune_and_test(self, input, dataset_name, ft_epochs, exclude_clf_head=False):
        """
        Fine-tune the model on the input data for a specified number of epochs and then test it on the dataset.
        """
        # Fine-tune the model
        return self.task.fine_tune_model(input, dataset_name=dataset_name, ft_epochs=ft_epochs, exclude_clf_head=exclude_clf_head)

    def training_step(self, batch, batch_idx, **kwargs):
        optimizer = self.optimizers()
        loss = self.forward(batch, **kwargs)
        optimizer.zero_grad()
        self.manual_backward(loss)
        optimizer.step()

        if hasattr(self, 'lr_scheduler'):
            self.lr_scheduler.step()

        return {'loss': loss}

    def build_model(self, **kwargs):
        if 'arch' in self.model_cfg:
            model = hydra.utils.instantiate(self.model_cfg.arch, **kwargs)
            return model
        else:
            warnings.warn("No model architecture is specified")


    def build_loss_func(self):
        if 'loss_func' in self.train_cfg:
            loss_func = hydra.utils.instantiate(self.train_cfg.loss_func)
            return loss_func
        else:
            warnings.warn("No loss function is specified, using default loss function")


    def configure_optimizers(self, **kwargs):
        params = self.model.parameters()
        self.optimizer = hydra.utils.instantiate(self.train_cfg.optimizer, params)

        if 'lr_scheduler' in self.train_cfg and self.train_cfg.lr_scheduler is not None:
            self.lr_scheduler = hydra.utils.instantiate(self.train_cfg.lr_scheduler, self.optimizer)

        return self.optimizer

    def validation_step(self, batch, batch_idx, **kwargs):
        # TODO using task layer
        pass

    @abc.abstractmethod
    def forward(self, x, **kwargs):
        raise NotImplementedError