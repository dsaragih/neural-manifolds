from torchvision.datasets.vision import VisionDataset
import os
import torch
from .base import DataBase
from torch.utils.data import Dataset, DataLoader, random_split
from pytorch_lightning.utilities.combined_loader import CombinedLoader
import numpy as np

import sys
from .parameters import PDataMMFM, MMFMDataset, MMFMValDataset

sys.path.append("/root/work/flow-to-learn/core")
from core.utils.utils import *
from models.model_defs import NNmodule, CNN3
from .vision_dataset import VisionData
from scipy.stats import wasserstein_distance

torch.serialization.add_safe_globals(
    [
        NNmodule,
        CNN3,
        torch.nn.modules.container.ModuleList,
        torch.nn.modules.conv.Conv2d,
        torch.nn.modules.pooling.MaxPool2d,
        torch.nn.modules.activation.Tanh,
        torch.nn.modules.activation.ReLU,
        torch.nn.modules.dropout.Dropout,
        torch.nn.modules.linear.Linear,
        torch.nn.modules.normalization.LayerNorm,
        torch.nn.modules.flatten.Flatten,
        torch.nn.modules.loss.NLLLoss,
        torch.nn.modules.loss.MSELoss,
        torch.optim.Adam,
    ]
)


def get_weight_init(model, init_type='kaiming_uniform', train_layer="all"):
    init_weights = model
    # init_weights = hydra.utils.instantiate(model)

    try:
        init_weights.initialize_weights(init_type)
    except AttributeError:
        init_weights.model.initialize_weights(init_type)
    except Exception as e:
        raise ValueError(f"Failed to initialize weights with type {init_type}: {e}")
    train_layer = (
        [name for name, param in init_weights.named_parameters()]
        if train_layer == "all"
        else train_layer
    )
    return extract_flattened_params(init_weights, train_layer)

def get_prepend_vector(bs, model, train_layer="all", init_type="kaiming_uniform"):
    if model is None:
        raise ValueError(f"Model configuration not found.")
        
    with torch.no_grad():
        prepend_vector = []
        for i in range(bs):
            prepend_vector.append(
                get_weight_init(model, init_type=init_type, train_layer=train_layer)
            )
        prepend_vector = torch.stack(prepend_vector)

    prepend_vector = prepend_vector.unsqueeze(0)  # Add batch dimension
    return prepend_vector


def sample_from_density(density, batch_size, device="cpu"):
    samples = []
    while len(samples) < batch_size:
        x = torch.rand(batch_size, device=device)
        y = torch.rand(batch_size, device=device)
        accept = y < density(x) / density(x).max()
        accepted_x = x[accept]
        samples.append(accepted_x)
    samples = torch.cat(samples)[:batch_size]
    return samples


def power_density(x, a=1.0):
    return torch.pow(a, x)


def parabolic_density(x):
    # cosh(4(x-0.5))
    return torch.cosh(4 * (x - 0.5))


class PDataJKO(PDataMMFM):
    def __init__(self, cfg, ae_epochs, gamma, use_pretrained_ae, **kwargs):
        super(PDataJKO, self).__init__(cfg, ae_epochs, gamma, use_pretrained_ae, **kwargs)

    def val_dataloader(self):
        if self.trainer.current_epoch < self.ae_epochs and not self.use_pretrained_ae:
            self.ae_data = self.pdata_val

            return DataLoader(
                MMFMDataset(self.ae_data),
                batch_size=self.val_batch_size,
                num_workers=self.num_workers,
                shuffle=False,
                drop_last=False,
                pin_memory=False,
                persistent_workers=True,
            )
        else:
            self.pdata_val = self.pdata_val[torch.randperm(self.pdata_val.shape[0])]
            rand_pdata_indices = (
                torch.rand(self.gen_mmfm_pdata_val.shape[1]) * self.pdata_val.shape[0]
            ).to(
                dtype=int
            )  # TODO: uncomment

            pdata_samples = self.pdata_val[rand_pdata_indices].reshape(
                1, self.gen_mmfm_pdata_val.shape[1], -1
            )  # TODO: uncomment
            prepend_vector = get_prepend_vector(self.gen_mmfm_pdata_val.shape[1], self.fix_model)

            prepend_times = (
                torch.reshape(torch.rand(self.gen_mmfm_pdata_val.shape[1]) * 1e-3, (1, -1))
                * 1.0
            )
            # breakpoint()
            gen_data = torch.cat([prepend_vector, self.gen_mmfm_pdata_val, pdata_samples], dim=0)
            timestamps = torch.cat(
                [prepend_times, self.timestamps_mmfm_val, self.timestamps_cfm[:, rand_pdata_indices]],
                dim=0,
            ).permute(
                1, 0
            )  # TODO: uncomment
            
            self._val_dataset = MMFMValDataset(gen_data, timestamps, self.fix_model, extra_items=True)

            return DataLoader(
                self._val_dataset,
                batch_size=self.val_batch_size,
                num_workers=self.num_workers,
                shuffle=False,
                persistent_workers=True,
            )
        
    def test_dataloader(self):
        self.pdata_test = self.pdata_test[torch.randperm(self.pdata_test.shape[0])]
        rand_pdata_indices = (
            torch.rand(self.gen_mmfm_pdata_test.shape[1]) * self.pdata_test.shape[0]
        ).to(
            dtype=int
        )  # TODO: uncomment

        pdata_samples = self.pdata_test[rand_pdata_indices].reshape(
            1, self.gen_mmfm_pdata_test.shape[1], -1
        )  # TODO: uncomment
        prepend_vector = get_prepend_vector(self.gen_mmfm_pdata_test.shape[1], self.fix_model)

        prepend_times = (
            torch.reshape(torch.rand(self.gen_mmfm_pdata_test.shape[1]) * 1e-3, (1, -1))
            * 1.0
        )

        gen_data = torch.cat([prepend_vector, self.gen_mmfm_pdata_test, pdata_samples], dim=0)
        timestamps = torch.cat(
            [prepend_times, self.timestamps_mmfm_test, self.timestamps_cfm[:, rand_pdata_indices]], dim=0
        ).permute(
            1, 0
        )  # TODO: uncomment
        self._test_dataset = MMFMValDataset(gen_data, timestamps, self.fix_model, extra_items=True)
        return DataLoader(
            self._test_dataset,
            batch_size=self.test_batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            persistent_workers=True,
        )

