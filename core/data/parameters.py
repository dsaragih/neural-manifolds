from torchvision.datasets.vision import VisionDataset
import os
import torch
from .base import DataBase
from torch.utils.data import Dataset, DataLoader, random_split
from pytorch_lightning.utilities.combined_loader import CombinedLoader
import numpy as np

import sys
import omegaconf

sys.path.append("/root/work/flow-to-learn/core")
from core.utils.utils import *
from core.utils.alignment_utils import *
from models.model_defs import NNmodule, CNN3, CNN4
from .vision_dataset import VisionData
from scipy.stats import wasserstein_distance

torch.serialization.add_safe_globals(
    [
        NNmodule,
        CNN3,
        CNN4,
        torch.nn.modules.container.ModuleList,
        torch.nn.modules.conv.Conv2d,
        torch.nn.modules.pooling.MaxPool2d,
        torch.nn.modules.activation.Tanh,
        torch.nn.modules.activation.ReLU,
        torch.nn.modules.dropout.Dropout,
        torch.nn.modules.linear.Linear,
        torch.nn.modules.normalization.LayerNorm,
        torch.nn.modules.flatten.Flatten,
        torch.nn.modules.pooling.AdaptiveAvgPool2d,
        torch.nn.modules.loss.NLLLoss,
        omegaconf.dictconfig.DictConfig,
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

    # Hack for Gaussian initialization
    store_init_type = None
    if init_type == 'gaussian_vector':
        store_init_type = 'gaussian_vector'
        init_type = 'kaiming_uniform'
        
    with torch.no_grad():
        prepend_vector = []
        for i in range(bs):
            prepend_vector.append(
                get_weight_init(model, init_type=init_type, train_layer=train_layer)
            )
        prepend_vector = torch.stack(prepend_vector)

    if store_init_type is not None:
        # Gaussian vector case
        prepend_vector = torch.randn_like(prepend_vector)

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

class StatTracker:
    def __init__(self):
        self.sum, self.sq_sum, self.count = 0, 0, 0

    def update(self, x: torch.Tensor):
        # x is a tensor of shape (batch_size, ...)
        self.sum += x.sum(dim=0)
        self.sq_sum += (x ** 2).sum(dim=0)
        self.count += x.shape[0]

    def get_mean_std(self):
        mean = self.sum / self.count
        std = torch.sqrt(self.sq_sum / self.count - mean ** 2)
        return mean, std

    
def compute_mean_std(pdata, max_batches=None):
    i = 0
    layer_stats = {}
    for state_dict in pdata:
        if max_batches is not None and i >= max_batches:
            break
        # Assume state_dict is an OrderedDict or dict of parameter_name: tensor
        if layer_stats == {}:
            layer_stats = {k: StatTracker() for k in state_dict}
        for k, v in state_dict.items():
            if k in layer_stats:
                layer_stats[k].update(v.unsqueeze(0))
        i += 1

    for k, tracker in layer_stats.items():
        layer_stats[k] = tracker.get_mean_std()
    return layer_stats


class PData(DataBase):
    def __init__(self, cfg, **kwargs):
        super(PData, self).__init__(cfg, **kwargs)
        self.root = getattr(self.cfg, "data_root", "./data")
        self.k = getattr(self.cfg, "k", 64)
        self.batch_size = self.k
        self.val_batch_size = getattr(self.cfg, "val_batch_size", 8)
        self.test_batch_size = getattr(self.cfg, "test_batch_size", 16)
        print(f"Expanded data_root path: {os.path.expanduser(self.root)}")

        self.root = os.path.expanduser(self.root)
        print(f"Expanded data_root path: {self.root}")

        # Check if the root path exists
        assert os.path.exists(self.root), f"{self.root} not exists"

        # # check the root path is  exist or not
        # assert os.path.exists(self.root), f'{self.root} not exists'

        # check the root is a directory or file
        if os.path.isfile(self.root):
            # Load the main file
            state = torch.load(self.root, map_location="cpu", weights_only=False)
            pdata_list = [state["pdata"]]
            # Try loading additional files with _N suffix
            base, ext = os.path.splitext(self.root)
            N = 1
            while True:
                next_path = f"{base}_{N}{ext}"
                if os.path.isfile(next_path):
                    next_state = torch.load(next_path, map_location="cpu", weights_only=False)
                    pdata_list.append(next_state["pdata"])
                    N += 1
                else:
                    break
            # Concatenate all loaded pdata tensors
            self.pdata = torch.cat(pdata_list, dim=0)
            self.fix_model = state["model"]
            self.fix_model.eval()
            self.fix_model.to("cpu")
            self.fix_model.requires_grad_(False)
            self.accuracy = 0.0
            self.train_layer = state["train_layer"]
            print(f"Base model: {self.fix_model}\n")


    def get_train_layer(self):
        return self.train_layer

    def get_model(self):
        return self.fix_model

    def get_accuracy(self):
        return self.accuracy

    @property
    def train_dataset(self):
        return Parameters(self.pdata, self.k, split="train")

    @property
    def val_dataset(self):
        return Parameters(self.pdata, self.k, split="val")

    @property
    def test_dataset(self):
        return Parameters(self.pdata, self.k, split="test")


class PDataMMFM(PData):
    def __init__(self, cfg, ae_epochs, gamma, use_pretrained_ae, **kwargs):
        super(PDataMMFM, self).__init__(cfg.param, **kwargs)
        self.num_metric_savepoints = cfg.num_metric_savepoints
        use_dense_weights = getattr(self.cfg, "use_dense_weights")
        if use_dense_weights:
            self.num_random_sample = getattr(self.cfg, "num_rand_sample")
        self.num_metric_savepoints_per_epoch = cfg.num_metric_savepoints_per_epoch
        self.mfm_root = getattr(self.cfg, "mfm_data_root", "./data")
        self.mfm_root = os.path.expanduser(self.mfm_root)
        self.ae_epochs = ae_epochs
        self.gamma = gamma
        self.use_pretrained_ae = use_pretrained_ae
        self.train_layer = cfg.train_layer

        ##### Weight Transformation Parameters #####
        self.align = cfg.align
        self.normalize = cfg.normalize
        self.augment_batches = getattr(cfg.param, "augment_batches", 0)
        self.augment_inplace = getattr(cfg.param, "augment_inplace", True)
        self.augment_type = getattr(cfg.param, "augment_type", "gaussian")
        self.scale_low = getattr(cfg.param, "scale_low", -1.0)
        self.scale_high = getattr(cfg.param, "scale_high", 1.0)
        print(f"Augmentation Type: {self.augment_type} | Gamma: {self.gamma} | Augmentation Inplace: {self.augment_inplace}")
        ###############################################

        self.channels_in = cfg.model.config["model::channels_in"]
        self.num_classes = cfg.model.config["model::num_classes"]
        self.vision_dataset = VisionData(cfg.data)
        self.rand_pdata_indices = (torch.rand(100) * self.pdata.shape[0]).to(
            dtype=int
        )  # TODO: remove
        split_ratio = getattr(cfg.param, "split_ratio", [0.8, 0.1, 0.1])
        self.limited_ae_training = getattr(cfg.param, "limited_ae_training", False)
        self.init_type = getattr(cfg.param, "init_type", "kaiming_uniform")

        if self.train_layer == "all":
            self.train_layer = []
            for name, param in self.fix_model.named_parameters():
                self.train_layer.append(name)

        self.model_cfg = cfg.model
        assert os.path.exists(self.mfm_root), f"{self.mfm_root} not exists"

        gen_mmfm_data_list = []
        timestamps_mmfm_list = []

        N = 0
        while True:
            if N == 0:
                next_root = self.mfm_root
            else:
                base, ext = os.path.splitext(self.mfm_root)
                next_root = f"{base}_{N}{ext}"

            if os.path.isfile(next_root):
                mfm_state = torch.load(next_root, map_location="cpu")
                mfm_pdata = mfm_state["pdata"]

                if use_dense_weights:
                    mfm_pdata = mfm_pdata.reshape(-1, mfm_pdata.shape[-1])
                    num_dense_points = mfm_pdata.shape[0]

                    density = lambda x: power_density(x, a=1.0)
                    samples = sample_from_density(
                        density,
                        self.num_metric_savepoints * self.num_metric_savepoints_per_epoch,
                    )
                    indices = (samples * mfm_pdata.shape[0]).long().sort()[0]

                    mfm_pdata = mfm_pdata[indices].reshape(
                        self.num_metric_savepoints, self.num_metric_savepoints_per_epoch, -1
                    )


                    new_mmfm_pdata = []

                    for i in range(self.num_metric_savepoints):
                        base = mfm_pdata[i]
                        noise = (
                            torch.randn(self.num_random_sample, base.shape[0], base.shape[1])
                            * self.gamma
                        )
                        noisy_samples = base.unsqueeze(0) + noise
                        combined_samples = torch.cat([noisy_samples, base.unsqueeze(0)], dim=0)
                        reshaped_samples = combined_samples.permute(1, 0, 2).reshape(
                            -1, base.shape[1]
                        )
                        # Shuffle over dim 0
                        reshaped_samples = reshaped_samples[torch.randperm(reshaped_samples.shape[0])]
                        new_mmfm_pdata.append(reshaped_samples)

                    gen_mmfm_data_list.append(torch.stack(new_mmfm_pdata))

                timestamps_mmfm = torch.reshape(
                    torch.cat(
                        [
                            torch.rand(self.num_random_sample + 1) * 1e-3 + k
                            for k in indices
                        ]
                    )
                    / num_dense_points,
                    (self.num_metric_savepoints, -1),
                )
                divisions = torch.linspace(0.0, 1.0, self.num_metric_savepoints + 2)
                start_time, end_time = divisions[1], divisions[-2]
                # Scale timestamps_mmfm to [start_time, end_time]
                timestamps_mmfm = (timestamps_mmfm - timestamps_mmfm.min()) / (
                    timestamps_mmfm.max() - timestamps_mmfm.min()
                )
                timestamps_mmfm = (
                    timestamps_mmfm * (end_time - start_time) + start_time
                )
                timestamps_mmfm_list.append(timestamps_mmfm)

                N += 1
            else:
                break

        self.timestamps_cfm = torch.reshape(
            torch.rand(self.pdata.shape[0]) * 1e-3 + (1 - 1e-3), (1, -1)
        )

        # Split gen_mmfm_pdata, timestamps_mmfm along dim=1
        gen_total = torch.cat(gen_mmfm_data_list, dim=1)
        timestamps_total = torch.cat(timestamps_mmfm_list, dim=1)

        if self.align:
            self.permutation_spec = zoo_cnn_large_permutation_spec()
            self.reference_model = partial_reverse_tomodel(self.pdata[-1], self.fix_model, self.train_layer, copy_model=True).state_dict()

            self.pdata = self.align_batch(self.pdata)
            for i, savepoints in enumerate(gen_total):
                gen_total[i] = self.align_batch(savepoints)

        if self.augment_batches > 0 and not self.augment_inplace:
            # Assumes tensor of shape [B, dim]
            # Results in tensor of shape [B * (augment_batches +1), dim]
            bs = self.pdata.shape[0]
            self.pdata = torch.cat([self.pdata, self.augment_batch(self.pdata)], dim=0)
            ### Check symmetry
            sd = partial_reverse_tomodel(
                self.pdata[0],
                self.fix_model,
                self.train_layer,
                copy_model=True
            ).state_dict()
            permuted_sd = partial_reverse_tomodel(
                self.pdata[bs],
                self.fix_model,
                self.train_layer,
                copy_model=True
            ).state_dict()
            check, (out1, out2) = check_perm_scale_symmetry(self.fix_model, sd, permuted_sd)
            print(f"Permutation scale symmetry check: {check}")
            # Repeat dim 1 of gen_total
            new_gen_total = gen_total.repeat(1, self.augment_batches + 1, 1)
            for i, savepoints in enumerate(gen_total):
                new_gen_total[i] = torch.cat([savepoints, self.augment_batch(savepoints)], dim=0)
            gen_total = new_gen_total
            timestamps_total = timestamps_total.repeat(1, self.augment_batches + 1)
            self.timestamps_cfm = self.timestamps_cfm.repeat(1, self.augment_batches + 1)


        gen_train_size = int(split_ratio[0] * gen_total.shape[1])
        gen_val_size = int(split_ratio[1] * gen_total.shape[1])
        gen_test_size = gen_total.shape[1] - gen_train_size - gen_val_size

        self.gen_mmfm_pdata_train, self.gen_mmfm_pdata_val, self.gen_mmfm_pdata_test = torch.split(
            gen_total, [gen_train_size, gen_val_size, gen_test_size], dim=1
        )
        self.ae_mmfm_pdata_train = self.gen_mmfm_pdata_train.clone().reshape(
            -1, self.gen_mmfm_pdata_train.shape[-1]
        )
        self.ae_mmfm_pdata_val = self.gen_mmfm_pdata_val.clone().reshape(
            -1, self.gen_mmfm_pdata_val.shape[-1]
        )
        self.ae_mmfm_pdata_test = self.gen_mmfm_pdata_test.clone().reshape(
            -1, self.gen_mmfm_pdata_test.shape[-1]
        )
        self.timestamps_mmfm_train, self.timestamps_mmfm_val, self.timestamps_mmfm_test = torch.split(
            timestamps_total, [gen_train_size, gen_val_size, gen_test_size], dim=1
        )

        pdata_train_size = int(split_ratio[0] * self.pdata.shape[0])
        pdata_val_size = int(split_ratio[1] * self.pdata.shape[0])
        pdata_test_size = self.pdata.shape[0] - pdata_train_size - pdata_val_size
        self.pdata_train, self.pdata_val, self.pdata_test = torch.split(
            self.pdata, [pdata_train_size, pdata_val_size, pdata_test_size], dim=0
        )

        if self.normalize:
            # Only normalize on train split
            self.mean_arr = torch.empty((self.num_metric_savepoints + 1, self.pdata.shape[-1]))
            self.std_arr = torch.empty((self.num_metric_savepoints + 1, self.pdata.shape[-1]))

            self.pdata_train, self.mean_arr[-1], self.std_arr[-1] = self.normalize_batch(self.pdata_train, return_flat_stats=True)
            for i, savepoint in enumerate(self.gen_mmfm_pdata_train):
                self.gen_mmfm_pdata_train[i], self.mean_arr[i], self.std_arr[i] = self.normalize_batch(savepoint, return_flat_stats=True)

        print(f"Split ratio: {split_ratio}")
        print(f"Sizes: {gen_train_size}, {gen_val_size}, {gen_test_size}")
        print(f"ae_jko_pdata shape: {self.ae_mmfm_pdata_train.shape}")
        print(f"gen_mmfm_pdata shape: {self.gen_mmfm_pdata_train.shape}")
        print(f"timestamps_mmfm shape: {self.timestamps_mmfm_train.shape}")
        print(f"timestamps_cfm shape: {self.timestamps_cfm.shape}")
        print(f"pdata shape: {self.pdata_train.shape}")

    def augment_batch(self, batched_pdata, inplace=False):
        new_pdata = []
        new_batches = self.augment_batches if not inplace else 1
        for i in range(batched_pdata.shape[0]): 
            for j in range(new_batches):
                if self.augment_type == 'permscale':
                    sd = partial_reverse_tomodel(
                        batched_pdata[i],
                        self.fix_model,
                        self.train_layer,
                        copy_model=True
                    ).state_dict()
                    permutated_sd = sample_perm_scale(sd, scale_low=self.scale_low, scale_high=self.scale_high)
                    check, (out1,out2) = check_perm_scale_symmetry(self.fix_model, sd, permutated_sd)
                    if not check: print("Warning: Permutation-Symmetry Check Failed\n")
                    new_batch = extract_flattened_params_from_sd(permutated_sd, self.train_layer)
                elif self.augment_type == 'gaussian':
                    new_batch = batched_pdata[i] + torch.randn_like(batched_pdata[i]) * self.gamma
                new_pdata.append(new_batch)
        new_pdata = torch.stack(new_pdata)
        return new_pdata

    def align_batch(self, batched_pdata):
        # input: [b, dim]
        # Fit to original model
        to_state_dict = lambda pdata: partial_reverse_tomodel(pdata, self.fix_model, self.train_layer, copy_model=True).state_dict()
        
        # Apply to_state_dict to each sample in the batch
        data_curr = [to_state_dict(p) for p in batched_pdata]
        data_curr = compute_single_canon_form(
            reference_model=self.reference_model,
            data_curr=data_curr,
            perm_spec=self.permutation_spec,
        )
        # Stats is dict of layer statistics (name: (mean, std))
        for i, sd in enumerate(data_curr):
            layer_idx = 0       
            for name, pa in sd.items():
                # print(name)
                pa_length = pa.view(-1).shape[0]
                batched_pdata[i, layer_idx:layer_idx + pa_length] = pa.view(-1)
                layer_idx += pa_length

        return batched_pdata
    
    def normalize_batch(self, batched_pdata, return_flat_stats=False):
        # input: [b, dim]
        # Fit to original model
        to_state_dict = lambda pdata: partial_reverse_tomodel(pdata, self.fix_model, self.train_layer, copy_model=True).state_dict()
        
        # Apply to_state_dict to each sample in the batch
        data_curr = [to_state_dict(p) for p in batched_pdata]
        stats = compute_mean_std(data_curr)
        # Stats is dict of layer statistics (name: (mean, std))
        for i, sd in enumerate(data_curr):
            layer_idx = 0       
            for name, pa in sd.items():
                # print(name)
                if name in stats.keys():
                    pa_length = pa.view(-1).shape[0]

                    mean, std = stats[name]
                    normalized_pa = (pa - mean) / std
                    # Normalize
                    batched_pdata[i, layer_idx:layer_idx + pa_length] = normalized_pa.view(-1)
                    layer_idx += pa_length

        if return_flat_stats:
            mean_flat, std_flat = torch.empty_like(batched_pdata[0]), torch.empty_like(batched_pdata[0])
            layer_idx = 0
            for name, (mean, std) in stats.items():
                pa_length = mean.view(-1).shape[0]
                mean_flat[layer_idx:layer_idx + pa_length] = mean.view(-1)
                std_flat[layer_idx:layer_idx + pa_length] = std.view(-1)
                layer_idx += pa_length
            return batched_pdata, mean_flat, std_flat

        return batched_pdata

    def unnormalize(self, batched_pdata):
        assert batched_pdata.ndim == 2, f"Expected 2D tensor, got {batched_pdata.ndim}D tensor"
        return batched_pdata * self.std_arr[-1].unsqueeze(0).to(batched_pdata.device) + self.mean_arr[-1].unsqueeze(0).to(batched_pdata.device)

    def unnormalize_traj(self, batched_traj):
        # input: [B, T, dim]
        assert batched_traj.ndim == 3, f"Expected 3D tensor, got {batched_traj.ndim}D tensor"
        assert batched_traj.shape[1] == self.num_metric_savepoints + 2
        traj_mean = self.mean_arr.unsqueeze(0).to(batched_traj.device)
        traj_std = self.std_arr.unsqueeze(0).to(batched_traj.device)
        batched_traj[:, 1:] = batched_traj[:, 1:] * traj_std + traj_mean
        return batched_traj

    def train_dataloader(self):
        if self.trainer.current_epoch < self.ae_epochs and not self.use_pretrained_ae and self.limited_ae_training:
            # Train AE on initial weights and converged weights.
            self.ae_data = torch.cat([get_prepend_vector(self.pdata_train.shape[0], self.fix_model, init_type=self.init_type).squeeze(0), self.pdata_train])
            return DataLoader(
                MMFMDataset(self.ae_data),
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                shuffle=True,
                drop_last=False,
                pin_memory=False,
                persistent_workers=True,
            )
        else:
            prepend_vector = get_prepend_vector(self.gen_mmfm_pdata_train.shape[1], self.fix_model, init_type=self.init_type)

            prepend_times = (
                torch.reshape(torch.rand(self.gen_mmfm_pdata_train.shape[1]) * 1e-3, (1, -1))
                * 1.0
            )
            for i in range(self.gen_mmfm_pdata_train.shape[0]):
                rand_perm = torch.randperm(self.gen_mmfm_pdata_train[i].shape[0])
                self.gen_mmfm_pdata_train[i] = self.gen_mmfm_pdata_train[i][rand_perm]
                self.timestamps_mmfm_train[i] = self.timestamps_mmfm_train[i][rand_perm]

            self.pdata_train = self.pdata_train[torch.randperm(self.pdata_train.shape[0])]
            rand_pdata_indices = (
                torch.rand(self.gen_mmfm_pdata_train.shape[1]) * self.pdata_train.shape[0]
            ).to(
                dtype=int
            )  # TODO: uncomment

            pdata_samples = self.pdata_train[rand_pdata_indices].reshape(
                1, self.gen_mmfm_pdata_train.shape[1], -1
            )  
            gen_data = torch.cat([prepend_vector, self.gen_mmfm_pdata_train, pdata_samples], dim=0)
            if self.augment_inplace and self.augment_batches > 0:
                for i in range(1, gen_data.shape[0]):
                    gen_data[i] = self.augment_batch(gen_data[i], inplace=True)
            gen_data = gen_data.permute(1, 0, 2)

            timestamps = torch.cat(
                [prepend_times, self.timestamps_mmfm_train, self.timestamps_cfm[:, rand_pdata_indices]],
                dim=0,
            ).permute(
                1, 0
            )  # TODO: uncomment
            # timestamps = self.timestamps_cfm[:,self.rand_pdata_indices].permute(1,0) # TODO: remove
            # timestamps = torch.linspace(0, 1, self.mfm_pdata.shape[0] + self.pdata.shape[0])

            # print(f"gen_data: {gen_data.shape}; timestamps: {timestamps.shape}")
            self._train_dataset = MMFMDataset(gen_data, timestamps, self.gamma)
            return DataLoader(
                self._train_dataset,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                shuffle=True,
                drop_last=False,
                pin_memory=False,
                persistent_workers=True,
            )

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
            prepend_vector = get_prepend_vector(self.gen_mmfm_pdata_val.shape[1], self.fix_model, init_type=self.init_type)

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
            self._val_dataset = MMFMValDataset(gen_data, timestamps, self.fix_model, init_type=self.init_type)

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
        prepend_vector = get_prepend_vector(self.gen_mmfm_pdata_test.shape[1], self.fix_model, init_type=self.init_type)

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
        self._test_dataset = MMFMValDataset(gen_data, timestamps, self.fix_model, init_type=self.init_type)
        return DataLoader(
            self._test_dataset,
            batch_size=self.test_batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            persistent_workers=True,
        )

    # Setters
    @property
    def train_dataset(self):
        if hasattr(self, "_train_dataset"):
            return self._train_dataset
        else:
            raise AttributeError(
                "Train dataset not set. Call train_dataloader() first."
            )

    @property
    def val_dataset(self):
        if hasattr(self, "_val_dataset"):
            return self._val_dataset
        else:
            raise AttributeError("Val dataset not set. Call val_dataloader() first.")

    @property
    def test_dataset(self):
        if hasattr(self, "_test_dataset"):
            return self._test_dataset
        else:
            raise AttributeError("Test dataset not set. Call test_dataloader() first.")


class MMFMValDataset(VisionDataset):
    def __init__(self, int_data, timestamps, model, extra_items=False, init_type='kaiming_uniform'):
        super(MMFMValDataset, self).__init__(
            root=None, transform=None, target_transform=None
        )
        # Transpose first and second dim of int_data
        self.int_data = int_data  # (num_epochs, sample_per_epoch, num_params)
        self.T = self.int_data.shape[0]
        self.timestamps = timestamps  # (sample_per_epoch, num_epochs)
        self.model = model
        self.extra_items = extra_items
        self.init_type = init_type

    def __getitem__(self, item):
        if self.init_type == 'gaussian_vector':
            init_sample = torch.randn((self.int_data.shape[-1],))
        else:
            init_sample = get_weight_init(self.model, init_type=self.init_type)

        if self.extra_items:
            # Return the initial sample along with the int_data and timestamps
            return (
                init_sample,
                self.timestamps[item],
                item
            )
        return init_sample

    def __len__(self) -> int:
        return self.int_data.shape[1]

    def error_wasserstein_cumulative(
        self,
        predictions: torch.Tensor,
        subset_indices: torch.Tensor = None,
    ) -> torch.Tensor:
        if subset_indices is None:
            # Random indexing
            subset_indices = torch.randperm(predictions.shape[1])[
                : self.int_data.shape[1]
            ]
        error_wasserstein_cumulative = torch.ones(self.T)
        for t in range(self.T):
            reference = self.int_data[t]
            reference = reference[subset_indices.detach().cpu().numpy()].cpu().numpy()
            wass_dists = []
            for j in range(reference.shape[0]):
                wd = wasserstein_distance(
                    predictions[t, subset_indices[j]].detach().cpu().numpy(),
                    reference[j],
                )
                wass_dists.append(wd)
            error_wasserstein_cumulative[t] = np.mean(wass_dists)

        return error_wasserstein_cumulative


class MMFMDataset(Dataset):
    def __init__(self, mfm_pdata, timestamps=None, gamma=0.004):
        super(MMFMDataset, self).__init__()
        self.mfm_pdata = mfm_pdata
        self.timestamps = timestamps
        self.gamma = gamma

    def __getitem__(self, item):
        noise = torch.randn_like(self.mfm_pdata[item]) * self.gamma
        if self.timestamps is not None:
            return self.mfm_pdata[item] + noise, self.timestamps[item]
        else:
            return self.mfm_pdata[item] + noise

    def __len__(self):
        return len(self.mfm_pdata)



class Parameters(VisionDataset):
    def __init__(self, batch, k, split="train"):
        super(Parameters, self).__init__(
            root=None, transform=None, target_transform=None
        )
        if split == "train":
            self.data = batch
        else:
            self.data = batch
        # data is a tensor list which is the parameters of the model

    def __getitem__(self, item):
        return self.data[item]

    def __len__(self) -> int:
        return len(self.data)

    def shape(self):
        if isinstance(self.data, list):
            return [tensor.shape for tensor in self.data]
        else:
            return self.data.shape
