import os
import sys
from typing import Literal, List, Callable
import random
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset, random_split
import matplotlib.pyplot as plt


sys.path.append('/root/workspace/flow-to-learn')

import hydra
from tqdm import tqdm
from tqdm import tqdm
from pydantic import BaseModel

#from core.module.modules.CAML_encoder import CAMLConfig, CAMLEmbedding
from core.data.parameters import power_density, sample_from_density

from core.data.base import DataBase
from core.data.vision_dataset_mr import VisionData

#from CAML.src.evaluation.datasets.dataloaders import get_dataset, direct_get_dataset
#from CAML.src.evaluation.datasets.samplers import random_sampler
#from CAML.src.models.feature_extractors.pretrained_fe import get_fe_metadata

from core.utils.utils import *

from models.model_defs import CNN3
import numpy as np
import time

class FeatureExtractorConfig(BaseModel):
    fe_type: str = "timm:vit_base_patch16_clip_224.openai:768"
    fe_dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    model: Literal["CAML", "SetTransformer"] = "CAML"


#### Augmentations ####
def _avg_params(params0, params1, alpha=-1):
    if alpha < 0 or alpha > 1:
        alpha = torch.rand(1, device=params0.device, dtype=params0.dtype)
    return alpha * params0 + (1 - alpha) * params1

def _dropout_params(params, dropout_rate=0.01):
    """
    Randomly zero out some parameters based on the dropout rate.
    """
    return F.dropout(params, p=dropout_rate, training=True)

def _gaussian_noise_params(params, std=2e-3):
    """
    Add Gaussian noise to the parameters.
    """
    noise = torch.randn_like(params) * std
    return params + noise

def _compute_coupled_trajectory(
    traj: torch.Tensor,
    ot_batch_size: int = 200, 
    sinkhorn_epsilon: float = 1e-3,
):
    """
    Compute the coupled trajectory for the given trajectory using Optimal Transport. The coupling is computed for every subsequent pair of points in the trajectory, i.e. traj[i] and traj[i+1] will be coupled together.

    traj: torch.Tensor
    The trajectory to compute the coupled trajectory for. Shape: (traj, bs, num_params)
    """
    traj = traj.to(device='cuda' if torch.cuda.is_available() else 'cpu')
    traj_len, bs, num_params = traj.shape

    coupled_traj = [traj[0].unsqueeze(0)]  # Start with the first point in the trajectory
    start_time = time.time()
    for t in range(traj_len - 1):
        traj0 = traj[t]
        traj1 = traj[t + 1]
        # Compute pairwise cost matrix (L2 distance)
        cost_matrix = torch.cdist(traj0, traj1, p=2)  # shape: (bs, bs)
        # Uniform marginals
        mu = torch.full((bs,), 1.0 / bs, device=traj.device)
        nu = torch.full((bs,), 1.0 / bs, device=traj.device)
        # Sinkhorn algorithm for OT plan
        K = torch.exp(-cost_matrix / sinkhorn_epsilon)
        u = torch.ones_like(mu)
        v = torch.ones_like(nu)
        for _ in range(50):
            u = mu / (K @ v + 1e-8)
            v = nu / (K.t() @ u + 1e-8)
        P = torch.diag(u) @ K @ torch.diag(v)  # shape: (bs, bs)
        # For each point in traj0, find the best match in traj1
        indices = P.argmax(dim=1)
        coupled = traj1[indices]
        coupled_traj.append(coupled.unsqueeze(0))

    print(f"Coupled trajectory computed in {time.time() - start_time:.2f} seconds")
    # Stack to shape (traj, bs, num_params)
    return torch.cat(coupled_traj, dim=0).cpu()
        
def matpadder(x, max_in=512):
    assert x.ndim == 2, "Input tensor must be 2D"
    shape = x.shape
    # delta1 = max_in - shape[0]
    delta2 = max_in - shape[1]

    out = F.pad(x, (0, delta2, 0, 0), "constant", 0)
    return out

def flatten_classifier_sd(classifier_sd: dict) -> torch.Tensor:
    """
    flatten all parameters in state dict
    """
    params = []
    for _, param_tensor in classifier_sd.items():
        params.append(param_tensor.view(-1))
    return torch.cat(params, dim=0)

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
    return prepend_vector

class TransformedDataset(Dataset):
    """
    Wraps an existing dataset and applies a transform to each image.
    """
    def __init__(self, base_dataset, transform=None):
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img, label = self.base_dataset[idx]
        if self.transform:
            img = self.transform(img)
        return img, label

class DatasetForModelRetrieval(Dataset):
    """
    Custom dataset class used for model retrieval setting
    Each datapoint is a dictionary containing the following
    - weight: model weights (num_params, )
    - dataset: CAML embedding of the few-shot dataset (CAML_emb_dim, )
    - base_dataset: name of the base dataset (str)
    Use lazy loading to load the few-shot images
    """

    def __init__(
        self,
        weight_data: torch.Tensor,
        times_data: torch.Tensor,
        dataset_data: torch.Tensor,
        base_dataset_list: list[str],
        base_transforms: transforms.Compose | list[Callable] | None = None,
        mixup_transforms: transforms.Compose | list[Callable] | None = None,
    ):
        assert len(weight_data) == len(dataset_data) and len(weight_data) == len(
            base_dataset_list
        ), f"The length of weight data, dataset data and base dataset list should be the same. Got {len(weight_data)}, {len(dataset_data)}, {len(base_dataset_list)} respectively."
        self.weight_data = weight_data  # shape: (total_num_models, num_savepoints, num_params)
        self.times_data = times_data  # shape: (total_num_models, num_savepoints)
        self.dataset_data = dataset_data  # shape: (total_num_models, CAML_emb_dim)
        self.base_dataset_list = (
            base_dataset_list  # list of dataset names, whose length is total_num_models
        )

        self.base_transforms = base_transforms
        self.mixup_transforms = mixup_transforms
        self.trained_module: Literal["auto-encoder", "parameter-generator"] = (
            "auto-encoder"
        )

    def set_trained_module(
        self, module: Literal["auto-encoder", "parameter-generator"]
    ):
        self.trained_module = module
        print(f"Set trained module to {module}")

    def __len__(self):
        return self.weight_data.shape[0]

    def __getitem__(self, idx):
        # load weight data
        weight = self.weight_data[idx]
        # Apply base_transforms if provided
        if self.base_transforms:
            if isinstance(self.base_transforms, list):
                for t in self.base_transforms:
                    weight = t(weight)
            else:
                weight = self.base_transforms(weight)

        # Apply mixup_transforms if provided
        if self.mixup_transforms:
            # Sample another index different from idx
            alt_idx = random.randint(0, len(self) - 1)
            weight2 = self.weight_data[alt_idx]
            if self.base_transforms:
                if isinstance(self.base_transforms, list):
                    for t in self.base_transforms:
                        weight2 = t(weight2)
                else:
                    weight2 = self.base_transforms(weight2)
            if isinstance(self.mixup_transforms, list):
                for t in self.mixup_transforms:
                    weight = t(weight, weight2)
            else:
                weight = self.mixup_transforms(weight, weight2)

        time = self.times_data[idx]  # shape: (num_savepoints, )
        base_dataset_name = self.base_dataset_list[idx]

        dataset_embedding = self.dataset_data[idx]  # shape: (fe_dim, )

        return {
            "weight": weight, # [batch_size, n_savepoints, num_params]
            "time": time, # [batch_size, n_savepoints]
            "dataset": dataset_embedding, # [batch_size, way * shot, fe_dim]
            "base_dataset": base_dataset_name, # len = batch_size
        }


class DatasetForFSL(DatasetForModelRetrieval):
    def __init__(
        self,
        weight_data: torch.Tensor,
        dataset_data: torch.Tensor,
        query_indices: torch.Tensor,
        class_ids: torch.Tensor,
        class_id_to_label_list: list[dict[int, int]],
        base_dataset_list: list[str],
        query_labels: torch.Tensor,
        transform: transforms.Compose | None = None,
    ):
        super(DatasetForFSL, self).__init__(
            weight_data, dataset_data, base_dataset_list, transform
        )

        self.query_indices = query_indices  # shape: (total_num_models, way*query_shot)
        self.class_ids = class_ids  # shape: (total_num_models, num_classes)
        self.class_id_to_label_list = class_id_to_label_list
        self.query_labels = query_labels  # shape: (total_num_models, way*query_shot)

    def __getitem__(self, idx):
        data = super(DatasetForFSL, self).__getitem__(idx)
        class_ids = self.class_ids[idx]  # shape: (num_classes, )
        data["class_labels"] = class_ids
        data["query_labels"] = self.query_labels[idx]

        # Load images for query set
        data["query_indices"] = self.query_indices[idx]
        # query_images = []
        # for idx in query_indices:
        #     img_tensor, _ = self.name_to_base_dataset[data["base_dataset"]][idx]
        #     query_images.append(img_tensor)

        # query_images_tensor = torch.stack(query_images, dim=0)
        # data["query_data"] = query_images_tensor

        return data


class DatasetForFSLBeforeDatasetEncoding(Dataset):
    """
    Custom dataset class used for few-shot learning setting
    where the dataset is stored as a set of images (of their features) before being encoded
    """

    def __init__(
        self,
        weight_data: torch.Tensor,
        epochs_data: torch.Tensor,
        features_data: torch.Tensor,
        support_indices: torch.Tensor,
        query_indices: torch.Tensor,
        # merged_indices: torch.Tensor,
        class_ids: torch.Tensor,
        class_id_to_label_list: list[dict[int, int]],
        base_dataset_list: list[str],
        query_labels: torch.Tensor,
        support_labels: torch.Tensor,
    ):
        assert len(weight_data) == len(
            base_dataset_list
        ), "The length of weight data, dataset data and base dataset list should be the same"
        self.weight_data = (
            weight_data  # shape: (total_num_models, num_checkpoints, num_params)
        )
        self.num_checkpoints = self.weight_data.shape[1]
        self.epochs_data = epochs_data  # shape: (total_num_models, num_checkpoints)
        self.features_data = features_data  # shape: (total_num_models, num_images_per_dataset, feature_dim) in case of CAML encoder and (total_num_models, num_classes, num_images_per_class, feature_dim) in case of Set Transformer-based encoder
        self.base_dataset_list = (
            base_dataset_list  # list of dataset names, whose length is total_num_models
        )

        self.support_indices = support_indices  # shape: (total_num_models, way*shot)
        self.query_indices = query_indices  # shape: (total_num_models, way*query_shot)
        # self.merged_indices = (
        #     merged_indices  # shape: (total_num_models, way*(shot+query_shot))
        # )
        self.class_ids = class_ids  # shape: (total_num_models, num_classes)
        self.class_id_to_label_list = class_id_to_label_list
        self.query_labels = query_labels  # shape: (total_num_models, way*query_shot)
        self.support_labels = support_labels  # shape: (total_num_models, way*shot)

    def __len__(self):
        return self.weight_data.shape[0]

    def __getitem__(self, idx):
        ###### Uncomment when doing random sampling
        # Randomly sample one checkpoint per dataset
        # checkpoint_idx = torch.randint(0, self.num_checkpoints, (1,)).item()

        # # Load weight data for the sampled checkpoint
        # weight = self.weight_data[idx, checkpoint_idx]  # shape: (num_params,)
        # epoch = self.epochs_data[idx, checkpoint_idx].item()  # scalar
        #######

        weight = self.weight_data[idx]  # shape: (num_checkpoints, num_params)

        features = self.features_data[
            idx
        ]  # shape: (num_images_per_dataset, feature_dim) in case of CAML encoder and (num_classes, num_images_per_class, feature_dim) in case of Set Transformer-based encoder

        class_ids = self.class_ids[idx]  # shape: (num_classes, )
        query_labels = self.query_labels[idx]  # shape: (way*query_shot, )
        support_labels = self.support_labels[idx]  # shape: (way*shot, )
        # support_indices = self.support_indices[idx]  # shape: (way*shot, )
        query_indices = self.query_indices[idx]  # shape: (way*query_shot, )
        # merged_indices = self.merged_indices[idx]  # shape: (way*(shot+query_shot), )

        base_dataset_name = self.base_dataset_list[idx]

        return {
            "index": idx,
            "weight": weight,
            # "epoch": epoch,
            "features": features,
            "base_dataset": base_dataset_name,
            "class_labels": class_ids,
            "support_labels": support_labels,
            "query_labels": query_labels,
            # "support_indices": support_indices,
            "query_indices": query_indices,
            # "merged_indices": merged_indices,
        }


class PDataModelRetrieval(DataBase):
    """
    This class is used to load and store pre-trained weights from model zoos
    """

    def __init__(self, cfg: dict, **kwargs):
        """

        Args:
            cfg (dict): Configuration dictionary
            The configuration dictionary should contain the following keys:
            - dataset_root: str, path to the root directory of image datasets
            - pdata_paths: list of str, paths to the pre-trained weights
            - image_datasets: list of str, names of the image datasets
            - dataset_type: Literal["Seed", "Hyp-fix", "Hyp-rand"] : type of the model zoo (refer to the model zoo paper)
            - model_size: Literal["small", "large"], size of the CNN in the zoo
            - epoch_list: list of int, epochs of which to load the models
            - max_len: int, maximum length of the weights
            - way: int, number of classes in the few-shot dataset
            - shot: int, number of support samples per class in the few-shot dataset
            - query_shot: int, number of query samples per class in the few-shot dataset
            - topk: int, number of samples per dataset in the training loader
            - split_ratio: list of float, ratio of the training, validation and test datasets
            - cache_dir: str, path to the cache file directory where the whole dataset is stored
            - num_workers: int, number of workers for the DataLoader
            - caml
                - fe_type: str, feature extractor type
                - dropout: float, dropout rate
                - encode_type: Literal["before_sequence_model", "after_sequence_model"], type of encoding
                - num_classes: int, number of classes
                - fe_dtype: Literal["float32", "float16", "bfloat16"], data type of the feature extractor

        """
        super(PDataModelRetrieval, self).__init__(cfg, **kwargs)
        self.load_pretrained_model = getattr(self.cfg, "load_pretrained_model", True)
        self.dataset_root = getattr(self.cfg, "dataset_root", "./data")
        self.pdata_paths = getattr(self.cfg, "pdata_paths", [])
        self.mfm_data_paths = getattr(self.cfg, "mfm_data_paths", [])
        self.image_datasets = getattr(self.cfg, "image_datasets", [])
        self.dataset_type = getattr(self.cfg, "dataset_type", "Seed")
        self.model_size = getattr(self.cfg, "model_size", "small")
        self.epoch_list = list(getattr(self.cfg, "epoch_list", []))
        self.max_len = getattr(self.cfg, "max_len", 12743)
        self.models_list = getattr(self.cfg, "models", [])
        self.way = getattr(self.cfg, "way", 5)
        self.shot = getattr(self.cfg, "shot", 5)
        self.query_shot = getattr(self.cfg, "query_shot", 16)
        self.num_models = getattr(self.cfg, "num_models", [])
        self.num_metric_savepoints = getattr(self.cfg, "num_metric_savepoints", 10)
        self.num_metric_savepoints_per_epoch = getattr(
            self.cfg, "num_metric_savepoints_per_epoch", 10
        )
        self.num_random_sample = getattr(self.cfg, "num_random_sample", 0)
        self.subsample_savepoints = getattr(
            self.cfg, "subsample_savepoints", self.num_metric_savepoints_per_epoch * (self.num_random_sample + 1)
        )

        self.gamma = getattr(self.cfg, "gamma", 1e-3)
        self.split_ratio = getattr(self.cfg, "split_ratio", [0.8, 0.1, 0.1])
        self.cache_dir = getattr(self.cfg, "cache_dir", "./data")
        self.cache_file = os.path.join(
            self.cache_dir, self.cfg.get("cache_file", "model_retrievaldata.pth")
        )
        self.num_workers = getattr(self.cfg, "num_workers", os.cpu_count())
        self.fe_type = getattr(
            self.cfg.caml, "fe_type", "timm:vit_base_patch16_clip_224.openai:768"
        )
        self.dropout = getattr(self.cfg.caml, "dropout", 0.0)
        self.encode_type = getattr(self.cfg.caml, "encode_type", "after_sequence_model")
        self.num_classes = getattr(self.cfg.caml, "num_classes", 10)
        self.fe_dtype = getattr(self.cfg.caml, "fe_dtype", "float32")
        combine_method = getattr(self.cfg.caml, "combine_method", "mean")
        if combine_method == "pma":
            self.combine_method = "none"  # No need to combine at this stage (will be handled in the CFM model)
        else:
            self.combine_method = combine_method

        self.dataset_to_models_cfg = {}

        for model_config in self.models_list:
            self.dataset_to_models_cfg[model_config["dataset"]] = {
                "model": model_config["model"],
                "train_layers": model_config.get("train_layers", "all"),
            }

        # Get image transform type applied before CAML encoding
        caml_config = CAMLConfig(
            fe_type=self.fe_type,
            dropout=self.dropout,
            num_classes=self.num_classes,
            fe_dtype=self.fe_dtype,
        )
        self.image_transform_type = get_fe_metadata(caml_config)["test_transform"]
        self.compute_coupled_trajectory = getattr(self.cfg, "compute_coupled_trajectory", False)
        self.weight_augmentations = getattr(self.cfg, "w_augmentations", 'none')
        self.init_type = getattr(self.cfg, "init_type", "kaiming_uniform")
        if self.weight_augmentations == 'all':
            print("Using all weight augmentations")
            self.base_weight_augs = [
                _dropout_params,
                _gaussian_noise_params,
            ]
            self.mixup_weight_augs = [
                _avg_params,
            ]
        else:
            print(f"Using just gaussian noise as base weight augmentation")
            self.base_weight_augs = [_gaussian_noise_params]
            self.mixup_weight_augs = []

        corruption = getattr(self.cfg, "corruption", False)
        if corruption:
            # random rotation, flipping, Gaussian noise, and color jittering.
            self.corruption_transform = transforms.Compose([
                transforms.RandomRotation(15),
                transforms.RandomHorizontalFlip(),
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
                ),
            ])
        else:
            self.corruption_transform = None

        if getattr(self.cfg, "augment", False):
            # Randomly flip, rotate, and color jitter the images
            self.augmentation_transform = transforms.Compose(
                [
                    # Geometry‑preserving transforms
                    transforms.RandomHorizontalFlip(p=0.2),  # Horizontal flip
                    transforms.RandomRotation(
                        degrees=10,  # Rotate within ±10°
                        interpolation=transforms.InterpolationMode.BILINEAR,
                        expand=False,  # Keeps original H × W
                        fill=0,  # Padding value for empty pixels
                    ),
                    # Filter‑based transforms (shape unchanged)
                    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
                    # Cutout / random erasing
                    transforms.RandomErasing(
                        p=0.1,
                        scale=(0.02, 0.1),
                        ratio=(0.3, 3.3),
                        value="random",  # Random fill value
                    ),
                ]
            )
        else:
            self.augmentation_transform = None

        print(f"Corruption transform: {self.corruption_transform}")

        # Initialize CAML embedding model
        self.caml_encoder = CAMLEmbedding(
            fe_type=self.fe_type,
            dropout=self.dropout,
            encode_type=self.encode_type,
            num_classes=self.num_classes,
            fe_dtype=self.fe_dtype,
            way=self.way,
            shot=self.shot,
            query_shot=self.query_shot,
            combine_method=self.combine_method,
        )

        self.base_datasets = (
            {}
        )  # dataset name -> dataset object (e.g. mnist -> MNIST object)

        # Load per-trained weights (referred to as weight data), few-shot datasets (referred to as dataset data) and the base dataset
        self.mfm_data, self.times_data, self.pdata, self.dataset_data = self.load_data()

        # Prepare the datasets
        self._train_dataset, self._val_dataset, self._test_dataset = (
            self.prepare_datasets()
        )

    def load_data(self) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        """Load data

        Returns:
            tuple[torch.Tensor, torch.Tensor, list[str]]: model weights data, few-shot dataset data, base dataset names
        """
        if os.path.exists(self.cache_file):
            print(f"Loading dataset from cache file {self.cache_file}")
            data = torch.load(self.cache_file)
            mfm_data = data["mfm_data"]
            times_data = data["times_data"]
            pdata = data["pdata"]
            dataset_data = data["dataset_data"]

            return mfm_data, times_data, pdata, dataset_data
        ## Load model weights data
        mfm_list = []
        pdata_list = []
        times_list = []  # Store the timestamps of each model
        caml_embedding_list = []

        for i, (pdata_path, mfm_data_path, image_dataset_name) in enumerate(
            zip(self.pdata_paths, self.mfm_data_paths, self.image_datasets)
        ):
            if self.load_pretrained_model:
                print(
                    f"Loading pre-trained weights on {image_dataset_name} data from {pdata_path} and {mfm_data_path}"
                )
                assert os.path.exists(pdata_path), f"Path {pdata_path} does not exist"
                assert os.path.exists(mfm_data_path), f"Path {mfm_data_path} does not exist"
                gen_mmfm_pdata_list = []
                timestamps_mmfm_list = []
                pdata_tmp_list = []
                N = 0
                while True:
                    if N == 0:
                        next_root = mfm_data_path
                        next_pdata_root = pdata_path
                    else:
                        base, ext = os.path.splitext(mfm_data_path)
                        next_root = f"{base}_{N}{ext}"
                        next_pdata_root = f"{next_root.replace('mfm', 'pdata')}"

                    if os.path.isfile(next_root):
                        mfm_state = torch.load(next_root, map_location="cpu")
                        mfm_pdata = mfm_state["pdata"]
                        mfm_pdata = mfm_pdata.reshape(-1, mfm_pdata.shape[-1])
                        num_dense_points = mfm_pdata.shape[0]

                        if mfm_pdata.shape[-1] < self.max_len:
                            mfm_pdata = matpadder(mfm_pdata, max_in=self.max_len)
                        
                        state = torch.load(pdata_path, map_location="cpu", weights_only=False)
                        pdata = state["pdata"]

                        if pdata.shape[-1] < self.max_len:
                            pdata = matpadder(pdata, max_in=self.max_len)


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

                        gen_mmfm_pdata_list.append(torch.stack(new_mmfm_pdata))
                        pdata_tmp_list.append(pdata)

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
                
                mfm_data = torch.cat(gen_mmfm_pdata_list, dim=1)
                times_data = torch.cat(timestamps_mmfm_list, dim=1)
                pdata = torch.cat(pdata_tmp_list, dim=0)
                print(f"Loaded {mfm_data.shape[0]} models with {mfm_data.shape[1]} savepoints each from {image_dataset_name}")
                print(f"Loaded pdata shape: {pdata.shape}")
                print(f"Loaded times data shape: {times_data.shape}")
                mfm_list.append(mfm_data)
                pdata_list.append(pdata)  # Use the first pdata as representative
                times_list.append(times_data)
                
            else:
                # Randomly generate model weights
                # This is used for testing parameter generation model, where pre-trained weights are not used.
                print(f"Randomly generating weights for {image_dataset_name}")
                print(f"Warning: Randomly generated weights are used for testing only.")
                w = torch.randn(self.num_metric_savepoints, self.num_metric_savepoints_per_epoch, 10853)
                mfm_list.append(w)
                pdata_list.append(w[0])
                t = torch.rand(self.num_metric_savepoints, self.num_metric_savepoints_per_epoch)
                times_list.append(t)

            ## Create few-shot image datasets (one for each set of weights)
            # Initialize the original dataset
            dataset_path = os.path.join(self.dataset_root, image_dataset_name)
            # Check if dataset_path/imgfolder exists
            if os.path.exists(os.path.join(dataset_path, "imgfolder")):
                dataset_path = os.path.join(dataset_path, "imgfolder")
            print(f"Loading dataset from {dataset_path}")
            base_dataset = direct_get_dataset(
                data_path=dataset_path,
                is_training=False,
                transform_type=self.image_transform_type,
                pre=False,
                dataset_name=image_dataset_name
            )

            if self.corruption_transform is not None:
                transformed_dataset = TransformedDataset(
                    base_dataset=base_dataset,
                    transform=self.corruption_transform,
                )
            elif self.augmentation_transform is not None:
                transformed_dataset = TransformedDataset(
                    base_dataset=base_dataset,
                    transform=self.augmentation_transform,
                )
            else:
                transformed_dataset = TransformedDataset(
                    base_dataset=base_dataset,
                    transform=None,
                )
                
            self.base_datasets[image_dataset_name] = transformed_dataset

            # Initialize the random sampler to sample the support and query dataset for each episode
            sampler = random_sampler(
                data_source=base_dataset,
                way=self.way,
                shot=self.shot,
                query_shot=self.query_shot,
                trial=2 * self.num_metric_savepoints_per_epoch * (self.num_random_sample + 1),
            )

            # Sample a few-shot dataset for each set of weights
            few_shot_dataset_list = []

            few_shot_images_loader = DataLoader(
                dataset=transformed_dataset,
                batch_sampler=sampler,
                num_workers=self.num_workers,
            )

            for batch in tqdm(few_shot_images_loader, desc="Creating few-shot dataset"):
                img = batch[0]  # shape: (batch_size, C, H, W)
                few_shot_dataset_list.append(
                    img
                )  # shape: (batch_size, C, H, W) (Do not use labels)
            few_shot_datasets = torch.stack(
                few_shot_dataset_list, dim=0
            )  # shape: (num_models_for_dataset, num_images_in_each_task, C, H, W)
            print(f"Few-shot dataset shape for {image_dataset_name}: {few_shot_datasets.shape}")

            print(f"Finished loading weights and datasets for {image_dataset_name}")

            # Encode the support set only using the feature extractor
            caml_embedding = self.get_features(
                few_shot_datasets[:, :self.way * self.shot, ...],
            )  # shape: (num_models_for_dataset, way * shot, fe_dim)
            caml_embedding_list.append(caml_embedding)
            print(
                f"Finished encoding few-shot datasets for {image_dataset_name} using CAML"
            )


        ## Aggregate the data
        # Stack each weight data to create the weight data
        mfm_data = torch.stack(
            mfm_list, dim=0
        )  # shape: (num_datasets, num_metric_savepoints, num_metric_savepoints_per_epoch, num_params)
        print(f"Loaded weight data shape: {mfm_data.shape}")

        times_data = torch.stack(
            times_list, dim=0
        )  # shape: (num_datasets, num_metric_savepoints, num_metric_savepoints_per_epoch)

        pdata = torch.stack(
            pdata_list, dim=0
        )  # shape: (num_datasets, total_pdata_points, num_params)
        print(f"Loaded pdata shape: {pdata.shape}")

        # Concat feature embeddings of all few-shot datasets
        dataset_data = torch.stack(
            caml_embedding_list, dim=0
        )  # shape: (num_datasets, 2*num_metric_savepoints_per_epoch, way * shot, fe_dim)

        # print(f"Loaded few-shot dataset shape: {dataset_data.shape}")

        # Save the data to a cache file
        full_data = {
            "mfm_data": mfm_data,
            "times_data": times_data,
            "pdata": pdata,
            "dataset_data": dataset_data,
        }

        os.makedirs(os.path.dirname(self.cache_dir), exist_ok=True)
        torch.save(full_data, self.cache_file)
        print(
            f"Saved whole dataset (for model retrieval) to cache file {self.cache_file}"
        )

        return mfm_data, times_data, pdata, dataset_data

    def prepare_datasets(self):
        gen_data_list = []
        times_data_list = []
        dataset_list = []
        base_dataset_list = []

        for i, image_dataset_name in enumerate(self.image_datasets):
            gen_mmfm_pdata = self.mfm_data[i]
            pdata = self.pdata[i]
            timestamps_mmfm = self.times_data[i]
            feats = self.dataset_data[i]

            prepend_vector = get_prepend_vector(gen_mmfm_pdata.shape[1], self.dataset_to_models_cfg[image_dataset_name]["model"], self.dataset_to_models_cfg[image_dataset_name]["train_layers"], init_type=self.init_type)
            prepend_vector = matpadder(prepend_vector, max_in=self.max_len).unsqueeze(0)
            n_pts = min(self.subsample_savepoints, gen_mmfm_pdata.shape[1])
            for j in range(gen_mmfm_pdata.shape[0]):
                # Return n_pts numbers from [0, gen_mmfm_pdata[i].shape[0]) in a random order
                rand_perm = torch.randperm(gen_mmfm_pdata[j].shape[0])[:n_pts]
                gen_mmfm_pdata[j] = gen_mmfm_pdata[j][rand_perm]
                timestamps_mmfm[j] = timestamps_mmfm[j][rand_perm]

            pdata = pdata[torch.randperm(pdata.shape[0])]
            rand_pdata_indices = (
                torch.rand(n_pts) * pdata.shape[0]
            ).to(
                dtype=int
            )
            pdata_samples = pdata[rand_pdata_indices].reshape(
                1, n_pts, -1
            )
            gen_data = torch.cat([prepend_vector, gen_mmfm_pdata, pdata_samples], dim=0)

            if self.compute_coupled_trajectory:
                gen_data = _compute_coupled_trajectory(gen_data).permute(1, 0, 2)
            else:
                gen_data = gen_data.permute(1, 0, 2)

            divisions = torch.linspace(0.0, 1.0, self.num_metric_savepoints + 2)
            start_time, end_time = divisions[1], divisions[-2]
            # Scale timestamps_mmfm to [start_time, end_time]
            timestamps_mmfm = (timestamps_mmfm - timestamps_mmfm.min()) / (
                timestamps_mmfm.max() - timestamps_mmfm.min()
            )
            timestamps_mmfm = (
                timestamps_mmfm * (end_time - start_time) + start_time
            )

            prepend_times = (
                torch.reshape(torch.rand(n_pts) * 1e-3, (1, -1))
                * 1.0
            )
            timestamps_cfm = torch.reshape(
            torch.rand(pdata.shape[0]) * 1e-3 + (1 - 1e-3), (1, -1)
            )
            
            timestamps = torch.cat(
                [prepend_times, timestamps_mmfm, timestamps_cfm[:, rand_pdata_indices]],
                dim=0,
            ).permute(
                1, 0
            )

            gen_data_list.append(gen_data)
            times_data_list.append(timestamps)
            rand_feats_indices = torch.randperm(
                feats.shape[0]
            )[: n_pts]
            dataset_list.append(
                feats[rand_feats_indices]
            )
            base_dataset_list.extend(
                [image_dataset_name] * gen_data.shape[0]
            )  # Extend the base dataset list with the current dataset name

        weight_data = torch.cat(
            gen_data_list, dim=0
        ) # shape: (total_n_models * num_savepoints_per_epoch, num_savepoints, num_params)
        times_data = torch.cat(
            times_data_list, dim=0
        )  # shape: (total_n_models * num_savepoints_per_epoch, num_savepoints)
        dataset_data = torch.cat(
            dataset_list, dim=0
        )
        # shape: (total_n_models * num_savepoints_per_epoch, way * shot, fe_dim)

        full_dataset = DatasetForModelRetrieval(
            weight_data=weight_data,
            times_data=times_data,
            dataset_data=dataset_data,
            base_dataset_list=base_dataset_list,
            base_transforms=self.base_weight_augs,
            mixup_transforms=self.mixup_weight_augs,
        )

        # Split the dataset into training, validation and test datasets
        train_len = int(self.split_ratio[0] * len(full_dataset))
        val_len = int(self.split_ratio[1] * len(full_dataset))
        test_len = len(full_dataset) - train_len - val_len

        generator = torch.Generator()

        train_dataset, val_dataset, test_dataset = random_split(
            full_dataset, [train_len, val_len, test_len], generator=generator
        )

        print(f"Number of training samples: {len(train_dataset)}")

        return train_dataset, val_dataset, test_dataset

    def get_CAML_encoding(self, dataset_data: torch.Tensor) -> torch.Tensor:
        """
        Get the CAML encoding of a mini-batch of few-shot datasets
        (Note: The CAML encoding process is performed sequentially for each dataset in the mini-batch)
        Args:
            dataset_data (torch.Tensor): Few-shot dataset data, shape (batch_size, num_images_in_each_task, C, H, W)
        Returns:
            torch.Tensor: CAML encoding of the few-shot dataset, shape (batch_size, CAML_emb_dim) if combine_method is "mean" and (batch_size, way * query_shot, emb_size) if combine_method is "pma"
        """
        caml_embedding = self.caml_encoder(dataset_data)

        return caml_embedding.to("cpu")
    
    def get_features(self, dataset_data: torch.Tensor) -> torch.Tensor:
        """
        Get the features of a mini-batch of few-shot datasets
        Args:
            dataset_data (torch.Tensor): Few-shot dataset data, shape (batch_size, num_images_in_each_task, C, H, W)
        Returns:
            torch.Tensor: Features of the few-shot dataset, shape (batch_size, num_images_in_each_task, feature_dim)
        """
        features = self.caml_encoder.extract_features_only(dataset_data)

        return features.to("cpu")

    def train_dataloader(self):
        # Resample every epoch
        self._train_dataset, self._val_dataset, self._test_dataset = (
            self.prepare_datasets()
        )
        return super().train_dataloader()

    @property
    def train_dataset(self):
        return self._train_dataset

    @property
    def val_dataset(self):
        return self._val_dataset

    @property
    def test_dataset(self):
        return self._test_dataset

@hydra.main(config_path="../../configs", config_name="base_model_retrieval", version_base='1.2')
def test_func(config):
    config.task.param.cfg.corruption = True
    loader = PDataModelRetrieval(cfg=config.task.param.cfg).train_dataloader()

    net = CNN3(
        channels_in=3,
        nlin="tanh",
        dropout=0.0,
        init_type="kaiming_uniform",
    )
    params_num = 0
    for name, param in net.named_parameters():
        if param.requires_grad:
            params_num += param.numel()
            print(f"Parameter {name} has shape {param.shape} and requires grad")
        else:
            print(f"Parameter {name} has shape {param.shape} and does not require grad")
    train_layer = [name for name, param in net.named_parameters()]
    cifar_cfg = None
    for dataset_cfg in config.task.datasets:
        if dataset_cfg.dataset == "cifar10":
            cifar_cfg = dataset_cfg
            break

    other_cfg = {
        "data_root": "./data/cifar10",
        "dataset": "cifar10",
        "batch_size": 64,
        "num_workers": 1,
        "model": "cnn3",
    }

    task_ds = VisionData(cifar_cfg)
    task_loader = task_ds.val_dataloader()
    data, target = next(iter(task_loader))
    print(f"Data shape: {data.shape}, Target shape: {target.shape}")

    cifar_weights = []
    cifar_data = []

    for i, batch in enumerate(tqdm(loader, desc="Loading CIFAR10 data")):
        if i >= 100:
            break
        feats = batch["dataset"]
        feats = feats.to("cpu")

        weights = batch["weight"]
        weights = weights.to("cpu")

        data_list = batch["base_dataset"]
        for i in range(len(data_list)):
            if data_list[i] == "cifar10":
                cifar_weights.append(weights[i])
                cifar_data.append(feats[i])
    cifar_weights = torch.stack(cifar_weights, dim=0)[:3]
    cifar_data = torch.stack(cifar_data, dim=0)
    print(f"cifar_weights shape: {cifar_weights.shape}")
    print(f"cifar_data shape: {cifar_data.shape}")

    cifar_weights = cifar_weights.permute(1, 0, 2)  # shape: (num_savepoints, num_models=5, num_params)

    for i in range(cifar_weights.shape[0]):
        print(f"Savepoint {i} weights shape: {cifar_weights[i].shape}, restrict to {params_num}")
        acc_sum = 0.
        for j in range(cifar_weights.shape[1]):
            param = cifar_weights[i, j, :params_num]
            model = partial_reverse_tomodel(
                param,
                net,
                train_layer=train_layer,
            )
            acc, _, _ = _eval_model(
                model=model,
                task_loader=task_loader,
            )
            print(f"Accuracy for savepoint {i}, model {j}: {acc:.2f}%")
            acc_sum += acc
        print(f"Average accuracy for savepoint {i}: {acc_sum / cifar_weights.shape[1]:.2f}%")


def _eval_model(model, task_loader):
    model.eval()
    model.cuda()
    test_loss = 0
    correct = 0
    total = 0
    output_list = []
    with torch.no_grad():
        for data, target in task_loader:
            data, target = data.cuda(), target.cuda()
            output = model(data)
            target = target.to(torch.int64)
            test_loss += F.cross_entropy(
                output, target, size_average=False
            ).item()  # sum up batch loss

            total += data.shape[0]
            pred = torch.max(output, 1)[1]
            output_list += pred.cpu().numpy().tolist()
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= total
    acc = 100.0 * correct / total
    del model
    return acc, test_loss, output_list

if __name__ == "__main__":
    test_func()