"""
Module that implements the JKOnet* model based on the base interface.

The models are implemented using PyTorch, following a functional paradigm to
support efficient differentiation and optimization. The core classes include:

- ``JKOnetStar``: The full JKOnet* method, used for learning all the energy terms.
- ``JKOnetStarPotentialInternal``: A variant focusing on potential and internal energies.
- ``JKOnetStarPotential``: A variant focusing solely on the potential energy term.
- ``JKOnetStarTimePotential``: A time-extended variant of ``JKOnetStarPotential``.
- ``JKOnetStarLinear``: A model using linear parametrizations with various feature functions.
"""

from itertools import chain
import functools
from core.utils.features import rbfs
from core.utils.utils import MLP_Torch, MLP_Time
from core.utils.sde_simulator import get_SDE_predictions
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset
from typing import Tuple, Callable, Union, Literal, Any, Dict
import hydra.utils
from core.module.modules.encoder_D2N import AutoencoderKL
from collections import defaultdict
import json
from tqdm import tqdm
import os, sys
import time
from core.utils.utils import get_cosine_schedule_with_warmup
import numpy as np
from core.system.jkonet import JKOnetStarTimePotential
sys.path.append("/root/work/flow-to-learn/core")

from core.module.modules.CAML_encoder import CAMLConfig, CAMLEmbedding
# from CAML.src.models.feature_extractors.pretrained_fe import get_fe_metadata
from core.module.modules.setencoder_modules import PMA, SAB

def _round_to_multiple_of(x, multiple):
    """Round x to the nearest multiple of multiple."""
    return int(round(x / multiple) * multiple)

class OptimizerWithClipping(optim.Optimizer):
    def __init__(self, optimizer, grad_clip):
        self.optimizer = optimizer
        self.grad_clip = grad_clip

    def step(self, closure=None):
        torch.nn.utils.clip_grad_norm_(
            self.optimizer.param_groups[0]["params"], self.grad_clip
        )
        self.optimizer.step(closure)

    def __getattr__(self, name):
        return getattr(self.optimizer, name)


def get_optimizer(config: Dict[str, Any], model: nn.Module) -> torch.optim.Optimizer:
    """
    Returns a PyTorch optimizer object based on the provided configuration.

    Parameters
    ----------
    config : Dict[str, Any]
        Dictionary containing optimizer configuration. Expected keys are:

        - 'optimizer': The name of the optimizer ('Adam' or 'SGD').
        - 'lr': Learning rate for the optimizer.
        - 'beta1': Beta1 parameter for the Adam optimizer.
        - 'beta2': Beta2 parameter for the Adam optimizer.
        - 'eps': Epsilon parameter for the Adam optimizer.
        - 'grad_clip': Optional maximum global norm for gradient clipping.

    model : nn.Module
        The PyTorch model whose parameters will be optimized.

    Returns
    -------
    torch.optim.Optimizer
        The configured PyTorch optimizer object.

    Raises
    ------
    NotImplementedError
        If the optimizer name is not supported.
    """

    assert (
        isinstance(config["lr"], float) and config["lr"] > 0
    ), "Learning rate must be a positive float."
    assert (
        isinstance(config["beta1"], float) and config["beta1"] > 0
    ), "Beta1 must be a positive float."
    assert (
        isinstance(config["beta2"], float) and config["beta2"] > 0
    ), "Beta2 must be a positive float."
    assert (
        isinstance(config["eps"], float) and config["eps"] > 0
    ), "Epsilon must be a positive float."

    if "grad_clip" in config and config["grad_clip"] is not None:
        assert (
            isinstance(config["grad_clip"], float) and config["grad_clip"] > 0
        ), "Grad clip must be a positive float."

    optimizer_name = config["optimizer"]
    if optimizer_name == "Adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=config["lr"],
            betas=(config["beta1"], config["beta2"]),
            eps=config["eps"],
        )
    elif optimizer_name == "SGD":
        optimizer = optim.SGD(model.parameters(), lr=config["lr"])
    else:
        raise NotImplementedError(f"Optimizer {optimizer_name} not supported yet!")

    if config.get("grad_clip"):
        # Wrap the optimizer step to include gradient clipping
        optimizer = OptimizerWithClipping(optimizer, config["grad_clip"])

    return optimizer


class JKOnetModelRet(JKOnetStarTimePotential):
    def __init__(self, config, **kwargs):
        """
        Initialize the JKOnet model with the given configuration.

        Parameters
        ----------
        config : Dict[str, Any]
            Configuration dictionary containing model parameters.
        **kwargs : Any
            Additional keyword arguments.
        """
        super(JKOnetModelRet, self).__init__(config, **kwargs)

        self.config = config
        self.combine_only = getattr(config.system.train, "combine_only", False)
        if self.use_ae:
            input_dim = config.system.ae_model.in_dim
            input_noise = torch.randn((1, input_dim))
            latent_dim = self.ae_model.encode(input_noise).shape
            print("latent_dim of parameter autoencoder", latent_dim)
            self.flattened_latent_dim = int(
                torch.prod(torch.tensor(latent_dim))
            )  # Flattened length of the latent space

        # self.train_dataset_encoder = True  # Indicates whether the dataset encoder is trained or not (i.e. whether just loading a pre-trained model or training it)
        dataset_encoder_config = config.system.dataset_encoder_model
        dataset_encoder_model = hydra.utils.instantiate(dataset_encoder_config) if not self.combine_only else None

        # Projection layer for the dataset embedding to align with the latent space of the autoencoder
        dataset_embedding_projection = nn.Linear(
                dataset_encoder_model.emb_dim, self.flattened_latent_dim
            ) if (self.use_ae and not self.combine_only) else None


        # Load pre-trained dataset encoder and projection layer from checkpoint
        # This should be used when loading checkpoint of the dataset encoder wrapped in DatasetEncoder class
        if hasattr(dataset_encoder_config, "custom_ckpt_path"):
            print(
                f"Loading dataset encoder from {dataset_encoder_config.custom_ckpt_path}"
            )
            checkpoint = torch.load(dataset_encoder_config.custom_ckpt_path)
            full_state_dict = checkpoint["state_dict"]
            dataset_encoder_model_prefix = "dataset_encoder_model."
            dataset_embedding_projection_prefix = "dataset_embedding_projection."
            dataset_encoder_state_dict = {
                key[len(dataset_encoder_model_prefix) :]: value
                for key, value in full_state_dict.items()
                if key.startswith(dataset_encoder_model_prefix)
            }

            dataset_encoder_model.load_state_dict(
                dataset_encoder_state_dict, strict=False
            )

            dataset_embedding_projection_state_dict = {
                key[len(dataset_embedding_projection_prefix) :]: value
                for key, value in full_state_dict.items()
                if key.startswith(dataset_embedding_projection_prefix)
            }

            if dataset_embedding_projection_state_dict:

                dataset_embedding_projection.load_state_dict(
                    dataset_embedding_projection_state_dict
                )

        self.add_contrastive_loss = config.system.add_contrastive_loss
        self.freeze_dataset_encoder = config.system.freeze_dataset_encoder
        self.freeze_dataset_embedding_projection = (
            config.system.freeze_dataset_embedding_projection
        )
        self.freeze_cfm = config.system.freeze_cfm
        # Define how to feed conditioning information into the input data of the UNet model
        self.conditioning_key = config.system.get("conditioning_key", "concat")

        # Directory to save test results
        self.result_dir = os.path.join(config.output_dir, "results", config.version)

        self.way = config.task.param.cfg.way
        self.num_shot = config.task.param.cfg.shot
        self.num_query = config.task.param.cfg.query_shot

        # For few-shot learning
        if self.eval_task == "few_shot_learning":
            self.topk = config.task.param.cfg.topk
            self.samples_per_episode = config.task.param.cfg.samples_per_episode

        # Whether to use pre-calculated dataset embeddings or encode them on-the-fly
        self.use_cached_dataset_embeddings = config.task.param.cfg.get(
            "use_cached_dataset_embeddings", False
        )

        if self.freeze_dataset_encoder:
            # Freeze the dataset encoder model
            for param in dataset_encoder_model.parameters():
                param.requires_grad = False

        if self.freeze_dataset_embedding_projection:
            # Freeze the dataset embedding projection layer
            for param in dataset_embedding_projection.parameters():
                param.requires_grad = False

        
        self.save_hyperparameters()

        self.dataset_encoder_model = dataset_encoder_model
        self.dataset_embedding_projection = dataset_embedding_projection

        if self.combine_only:
            self.caml_combine_method = config.task.param.cfg.caml.get(
                "combine_method", None # PMA
            )

            # Whether to use pre-calculated dataset embeddings or encode them on-the-fly
            self.use_cached_dataset_embeddings = config.task.param.cfg.get(
                "use_cached_dataset_embeddings", False
            )
            if self.caml_combine_method == "linear_proj":
                emb_dim = config.task.param.cfg.caml.emb_dim
                self.caml_proj1 = torch.nn.Linear(emb_dim * self.way * self.num_query, emb_dim)
                self.caml_proj2 = torch.nn.Linear(emb_dim, emb_dim)

            if self.caml_combine_method == "pma":
                # Use Pooling by Multi-head Attention to combine CAML query embeddings to form a dataset embedding
                emb_dim = config.task.param.cfg.caml.fe_type
                # fe_type = timm:vit_base_patch16_clip_224.openai:768
                emb_dim = int(emb_dim.split(":")[-1])

                if self.use_ae:
                    out_dim = self.flattened_latent_dim
                else:
                    out_dim = emb_dim #config.task.param.cfg.max_len
                num_heads = config.task.param.cfg.caml.get("num_heads", 2)
                hidden_dim = _round_to_multiple_of(emb_dim, num_heads)  # Round to the nearest multiple of num_heads
                self.pma_decoder = nn.Sequential(
                    # SAB(dim_in=hidden_dim,
                    #     dim_out=hidden_dim, num_heads=num_heads),
                    # SAB(dim_in=hidden_dim,
                    #     dim_out=hidden_dim, num_heads=num_heads),
                    PMA(dim=hidden_dim, num_heads=num_heads, num_seeds=1),
                    nn.Linear(hidden_dim, out_dim),
                )
        if self.use_ae and hasattr(self.ae_model, "loss"):
            self.loss_func = self.ae_model.loss
        else:
            self.loss_func = nn.MSELoss()

        # self.dataset_encoder_training_start_epoch = (
        #     self.train_cfg.dataset_encoder_training_start_epoch
        # )
        if not self.use_ae:
            assert self.ae_epochs == 0, (
                "CFM training start epoch should be 0 when not using autoencoder"
            )

        self.base_config = config
        self.attempted_cache_dataset_embeddings = False

        # For training the dataset encoder (to align the dataset embeddings with the autoencoder latent space)
        self.temperature = self.train_cfg.get("temperature", 1.0)
        if self.use_ae:
            self.use_pretrained_ae = getattr(config.system, 'use_pretrained_ae', False)
            if self.use_pretrained_ae:
                ae_state_dict = torch.load(config.system.pretrained_ae_model_path)
                self.ae_model.load_state_dict(state_dict=ae_state_dict)

        if getattr(config.system, "use_pretrained_potential", False):
            model_path = config.system.pretrained_potential_path
            print(f"Loading pretrained potential model from {model_path}")
            pot_state_dict = torch.load(model_path, map_location=self.device)
            if isinstance(self.model_potential, MLP_Time):
                self.model_potential.load_state_dict(pot_state_dict)
            else:
                self.model_potential.model.load_state_dict(pot_state_dict)

        if getattr(config.system, "use_pretrained_pma_decoder", False):
            pma_decoder_path = config.system.pretrained_pma_decoder_path
            print(f"Loading pretrained PMA decoder from {pma_decoder_path}")
            pma_state_dict = torch.load(pma_decoder_path, map_location=self.device)
            self.pma_decoder.load_state_dict(pma_state_dict)

        # For few-shot learning
        self.way = config.task.param.cfg.way
        self.num_shot = config.task.param.cfg.shot
        self.num_query = config.task.param.cfg.query_shot
        # Gradient clipping: if None, clipping is disabled
        self.grad_clip_norm = getattr(self.train_cfg, "grad_clip_norm", None)
        self.use_mean = getattr(self.train_cfg, "use_mean", False)

    @torch.no_grad()
    def _clip_gradients(self, modules):
        """
        Clip gradients of all trainable parameters in the given modules to
        have global L2‑norm ≤ self.grad_clip_norm.
        Pass a list of modules; None entries are ignored.
        """
        if self.grad_clip_norm is None:
            return
        params = []
        for m in modules:
            if m is None:
                continue
            for p in m.parameters():
                if p.requires_grad and p.grad is not None:
                    params.append(p)
        if params:  # avoid empty list
            torch.nn.utils.clip_grad_norm_(params, self.grad_clip_norm)

    def ae_forward(self, batch, **kwargs):
        if isinstance(self.ae_model, AutoencoderKL):
            inputs, reconstructions, posteriors = self.ae_model(batch)
            loss = self.loss_func(inputs, reconstructions, posteriors)
        else:
            output = self.ae_model(batch)
            loss = self.loss_func(batch, output)
        self.log(
            "ae_loss",
            loss.cpu().detach().mean().item(),
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )
        return loss

    def combine_image_features(self, features_batch: torch.Tensor, use_mean: bool = False) -> torch.Tensor:
        """
        Combine image features into a single dataset embedding
        Input: features_batch (torch.Tensor): shape (batch_size, way * shot, fe_dim)
        Output: dataset_embedding (torch.Tensor): shape (batch_size, fe_dim)
        """
        assert self.pma_decoder, "PMA decoder is not provided for combining image features"
        if not use_mean:
            out = self.pma_decoder(features_batch)
        else:
            out = features_batch.mean(dim=1)  # Mean pooling over the way * shot dimension
            # Pad to the expected output shape: self.flattened_latent_dim
            if self.use_ae:
                out = torch.nn.functional.pad(
                    out, (0, self.flattened_latent_dim - out.shape[-1])
                )
        return out.requires_grad_()
    
    def on_train_epoch_start(self):
        if self.dataset_encoder_model:
            self.dataset_encoder_model.train()
        if (
            self.current_epoch >= self.ae_epochs
            and not self.attempted_cache_dataset_embeddings
            and not self.combine_only
        ):
            # Pre-compute and cache dataset embeddings for faster training after training the dataset encoder
            self.pre_compute_dataset_embeddings()
            self.attempted_cache_dataset_embeddings = True

    def pre_compute_dataset_embeddings(self):
        # Pre-compute and cache dataset embeddings for faster training after training the dataset encoder
        print("Pre-computing dataset embeddings for faster training")

        # Switch dataset encoder model to evaluation mode
        self.dataset_encoder_model.eval()
        # 1. Determine the size of the dataset
        train_dataset = self.task.param_data.train_dataset
        dataset_size = len(train_dataset)

        # Determine what to cache based on which parts are trainable
        if (
            isinstance(self.dataset_encoder_model, CAMLEmbedding)
            and self.dataset_encoder_model.only_train_combining_layers
            and not self.freeze_dataset_encoder
        ):
            print(
                "Your dataset encoder model is CAML based, and you are training only the combining layers in CFM training stage."
            )
            without_combining = True
            without_projection = True

            self.cached_dataset_embeddings = torch.empty(
                (
                    dataset_size,
                    self.way * self.num_query,
                    self.dataset_encoder_model.emb_dim,
                ),
                device="cpu",
            )
        elif self.freeze_dataset_encoder:
            if self.freeze_dataset_embedding_projection:
                print(
                    "Both your dataset encoder model and projection layer are frozen in CFM training stage."
                )
                without_combining = False  # Note that this is not used if the dataset encoder model is SetTransformer based.
                without_projection = False

                self.cached_dataset_embeddings = torch.empty(
                    (dataset_size, self.dataset_embedding_projection.out_features),
                    device="cpu",
                )
            else:
                print(
                    "Your dataset encoder model is frozen, and you are training the projection layer in CFM training stage."
                )
                without_combining = False
                without_projection = True

                self.cached_dataset_embeddings = torch.empty(
                    (dataset_size, self.dataset_encoder_model.emb_dim),
                    device="cpu",
                )
        else:
            print(
                "Your dataset encoder model and projection layer are both trainable in CFM training stage. Thus, dataset embeddings are not cached."
            )
            return

        # Encode one batch to determine the embedding dimension
        # temp_dataloader = DataLoader(
        #     train_dataset, batch_size=128, shuffle=False, num_workers=0
        # )
        # first_batch = next(iter(temp_dataloader))
        # temp_embedding = self.encode_dataset(
        #     first_batch["features"], first_batch["support_labels"]
        # )
        # embedding_dim = temp_embedding.size(-1)

        whether_processed = torch.tensor([False] * dataset_size)

        # 3. Encode all datasets and store the embeddings in the tensor
        for batch in tqdm(
            self.task.param_data.train_dataloader(),
            desc="Encoding all datasets into a big tensor",
        ):
            features_batch = batch["features"]
            support_labels_batch = batch["support_labels"]
            indices = batch["index"]  # shape: (batch_size,)

            batch_dataset_embeddings = self.encode_dataset(
                features_batch,
                support_labels_batch,
                without_combining=without_combining,
                without_projection=without_projection,
            ).cpu()

            # Store the embeddings in the tensor
            self.cached_dataset_embeddings[indices] = batch_dataset_embeddings

            whether_processed[indices] = True

        # 4. Check if all datasets have been processed
        if not whether_processed.all():
            raise ValueError("Not all datasets have been processed")

        print(
            f"Cached embeddings (tensor-based) shape: {self.cached_dataset_embeddings.shape}"
        )

    def combine_caml_embeddings(
        self, embeddings: torch.Tensor, method: Literal["pma", "linear_proj", "mean_pool"] = "pma"
    ):
        """Combine CAML embeddings

        Args:
            # embeddings (torch.Tensor): CAML embeddings for different classes, shape (num_episodes, way*query_shot, emb_dim)
            #                             Each row contains the embeddings for a single episode, which is the concatenation of the embeddings for different classes in the episode.
            embeddings (torch.Tensor): CAML query embeddings, shape (num_episodes, way*query_shot, emb_dim) if combine_method is PMA
            method (str, optional): method to used to combine embeddings for different classes. Defaults to "linear_proj".

        Returns:
            torch.Tensor: combined embeddings for different classes (num_episodes, emb_dim)
        """
        if method == "linear_proj":
            embeddings = embeddings.view(embeddings.shape[0], -1)
            embeddings = self.caml_proj1(embeddings)
            dataset_embedding = self.caml_proj2(embeddings)
        elif method == "pma":
            dataset_embedding = self.pma_decoder(embeddings)
            dataset_embedding = dataset_embedding.squeeze(1) # (num_episodes, 1, emb_dim) => (num_episodes, emb_dim)
        elif method == "mean_pool":
            # Non-trainable: mean over the num_images axis
            dataset_embedding = embeddings.mean(dim=1)  # (num_episodes, emb_dim)
        else:
            raise ValueError(f"Unknown combine method: {method}")

        return dataset_embedding

    def combine_conditioning_info(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Combine the conditioning information with the input data
        """
        # If batch sizes mismatch, repeat cond to match x's batch size
        if cond.shape[0] != x.shape[0]:
            assert x.shape[0] % cond.shape[0] == 0, "x.shape[0] must be a multiple of cond.shape[0]"
            repeat_factor = x.shape[0] // cond.shape[0]
            cond = cond.repeat_interleave(repeat_factor, dim=0)
        if self.conditioning_key == "concat":
            # Reshape the conditioning information to match the input data shape
            x = x.squeeze(1) 
            input_shape = x.shape
            cond = cond.squeeze(1) 
            if cond.dim() != x.dim():
                cond = cond.view(*input_shape)
            combined_input = torch.cat([x, cond], dim=1)  # concatenate along the channel dimension
        elif self.conditioning_key == "concat_ch":
            x = x.reshape(x.shape[0], 1, -1)  # Reshape to (batch_size, 1, emb_dim)
            cond = cond.reshape(cond.shape[0], 1, -1)  # Reshape to (batch_size, 1, emb_dim)
            combined_input = torch.cat([x, cond], dim=1)  # concatenate along the channel dimension
        else:
            return (x, cond)
        return combined_input

    def encode_dataset(
        self,
        features_batch: torch.Tensor,
        support_labels_batch: torch.Tensor,
        without_projection: bool = False,
        without_combining: bool = False,
    ) -> torch.Tensor:
        """
        Encode the dataset using the dataset encoder model (used after training the dataset encoder)

        Args:
            features_batch (torch.Tensor): features of the images in few-shot datasets instead of the images themselves (batch_size, num_images_per_dataset, emb_dim)
            support_labels_batch (torch.Tensor): labels of the support sets (batch_size, way*shot)
            without_projection (bool): whether to use the projection layer or not (default: False)
            without_combining (bool): whether to use the combining layers or not (default: False). This applys only to CAML-based dataset encoder model, where you need some layers to combine query image features to form a single embedding for each few-shot dataset.
        """
        if not self.dataset_encoder_model:
            raise ValueError(
                "Dataset encoder model not provided when trying to encode dataset"
            )

        dataset_embeddings = self.dataset_encoder_model.forward(
            features_batch,
            support_labels=support_labels_batch,
            features_as_input=True,
            without_combining=without_combining,
        )  # (batch_size, emb_dim)

        if without_projection:
            return dataset_embeddings
        else:
            dataset_embeddings = self.dataset_embedding_projection(
                dataset_embeddings
            )  # (batch_size, flattened_latent_dim)

            return dataset_embeddings


    def on_train_end(self):
        if self.use_ae:
            torch.save(
                self.ae_model.state_dict(),
                os.path.abspath(
                    os.path.join(
                        self.base_config.output_dir,
                        self.base_config.system.name,
                        self.base_config.version,
                        "ae_model.pth",
                    )
                ),
            )
        if self.dataset_encoder_model:
            torch.save(
                self.dataset_encoder_model.state_dict(),
                os.path.abspath(
                    os.path.join(
                        self.base_config.output_dir,
                        self.base_config.system.name,
                        self.base_config.version,
                        "dataset_encoder_model.pth",
                    )
                ),
            )
        if self.pma_decoder:
            torch.save(
                self.pma_decoder.state_dict(),
                os.path.abspath(
                    os.path.join(
                        self.base_config.output_dir,
                        self.base_config.system.name,
                        self.base_config.version,
                        "pma_decoder.pth",
                    )
                ),
            )
        # Save the model parameters
        if isinstance(self.model_potential, MLP_Time):
            potential_params, internal_params, interaction_params = (
                dict(self.model_potential.state_dict()),
                dict(self.model_internal.state_dict()),
                dict(self.model_interaction.state_dict()),
            )
        else:
            # EMA for model_potential
            potential_params, internal_params, interaction_params = (
                dict(self.model_potential.model.state_dict()),
                dict(self.model_internal.state_dict()),
                dict(self.model_interaction.state_dict()),
            )
        torch.save(
            potential_params,
            os.path.join(
                self.base_config.output_dir,
                self.base_config.system.name,
                self.base_config.version,
                "potential_model.pth",
            ),
        )
        torch.save(
            internal_params,
            os.path.join(
                self.base_config.output_dir,
                self.base_config.system.name,
                self.base_config.version,
                "internal_model.pth",
            ),
        )
        torch.save(
            interaction_params,
            os.path.join(
                self.base_config.output_dir,
                self.base_config.system.name,
                self.base_config.version,
                "interaction_model.pth",
            ),
        )

    def on_train_epoch_end(self):
        if self.current_epoch == self.ae_epochs and self.use_ae and not self.use_pretrained_ae:
            print(f"Epoch {self.current_epoch} AE model saved.")

            torch.save(self.ae_model.state_dict(), os.path.abspath(os.path.join(self.base_config.output_dir, self.base_config.system.name, self.base_config.version, f'ae_model_epoch_{self.current_epoch}.pth')))

    def pre_process(self, batch):
        if self.use_ae:
            latent = self.ae_model.encode(batch)
            self.latent_shape = latent.shape[1:]
            return latent
        else:
            return batch

    def post_process(self, outputs):
        if self.use_ae:
            outputs = outputs.reshape(-1, *self.latent_shape)
            return self.ae_model.decode(outputs)
        else:
            return outputs

    def training_step(self, batch: Tuple[torch.Tensor], batch_idx, **kwargs) -> float:
        param_data = batch["weight"]
        time_data = batch["time"]
        base_dataset_names = batch[
            "base_dataset"
        ]

        train_step_start_time = time.time()

        if self.current_epoch < self.ae_epochs:
            ## Train the autoencoder, flatten first two dims
            ae_batch = param_data.reshape(
                -1, param_data.shape[-1]
            )
            loss = self.ae_forward(ae_batch, **kwargs)
            self.ae_optimizer.zero_grad()
            self.manual_backward(loss)
            self._clip_gradients([self.ae_model])
            self.ae_optimizer.step()
            self.log("ae_train_step_time", time.time() - train_step_start_time)\
            
        else:
            if self.use_cached_dataset_embeddings:
                # (Old implementation in model retrieval setting) Assumes that the dataset embeddings are pre-calculated and already stored in the batch
                dataset_embeddings = batch["dataset"] # (batch_size, CAML_emb_dim)

                if self.caml_combine_method is not None:
                    dataset_embeddings = self.combine_caml_embeddings(
                        dataset_embeddings, self.caml_combine_method
                    )

            elif self.combine_only:
                dataset_embeddings = self.combine_image_features(features_batch=batch["dataset"], use_mean=self.use_mean)
            else:
                # Get dataset information
                features_batch = batch[
                    "features"
                ]  # (batch_size, num_images_per_dataset, emb_dim), features of the images in few-shot datasets instead of the images themselves
                support_labels_batch = batch[
                    "support_labels"
                ]  # (batch_size, way*shot) labels of the support sets
                dataset_embeddings = self.encode_dataset(features_batch, support_labels_batch)

            self.potential_optimizer.zero_grad()
            self.internal_optimizer.zero_grad()
            self.interaction_optimizer.zero_grad()

            # for i in range(param_data.shape[1] - 1):
            xs = param_data[:, :-1, :]
            ys = param_data[:, 1:, :]

            xs = xs.reshape(-1, self.data_dim)
            ys = ys.reshape(-1, self.data_dim)
            ts = time_data

            weights = torch.ones_like(time_data[:, :-1]).reshape(-1)
 
            loss = self.forward(xs, ys, ts, weights, 0.0, 0.0, emb=dataset_embeddings)
            self.log("train_loss", loss.item(), prog_bar=True)
            self.log("jko_lr", self.potential_optimizer.param_groups[0]["lr"], prog_bar=True)
            self.manual_backward(loss)

            # Gradient clipping
            self._clip_gradients(
                    [
                        self.model_potential,
                        None if self.freeze_dataset_encoder or self.combine_only else self.dataset_encoder_model,
                        (
                            None
                            if self.freeze_dataset_embedding_projection or self.combine_only
                            else self.dataset_embedding_projection
                        ),
                    ]
                )

            self.potential_optimizer.step()
            self.internal_optimizer.step()
            self.interaction_optimizer.step()

            if hasattr(self, "lr_scheduler"):
                if self.cfm_scheduler_type == "cosine_schedule_with_warmup":
                    self.lr_scheduler.step()
                elif self.cfm_scheduler_type == "multi_step":
                    # Only update if batch_idx is 0 (i.e., at the start of the epoch)
                    if batch_idx == 0:
                        self.lr_scheduler.step()
        

        return {"loss": loss}

    def _loss_potential_time_term(self, xs, ys, ts, ws, rho, rho_grad, create_graph=True, cond=None):
        output = self.model_potential(ts, xs.requires_grad_(), cond=cond)
        return torch.autograd.grad(
            output,
            xs,
            create_graph=create_graph,
            grad_outputs=torch.ones_like(output).to(xs.device),
        )[0]

    def _loss_implicit_potential_time_term(self, xs, ys, ts, ws, rho, rho_grad):
        return torch.autograd.grad(
            self.model_potential(ts, ys),
            ys,
            create_graph=True,
            grad_outputs=torch.ones(ys.shape[0]).to(ys.device),
        )[0]

    def forward(self, xs, ys, ts, ws, rho, rho_grad, emb):
        # ts: [b, epochs]
        ts_x = ts[:, :-1].reshape(-1)
        ts_y = ts[:, 1:].reshape(-1)

        xs = self.pre_process(xs).detach()
        ys = self.pre_process(ys).detach()

        if self.conditioning_key == "concat" or self.conditioning_key == "concat_ch":
            combined_input = self.combine_conditioning_info(xs, emb)
            potential_loss = self._loss_potential_time_term(combined_input, ys, ts_x, ws, rho, rho_grad)
        elif self.conditioning_key == "sum":
            xs, emb = self.combine_conditioning_info(xs, emb)
            potential_loss = self._loss_potential_time_term(xs, ys, ts_x, ws, rho, rho_grad, cond=emb)
        # potential_loss = potential_loss.squeeze(1) if not self.use_ae else potential_loss

        # Only take the first half of the gradient.
        # breakpoint()
        potential_loss = potential_loss[:, :xs.shape[1], ...] if potential_loss.dim() == 3 else potential_loss[:, :xs.shape[-1]]

        dts = ts_y - ts_x

        # Reshape dts to have the same number of dimensions as ys for broadcasting
        while dts.dim() < ys.dim():
            dts = dts.unsqueeze(-1)
        total_loss = torch.sum(
            (dts * potential_loss + (ys - xs)) ** 2, dim=tuple(range(1, dts.dim()))
        )

        while ws.dim() < total_loss.dim():
            ws = ws.unsqueeze(-1)
        total_loss = ws * total_loss

        return total_loss.sum() / xs.shape[0]


    def get_time_potential_with_cond(self, cond_data, cond_key) -> Callable[[torch.Tensor], torch.Tensor]:
        """
        Returns the potential function based on the current model parameters.

        Returns
        -------
        Callable[[torch.Tensor], torch.Tensor]
            A function that computes the potential for a given input `x`.
        """
        def concat_in_situ(x, cond):
            # If batch sizes mismatch, repeat cond to match x's batch size
            if cond.shape[0] != x.shape[0]:
                assert x.shape[0] % cond.shape[0] == 0, "x.shape[0] must be a multiple of cond.shape[0]"
                repeat_factor = x.shape[0] // cond.shape[0]
                cond = cond.repeat_interleave(repeat_factor, dim=0)
            # Reshape the conditioning information to match the input data shape
            if cond_key == 'concat':
                input_shape = x.shape
                cond = cond.squeeze(1)
                if cond.dim() != x.dim():
                    cond = cond.view(*input_shape)
            elif cond_key == 'concat_ch':
                x = x.reshape(x.shape[0], 1, -1)
                cond = cond.reshape(cond.shape[0], 1, -1)  # Reshape to (batch_size, 1, emb_dim)
            combined_input = torch.cat([x, cond], dim=1)  # concatenate along the channel dimension

            return combined_input
        
        if cond_key == 'concat' or cond_key == 'concat_ch':
            return lambda t, x: self.model_potential(t, concat_in_situ(x, cond_data))
        elif cond_key == 'sum':
            return lambda t, x: self.model_potential(t, x, cond=cond_data)
        else:
            raise ValueError(f"Unknown conditioning key: {cond_key}. Supported keys are 'concat' and 'sum'.")

    def ae_validation_step(self, param_data, base_dataset_names, class_data, batch_query_indices, batch_query_labels, **kwargs: Any):
        # Validate the autoencoder
        # Use reconstruction accuracy as the validation metric
        valid_step_start_time = time.time()
        # Get the accuracy of the input models
        good_param = param_data[:, -1, :]
        input_accs = []
        for i, param in enumerate(good_param[:20]):
            if self.eval_task == "few_shot_learning":
                # Get query set
                query_indices = batch_query_indices[i]  # (way*num_query)
                query_labels = batch_query_labels[i]  # (way*num_query)

                acc, test_loss, output_list = self.task_func_few_shot(
                    param,
                    base_dataset_names[i],
                    query_indices,
                    query_labels,
                    "val",
                    class_data[i],
                )
            else:
                acc, test_loss, output_list = self.task_func(
                    param, base_dataset_names[i]
                )
            print(
                f"input model {i}: base dataset {base_dataset_names[i]} accuracy:{acc}"
            )
            input_accs.append(acc)
        print("input model accuracy:{}".format(input_accs))

        # Get the best accuracy of the reconstructed models
        print("---------------------------------")
        print("Test the AE model")
        ae_rec_accs = []
        latent = self.pre_process(good_param)
        print("latent shape:{}".format(latent.shape))
        ae_params = self.post_process(latent)
        print("ae params shape:{}".format(ae_params.shape))
        ae_params = ae_params.cpu()
        for i, param in enumerate(ae_params):
            param = param.to(param_data.device)
            if self.eval_task == "few_shot_learning":
                # Get query set
                query_indices = batch_query_indices[i]  # (way*num_query)
                query_labels = batch_query_labels[i]  # (way*num_query)

                acc, test_loss, output_list = self.task_func_few_shot(
                    param,
                    base_dataset_names[i],
                    query_indices,
                    query_labels,
                    "val",
                    class_data[i],
                )
            else:
                acc, test_loss, output_list = self.task_func(
                    param, base_dataset_names[i]
                )
            ae_rec_accs.append(acc)

        best_ae = max(ae_rec_accs)
        average_ae_acc = sum(ae_rec_accs) / len(ae_rec_accs)

        # calculate best accuracies for individual datasets
        best_ae_per_dataset = {}
        for i, dataset in enumerate(base_dataset_names):
            if dataset not in best_ae_per_dataset:
                best_ae_per_dataset[dataset] = ae_rec_accs[i]
            else:
                best_ae_per_dataset[dataset] = max(
                    best_ae_per_dataset[dataset], ae_rec_accs[i]
                )

        for dataset, best_acc in best_ae_per_dataset.items():
            print(f"Best AE reconstruction accuracy for {dataset}: {best_acc}")
            self.log(f"best_ae_acc_{dataset}", best_acc)

        print(f"AE reconstruction models accuracy:{ae_rec_accs}")
        print(f"AE reconstruction models best accuracy:{best_ae}")
        print("---------------------------------")
        self.log("ae_acc", best_ae)
        self.log("average_ae_acc", average_ae_acc)
        self.log("mean_g_acc", 0)
        self.log("ae_valid_step_time", time.time() - valid_step_start_time)
        self.log(
            "dataset_encoder_val_loss", 10000
        )  # Set a high value so that the checkpoint of dataset encoder is not saved

    def validation_step(self, batch, batch_idx, **kwargs: Any):
        param_data = batch["weight"]  # parameters of pre-trained models
        base_dataset_names = batch[
            "base_dataset"
        ]  # names of the base datasets used to train the models
        solver = self.base_config.system.name
        class_data, batch_query_indices, batch_query_labels = None, None, None
        if self.eval_task == "few_shot_learning":
            class_data = batch["class_labels"]
            batch_query_indices = batch["query_indices"]  # (batch_size, way*num_query)
            batch_query_labels = batch["query_labels"]  # (batch_size, way*num_query)
        if self.current_epoch < self.ae_epochs:
            self.ae_validation_step(param_data, base_dataset_names, class_data, batch_query_indices, batch_query_labels, **kwargs)

        else:
            ## Validate the CFM (Refer to CFM class for details)
            if self.use_cached_dataset_embeddings:
                # (Old implementation in model retrieval setting) Assumes that the dataset embeddings are pre-calculated and already stored in the batch
                dataset_embeddings = batch["dataset"] # (batch_size, CAML_emb_dim)

                if self.caml_combine_method is not None:
                    dataset_embeddings = self.combine_caml_embeddings(
                        dataset_embeddings, self.caml_combine_method
                    )

            elif self.combine_only:
                dataset_embeddings = self.combine_image_features(features_batch=batch["dataset"], use_mean=self.use_mean)
            else:
                # Get dataset information
                features_batch = batch[
                    "features"
                ]  # (batch_size, num_images_per_dataset, emb_dim), features of the images in few-shot datasets instead of the images themselves
                support_labels_batch = batch[
                    "support_labels"
                ]  # (batch_size, way*shot) labels of the support sets
                dataset_embeddings = self.encode_dataset(features_batch, support_labels_batch)

            time_data = batch["time"]  # (batch_size, epochs)

            # Find indices where base_dataset_names is cifar10
            # indices = [i for i, name in enumerate(base_dataset_names) if name == "cifar10"]
            # base_dataset_names = [base_dataset_names[i] for i in indices]
            # param_data = param_data[indices]
            # time_data = time_data[indices]
            # dataset_embeddings = dataset_embeddings[indices]  # (batch_size, CAML_emb_dim)

            dts = time_data[:, 1:] - time_data[:, :-1]  # [B, T-1]
            dts_zero = dts.clone()
            dts_zero[:, 0] += time_data[:, 0]  # as if time_data start at 0

            potential = self.get_time_potential_with_cond(
                dataset_embeddings, self.conditioning_key
                )
            # potential = self.get_time_potential()
            beta = self.get_beta()
            interaction = self.get_interaction()

            init_pp = self.pre_process(param_data[:, 0, :]).detach()
            # init_pp = init_pp.unsqueeze(1) if not self.use_ae else init_pp

            with torch.enable_grad():  # Enable grad only for this block
                predictions = get_SDE_predictions(
                    solver,
                    dts,
                    dts.shape[1],
                    0,
                    potential,
                    beta,
                    interaction,
                    self.base_config.seed,
                    init_pp,
                )

            # Base model accuracy evaluation
            params = self.post_process(predictions[:, -1]).detach().cpu()

            accs = []
            task_func_times = []
            for i in range(params.shape[0]):
                param = params[i].to(param_data.device)
                task_func_start_time = time.time()
                if self.eval_task == "few_shot_learning":
                    # Get query set
                    query_indices = batch_query_indices[i]  # (way*num_query)
                    query_labels = batch_query_labels[i]  # (way*num_query)

                    acc, test_loss, output_list = self.task_func_few_shot(
                        param, base_dataset_names[i], query_indices, query_labels, "val", class_data[i]
                    )
                else:
                    acc, test_loss, output_list = self.task_func(param, base_dataset_names[i])
                task_func_times.append(time.time() - task_func_start_time)
                accs.append(acc)
            self.log("task_func_time", sum(task_func_times) / len(task_func_times))

            # calculate accuracy statistics for individual datasets
            tmp_dict = defaultdict(list)
            for i, dataset in enumerate(base_dataset_names):
                tmp_dict[dataset].append(accs[i])
            mean_g_acc_per_dataset = { dataset: np.mean(accs) for dataset, accs in tmp_dict.items() }
            std_g_acc_per_dataset = { dataset: np.std(accs) for dataset, accs in tmp_dict.items() }
            best_g_acc_per_dataset = { dataset: np.max(accs) for dataset, accs in tmp_dict.items() }

            for dataset, best_acc in best_g_acc_per_dataset.items():
                print(f"Best generated model accuracy for {dataset}: {best_acc}")
                print(f"Mean generated model accuracy for {dataset}: {mean_g_acc_per_dataset[dataset]}")
                print(f"Std generated model accuracy for {dataset}: {std_g_acc_per_dataset[dataset]}")
                self.log(f"best_g_acc_{dataset}", best_acc)
                self.log(f"mean_g_acc_{dataset}", mean_g_acc_per_dataset[dataset])
                self.log(f"std_g_acc_{dataset}", std_g_acc_per_dataset[dataset])

            best_acc = np.max(accs)
            print("generated models accuracy:", accs)
            print("generated models mean accuracy:", np.mean(accs))
            print("generated models best accuracy:", best_acc)
            self.log("best_g_acc", best_acc) 
            self.log("mean_g_acc", np.mean(accs).item())
            self.log("med_g_acc", np.median(accs).item())
            return {
                "best_g_acc": best_acc,
                "mean_g_acc": np.mean(accs).item(),
                "med_g_acc": np.median(accs).item(),
            }

    def test_fine_tune(self, batch, ft_epochs=25, topk=3):
        param_data = batch["weight"]  # parameters of pre-trained models
        base_dataset_names = batch[
            "base_dataset"
        ]  # names of the base datasets used to train the models
        solver = self.base_config.system.name

        ## Validate the CFM (Refer to CFM class for details)
        if self.use_cached_dataset_embeddings:
            # (Old implementation in model retrieval setting) Assumes that the dataset embeddings are pre-calculated and already stored in the batch
            dataset_embeddings = batch["dataset"] # (batch_size, CAML_emb_dim)

            if self.caml_combine_method is not None:
                dataset_embeddings = self.combine_caml_embeddings(
                    dataset_embeddings, self.caml_combine_method
                )

        elif self.combine_only:
            dataset_embeddings = self.combine_image_features(features_batch=batch["dataset"], use_mean=self.use_mean)
        else:
            # Get dataset information
            features_batch = batch[
                "features"
            ]  # (batch_size, num_images_per_dataset, emb_dim), features of the images in few-shot datasets instead of the images themselves
            support_labels_batch = batch[
                "support_labels"
            ]  # (batch_size, way*shot) labels of the support sets
            dataset_embeddings = self.encode_dataset(features_batch, support_labels_batch)

        times = batch["time"]  # (batch_size, epochs)
        dts = times[:, 1:] - times[:, :-1]  # [B, T-1]
        dts_zero = dts.clone()
        dts_zero[:, 0] += times[:, 0]  # as if times start at 0

        potential = self.get_time_potential_with_cond(
            dataset_embeddings, self.conditioning_key
            )

        beta = self.get_beta()
        interaction = self.get_interaction()

        init_pp = self.pre_process(param_data[:, 0, :]).detach()
        # init_pp = init_pp.unsqueeze(1) if not self.use_ae else init_pp

        with torch.enable_grad():  # Enable grad only for this block
            predictions = get_SDE_predictions(
                solver,
                dts,
                dts.shape[1],
                0,
                potential,
                beta,
                interaction,
                self.base_config.seed,
                init_pp,
            )
        params = self.post_process(predictions[:, -1]).detach().cpu()
        accs = []

        task_func_times = []
        device = param_data.device
        for i in tqdm(
            range(params.shape[0]), desc="Testing generated models on data"
        ):
            param = params[i].to(device)
            # Evaluate accuracy of generated models on data of the base dataset
            acc, test_loss, output_list = self.task_func(
                param, base_dataset_names[i], use_train_data=True
            )
            accs.append(acc)

        acc_map = defaultdict(
            list
        )  # dataset_name → [(acc1, model_index1), (acc2, model_index2), ...]
        for i, dataset in enumerate(base_dataset_names):
            acc_map[dataset].append((accs[i], i))

        dataset_to_results = {}

        with torch.enable_grad():
            # Choose the topk models for each dataset and fine tune them
            for dataset, acc_model_indices in acc_map.items():
                acc_model_indices.sort(key=lambda x: x[0], reverse=True)

                # Initialize 2-d numpy array to store fine-tuning results (num_models, num_ft_epochs)
                ft_train_losses = np.zeros((topk, ft_epochs + 1))  # +1 for initial model
                ft_train_accs = np.zeros((topk, ft_epochs + 1))
                ft_val_losses = np.zeros((topk, ft_epochs + 1))
                ft_val_accs = np.zeros((topk, ft_epochs + 1))

                for i, (acc, model_index) in enumerate(acc_model_indices[:topk]):
                    print(
                        f"Fine-tuning model {model_index} for dataset {dataset} with initial accuracy {acc:.4f}")
                    param = params[model_index].to(device)
                    (
                        ft_train_losses_indiv,
                        ft_train_accs_indiv,
                        ft_val_losses_indiv,
                        ft_val_accs_indiv,
                    ) = self.fine_tune_and_test(param, dataset, ft_epochs)
                    ft_train_losses[i] = ft_train_losses_indiv
                    ft_train_accs[i] = ft_train_accs_indiv
                    ft_val_losses[i] = ft_val_losses_indiv
                    ft_val_accs[i] = ft_val_accs_indiv

                # Calculate average and std over different models
                dataset_to_results[dataset] = {
                    "train_accs_before_ft": [x[0] for x in acc_model_indices[:topk]],
                    "ft_train_losses_mean": np.mean(ft_train_losses, axis=0).tolist(),
                    "ft_train_accs_mean": np.mean(ft_train_accs, axis=0).tolist(),
                    "ft_val_losses_mean": np.mean(ft_val_losses, axis=0).tolist(),
                    "ft_val_accs_mean": np.mean(ft_val_accs, axis=0).tolist(),
                    "ft_train_losses_std": np.std(ft_train_losses, axis=0).tolist(),
                    "ft_train_accs_std": np.std(ft_train_accs, axis=0).tolist(),
                    "ft_val_losses_std": np.std(ft_val_losses, axis=0).tolist(),
                    "ft_val_accs_std": np.std(ft_val_accs, axis=0).tolist(),
                }

        # unique dataset names
        unique_datasets = set(base_dataset_names)
        # Save results to a json file
        if not os.path.exists(self.result_dir):
            os.makedirs(self.result_dir)
        # Get an arbitrary element from the set for the filename
        dataset_name_for_file = next(iter(unique_datasets))
        save_path = os.path.join(self.result_dir, f"{dataset_name_for_file}-fine_tune_results.json")
        with open(save_path, "w") as f:
            json.dump(dataset_to_results, f)
        print(f"Test results saved to {save_path}")

    def test_step(self, batch, batch_idx, **kwargs):
        if self.eval_task == "model_retrieval":
            return self.validation_step(batch, batch_idx, **kwargs)
        elif self.eval_task == "fine_tune":
            return self.test_fine_tune(batch, ft_epochs=25, topk=3)

        

    def configure_optimizers(self):
        if self.use_ae:
            ae_params = self.ae_model.parameters()

        cfm_params = filter(
            lambda p: p.requires_grad,
            chain(
                self.dataset_encoder_model.parameters() if not self.combine_only else self.pma_decoder.parameters(),
                (
                    self.dataset_embedding_projection.parameters()
                    if self.dataset_embedding_projection
                    else []
                ),
                self.model_potential.parameters() if not self.freeze_cfm else [],
            ),
        )  # All trainable parameters of both the dataset encoder model and the generative model are trained in CFM training stage.

        self.potential_optimizer = hydra.utils.instantiate(
            self.train_cfg.optimizer, cfm_params
        )
        self.internal_optimizer = hydra.utils.instantiate(
            self.train_cfg.optimizer, self.model_internal.parameters()
        )
        self.interaction_optimizer = hydra.utils.instantiate(
            self.train_cfg.optimizer, self.model_interaction.parameters()
        )
        optimizers = [self.potential_optimizer, self.internal_optimizer, self.interaction_optimizer]
        if self.use_ae:
            self.ae_optimizer = hydra.utils.instantiate(
                self.train_cfg.ae_optimizer, ae_params
            )
            optimizers.insert(0, self.ae_optimizer)
    

        lr_schedulers = []

        if "cfm_lr_scheduler" in self.train_cfg:
            if self.train_cfg.cfm_lr_scheduler.type == "cosine_schedule_with_warmup":
                self.cfm_scheduler_type = "cosine_schedule_with_warmup"
                dataset_size = len(self.task.param_data.train_dataset)
                scheduler_config = self.train_cfg.cfm_lr_scheduler.config
                num_warmup_steps = scheduler_config.get("num_warmup_epochs", 0) * (
                    dataset_size // self.task.cfg.param.cfg.batch_size
                )
                num_training_steps = scheduler_config.get("max_epochs", 3000) * (
                    dataset_size // self.task.cfg.param.cfg.batch_size
                )
                min_lr = scheduler_config.get("min_lr", 1e-7)
                self.lr_scheduler = get_cosine_schedule_with_warmup(
                    self.potential_optimizer,
                    num_warmup_steps=num_warmup_steps,
                    num_training_steps=num_training_steps,
                    num_cycles=scheduler_config.get("num_cycles", 0.5),
                    min_lr=min_lr,
                )

                lr_schedulers.append(
                    {"scheduler": self.lr_scheduler, "interval": "step"}
                )
            elif self.train_cfg.cfm_lr_scheduler.type == "multi_step":
                self.cfm_scheduler_type = "multi_step"
                scheduler_config = self.train_cfg.cfm_lr_scheduler.config
                milestones = scheduler_config.get("milestones", [1000, 2000])
                gamma = scheduler_config.get("gamma", 0.1)
                self.lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
                    self.potential_optimizer, milestones=milestones, gamma=gamma
                )
                lr_schedulers.append(
                    {"scheduler": self.lr_scheduler, "interval": "epoch"}
                )
            elif self.train_cfg.cfm_lr_scheduler.type == "reduce_lr_on_plateau":
                self.cfm_scheduler_type = "reduce_lr_on_plateau"
                scheduler_config = self.train_cfg.cfm_lr_scheduler.config
                factor = scheduler_config.get("factor", 0.5)
                patience = scheduler_config.get("patience", 5)
                min_lr = scheduler_config.get("min_lr", 1e-6)

                self.lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    self.potential_optimizer,
                    mode="max",
                    factor=factor,
                    patience=patience,
                    min_lr=min_lr,
                )
                lr_schedulers.append(
                    {
                        "scheduler": self.lr_scheduler,
                        "interval": "epoch",
                        "monitor": "mean_g_acc",
                    }
                )
        else:
            self.cfm_scheduler_type = None

        if lr_schedulers:
            return optimizers, lr_schedulers
        else:
            return optimizers  # in the order of ae_optimizer, cfm_optimizer

    def on_save_checkpoint(self, checkpoint):
        print("checkpoint saved")
    