import os
import sys
from itertools import chain
import numpy as np

import hydra.utils
import torch
from typing import Any
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
import time
from tqdm import tqdm

from core.utils.ddpm import *
from core.utils.utils import *
from core.utils.utils import get_cosine_schedule_with_warmup
from .mmfm_model_ret import MMFM
from core.module.modules.encoder_D2N import AutoencoderKL

sys.path.append("/root/work/flow-to-learn/core")

from core.module.modules.CAML_encoder import CAMLConfig, CAMLEmbedding
# from CAML.src.models.feature_extractors.pretrained_fe import get_fe_metadata
from core.module.modules.setencoder_modules import PMA, SAB

def _round_to_multiple_of(x, multiple):
    """Round x to the nearest multiple of multiple."""
    return int(round(x / multiple) * multiple)

class CustomDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data) - 1

    def __getitem__(self, idx):
        if idx >= len(self.data) - 1:
            return None, None

        sample1, sample2 = self.data[idx], self.data[idx + 1]
        if not isinstance(sample1, torch.Tensor):
            sample1 = torch.tensor(sample1, dtype=torch.float32)
        if not isinstance(sample2, torch.Tensor):
            sample2 = torch.tensor(sample2, dtype=torch.float32)
        return sample1, sample2


class AE_MMFM_MR(MMFM):
    def __init__(self, config, **kwargs):
        # Load pre-trained autoencoder from checkpoint
        self.use_ae = config.system.use_ae
        self.combine_only = getattr(config.system.train, "combine_only", False)
        if self.use_ae:
            ae_model = hydra.utils.instantiate(config.system.ae_model)
            input_dim = config.system.ae_model.in_dim
            input_noise = torch.randn((1, input_dim))
            latent_dim = ae_model.encode(input_noise).shape
            print("latent_dim of parameter autoencoder", latent_dim)

            self.flattened_latent_dim = int(
                torch.prod(torch.tensor(latent_dim))
            )  # Flattened length of the latent space
            # config.system.model.arch.model.in_dim = self.flattened_latent_dim  # Set the input dimension of the model to the flattened latent dimension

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

        if self.freeze_dataset_encoder:
            # Freeze the dataset encoder model
            for param in dataset_encoder_model.parameters():
                param.requires_grad = False

        if self.freeze_dataset_embedding_projection:
            # Freeze the dataset embedding projection layer
            for param in dataset_embedding_projection.parameters():
                param.requires_grad = False

        super(AE_MMFM_MR, self).__init__(config)

        self.save_hyperparameters()
        if self.use_ae:
            self.ae_model = ae_model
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

                out_dim = emb_dim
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
        self.cfm_training_start_epoch = self.train_cfg.cfm_training_start_epoch
        if not self.use_ae:
            assert self.cfm_training_start_epoch == 0, (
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

        if getattr(config.system, 'use_pretrained_model', False):
            pretrained_model_path = config.system.pretrained_model_path
            print(f"Loading pretrained model from {pretrained_model_path}")
            self.model.model.load_state_dict(torch.load(pretrained_model_path, map_location=self.device))
            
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

    def combine_image_features(self, features_batch: torch.Tensor) -> torch.Tensor:
        """
        Combine image features into a single dataset embedding
        Input: features_batch (torch.Tensor): shape (batch_size, way * shot, fe_dim)
        Output: dataset_embedding (torch.Tensor): shape (batch_size, fe_dim)
        """
        assert self.pma_decoder, "PMA decoder is not provided for combining image features"

        return self.pma_decoder(features_batch)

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

    def encode_weight_and_dataset(
        self,
        weights: torch.Tensor,
        features: torch.Tensor,
        support_labels: torch.Tensor | None = None,
        **kwargs,
    ):
        """
        Encode weights and datasets using the autoencoder and dataset encoder models, and then calculate the contrastive loss between the encoded weights and datasets
        """
        if not self.dataset_encoder_model:
            raise ValueError(
                "Dataset encoder model not provided when trying to encode dataset"
            )

        # Encode weights and datasets
        weight_embeddings = self.pre_process(weights)
        weight_embeddings = torch.flatten(
            weight_embeddings, start_dim=1
        )  # (batch_size, flattened_latent_dim)
        dataset_embeddings = self.dataset_encoder_model.forward(
            features, support_labels=support_labels, features_as_input=True
        )  # (batch_size, emb_dim)
        dataset_embeddings = self.dataset_embedding_projection(
            dataset_embeddings
        )  # (batch_size, flattened_latent_dim)

        # Calculate dataset and weight similarities
        dataset_similarities = (
            dataset_embeddings @ dataset_embeddings.T
        )  # (batch_size, batch_size), element (i, j) is the similarity between dataset i and dataset j
        weight_similarities = (
            weight_embeddings @ weight_embeddings.T
        )  # (batch_size, batch_size), element (i, j) is the similarity between weight i and weight j
        targets = F.softmax(
            (dataset_similarities + weight_similarities) / 2 / self.temperature, dim=1
        )  # (batch_size, batch_size)

        # Calculate logits
        logits = (weight_embeddings @ dataset_embeddings.T) / self.temperature

        # Calculate cross-entropy loss
        weight_loss = F.cross_entropy(logits, targets, reduction="none")
        dataset_loss = F.cross_entropy(logits.T, targets.T, reduction="none")
        loss = (weight_loss + dataset_loss) / 2

        return loss.mean()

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

    def finish_dataset_encoding(self, intermediate_dataset_embeddings: torch.Tensor):
        """
        Finish dataset encoding by performing the leftover processing
        This function is called to the dataset embedding retrieved from cached_dataset_embeddings

        Args:
            intermediate_dataset_embeddings (torch.Tensor): Intermediate dataset embeddings

        Returns:
            torch.Tensor: Final dataset embeddings (batch_size, flattened_latent_dim)
        """

        if (
            isinstance(self.dataset_encoder_model, CAMLEmbedding)
            and self.dataset_encoder_model.only_train_combining_layers
            and not self.freeze_dataset_encoder
        ):
            # Your dataset encoder model is CAML based, and you are training only the combining layers in CFM training stage.
            caml_embeddings = self.dataset_encoder_model.combine_embeddings(
                intermediate_dataset_embeddings
            )
            final_embeddings = self.dataset_embedding_projection(caml_embeddings)

        elif self.freeze_dataset_encoder:
            if self.freeze_dataset_embedding_projection:
                # Both your dataset encoder model and projection layer are frozen in CFM training stage.
                final_embeddings = intermediate_dataset_embeddings
            else:
                # Your dataset encoder model is frozen, and you are training the projection layer in CFM training stage.
                final_embeddings = self.dataset_embedding_projection(
                    intermediate_dataset_embeddings
                )
        else:
            raise ValueError(
                "Your dataset encoder model and projection layer are both trainable in CFM training stage. Thus, dataset embeddings are not cached. Please use self.encode_dataset() to encode the dataset."
            )

        return final_embeddings

    def on_train_epoch_start(self):
        if self.dataset_encoder_model:
            self.dataset_encoder_model.train()
        if (
            self.current_epoch >= self.cfm_training_start_epoch
            and not self.attempted_cache_dataset_embeddings
            and not self.combine_only
        ):
            # Pre-compute and cache dataset embeddings for faster training after training the dataset encoder
            self.pre_compute_dataset_embeddings()
            self.attempted_cache_dataset_embeddings = True

    def training_step(self, batch, batch_idx, **kwargs):
        data_load_start_time = time.time()
        param_data = batch["weight"]

        self.log("data_load_time", time.time() - data_load_start_time)

        train_step_start_time = time.time()
        if self.use_ae:
            ae_optimizer, cfm_optimizer = self.optimizers()
        else:
            cfm_optimizer = self.optimizers()

        if self.current_epoch < self.cfm_training_start_epoch:
            ## Train the autoencoder, flatten first two dims
            ae_batch = param_data.reshape(
                -1, param_data.shape[-1]
            )
            loss = self.ae_forward(ae_batch, **kwargs)
            ae_optimizer.zero_grad()
            self.manual_backward(loss)
            self._clip_gradients([self.ae_model])
            ae_optimizer.step()
            self.log("ae_train_step_time", time.time() - train_step_start_time)

        else:
            if self.cached_dataset_embeddings is None and self.freeze_dataset_encoder:
                self.pre_compute_dataset_embeddings()
            ## Train the CFM
            loss = self.forward(batch, **kwargs, batch_idx=batch_idx)

            # Add contrastive loss as regularization term
            if self.add_contrastive_loss:
                contrastive_loss = self.encode_weight_and_dataset(
                    param_data,
                    batch["features"],
                    support_labels=batch["support_labels"],
                )
                loss += contrastive_loss
            cfm_optimizer.zero_grad()
            self.manual_backward(loss)
            self._clip_gradients(
                [
                    self.model,
                    None if self.freeze_dataset_encoder or self.combine_only else self.dataset_encoder_model,
                    (
                        None
                        if self.freeze_dataset_embedding_projection or self.combine_only
                        else self.dataset_embedding_projection
                    ),
                ]
            )
            cfm_optimizer.step()
            self.log("generative_train_step_time", time.time() - train_step_start_time)

            if (
                hasattr(self, "cfm_lr_scheduler")
                and self.cfm_scheduler_type == "cosine_schedule_with_warmup"
            ):
                # ReduceLROnPlateau scheduler updates the learning rate based on validation loss per epoch, so it is not called here
                self.cfm_lr_scheduler.step()
            self.log('cfm_loss', loss.item(), prog_bar=True, logger=True)
            self.log('cfm_lr', cfm_optimizer.param_groups[0]['lr'], prog_bar=True, logger=True)
        return {"loss": loss}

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
        try:
            torch.save(
                self.model.model.state_dict(),
                os.path.abspath(
                    os.path.join(
                    self.base_config.output_dir,
                    self.base_config.system.name,
                    self.base_config.version,
                    "generative.pth",
                    )
                ),
            )
        except AttributeError:
            torch.save(
                self.model.state_dict(),
                os.path.abspath(
                    os.path.join(
                    self.base_config.output_dir,
                    self.base_config.system.name,
                    self.base_config.version,
                    "generative.pth",
                    )
                ),
            )

    def on_train_epoch_end(self):
        if self.current_epoch == self.cfm_training_start_epoch and self.use_ae and not self.use_pretrained_ae:
            print(f"Epoch {self.current_epoch} AE model saved.")

            torch.save(self.ae_model.state_dict(), os.path.abspath(os.path.join(self.base_config.output_dir, self.base_config.system.name, self.base_config.version, f'ae_model_epoch_{self.current_epoch}.pth')))
        if self.current_epoch % 100 == 0:
            print(f"Epoch {self.current_epoch} models saved.")
            self.on_train_end()  # Save the model every 100 epochs

   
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

    def validation_step(self, batch, batch_idx, **kwargs: Any):
        param_data = batch["weight"]  # parameters of pre-trained models
        base_dataset_names = batch[
            "base_dataset"
        ]  # names of the base datasets used to train the models
        if self.eval_task == "few_shot_learning":
            class_data = batch["class_labels"]
            batch_query_indices = batch["query_indices"]  # (batch_size, way*num_query)
            batch_query_labels = batch["query_labels"]  # (batch_size, way*num_query)
        if self.current_epoch < self.cfm_training_start_epoch:
            ## Validate the autoencoder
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

        else:
            ## Validate the CFM (Refer to CFM class for details)
            dict = super(AE_MMFM_MR, self).validation_step(batch, batch_idx, **kwargs)
            self.log("average_ae_acc", 0.)
            self.log("ae_loss", 10000.)
            self.log(
                "dataset_encoder_val_loss", 10000.
            )  # Set a high value so that the checkpoint of dataset encoder is not saved
            return dict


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
                self.model.parameters() if not self.freeze_cfm else [],
            ),
        )  # All trainable parameters of both the dataset encoder model and the generative model are trained in CFM training stage.

        self.cfm_optimizer = hydra.utils.instantiate(
            self.train_cfg.optimizer, cfm_params
        )
        optimizers = [self.cfm_optimizer]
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
                self.cfm_lr_scheduler = get_cosine_schedule_with_warmup(
                    self.cfm_optimizer,
                    num_warmup_steps=num_warmup_steps,
                    num_training_steps=num_training_steps,
                    num_cycles=scheduler_config.get("num_cycles", 0.5),
                    min_lr=min_lr,
                )

                lr_schedulers.append(
                    {"scheduler": self.cfm_lr_scheduler, "interval": "step"}
                )
            elif self.train_cfg.cfm_lr_scheduler.type == "reduce_lr_on_plateau":
                self.cfm_scheduler_type = "reduce_lr_on_plateau"
                scheduler_config = self.train_cfg.cfm_lr_scheduler.config
                factor = scheduler_config.get("factor", 0.5)
                patience = scheduler_config.get("patience", 5)
                min_lr = scheduler_config.get("min_lr", 1e-6)

                self.cfm_lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    self.cfm_optimizer,
                    mode="max",
                    factor=factor,
                    patience=patience,
                    min_lr=min_lr,
                )
                lr_schedulers.append(
                    {
                        "scheduler": self.cfm_lr_scheduler,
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
