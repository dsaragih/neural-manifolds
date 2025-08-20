from statistics import median
import torch
import torch.nn as nn
import time
import numpy as np
from typing import Literal
import os
import json
from tqdm import tqdm
from collections import defaultdict
from scipy.stats import wasserstein_distance
from scipy import interpolate

from .base import BaseSystem
from core.utils.ddpm import *
from core.utils.utils import *
from torchdyn.core import NeuralODE

from torchcfm.conditional_flow_matching import *
from torchcfm.models.models import *
from torchcfm.utils import *

from core.module.modules.setencoder_modules import PMA, SAB

def _round_to_multiple_of(x, multiple):
    """Round x to the nearest multiple of multiple."""
    return int(round(x / multiple) * multiple)


class torch_wrapper(torch.nn.Module):
    """Wraps model to torchdyn compatible format."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, t, x, *args, **kwargs):
        # print("SHAPES", t.shape, x.shape)
        return self.model(t.repeat(x.shape[0]), x)


class torch_wrapper_conditional(torch.nn.Module):
    """Wraps conditional generation model to torchdyn compatible format."""

    def __init__(self, model, cond_data, conditioning_key="concat"):
        super().__init__()
        self.model = model
        self.cond_data = cond_data
        self.conditioning_key = conditioning_key

    def forward(self, t, x, *args, **kwargs):
        assert (
            x.shape[0] == self.cond_data.shape[0]
        ), "Batch size of x and cond_data should be the same"
        # print("SHAPES", t.shape, x.shape)
        if self.conditioning_key == "concat":
            # Concatenate the conditioning information with the input data
            # Reshape the conditioning information to match the input data shape
            
            input_shape = x.shape
            cond = self.cond_data
            if cond.dim() != x.dim():
                cond = cond.view(*input_shape)
            combined_input = torch.cat([x, cond], dim=-1)  # concatenate along the channel dimension
        else:
            raise ValueError(f"Unknown conditioning method: {self.conditioning_key}")
        out = self.model(t.repeat(x.shape[0]), combined_input)
        if out.shape != x.shape:
            # The concatenation might have changed the shape of the output
            # So cut the output to match the input shape
            out = out[..., :x.shape[-1]]  # Keep only the original channels
        return out


def pad_t_like_x(t, x):
    """Function to reshape the time vector t by the number of dimensions of x.

    Parameters
    ----------
    x : Tensor, shape (bs, *dim)
        represents the source minibatch
    t : FloatTensor, shape (bs)

    Returns
    -------
    t : Tensor, shape (bs, number of x dimensions)

    Example
    -------
    x: Tensor (bs, C, W, H)
    t: Vector (bs)
    pad_t_like_x(t, x): Tensor (bs, 1, 1, 1)
    """
    if isinstance(t, (float, int)):
        return t
    return t.reshape(-1, *([1] * (x.dim() - 1)))


class MMFM(BaseSystem):
    def __init__(self, config, **kwargs):
        print(config)
        super(MMFM, self).__init__(config)
        self.save_hyperparameters()
        self.sigma = config.system.sigma
        self.interpolation = getattr(config.system, "interpolation", None)
        if self.interpolation == 'none':
            self.interpolation = None

        self.sample_from = config.system.sample_from
        self.num_timesteps = config.system.num_timesteps
        self.combine_only = getattr(config.system.train, "combine_only", False)
        self.exclude_clf_head_from_eval = config.system.get(
            "exclude_clf_head_from_eval", False
        )
        
        # Define how to feed conditioning information into the input data of the UNet model
        self.conditioning_key = config.system.get("conditioning_key", "concat")
        
        # Projection layer applied to the dataset embeddings (initialized in the AE_MMFM class)
        self.freeze_dataset_embedding_projection = config.system.get("freeze_dataset_embedding_projection", False)
        self.dataset_embedding_projection = None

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
        if self.use_cached_dataset_embeddings:
            # Method to combine CAML embeddings for different classes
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
                out_dim = config.task.param.cfg.max_len
                num_heads = config.task.param.cfg.caml.get("num_heads", 2)

                self.pma_decoder = nn.Sequential(
                    SAB(dim_in=_round_to_multiple_of(emb_dim, num_heads),
                        dim_out=_round_to_multiple_of(out_dim//4, num_heads), num_heads=num_heads),
                    SAB(dim_in=_round_to_multiple_of(out_dim//4, num_heads),
                        dim_out=_round_to_multiple_of(out_dim//2, num_heads), num_heads=num_heads),
                    PMA(dim=_round_to_multiple_of(out_dim//2, num_heads), num_heads=num_heads, num_seeds=1),
                    nn.Linear(_round_to_multiple_of(out_dim//2, num_heads), out_dim),
                )
                # self.pma_decoder = nn.Sequential(
                #     SAB(dim_in=emb_dim, dim_out=emb_dim, num_heads=num_heads),
                #     SAB(dim_in=emb_dim, dim_out=emb_dim, num_heads=num_heads),
                #     PMA(dim=emb_dim, num_heads=num_heads, num_seeds=1),
                # )
                
        # Cached dataset embeddings (will be pre-computed and cached for faster training after training the dataset encoder)
        self.cached_dataset_embeddings = None

    def compute_mu_t(self, x0, x1, t):
        """
        Compute the mean of the probability path N(t * x1 + (1 - t) * x0, sigma), see (Eq.14) [1].

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            represents the source minibatch
        x1 : Tensor, shape (bs, *dim)
            represents the target minibatch
        t : FloatTensor, shape (bs)

        Returns
        -------
        mean mu_t: t * x1 + (1 - t) * x0

        References
        ----------
        [1] Improving and Generalizing Flow-Based Generative Models with minibatch optimal transport, Preprint, Tong et al.
        """
        t = pad_t_like_x(t, x0)
        return t * x1 + (1 - t) * x0

    def compute_sigma_t(self, t):
        """
        Compute the standard deviation of the probability path N(t * x1 + (1 - t) * x0, sigma), see (Eq.14) [1].

        Parameters
        ----------
        t : FloatTensor, shape (bs)

        Returns
        -------
        standard deviation sigma

        References
        ----------
        [1] Improving and Generalizing Flow-Based Generative Models with minibatch optimal transport, Preprint, Tong et al.
        """
        del t
        return self.sigma

    def sample_xt(self, x0, x1, t, epsilon):
        """
        Draw a sample from the probability path N(t * x1 + (1 - t) * x0, sigma), see (Eq.14) [1].

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            represents the source minibatch
        x1 : Tensor, shape (bs, *dim)
            represents the target minibatch
        t : FloatTensor, shape (bs)
        epsilon : Tensor, shape (bs, *dim)
            noise sample from N(0, 1)

        Returns
        -------
        xt : Tensor, shape (bs, *dim)

        References
        ----------
        [1] Improving and Generalizing Flow-Based Generative Models with minibatch optimal transport, Preprint, Tong et al.
        """
        mu_t = self.compute_mu_t(x0, x1, t)
        sigma_t = self.compute_sigma_t(t)
        sigma_t = pad_t_like_x(sigma_t, x0)
        return mu_t + sigma_t * epsilon

    def compute_conditional_flow(self, x0, x1, t, xt):
        """
        Compute the conditional vector field ut(x1|x0) = x1 - x0, see Eq.(15) [1].

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            represents the source minibatch
        x1 : Tensor, shape (bs, *dim)
            represents the target minibatch
        t : FloatTensor, shape (bs)
        xt : Tensor, shape (bs, *dim)
            represents the samples drawn from probability path pt

        Returns
        -------
        ut : conditional vector field ut(x1|x0) = x1 - x0

        References
        ----------
        [1] Improving and Generalizing Flow-Based Generative Models with minibatch optimal transport, Preprint, Tong et al.
        """
        del t, xt
        return x1 - x0

    def sample_noise_like(self, x):
        return torch.randn_like(x)

    def sample_location_and_conditional_flow(self, x0, x1, t=None, return_noise=False):
        """
        Compute the sample xt (drawn from N(t * x1 + (1 - t) * x0, sigma))
        and the conditional vector field ut(x1|x0) = x1 - x0, see Eq.(15) [1].

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            represents the source minibatch
        x1 : Tensor, shape (bs, *dim)
            represents the target minibatch
        (optionally) t : Tensor, shape (bs)
            represents the time levels
            if None, drawn from uniform [0,1]
        return_noise : bool
            return the noise sample epsilon


        Returns
        -------
        t : FloatTensor, shape (bs)
        xt : Tensor, shape (bs, *dim)
            represents the samples drawn from probability path pt
        ut : conditional vector field ut(x1|x0) = x1 - x0
        (optionally) eps: Tensor, shape (bs, *dim) such that xt = mu_t + sigma_t * epsilon

        References
        ----------
        [1] Improving and Generalizing Flow-Based Generative Models with minibatch optimal transport, Preprint, Tong et al.
        """
        if t is None:
            t = torch.rand(x0.shape[0]).type_as(x0)
        assert len(t) == x0.shape[0], "t has to have batch size dimension"

        eps = self.sample_noise_like(x0)
        xt = self.sample_xt(x0, x1, t, eps)
        ut = self.compute_conditional_flow(x0, x1, t, xt)
        if return_noise:
            return t, xt, ut, eps
        else:
            return t, xt, ut
        
    def mmfm_compute_mu_t(self, xs, t):
        """Compute the mean mu_t(x) of the probability density path N(mu_t(x), sigma_t(x)).

        Args:
            xs (torch.Tensor): The data points.
            t (torch.Tensor): The timepoints.
        """
        # t = pad_a_like_b(t, xs)
        return self.P(t, 0)

    def mmfm_compute_sigma_t(self, t, derative=0):
        """Compute the variance sigma_t(x) of the probability density path N(mu_t(x), sigma_t(x)).

        Args:
            t (torch.Tensor): The timepoints.
            derative (int): The derivative order to compute.
        """
        if derative == 0:
            # Description name: "adaptiveX-{M}-{d}"
            if isinstance(self.sigma, float | int):
                return self.sigma
            else:
                if "adaptive1" in self.sigma:
                    # Adaptive1: M * sqrt(t * (1 - t))
                    # Always reaches variance 1 between two timepoints
                    M = float(self.sigma.split("-")[1])
                    d = float(self.sigma.split("-")[2])
                    t_np = t.cpu().detach().numpy()
                    lower_mask = np.where(
                        np.isnan(self.timepoints),
                        False,
                        self.timepoints <= t_np[:, None],
                    )
                    lower_idx = np.nanmax(
                        np.where(lower_mask, self.timepoints, np.nan), axis=1
                    )
                    upper_idx = np.nanmin(
                        np.where(1 - lower_mask, self.timepoints, np.nan), axis=1
                    )
                    # Normalize each timepoint to be between 0 and 1
                    t_np = (t_np - lower_idx) / (upper_idx - lower_idx)
                    std = M * np.sqrt(t_np * (1 - t_np))
                    if d > 0:
                        std = np.clip(std, d, None)
                    return torch.tensor(std).to(t.device)
                elif "adaptive2" in self.sigma:
                    # Adaptive2:
                    # phi = lambda x, t0, t1: M * np.sqrt((x - t0) ** 2 * (x - t1) ** 2 / ((t1 - t0) ** 2))
                    M = float(self.sigma.split("-")[1])
                    d = float(self.sigma.split("-")[2])
                    t_np = t.cpu().detach().numpy()
                    lower_mask = np.where(
                        np.isnan(self.timepoints),
                        False,
                        self.timepoints <= t_np[:, None],
                    )
                    lower_idx = np.nanmax(
                        np.where(lower_mask, self.timepoints, np.nan), axis=1
                    )
                    upper_idx = np.nanmin(
                        np.where(1 - lower_mask, self.timepoints, np.nan), axis=1
                    )
                    # Normalize each timepoint
                    std = M * np.sqrt(
                        (t_np - lower_idx) ** 2
                        * (t_np - upper_idx) ** 2
                        / ((upper_idx - lower_idx) ** 2)
                    )
                    if d > 0:
                        std = np.clip(std, d, None)
                    return torch.tensor(std).to(t.device)
                elif "adaptive3" in self.sigma:
                    # Adaptive3:
                    # M = 1
                    # phi = lambda x, t0, t1: M * (1 - ((2 * (x - t0) / (t1 - t0) - 1) ** 2)) * ((t1 - t0) ** 2)
                    M = float(self.sigma.split("-")[1])
                    d = float(self.sigma.split("-")[2])
                    t_np = t.cpu().detach().numpy()
                    lower_mask = np.where(
                        np.isnan(self.timepoints),
                        False,
                        self.timepoints <= t_np[:, None],
                    )
                    lower_idx = np.nanmax(
                        np.where(lower_mask, self.timepoints, np.nan), axis=1
                    )
                    upper_idx = np.nanmin(
                        np.where(1 - lower_mask, self.timepoints, np.nan), axis=1
                    )
                    # Normalize each timepoint
                    std = M * np.sqrt(
                        (
                            1
                            - (
                                (2 * (t_np - lower_idx) / (upper_idx - lower_idx) - 1)
                                ** 2
                            )
                        )
                        * ((upper_idx - lower_idx) ** 2)
                    )
                    if d > 0:
                        std = np.clip(std, d, None)
                    return torch.tensor(std).to(t.device)
                elif "adaptive4" in self.sigma:
                    # M = 16
                    M = float(self.sigma.split("-")[1])
                    d = float(self.sigma.split("-")[2])
                    t_np = t.cpu().detach().numpy()
                    lower_mask = np.where(
                        np.isnan(self.timepoints),
                        False,
                        self.timepoints <= t_np[:, None],
                    )
                    lower_idx = np.nanmax(
                        np.where(lower_mask, self.timepoints, np.nan), axis=1
                    )
                    upper_idx = np.nanmin(
                        np.where(1 - lower_mask, self.timepoints, np.nan), axis=1
                    )
                    std = (
                        M
                        * (t_np - lower_idx) ** 2
                        * (upper_idx - t_np) ** 2
                        / (upper_idx - lower_idx) ** 2
                    )
                    if d > 0:
                        std = np.clip(std, d, None)
                    return torch.tensor(std).to(t.device)
        elif derative == 1:
            if isinstance(self.sigma, float | int):
                return torch.tensor(0.0).to(t.device)
            else:
                if "adaptive1" in self.sigma:
                    M = float(self.sigma.split("-")[1])
                    t_np = t.cpu().detach().numpy()
                    lower_mask = np.where(
                        np.isnan(self.timepoints),
                        False,
                        self.timepoints <= t_np[:, None],
                    )
                    lower_idx = np.nanmax(
                        np.where(lower_mask, self.timepoints, np.nan), axis=1
                    )
                    upper_idx = np.nanmin(
                        np.where(1 - lower_mask, self.timepoints, np.nan), axis=1
                    )
                    t_np = (t_np - lower_idx) / (upper_idx - lower_idx)
                    sigma_prime = M * (1 - 2 * t_np) / (2 * np.sqrt(t_np * (1 - t_np)))
                    return torch.tensor(sigma_prime).to(t.device)
                elif "adaptive2" in self.sigma:
                    M = float(self.sigma.split("-")[1])
                    t_np = t.cpu().detach().numpy()
                    lower_mask = np.where(
                        np.isnan(self.timepoints),
                        False,
                        self.timepoints <= t_np[:, None],
                    )
                    lower_idx = np.nanmax(
                        np.where(lower_mask, self.timepoints, np.nan), axis=1
                    )
                    upper_idx = np.nanmin(
                        np.where(1 - lower_mask, self.timepoints, np.nan), axis=1
                    )
                    sigma_prime = (
                        M
                        * (
                            (2 * (t_np - lower_idx) ** 2 * (t_np - upper_idx))
                            / (upper_idx - lower_idx) ** 2
                            + (2 * (t_np - lower_idx) * (t_np - upper_idx) ** 2)
                            / (upper_idx - lower_idx) ** 2
                        )
                        / (
                            2
                            * np.sqrt(
                                ((t_np - lower_idx) ** 2 * (t_np - upper_idx) ** 2)
                                / (upper_idx - lower_idx) ** 2
                            )
                        )
                    )
                    # At position where t == lower_idx/upper_idx, set sigma_prime to +-M
                    sigma_prime[np.isclose(t_np, lower_idx)] = M
                    sigma_prime[np.isclose(t_np, upper_idx)] = -M
                    return torch.tensor(sigma_prime).to(t.device)
                elif "adaptive3" in self.sigma:
                    M = float(self.sigma.split("-")[1])
                    t_np = t.cpu().detach().numpy()
                    lower_mask = np.where(
                        np.isnan(self.timepoints),
                        False,
                        self.timepoints <= t_np[:, None],
                    )
                    lower_idx = np.nanmax(
                        np.where(lower_mask, self.timepoints, np.nan), axis=1
                    )
                    upper_idx = np.nanmin(
                        np.where(1 - lower_mask, self.timepoints, np.nan), axis=1
                    )
                    sigma_prime = (
                        M
                        * 4
                        * (lower_idx + upper_idx - 2 * t_np)
                        / ((lower_idx - t_np) * (t_np - upper_idx))
                    )
                    # At position where t == lower_idx/upper_idx, set sigma_prime to +-M
                    sigma_prime[np.isclose(t_np, lower_idx)] = M
                    sigma_prime[np.isclose(t_np, upper_idx)] = -M
                    return torch.tensor(sigma_prime).to(t.device)
                elif "adaptive4" in self.sigma:
                    M = float(self.sigma.split("-")[1])
                    t_np = t.cpu().detach().numpy()
                    lower_mask = np.where(
                        np.isnan(self.timepoints),
                        False,
                        self.timepoints <= t_np[:, None],
                    )
                    lower_idx = np.nanmax(
                        np.where(lower_mask, self.timepoints, np.nan), axis=1
                    )
                    upper_idx = np.nanmin(
                        np.where(1 - lower_mask, self.timepoints, np.nan), axis=1
                    )
                    sigma_prime = (
                        M
                        * (
                            2
                            * (t_np - lower_idx)
                            * (upper_idx - t_np)
                            * (lower_idx + upper_idx - 2 * t_np)
                        )
                        / (lower_idx - upper_idx) ** 2
                    )
                    return torch.tensor(sigma_prime).to(t.device)
        else:
            raise ValueError("Only derivatives 0 and 1 are supported")

    def mmfm_sample_xt(self, xs, t, epsilon):
        """Sample from the conditional distribution N(mu_t(x), sigma_t(x)).

        Args:
            xs (torch.Tensor): The data points.
            t (torch.Tensor): The timepoints.
            epsilon (torch.Tensor): The noise to add to the sample.

        Returns:
            torch.Tensor: The sampled location x_t.
        """
        mu_t = self.mmfm_compute_mu_t(xs, t)
        sigma_t = self.mmfm_compute_sigma_t(t, 0)
        sigma_t = pad_t_like_x(sigma_t, xs)
        # print("SHAPES IN SAMPLE")
        # print(mu_t.shape, sigma_t, epsilon.shape, xs.shape)
        return mu_t + sigma_t * epsilon

    def mmfm_compute_conditional_flow(self, xs, t, xt):
        """Compute the conditional flow u_t(x | z).

        Args:
            xs (torch.Tensor): The data points.
            t (torch.Tensor): The timepoints.
            xt (torch.Tensor): The sampled location x_t.

        Returns:
            torch.Tensor: The conditional flow u_t(x | z).
        """
        if isinstance(self.sigma, float | int):
            # The derivatives of a constant variance is zero, hence we only return the derivative of the
            # mean function
            # t = pad_a_like_b(t, xs)
            return self.P(t, 1)
        else:
            # We need to evaluate the full formula
            # sigma' / sigma * (x - mu) + mu'
            return (self.compute_sigma_t(t, 1) / self.compute_sigma_t(t, 0)).reshape(
                -1, 1, 1
            ) * (xt - self.P(t, 0)) + self.P(t, 1)


    def sample_location_and_conditional_mmfm(self, xs, timepoints, t=None):
        """Sample a location x_t from probability density path p_t(x) and conditional flow u_t(x | z) at time t.

        Args:
            xs (torch.Tensor): The data points.
            timepoints (torch.Tensor): The timepoints.
            t (torch.Tensor): The timepoints to sample at. If None, samples are drawn from a uniform distribution.
        """
        if self.interpolation == "basic":
            if xs.shape[1] != 2:
                raise ValueError("Basic interpolation requires exactly 2 data points")

        if t is None:
            t = torch.rand(xs.shape[0]).type_as(xs)
            # TODO: Make sure the values in t are not too close to the self.timepoints
            # because derivatives will be unstable
        assert len(t) == xs.shape[0], "t has to have batch size dimension"

        # Convert timepoints to numpy array (check if it's on cuda first)
        if isinstance(timepoints, torch.Tensor):
            timepoints = timepoints.cpu().detach().numpy()
        self.timepoints = timepoints
        eps = torch.randn_like(xs)[:, 0]

        if self.interpolation == "linear":
            self.P = LinearInterpolation(xs, self.timepoints)
        xt = self.mmfm_sample_xt(xs, t, eps)
        ut = self.mmfm_compute_conditional_flow(xs, t, xt)

        return t, xt, ut, xs, self.P

    def compute_lambda(self, t):
        """Compute the lambda function, see Eq.(23) [3].

        Parameters
        ----------
        t : FloatTensor, shape (bs)

        Returns
        -------
        lambda : score weighting function

        References
        ----------
        [4] Simulation-free Schrodinger bridges via score and flow matching, Preprint, Tong et al.
        """
        sigma_t = self.compute_sigma_t(t)
        return 2 * sigma_t / (self.sigma**2 + 1e-8)

    def sample_from_gassian(self, batch):
        return torch.randn_like(batch)

    def sample_from_kaiming_normal(self, batch):
        return torch.nn.init.kaiming_normal_(torch.empty_like(batch))

    def combine_caml_embeddings(
        self, embeddings: torch.Tensor, method: Literal["pma", "linear_proj"] = "pma"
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
        if method == "pma":
            dataset_embedding = self.pma_decoder(embeddings)
            dataset_embedding = dataset_embedding.squeeze(1) # (num_episodes, 1, emb_dim) => (num_episodes, emb_dim)

        return dataset_embedding
    
    def encode_dataset(self, features_batch: torch.Tensor, support_labels_batch: torch.Tensor) -> torch.Tensor:
        """
        Dataset encoder
        Should be implemented in the AE_MMFM class
        """
        pass

    def combine_image_features(self, features_batch: torch.Tensor) -> torch.Tensor:
        """
        Combine image features into a single dataset embedding
        Input: features_batch (torch.Tensor): shape (batch_size, way * shot, fe_dim)
        Output: dataset_embedding (torch.Tensor): shape (batch_size, fe_dim)
        """
        pass
    
    def finish_dataset_encoding(self, dataset_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Finish up the dataset encoding process (if there is any left)
        Should be implemented in the AE_MMFM class
        """
        pass
    
    def combine_conditioning_info(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Combine the conditioning information with the input data
        """
        
        if self.conditioning_key == "concat":
            ## Concatenate the conditioning information with the input data
            # (Note) This assumes that the length of the conditioning information is the same as the flatten length of the input data
            # Reshape the conditioning information to match the input data shape
            input_shape = x.shape
            if cond.dim() != x.dim():
                cond = cond.view(*input_shape)
                # cond = cond.squeeze(1)  # Remove the second dimension if it exists
            combined_input = torch.cat([x, cond], dim=-1)  # concatenate along the channel dimension
        else:
            raise ValueError(f"Unknown conditioning method: {self.conditioning_key}")
        return combined_input
    
   
    def forward(self, batch, **kwargs):
        # {
        #     "weight": weight, # [batch_size, n_savepoints, num_params]
        #     "time": time, # [batch_size, n_savepoints]
        #     "dataset": dataset_embedding, # [batch_size, way * shot, fe_dim]
        #     "base_dataset": base_dataset_name, # len = batch_size
        # }
        # Modification to adapt to the model retrieval setting
        param_data = batch["weight"]

        if self.use_cached_dataset_embeddings:
            # (Old implementation in model retrieval setting) Assumes that the dataset embeddings are pre-calculated and already stored in the batch
            dataset_embeddings = batch["dataset"] # (batch_size, CAML_emb_dim)

            if self.caml_combine_method is not None:
                dataset_embeddings = self.combine_caml_embeddings(
                    dataset_embeddings, self.caml_combine_method
                )
        elif self.cached_dataset_embeddings is not None:
            # Dataset embeddings are cached when the dataset encoder training is finished
            # Retrieve the cached dataset embeddings
            indices = batch["index"]
            intermediate_dataset_embeddings = self.cached_dataset_embeddings[indices.cpu()].to(param_data.device)
            
            # Finish up the dataset encoding process (if there is any left)
            dataset_embeddings = self.finish_dataset_encoding(intermediate_dataset_embeddings)

        elif self.combine_only:
            dataset_embeddings = self.combine_image_features(features_batch=batch["dataset"])
        else:
            # Get dataset information
            features_batch = batch[
                "features"
            ]  # (batch_size, num_images_per_dataset, emb_dim), features of the images in few-shot datasets instead of the images themselves
            support_labels_batch = batch[
                "support_labels"
            ]  # (batch_size, way*shot) labels of the support sets
            dataset_embeddings = self.encode_dataset(features_batch, support_labels_batch)


        if self.interpolation is None:
            x1 = param_data[:, -1, :]
            x1 = self.pre_process(x1).detach()
        elif self.interpolation and self.use_ae:
            x1 = param_data.reshape(-1, param_data.shape[-1])
            x1 = self.pre_process(x1).detach()
        else:
            x1 = self.pre_process(param_data).detach()  # Use the last weight vector as x1

        
        x0 = param_data[:, 0, :]  # Use the first weight vector as x0
        x0 = self.pre_process(x0).detach()

        if self.interpolation is None:
            t = torch.rand(x0.shape[0]).type_as(x0)
            xt = self.sample_xt(x0, x1, t, self.sample_noise_like(x0))
            ut = self.compute_conditional_flow(x0, x1, t, xt)
        else:
            if self.use_ae:
                latent_shape = x1.shape[1:]
                x1 = x1.reshape(*param_data.shape[:2], -1)

            t, xt, ut, _, _ = self.sample_location_and_conditional_mmfm(
                x1, batch["time"]
            )
            if self.use_ae:
                xt = xt.reshape(-1, *latent_shape)
                ut = ut.reshape(-1, *latent_shape)
        xt = xt.unsqueeze(1) if not self.use_ae else xt
        ###### TESTING ######
        # dataset_embeddings_rand = torch.randn_like(dataset_embeddings)
        combined_input = self.combine_conditioning_info(xt, dataset_embeddings)
        vt = self.model(t, combined_input)
        if vt.shape != ut.shape:
            # Concatenation might have changed the shape
            # Cut off extra elements
            min_shape = min(vt.shape[-1], ut.shape[-1])
            vt = vt[..., :min_shape]
            vt = vt.view(*ut.shape)  
            assert vt.shape == ut.shape, "vt and ut should have the same shape after cutting off extra elements"
        loss = torch.mean((vt - ut) ** 2)

        # self.log("train_loss", loss)

        return loss

    def pre_process(self, batch):
        if hasattr(self, "data_transform") and self.data_transform is not None:
            batch = self.data_transform.pre_process(batch)
        return batch

    def post_process(self, outputs):
        if hasattr(self, "data_transform") and self.data_transform is not None:
            outputs = self.data_transform.post_process(outputs)
        return outputs


    def validation_step(self, batch, batch_idx, **kwargs):
        # Modification to adapt to the model retrieval setting
        param_data = batch["weight"]  # parameters of pre-trained models

        if self.use_cached_dataset_embeddings:
            dataset_embeddings = batch["dataset"] # (batch_size, CAML_emb_dim)

            if self.caml_combine_method is not None:
                dataset_embeddings = self.combine_caml_embeddings(
                    dataset_embeddings, self.caml_combine_method
                )
        elif self.combine_only:
            dataset_embeddings = self.combine_image_features(features_batch=batch["dataset"])
        else:
            # Get dataset information
            features_batch = batch[
                "features"
            ]  # (batch_size, num_images_per_dataset, emb_dim), features of the images in few-shot datasets instead of the images themselves
            support_labels_batch = batch[
                "support_labels"
            ]  # (batch_size, way*shot) labels of the support sets
            dataset_embeddings = self.encode_dataset(features_batch, support_labels_batch)

        base_dataset_names = batch[
            "base_dataset"
        ]  # base dataset the model is to perform classification on

        if self.eval_task == "few_shot_learning":
            class_data = batch["class_labels"] # classes used in the episode (labels correspond to the classes in the base dataset)
            batch_query_indices = batch["query_indices"]  # (batch_size, way*num_query)
            batch_query_labels = batch["query_labels"]  # (batch_size, way*num_query)

        batch_size = param_data.shape[0]

        node = NeuralODE(
            torch_wrapper_conditional(self.model, dataset_embeddings),
            solver="dopri5",
            sensitivity="adjoint",
            atol=1e-4,
            rtol=1e-4,
        )

        device = param_data.device
        generated_param = self.pre_process(param_data[:, 0, :]).detach()  # Use the first weight vector as x0
        generated_param = generated_param.unsqueeze(1) if not self.use_ae else generated_param

        traj_start_time = time.time()
        with torch.no_grad():
            traj = node.trajectory(
            generated_param.to(device),
            t_span=torch.linspace(0, 1, self.num_timesteps).to(device),
            )
        self.log("generative_valid_step_time", time.time() - traj_start_time)

        outputs = traj[-1]

        # W1 cumulative error
        # data_t = param_data.shape[1]  # Number of time steps in the data
        # assert self.num_timesteps >= data_t, "num_timesteps must be greater than or equal to T"

        # # Rescale traj to match (T, batchsize, ...)
        # traj = self.post_process(traj.detach())
        # num_traj = traj.shape[0]
        # batch_size = traj.shape[1]
        # rest_shape = traj.shape[2:]

        # # Group the first dimension to match T
        # assert num_traj % data_t == 0, "num_traj must be divisible by data_t for grouping"
        # group_size = num_traj // data_t
        # rescaled_traj = traj[:data_t * group_size]  # (data_t * group_size, batch_size, ...)
        # rescaled_traj = rescaled_traj.reshape(data_t, group_size, batch_size, *rest_shape)
        # # Optionally, average over the group dimension to get (T, batchsize, ...)
        # rescaled_traj = rescaled_traj.mean(dim=1)

        # error_wasserstein_cumulative = torch.ones(data_t)
        # int_data = param_data.permute(1, 0, 2).cpu().numpy()  # (T, batch_size, num_params)
        # rescaled_traj = rescaled_traj.to(torch.float32).cpu().numpy()  # (T, batch_size, num_params)
        # bs = min(int_data.shape[1], rescaled_traj.shape[1])  # Batch size
        # for t in range(data_t):
        #     reference = int_data[t] # Reference data for Wasserstein distance
        #     wass_dists = []
        #     for j in range(bs):
        #         wd = wasserstein_distance(
        #             rescaled_traj[t, j],
        #             reference[j],
        #         )
        #         wass_dists.append(wd)
        #     error_wasserstein_cumulative[t] = np.mean(wass_dists)

        # print(
        #     f"Epoch {self.current_epoch} | Wasserstein error cumulative: {error_wasserstein_cumulative}"
        # )
        # self.log("error_w_cumulative", float(error_wasserstein_cumulative[-1]))

        params = self.post_process(outputs)
        params = params.cpu()

        accs = []
        task_func_times = []
        for i in range(params.shape[0]):
            param = params[i].to(device)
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

    def test_fine_tune(
        self,
        batch,
        ft_epochs: int,
        topk: int = 5,
        device: torch.device = torch.device("cuda"),
    ):
        # Modification to adapt to the model retrieval setting
        param_data = batch["weight"]  # parameters of pre-trained models

        if self.use_cached_dataset_embeddings:
            dataset_embeddings = batch["dataset"] # (batch_size, CAML_emb_dim)

            if self.caml_combine_method is not None:
                dataset_embeddings = self.combine_caml_embeddings(
                    dataset_embeddings, self.caml_combine_method
                )
        elif self.combine_only:
            dataset_embeddings = self.combine_image_features(features_batch=batch["dataset"])
        else:
            # Get dataset information
            features_batch = batch[
                "features"
            ]  # (batch_size, num_images_per_dataset, emb_dim), features of the images in few-shot datasets instead of the images themselves
            support_labels_batch = batch[
                "support_labels"
            ]  # (batch_size, way*shot) labels of the support sets
            dataset_embeddings = self.encode_dataset(features_batch, support_labels_batch)

        base_dataset_names = batch[
            "base_dataset"
        ]  # base dataset the model is to perform classification on

        batch_size = param_data.shape[0]

        node = NeuralODE(
            torch_wrapper_conditional(self.model, dataset_embeddings),
            solver="dopri5",
            sensitivity="adjoint",
            atol=1e-4,
            rtol=1e-4,
        )

        device = param_data.device
        generated_param = self.pre_process(param_data[:, 0, :]).detach()  # Use the first weight vector as x0
        generated_param = generated_param.unsqueeze(1) if not self.use_ae else generated_param

        traj_start_time = time.time()
        with torch.no_grad():
            traj = node.trajectory(
                generated_param.to(device),
                t_span=torch.linspace(0, 1, self.num_timesteps).to(device),
            )
        self.log("generative_valid_step_time", time.time() - traj_start_time)

        outputs = traj[-1]
        with torch.no_grad():
            params = self.post_process(outputs)

        params = params.cpu()

        accs = []

        task_func_times = []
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
                    ) = self.fine_tune_and_test(param, dataset, ft_epochs, exclude_clf_head=self.exclude_clf_head_from_eval)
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

    def test_few_shot(self, batch, batch_idx, **kwargs):
        # Modification to adapt to the model retrieval setting
        param_data = batch["weight"]  # parameters of pre-trained models

        if self.use_cached_dataset_embeddings:
            dataset_embeddings = batch["dataset"] # (batch_size, CAML_emb_dim)

            if self.caml_combine_method is not None:
                dataset_embeddings = self.combine_caml_embeddings(
                    dataset_embeddings, self.caml_combine_method
                )
        else:
            # Get dataset information
            features_batch = batch[
                "features"
            ]  # (batch_size, num_images_per_dataset, emb_dim), features of the images in few-shot datasets instead of the images themselves
            support_labels_batch = batch[
                "support_labels"
            ]  # (batch_size, way*shot) labels of the support sets
            dataset_embeddings = self.encode_dataset(features_batch, support_labels_batch)

        base_dataset = batch[
            "base_dataset"
        ]  # base dataset the model is to perform classification on
        classes_data = batch["class_labels"]  # classes used in the episode (labels correspond to the classes in the base dataset)

        batch_query_indices = batch["query_indices"]  # (batch_size, way*num_query)
        batch_query_labels = batch["query_labels"]  # (batch_size, way*num_query)

        num_episodes = param_data.shape[0]

        encoded_param = self.pre_process(param_data)
        encoded_param_shape = encoded_param.shape
        device = encoded_param.device

        accs = []

        # Sample a number of weight vectors for each episode_idx
        for episode_idx in range(num_episodes):
            # Get information for the episode
            query_indices = batch_query_indices[episode_idx]  # (way*num_query)
            query_labels = batch_query_labels[episode_idx]  # (way*num_query)
            episode_dataset_data = dataset_embeddings[episode_idx].repeat(
                self.samples_per_episode, 1
            )
            episode_base_dataset = base_dataset[episode_idx]
            classes = classes_data[episode_idx]

            node = NeuralODE(
                torch_wrapper_conditional(self.model, episode_dataset_data),
                solver="dopri5",
                sensitivity="adjoint",
                atol=1e-4,
                rtol=1e-4,
            )

            shape = (
                self.samples_per_episode,
                *encoded_param_shape[1:],
            )
            generated_param = torch.randn(shape, dtype=param_data.dtype)

            traj_start_time = time.time()
            with torch.no_grad():
                traj = node.trajectory(
                    generated_param.to(device),
                    t_span=torch.linspace(0, 1, self.num_timesteps),
                )
            self.log("generative_test_step_time", time.time() - traj_start_time)

            outputs = traj[-1]

            params = self.post_process(outputs)
            params = params.cpu()

            # Evaluate the generated models on the few-shot learning task
            episode_accs = []
            task_func_times = []
            for i in tqdm(
                range(params.shape[0]),
                desc=f"Testing generated models for episode {episode_idx}",
            ):
                param = params[i].to(device)
                task_func_start_time = time.time()
                acc, test_loss, output_list = self.task_func_few_shot(
                    param, episode_base_dataset, query_indices, query_labels, "test", classes
                )
                task_func_times.append(time.time() - task_func_start_time)
                episode_accs.append(acc)
            self.log("task_func_time", sum(task_func_times) / len(task_func_times))

            # Calculate the mean accuracy of topk models
            episode_mean_acc = np.mean(np.sort(episode_accs)[-self.topk :])
            print(f"Episode {episode_idx} mean accuracy: {episode_mean_acc}")

            accs.append(episode_mean_acc)

        best_acc = np.max(accs)
        mean_acc = np.mean(accs)
        median_acc = median(accs)
        acc_std = np.std(accs)
        data_to_save = {
            "best_g_acc": best_acc,
            "mean_g_acc": mean_acc,
            "med_g_acc": median_acc,
            "acc_std": acc_std,
            "accs": accs,
        }
        print("generated models accuracy:", accs)
        print("generated models mean accuracy:", mean_acc)
        print("generated models best accuracy:", best_acc)
        print("generated models median accuracy:", median_acc)
        print("generated models accuracy std:", acc_std)

        if not os.path.exists(self.result_dir):
            os.makedirs(self.result_dir)
        save_path = os.path.join(self.result_dir, f"test_results.json")
        with open(save_path, "w") as f:
            json.dump(data_to_save, f)
        print(f"Test results saved to {save_path}")

        return {
            "best_g_acc": best_acc,
            "mean_g_acc": mean_acc,
            "med_g_acc": median_acc,
        }

    def test_model_retrieval(self, batch, batch_idx, **kwargs):
        return self.validation_step(batch, batch_idx, **kwargs)

    def test_step(self, batch, batch_idx, **kwargs):

        if self.eval_task == "few_shot_learning":
            return self.test_few_shot(batch, batch_idx, **kwargs)
        elif self.eval_task == "model_retrieval":
            return self.test_model_retrieval(batch, batch_idx, **kwargs)
        elif self.eval_task == "fine_tune":
            return self.test_fine_tune(batch, ft_epochs=25, topk=3)    

        topk = 5
        # Modification to adapt to the model retrieval setting
        param_data = batch["weight"]  # parameters of pre-trained models

        if self.use_cached_dataset_embeddings:
            dataset_embeddings = batch["dataset"] # (batch_size, CAML_emb_dim)

            if self.caml_combine_method is not None:
                dataset_embeddings = self.combine_caml_embeddings(
                    dataset_embeddings, self.caml_combine_method
                )
        else:
            # Get dataset information
            features_batch = batch[
                "features"
            ]  # (batch_size, num_images_per_dataset, emb_dim), features of the images in few-shot datasets instead of the images themselves
            support_labels_batch = batch[
                "support_labels"
            ]  # (batch_size, way*shot) labels of the support sets
            dataset_embeddings = self.encode_dataset(features_batch, support_labels_batch)

        base_dataset = batch[
            "base_dataset"
        ]  # base dataset the model is to perform classification on
        batch_size = param_data.shape[0]


        encoded_param = self.pre_process(param_data)

        node = NeuralODE(
            torch_wrapper_conditional(self.model, dataset_embeddings),
            solver="dopri5",
            sensitivity="adjoint",
            atol=1e-4,
            rtol=1e-4,
        )
        encoded_param_shape = encoded_param.shape
        shape = (
            batch_size,
            *encoded_param.shape[1:],
        )
        device = encoded_param.device
        generated_param = torch.randn(shape, dtype=param_data.dtype)
        print("DEVICE:", device)

        traj_start_time = time.time()
        with torch.no_grad():
            traj = node.trajectory(
                generated_param.to(device),
                t_span=torch.linspace(0, 1, self.num_timesteps),
            )
        self.log("generative_test_step_time", time.time() - traj_start_time)

        outputs = traj[-1]
        print("SHAPES", outputs.shape, generated_param.shape, encoded_param_shape)

        params = self.post_process(outputs)
        params = params.cpu()
        print("SHAPES 2.0", params.shape, generated_param.shape, encoded_param_shape)

        accs = []

        task_func_times = []
        for i in tqdm(
            range(params.shape[0]), desc="Testing generated models on training data"
        ):
            param = params[i].to(device)
            task_func_start_time = time.time()
            # Evaluate accuracy of generated models on training data of the base dataset
            acc, test_loss, output_list = self.task_func(
                param, base_dataset[i], use_train_data=False
            )
            task_func_times.append(time.time() - task_func_start_time)
            accs.append(acc)
        self.log("task_func_time", sum(task_func_times) / len(task_func_times))

        acc_map = defaultdict(
            list
        )  # dataset_name → [(acc1, model_index1), (acc2, model_index2), ...]
        for i, dataset in enumerate(base_dataset):
            acc_map[dataset].append((accs[i], i))

        dataset_to_results = {}

        # Extract topk models and evaluate them on the test set
        for dataset, acc_model_indices in acc_map.items():
            acc_model_indices.sort(key=lambda x: x[0], reverse=True)
            topk_accs = []
            for acc, model_index in acc_model_indices[:topk]:
                param = params[model_index].to(device)
                test_acc, test_loss, output_list = self.task_func(
                    param, dataset, use_train_data=False
                )
                topk_accs.append(test_acc)

            dataset_to_results[dataset] = {
                "topk_accs_on_test": topk_accs,
                "mean_test_accuracy": np.mean(topk_accs),
                "topk_accs_on_train": [x[0] for x in acc_model_indices[:topk]],
                "mean_train_accuracy": np.mean(
                    [x[0] for x in acc_model_indices[:topk]]
                ),
            }

            self.log(f"best_g_acc_test_{dataset}", np.mean(topk_accs))

        # Save results to a json file
        if not os.path.exists(self.result_dir):
            os.makedirs(self.result_dir)
        save_path = os.path.join(self.result_dir, f"test_results.json")
        with open(save_path, "w") as f:
            json.dump(dataset_to_results, f)
        print(f"Test results saved to {save_path}")

        best_acc = np.max(accs)
        print("generated models accuracy:", accs)
        print("generated models mean accuracy:", np.mean(accs))
        print("generated models best accuracy:", best_acc)
        print("generated models median accuracy:", np.median(accs))
        # self.log("best_g_acc", best_acc)
        # self.log("mean_g_acc", np.mean(accs).item())
        # self.log("med_g_acc", np.median(accs).item())
        return {
            "best_g_acc": best_acc,
            "mean_g_acc": np.mean(accs).item(),
            "med_g_acc": np.median(accs).item(),
        }
        
class LinearInterpolation:
    """Construct Linear Interpolation for a batch of data."""

    def __init__(self, xs, t_anchor):
        self.linear_interpolations = self.get_linear_interpolation(xs, t_anchor)
        self.device = getattr(xs, "device", None)
        self.x_dim = xs.ndim if isinstance(xs, np.ndarray) else xs.dim()

    def __call__(self, t_query, derivative):
        """Evaluate the Linear Interpolation at t_query."""
        return (
            torch.from_numpy(self.eval_linear_interpolation(t_query, derivative))
            .float()
            .to(self.device)
        )

    def get_linear_interpolation(self, xs, t_anchor):
        """Create linear interpolation functions for each batch."""
        if isinstance(t_anchor, torch.Tensor):
            t_anchor = t_anchor.cpu().numpy()
        if isinstance(xs, torch.Tensor):
            xs = xs.to(torch.float16).cpu().numpy()
        # print("SHAPES IN GET LIN")
        # print(t_anchor.shape, xs.shape)
        return [
            interpolate.interp1d(
                t_anchor[b],
                xs[b],
                axis=0,
                fill_value="extrapolate",
            ) for b in range(xs.shape[0])
        ]

    def eval_linear_interpolation(self, t_query, derivative=0):
        """Evaluate the Linear Interpolation or its derivative at t_query."""
        if isinstance(t_query, torch.Tensor):
            t_query = t_query.to(torch.float16).cpu().numpy()
        # if isinstance(t_query, int | float):
        #     t_query = [np.array(t_query)]
        # if len(t_query) == 1:
        #     t_query = np.repeat(t_query, len(self.splines))
        # if np.ndim(t_query) != self.x_dim:
        #     t_query = t_query.reshape(-1, *([1] * (self.x_dim - 1)))
        # print("EVAL SHAPES")
        # print(self.linear_interpolations[0](t_query[0]).shape, t_query.shape)  
        if derivative == 0:
            results = np.stack(
                [
                    interp(t_query[k])
                    for k, interp in enumerate(self.linear_interpolations)
                ],
                axis=0,
            )
        elif derivative == 1:
            results = np.stack(
                [
                    self.compute_derivative(interp, t_query[k])
                    for k, interp in enumerate(self.linear_interpolations)
                ],
                axis=0,
            )
        else:
            raise ValueError(
                "Derivative order must be 0 or 1 for linear interpolation."
            )
        # print("RESULTS SHAPE")
        # print(results.shape, t_query.shape)
        return results

    def compute_derivative(self, interp, t):
        """Compute the derivative of the linear interpolation."""
        eps = 1e-7
        return (interp(t + eps) - interp(t - eps)) / (2 * eps)