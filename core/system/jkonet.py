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

import itertools
import functools
from core.utils.features import rbfs
from core.utils.utils import MLP_Torch, MLP_Time
from core.utils.sde_simulator import get_SDE_predictions
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset
from typing import Tuple, Callable, Union, Any, Dict
import hydra.utils
from core.module.modules.encoder import AutoencoderKL
import json
import traceback
import os
import time
from .base import BaseSystem
import numpy as np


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


class JKOnetStar(BaseSystem):
    """
    The full JKOnet* model for learning all energy terms.
    """

    def __init__(self, config, **kwargs) -> None:
        """
        Initialize the JKOnetStar model.

        Parameters
        ----------
        config : dict
            Configuration dictionary containing model and optimizer settings.
        data_dim : int
            Dimension of the input data.
        tau : float
            Represents the time scale over which the diffusion process described by the
            Fokker-Planck equation is considered.
        """
        self.use_ae = getattr(config.system, "use_ae", False)
        if self.use_ae:
            ae_model = hydra.utils.instantiate(config.system.ae_model)

        # input_dim = config.system.ae_model.in_dim
        # try:
        #     input_noise = torch.randn((1, input_dim))
        #     latent_dim = ae_model.encode(input_noise).shape
        #     config.system.model.arch.model.in_dim = int(torch.prod(torch.tensor(latent_dim[1:])))
        #     print(f"Normal VAE")
        # except Exception as e:
        #     print(e)
        #     print(traceback.format_exc())
        #     print(f"Autoencoder is graph based")
        #     config.system.model.arch.model.in_dim = config.system.ae_model.graph_embed_dim

        super(JKOnetStar, self).__init__(config)

        self.save_hyperparameters()
        if hasattr(config.system.ae_model, "loss_fn"):
            self.loss_func = hydra.utils.instantiate(config.system.ae_model.loss_fn)
        else:
            self.loss_func = nn.MSELoss()

        if self.use_ae:
            self.ae_model = ae_model
        self.ae_epochs = self.train_cfg.ae_epochs
        self.base_config = config

        self.tau = config.system.dt
        self.use_pretrained_potential = getattr(config.system, "use_pretrained_potential", False)
        self.data_dim = config.system.ae_model.in_dim

        self.layers = [64, 64]

        self.normalize = getattr(config.task, 'normalize', False)

        self.init_models()
        if self.use_pretrained_potential:
            model_path = config.system.pretrained_potential_path
            print(f"Loading pretrained potential model from {model_path}")
            pot_state_dict = torch.load(model_path, map_location=self.device)
            if isinstance(self.model_potential, MLP_Time):
                self.model_potential.load_state_dict(pot_state_dict)
            else:
                self.model_potential.load_state_dict(pot_state_dict)

    def setup(self, stage=None):
        """
        Setup method to initialize the model and optimizers.
        """
        self.model_potential.to(self.device)
        self.model_internal.to(self.device)
        self.model_interaction.to(self.device)

        if self.use_ae:
            self.ae_model.to(self.device)


    def init_models(self):
        """
        Initialize the models for potential, internal, and interaction terms.
        """

        self.model_potential = hydra.utils.instantiate(self.model_cfg.arch)
        # self.model_potential = MLP_Time([self.data_dim] + [1024, 512, 512, 128])
        self.model_internal = MLP_Torch([1, 1])
        self.model_interaction = MLP_Torch([self.data_dim] + self.layers)

    def configure_optimizers(self):

        self.potential_optimizer = hydra.utils.instantiate(
            self.train_cfg.optimizer, self.model_potential.parameters()
        )
        self.internal_optimizer = hydra.utils.instantiate(
            self.train_cfg.optimizer, self.model_internal.parameters()
        )
        self.interaction_optimizer = hydra.utils.instantiate(
            self.train_cfg.optimizer, self.model_interaction.parameters()
        )
        optimizers = [self.potential_optimizer, self.internal_optimizer, self.interaction_optimizer]
        if self.use_ae:
            ae_parmas = self.ae_model.parameters()
            self.ae_optimizer = hydra.utils.instantiate(self.train_cfg.optimizer, ae_parmas)

            if (
                "ae_lr_scheduler" in self.train_cfg
                and self.train_cfg.ae_lr_scheduler is not None
            ):
                self.ae_lr_scheduler = hydra.utils.instantiate(
                    self.train_cfg.ae_lr_scheduler, optimizer=self.ae_optimizer
                )
            optimizers.append(self.ae_optimizer)

        if "lr_scheduler" in self.train_cfg and self.train_cfg.lr_scheduler is not None:
            self.lr_scheduler = hydra.utils.instantiate(
                self.train_cfg.lr_scheduler, optimizer=self.potential_optimizer
            )

        # if 'grad_clip' in self.train_cfg and self.train_cfg.grad_clip > 0:
        #     self.ae_optimizer = OptimizerWithClipping(self.ae_optimizer, self.train_cfg.grad_clip)
        #     self.potential_optimizer = OptimizerWithClipping(self.cfm_optimizer, self.train_cfg.grad_clip)

        return optimizers

    def forward(self, xs, ys, t, ws, rho, rho_grad):
        potential_loss = self._loss_potential_term(xs, ys, ws, rho, rho_grad)
        internal_loss = self._loss_internal_term(xs, ys, ws, rho, rho_grad)
        interaction_loss = self._loss_interaction_term(xs, ys, ws, rho, rho_grad)
        total_loss = (
            ws
            * (
                (self.tau * (potential_loss + internal_loss + interaction_loss))
                + (ys - xs)
            )
            ** 2
        )
        return total_loss.sum()

    def get_params(
        models: Tuple[nn.Module, nn.Module, nn.Module],
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        """
        Get parameters from PyTorch models.

        Parameters
        ----------
        models : Tuple[nn.Module, nn.Module, nn.Module]
            Tuple containing the potential, internal, and interaction models.

        Returns
        -------
        Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]
            Tuple containing the parameters for the potential, internal, and interaction models.
        """
        potential_model, internal_model, interaction_model = models
        return (
            dict(potential_model.state_dict()),
            dict(internal_model.state_dict()),
            dict(interaction_model.state_dict()),
        )

    def _loss_potential_term(self, xs, ys, ws, rho, rho_grad):
        return torch.autograd.grad(self.model_potential(ys), ys, create_graph=True)[0]

    def _loss_internal_term(self, xs, ys, ws, rho, rho_grad):
        beta = self.model_internal(torch.tensor([1.0]))
        return beta * rho_grad / rho.unsqueeze(-1)

    def _loss_interaction_term(self, xs, ys, ws, rho, rho_grad):
        interaction_grad = torch.autograd.grad(
            self.model_interaction(ys), ys, create_graph=True
        )[0]
        return interaction_grad

    def get_potential(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """
        Returns the potential function based on the current model parameters.

        Returns
        -------
        Callable[[torch.Tensor], torch.Tensor]
            A function that computes the potential for a given input `x`.
        """
        return lambda x: self.model_potential(x)

    def get_interaction(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """
        Returns the interaction function based on the current model parameters.

        Returns
        -------
        Callable[[torch.Tensor], torch.Tensor]
            A function that computes the interaction for a given input `x`.
        """
        return lambda x: self.model_interaction(x)

    def get_beta(self) -> float:
        """
        Returns the internal function based on the current model parameters.

        Returns
        -------
        Callable[[torch.Tensor], torch.Tensor]
            A function that computes the internal energy for a given input `x`.
        """
        # return abs(internal.apply_fn({'params': internal.params}, jnp.asarray([1])).item())
        return torch.abs(self.model_internal(torch.tensor([1.0]))).item()

    def training_step(self, sample: Tuple[torch.Tensor]) -> float:
        xs, ys, t, ws, rho, rho_grad = sample
        ws = ws.unsqueeze(1)

        self.potential_optimizer.zero_grad()
        self.internal_optimizer.zero_grad()
        self.interaction_optimizer.zero_grad()

        loss = self.forward(xs, ys, t, ws, rho, rho_grad)
        self.manual_backward(loss)

        self.potential_optimizer.step()
        self.internal_optimizer.step()
        self.interaction_optimizer.step()

        return loss

    def on_train_epoch_end(self):
        if hasattr(self, "lr_scheduler"):
            self.lr_scheduler.step()

        if hasattr(self, "ae_lr_scheduler"):
            self.ae_lr_scheduler.step()

    def on_train_end(self):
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
                "potential_model.pth",
            ),
        )
        torch.save(
            internal_params,
            os.path.join(
                self.base_config.output_dir,
                self.base_config.system.name,
                "internal_model.pth",
            ),
        )
        torch.save(
            interaction_params,
            os.path.join(
                self.base_config.output_dir,
                self.base_config.system.name,
                "interaction_model.pth",
            ),
        )
        # Save the autoencoder model
        if self.use_ae:
            torch.save(
                self.ae_model.state_dict(),
                os.path.join(
                    self.base_config.output_dir,
                    self.base_config.system.name,
                    "autoencoder_model.pth",
                ),
            )



class JKOnetStarPotentialInternal(JKOnetStar):
    """
    A specialized variant of the JKOnetStar model that only considers potential and internal terms.
    """

    def forward(self, xs, ys, ws, rho, rho_grad):
        potential_loss = self._loss_potential_term(xs, ys, ws, rho, rho_grad)
        internal_loss = self._loss_internal_term(xs, ys, ws, rho, rho_grad)
        total_loss = (
            ws * ((self.tau * (potential_loss + internal_loss)) + (ys - xs)) ** 2
        )
        return total_loss.sum()

    def _loss_interaction_term(self, xs, ys, ws, rho, rho_grad):
        return torch.zeros_like(xs)


class JKOnetStarTimePotential(JKOnetStarPotentialInternal):
    """
    A variant of the JKOnetStar model to learn only the potential term.
    """

    def training_step(self, batch: Tuple[torch.Tensor], batch_idx, **kwargs) -> float:
        x_batch, t_batch = batch  # [B, epochs, dim], [B, epochs]
  
        # Batch must be > 1
        assert x_batch.shape[0] > 1, "Batch size must be greater than 1"
        assert x_batch.shape[1] > 1, "Trajectory size must be greater than 1"
        xs = x_batch[:, :-1, :]
        ys = x_batch[:, 1:, :]

        xs = xs.reshape(-1, self.data_dim)
        ys = ys.reshape(-1, self.data_dim)
        ts = t_batch

        self.potential_optimizer.zero_grad()
        self.internal_optimizer.zero_grad()
        self.interaction_optimizer.zero_grad()

        weights = torch.ones_like(t_batch[:, :-1])

        loss = self.forward(xs, ys, ts, weights, 0.0, 0.0)
        self.log("train_loss", loss.item(), prog_bar=True)
        self.log("jko_lr", self.potential_optimizer.param_groups[0]["lr"], prog_bar=True)
        self.manual_backward(loss)

        # Check gradients for model_potential
        grads = [p.grad for p in self.model_potential.parameters() if p.grad is not None]
        if not grads or all(torch.all(g == 0) for g in grads):
            print("Warning: No gradients found for model_potential parameters after backward.")

        # Save parameters before optimizer step
        old_params = [p.clone().detach() for p in self.model_potential.parameters()]

        # Gradient clipping
        if self.train_cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
            self.potential_optimizer.param_groups[0]["params"],
            self.train_cfg.grad_clip,
            )
            torch.nn.utils.clip_grad_norm_(
            self.internal_optimizer.param_groups[0]["params"],
            self.train_cfg.grad_clip,
            )
            torch.nn.utils.clip_grad_norm_(
            self.interaction_optimizer.param_groups[0]["params"],
            self.train_cfg.grad_clip,
            )
        self.potential_optimizer.step()
        self.internal_optimizer.step()
        self.interaction_optimizer.step()

        # Check if parameters changed after optimizer step
        new_params = [p.clone().detach() for p in self.model_potential.parameters()]
        params_changed = any(not torch.equal(o, n) for o, n in zip(old_params, new_params))
        if not params_changed:
            print("Warning: model_potential parameters did not change after optimizer step.")
            

        return loss

    def _loss_potential_time_term(self, xs, ys, ts, ws, rho, rho_grad):
        xs.requires_grad = True
        out = self.model_potential(ts, xs)
        return torch.autograd.grad(
            out,
            xs,
            create_graph=True,
            grad_outputs=torch.ones_like(out).to(xs.device),
        )[0]

    def _loss_implicit_potential_time_term(self, xs, ys, ts, ws, rho, rho_grad):
        ys.requires_grad = True
        return torch.autograd.grad(
            self.model_potential(ts, ys),
            ys,
            create_graph=True,
            grad_outputs=torch.ones(ys.shape[0]).to(ys.device),
        )[0]

    def forward(self, xs, ys, ts, ws, rho, rho_grad):
        # ts: [b, epochs]
        ts_x = ts[:, :-1].reshape(-1)
        ts_y = ts[:, 1:].reshape(-1)

        potential_loss = self._loss_potential_time_term(xs, ys, ts_x, ws, rho, rho_grad)
        # potential_loss = self._loss_implicit_potential_time_term(
        #     xs, ys, ts[1:], ws, rho, rho_grad
        # )
        dts = ts_y - ts_x

        total_loss = torch.sum(
            (dts.unsqueeze(1) * potential_loss + (ys - xs)) ** 2, dim=1
        )
        total_loss = ws.reshape(-1) * total_loss
        # total_loss = torch.abs(dts.unsqueeze(1) * potential_loss + (ys - xs))
        return total_loss.sum() / xs.shape[0]

    def _loss_internal_term(self, xs, ys, ws, rho, rho_grad):
        return torch.zeros_like(xs)

    def get_time_potential(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """
        Returns the potential function based on the current model parameters.

        Returns
        -------
        Callable[[torch.Tensor], torch.Tensor]
            A function that computes the potential for a given input `x`.
        """
        return lambda t, x: self.model_potential(t, x)

    def get_beta(self):
        return 0.0
    
    def unnormalize(self, batched_pdata):
        """
        Unnormalize the input data.

        Parameters
        ----------
        batched_pdata : torch.Tensor
            Batched parameter data to be unnormalized.

        Returns
        -------
        torch.Tensor
            Unnormalized parameter data.
        """
        if self.normalize:
            if batched_pdata.ndim == 2:
                batched_pdata = self.trainer.datamodule.unnormalize(batched_pdata)
            elif batched_pdata.ndim >= 3:
                batched_pdata = batched_pdata.squeeze()
                batched_pdata = self.trainer.datamodule.unnormalize_traj(batched_pdata)
            return batched_pdata
        else:
            return batched_pdata

    def ae_validation_step(
        self, batch: Tuple[torch.Tensor], batch_idx, **kwargs
    ) -> float:
        val_split = self.validation_batch_size
        valid_step_start_time = time.time()
        # todo
        if type(batch) == torch.Tensor:
            good_param = batch[:val_split]
        else:
            # good_param = batch.pdata[:val_split]
            good_param = batch.pdata[:val_split]
        input_accs = []
        print("PRINTING PARAMS")
        for i, param in enumerate(good_param):
            acc, test_loss, output_list = self.task_func(param)
            input_accs.append(acc)

        print("input model accuracy:{}".format(input_accs))
        good_param = batch.to(self.device)
        """
        AE MFM reconstruction parameters
        """
        print("---------------------------------")
        print("Validate AE MFM model")

        ae_rec_accs = []
        latent = self.ae_model.encode(good_param)
        ae_params = self.ae_model.decode(latent)
        ae_rec_losses = []
        ae_recon_errors = []
        for i, param in enumerate(ae_params):
            param = param.to(self.device)
            acc, test_loss, output_list = self.task_func(param)
            ae_rec_accs.append(acc)
            # ae_rec_losses.append(self.loss_func(good_param.pdata[i], ae_params[i], latent[i]))
            # ae_recon_errors.append(torch.nn.MSELoss(good_param.pdata[i], latent[i]))

        best_ae = max(ae_rec_accs)
        print(f"AE MFM reconstruction models accuracy:{ae_rec_accs}")
        print(f"AE MFM reconstruction models losses:{ae_rec_losses}")
        print(f"AE MFM reconstruction models recon errors:{ae_recon_errors}")
        print(f"AE MFM reconstruction models best accuracy:{best_ae}")
        print("---------------------------------")
        self.log("ae_acc", best_ae)
        self.log("best_g_acc", 0.0)
        self.log("ae_valid_step_time", time.time() - valid_step_start_time)

        with open(
            os.path.abspath(
                os.path.join(
                    self.base_config.output_dir,
                    self.base_config.system.name,
                    "validation_accs.json",
                )
            ),
            "r+",
        ) as f:
            file = json.load(f)
            doc = {
                "Epoch": self.current_epoch,
                "Input Model Accuracies": input_accs,
                "Reconstruction Accuracies": ae_rec_accs,
            }
            f.seek(0)
            file.append(doc)
            json.dump(file, f, indent=4)

    def validation_step(self, batch, batch_idx, **kwargs: Any):
        init_pp, times, _ = batch  # [B, dim], [B, T], [B]
        solver = self.base_config.system.name


        dts = times[:, 1:] - times[:, :-1]  # [B, T-1]
        dts_zero = dts.clone()
        dts_zero[:, 0] += times[:, 0]  # as if times start at 0

        if self.current_epoch < self.ae_epochs and self.use_ae and not self.use_pretrained_ae:
            self.ae_validation_step(batch, batch_idx, **kwargs)
        else:
            potential = self.get_time_potential()
            beta = self.get_beta()
            interaction = self.get_interaction()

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

            # breakpoint()
            predictions = self.unnormalize(predictions)
            if self.base_config.system.metrics["w_cumulative"]:
                error_w_cumulative = (
                    self.trainer.datamodule.val_dataset.error_wasserstein_cumulative(
                        predictions.permute(
                            1, 0, 2
                        ),  # (timestep, batch_size, data_dim)
                    )
                )
                print(
                    f"Epoch {self.current_epoch} | Wasserstein error cumulative: {error_w_cumulative}"
                )
                self.log("error_w_cumulative", float(error_w_cumulative[-1]))

            # Base model accuracy evaluation
            params = predictions[:, -1].cpu()

            task_func_times, accs = self._test_params(init_pp, params, "time")

            # params = self.trainer.datamodule.val_dataset.jko_data[-1, indices.cpu()]
            # times = self.trainer.datamodule.val_dataset.timestamps[indices.cpu(), -1]
            # print("last time", times)

            # _, _ = self._test_params(init_pp, params, "last_time")

            # params = self.trainer.datamodule.val_dataset.jko_data[-2, indices.cpu()]
            # times = self.trainer.datamodule.val_dataset.timestamps[indices.cpu(), -2]
            # print("penultimate time", times)

            # _, _ = self._test_params(init_pp, params, "penultimate_time")

            best_acc = np.max(accs)
            print("generated models accuracy:", accs)
            print("generated models mean accuracy:", np.mean(accs))
            print("generated models std accuracy:", np.std(accs))
            print("generated models best accuracy:", best_acc)

            print("-" * 100)
            print("\n\n")
            self.log("best_g_acc_test", best_acc)
            self.log("mean_g_acc_test", np.mean(accs).item())
            self.log("med_g_acc_test", np.median(accs).item())
            return {
                "best_g_acc": best_acc,
                "mean_g_acc": np.mean(accs).item(),
                "med_g_acc": np.median(accs).item(),
            }

    def _test_params(self, init_pp, params, name):
        accs = []
        task_func_times = []
        for i in range(params.shape[0]):
            param = params[i].to(init_pp.device)
            task_func_start_time = time.time()
            acc, test_loss, output_list = self.task_func(param)
            task_func_times.append(time.time() - task_func_start_time)
            accs.append(acc)
        self.log(f"task_func_{name}", sum(task_func_times) / len(task_func_times))

        best_acc = np.max(accs)

        return task_func_times, accs

    def test_step(self, batch, batch_idx, **kwargs: Any):
        init_pp, times, indices = batch  # [B, dim], [B, T], [B]
        solver = self.base_config.system.name

        dts = times[:, 1:] - times[:, :-1]  # [B, T-1]
        dts_zero = dts.clone()
        dts_zero[:, 0] += times[:, 0]  # as if times start at 0

        with torch.enable_grad():  # Enable grad only for this block
            potential = self.get_time_potential()
            beta = self.get_beta()
            interaction = self.get_interaction()

            start_time = time.time()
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
        self.log("test_inference_time", time.time() - start_time)
        predictions = self.unnormalize(predictions)
        if self.base_config.system.metrics["w_cumulative"]:
            error_w_cumulative = (
                self.trainer.datamodule.test_dataset.error_wasserstein_cumulative(
                    predictions.permute(
                        1, 0, 2
                    ),  # (timestep, batch_size, data_dim)
                )
            )
            print(
                f"Epoch {self.current_epoch} | Wasserstein error cumulative: {error_w_cumulative}"
            )
            np.save(
                os.path.abspath(os.path.join(self.base_config.output_dir, self.base_config.system.name, f"w1_cumulative.npy")),
                error_w_cumulative.cpu().numpy()
            )
            return {}

        # Base model accuracy evaluation
        params = predictions[:, -1].cpu()

        params = predictions.cpu()
        # Base model accuracy evaluation
        accs = []
        losses = []
        task_func_times = []
        # (batch_size, num_epochs, num_features)  
        for i in range(params.shape[0]):
            param_batch = params[i].to(init_pp.device)
            batch_accs = []
            batch_losses = []
            for j in range(param_batch.shape[0]):
                param = param_batch[j]
                task_func_start_time = time.time()
                acc, test_loss, output_list = self.task_func(param)
                task_func_times.append(time.time() - task_func_start_time)
                batch_accs.append(acc)
                batch_losses.append(test_loss)
            accs.append(batch_accs)
            losses.append(batch_losses)
    
        # Save the accs and stds for later analysis
        accs = np.array(accs)
        losses = np.array(losses)
        np.save(
            os.path.abspath(os.path.join(self.base_config.output_dir, self.base_config.system.name, "accs.npy")),
            accs
            )
        np.save(
            os.path.abspath(os.path.join(self.base_config.output_dir, self.base_config.system.name, "losses.npy")),
            losses
            )
        # Only print the last timestep accuracies
        accs = accs[:, -1]

        print("generated models accuracy:", accs)
        self.log('task_func_time', sum(task_func_times)/len(task_func_times))

        best_acc = np.max(accs)
        print("generated models accuracy:", accs)
        print("generated models mean accuracy:", np.mean(accs))
        print(f"generated models std accuracy: {np.std(accs)}")
        print("generated models best accuracy:", best_acc)
        self.log('best_g_acc', best_acc)
        self.log('mean_g_acc', np.mean(accs).item())
        self.log('med_g_acc', np.median(accs).item())
        return {'best_g_acc': best_acc, 'mean_g_acc': np.mean(accs).item(), 'med_g_acc': np.median(accs).item()}


