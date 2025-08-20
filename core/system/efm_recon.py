import torch
from typing import Any

from .em_recon import EM
from .base import BaseSystem
from core.utils.ddpm import *
from core.utils.utils import *
import hydra
from torchcfm.conditional_flow_matching import *
from torchcfm.models.models import *
from torchcfm.utils import *
import time
from core.module.modules.siren_utils import unprocess_img_arr

import wandb
from PIL import Image
from core.data.nfn_data import network_spec_from_wsfeat, WeightSpaceFeatures, params_to_state_dicts, get_generic_keys, NetworkSpec, scale_edge_layers
from core.module.modules.nfn_layers import VectorizeWeights, UnvectorizeWeights


from core.module.wrapper.ema import EMA


class torch_wrapper(torch.nn.Module):
    """Wraps model to torchdyn compatible format."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, t, x, *args, **kwargs):
        assert type(x) is WeightSpaceFeatures, f"Input x must be of type WeightSpaceFeatures, it is {type(x)}"
        return self.model(t.repeat(x.batch_size), x)
    
class cond_velocity_wrapper(torch.nn.Module):
    def __init__(self, model, velocitize=False, img_cond=None, x0_flow=None):
        super().__init__()
        self.model = model
        self.velocitize = velocitize
        self.img_cond = img_cond
        self.x0_flow = x0_flow

    def forward(self, t, x, img_cond=None, x0_flow=None):
        assert type(x) is WeightSpaceFeatures, f"Input x must be of type WeightSpaceFeatures, it is {type(x)}"
        assert img_cond is not None or self.img_cond is not None, "Image conditioning must be provided."
        img_cond = img_cond if img_cond is not None else self.img_cond
        if self.velocitize:
            assert x0_flow is not None or self.x0_flow is not None, "x0_flow must be provided for velocity prediction."
            x0_flow = x0_flow if x0_flow is not None else self.x0_flow
            return self.model(t.repeat(x.batch_size), x, img_cond=img_cond) - x0_flow
        return self.model(t.repeat(x.batch_size), x, img_cond=img_cond)

class flat_wrapper(torch.nn.Module):
    """Wraps model to flatten and unflatten wsfeat."""

    def __init__(self, model, network_spec: NetworkSpec):
        super().__init__()
        self.model = model
        self.flatten = VectorizeWeights(network_spec)
        self.unflatten = UnvectorizeWeights(network_spec) # no need if scalar output

    def forward(self, t, x, *args, **kwargs):
        assert type(x) is WeightSpaceFeatures, f"Input x must be of type WeightSpaceFeatures, it is {type(x)}"
        x = self.flatten(x)
        out = self.model(t, x, img_cond=kwargs['img_cond']) if 'img_cond' in kwargs else self.model(t, x)
        return self.unflatten(out)


class EFM(EM):
    def __init__(self, config, **kwargs):
        BaseSystem.__init__(self, config)
        self.save_hyperparameters()
        self.sigma = config.system.sigma
        self.grad_clip = config.system.grad_clip

        # ------ Energy Matching specific parameters ------
        self.parameterization = getattr(config.system, "parameterization", "eps")
        assert self.parameterization in ["eps", "x1"], f"Parameterization must be one of ['eps', 'x1'], got {self.parameterization}"
        self.time_cutoff = config.system.time_cutoff

        # ------ Optional Time Density ------
        if getattr(config.system, "time_density", None) is not None:
            print("Using custom time density function:", config.system.time_density)
            self.time_density = hydra.utils.call(config.system.time_density)
        else:
            self.time_density = lambda size: torch.rand(size)

    def setup(self, stage: str):
        wsfeat = WeightSpaceFeatures(*next(iter(self.trainer.datamodule.train_dataloader()))[0]).to("cpu")
        spec = network_spec_from_wsfeat(
            wsfeat,
            set_all_dims=True
        )
        sample_sd = params_to_state_dicts(get_generic_keys(wsfeat), wsfeat)[0]
        layers = []
        layer_names = []
        for l in sample_sd:
            shape = sample_sd[l].shape
            layers.append(np.prod(shape))
            layer_names.append(l)
        # Check if the model config is for EMA
        if getattr(self.model_cfg, "arch", False) and getattr(self.model_cfg.arch, "_target_", "").endswith("EMA"):
            # Instantiate the inner model with spec
            model_cfg = self.model_cfg.arch.model
            if getattr(self.model_cfg.arch.model, "_target_", "").endswith("HyperDiff_Transformer"):
                model = hydra.utils.instantiate(model_cfg, parameter_names=layer_names, parameter_sizes=layers)
                model = flat_wrapper(model, spec)
            elif getattr(self.model_cfg.arch.model, "_target_", "").endswith("AutoEncoder"):
                model = hydra.utils.instantiate(model_cfg, spec)
                self.task.set_batch_siren(spatial=self.model_cfg.arch.model.spatial)
            else:
                model = hydra.utils.instantiate(model_cfg, spec)
            # Now instantiate EMA, passing the model as 'model'
            ema_cfg = dict(self.model_cfg.arch)
            ema_cfg.pop("model")
            ema_cfg["model"] = model
            self.model = hydra.utils.instantiate(ema_cfg).to(self.device)
            # self.add_module("model", hydra.utils.instantiate(ema_cfg).to(self.device))
        else:
            # Just instantiate the model with spec
            self.model = hydra.utils.instantiate(self.model_cfg, spec).to(self.device)
            # self.add_module("model", hydra.utils.instantiate(self.model_cfg.arch, spec).to(self.device))

    def velocitize_model(self, x0_flow, t, xt):
        # Assumes model predicts denoised sample
        return self.model(t, xt) - x0_flow

    def forward(self, x0_flow, x_real_flow, x_real_cd, **kwargs):
        device = x0_flow.device
        # Self.model is a potential model, outputs a scalar.
        # ----------------------------------------------------------
        # 1) Flow matching (using x_real_flow)
        # ----------------------------------------------------------
        t, xt, ut = self.sample_location_and_conditional_flow(x0_flow, x_real_flow)

        # Predict denoised
        # x1_hat = self.model(t, xt, img_cond=kwargs.get('img', None))
        pred = self.model(t, xt)
        if self.parameterization == "eps":
            # breakpoint()
            flow_mse = (pred - ut) ** 2
            x1_hat = x0_flow + pred
        elif self.parameterization == "x1":
            flow_mse = (pred - x_real_flow) ** 2
            x1_hat = pred
        # Mean over last two dimensions
        w_flow = self.flow_weight(t, cutoff=self.time_cutoff)
        flow_loss = torch.mean(w_flow * flow_mse.parameter_sum())

        # Log per-layer MSE for weights and biases
        for i, (w_mse, b_mse) in enumerate(zip(flow_mse.weights, flow_mse.biases)):
            self.log(
                f"loss/train/weights_layer_{i}",
                w_mse.sum(dim=list(range(1, w_mse.dim()))).mean().item(),
                prog_bar=False, on_step=True, on_epoch=False
            )
            self.log(
                f"loss/train/biases_layer_{i}",
                b_mse.sum(dim=list(range(1, b_mse.dim()))).mean().item(),
                prog_bar=False, on_step=True, on_epoch=False
            )

        if 'img' in kwargs:
            img = kwargs['img']
            img_hat = self.task.sample_diffble(x1_hat)
            img_loss = torch.nn.functional.mse_loss(img_hat, img)
            flow_loss = img_loss
            self.log("loss/train/img_loss", img_loss.item(), prog_bar=True, on_step=True, on_epoch=False)

        # if 'batch_idx' in kwargs:
        #     batch_idx = kwargs['batch_idx']
        #     if batch_idx == 0:
        #         real_images = [wandb.Image(Image.fromarray(x)) for x in unprocess_img_arr(img.cpu().numpy())]
        #         gen_images = [wandb.Image(Image.fromarray(x)) for x in unprocess_img_arr(img_hat.detach().cpu().numpy())]

        #         self.logger.experiment.log({
        #             "train/real_images": real_images,
        #             "train/gen_images": gen_images
        #         }, step=self.global_step)

        return flow_loss
    
    
    def training_step(self, batch, batch_idx):
        x_real_flow, x_real_cd, img = batch
        # Param setup
        x_real_flow = WeightSpaceFeatures(*x_real_flow).to(self.device)
        x_real_cd = WeightSpaceFeatures(*x_real_cd).to(self.device)

        x0_flow = self.task.get_initial_params(img.shape[0])
        x0_flow = WeightSpaceFeatures(*x0_flow).to(self.device)
        # x0_flow = x_real_flow.clone().map(lambda x: torch.zeros_like(x))

        opt = self.optimizers()
        opt.zero_grad()

        # Forward pass through the model
        loss = self.forward(
            x0_flow=x0_flow,
            x_real_flow=x_real_flow,
            x_real_cd=x_real_cd,
            img=img,
            batch_idx=batch_idx
        )
        self.manual_backward(loss)

        if self.grad_clip > 0:
            self.clip_gradients(opt, self.grad_clip, gradient_clip_algorithm="norm")

        opt.step()
        self.lr_scheduler.step()

        # If model is EMA, update it
        if isinstance(self.model, EMA):
            self.model.update()

        # Log losses
        self.log("loss/train", loss.item(), prog_bar=True, on_step=True, on_epoch=False)

        return loss

    def guided_euler_solver(self, model_fn, img, x0, t_span):
        """
        Euler solver with image guidance term.
        """
        x = x0.clone()
        trajectory = [x.clone()]

        for t0, t1 in zip(t_span[:-1], t_span[1:]):
            dt = t1 - t0
            with torch.enable_grad():
                v = model_fn(t0, x)
                x = x.requires_grad_(True)
                img_hat = self.task.sample_diffble(x)
                img_loss = torch.nn.functional.mse_loss(img_hat, img)
                u = -img_loss * guidance_scalar(t0)# * 10.0
                weights_grad = torch.autograd.grad(
                    outputs=u, inputs=x.weights, grad_outputs=torch.ones_like(u), create_graph=True
                )
                biases_grad = torch.autograd.grad(
                    outputs=u, inputs=x.biases, grad_outputs=torch.ones_like(u), create_graph=True
                )
            v += WeightSpaceFeatures(weights_grad, biases_grad)
            x = x + v * dt
            trajectory.append(x.clone())

        return trajectory

    def denoised_interp_euler(self, model_fn, img, x0, t_span, save_denoised=False):
        """
        Euler solver with denoised interpolation.
        """
        x = x0.clone()
        trajectory = [x.clone()]
        n_grad_steps = getattr(self.config, "num_grad_evals", 100)
        assert n_grad_steps <= len(t_span), f"Number of gradient steps {n_grad_steps} must be less than or equal to the number of time steps {len(t_span)}."
        mid_phase = n_grad_steps // 2
        first_phase = mid_phase // 2
        last_phase = mid_phase - first_phase
        # first_phase_idxs = torch.linspace(0, first_phase - 1, first_phase, device=x.device, dtype=torch.int64)
        # mid_phase_idxs = torch.randint(
        #     low=first_phase,
        #     high=len(t_span) - last_phase,
        #     size=(mid_phase,),
        #     device=x.device
        # )
        # last_phase_idxs = torch.linspace(0, last_phase - 1, last_phase, device=x.device, dtype=torch.int64) + (len(t_span) - last_phase)
        # step_idxs = torch.cat([first_phase_idxs, mid_phase_idxs, last_phase_idxs], dim=0)
        step_idxs = torch.linspace(0, len(t_span) - 5, n_grad_steps, device=x.device, dtype=torch.int64)
        step = 0
        for t0, t1 in zip(t_span[:-1], t_span[1:]):
            x1_hat = model_fn(t0, x)
            if step in step_idxs:
                with torch.enable_grad():
                    x1_hat = x1_hat.clone().detach().requires_grad_(True)
                    img_hat = self.task.sample_diffble(x1_hat)
                    img_loss = torch.nn.functional.mse_loss(img_hat, img)
                    scale = min(5.0, max(guidance_scalar(t0), 2.5))
                    u = img_loss * scale
                weights_grad = torch.autograd.grad(
                    outputs=u, inputs=x1_hat.weights, grad_outputs=torch.ones_like(u), create_graph=True
                )
                biases_grad = torch.autograd.grad(
                    outputs=u, inputs=x1_hat.biases, grad_outputs=torch.ones_like(u), create_graph=True
                )
                x1_hat = x1_hat - WeightSpaceFeatures(weights_grad, biases_grad)
            # Interpolation
            x = (1 - t1) * x0 + t1 * x1_hat
            trajectory.append(x.clone() if not save_denoised else x1_hat.clone())
            step += 1

        return trajectory

    def validation_step(self, batch, batch_idx, **kwargs: Any):
        mode = 'test' if kwargs.get('is_test', False) else 'val'

        #### EMA model
        if isinstance(self.model, EMA):
            self.model.set_use_ema(True)

        x_real_flow, x_real_cd, img = batch
        device = img.device

        # Param setup
        x_real_flow = WeightSpaceFeatures(*x_real_flow).to(device)
        x_real_cd = WeightSpaceFeatures(*x_real_cd).to(device)

        x0_flow = self.task.get_initial_params(img.shape[0])
        x0_flow = WeightSpaceFeatures(*x0_flow).to(device)
        # x0_flow = x_real_flow.clone().map(lambda x: torch.zeros_like(x))

        dt = self.config.sample_dt
        save_every = self.config.save_every_dt
        save_every_idx = int(save_every / dt)
        # Sample from the model
        with torch.no_grad():
            # Sample times = 0 to 3.0
            t_span = torch.arange(0, self.config.sample_time + dt, dt, device=device)
            steps_to_save = t_span[::save_every_idx]
            if self.parameterization == 'eps':
                vel_model_fn = torch_wrapper(self.model)
                x1_model_fn = torch_wrapper(lambda t, x: self.velocitize_model(-1.0 * x0_flow, t, x))
            elif self.parameterization == 'x1':
                vel_model_fn = torch_wrapper(lambda t, x: self.velocitize_model(x0_flow, t, x))
                x1_model_fn = torch_wrapper(self.model)

            no_cond_traj = self.euler_solver(vel_model_fn, x0_flow, t_span)  # list (T) of tensors (B, dim)
            # traj = self.euler_solver(cond_velocity_wrapper(self.model, velocitize=True, img_cond=img, x0_flow=x0_flow), x0_flow, t_span)  # list (T) of tensors (B, dim)
            # traj = self.guided_euler_solver(model_fn, img, x0_flow, t_span)  # list (T) of tensors (B, dim)
            traj = self.denoised_interp_euler(x1_model_fn, img, x0_flow, t_span, save_denoised=True)  # list (T) of tensors (B, dim)

        # FID storage
        out = traj[-1]  # Last time step
        img_hat = self.task.sample_diffble(out)
        img_loss = torch.nn.functional.mse_loss(img_hat, img)
        self.log(f"{mode}/img_loss", img_loss.item(), prog_bar=True, on_step=True, on_epoch=True)

        orig_siren, new_siren = self.task.sample(x_real_flow, out)
        self.real_images.append(unprocess_img_arr(img.cpu().numpy()))
        self.gen_images.append(new_siren)
        if batch_idx == 0:
            true_imgs = [wandb.Image(Image.fromarray(x)) for x in unprocess_img_arr(img.cpu().numpy())]
            save_dict = {
                f"true_img_samples/{mode}": true_imgs,
            }

            for i, t in enumerate(steps_to_save):
                # Get the trajectory at this time step
                new_params = traj[i * save_every_idx]
                orig_siren, new_siren = self.task.sample(x_real_flow, new_params)
                new_imgs = [wandb.Image(Image.fromarray(x)) for x in new_siren]
                save_dict[f"new_siren_samples/{mode}/{t.item()}"] = new_imgs

                no_cond_trajectory = no_cond_traj[i * save_every_idx]
                orig_siren, new_siren = self.task.sample(x_real_flow, no_cond_trajectory)
                new_imgs = [wandb.Image(Image.fromarray(x)) for x in new_siren]
                save_dict[f"no_cond_siren_samples/{mode}/{t.item()}"] = new_imgs

            save_dict[f"orig_siren_samples/{mode}"] = [wandb.Image(Image.fromarray(x)) for x in orig_siren]

            # Log
            global_step = self.trainer.global_step if hasattr(self.trainer, "global_step") else self.global_step
            self.logger.experiment.log(save_dict, step=global_step)

        #### EMA model
        if isinstance(self.model, EMA):
            self.model.set_use_ema(False)

