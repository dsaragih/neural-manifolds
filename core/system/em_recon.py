import torch
from typing import Any

from .base import BaseSystem
from core.utils.ddpm import *
from core.utils.utils import *
import numpy as np
from torchcfm.conditional_flow_matching import *
from torchcfm.models.models import *
from torchcfm.utils import *
import time
from core.module.modules.siren_utils import unprocess_img_arr
import wandb
from PIL import Image
from core.data.nfn_data import network_spec_from_wsfeat, WeightSpaceFeatures, NetworkSpec, combine_two_wsfeats, params_to_state_dicts, get_generic_keys
from core.module.modules.nfn_layers import VectorizeWeights, UnvectorizeWeights
from torchmetrics.image.fid import FrechetInceptionDistance
import hydra


from core.module.wrapper.ema import EMA


class torch_wrapper(torch.nn.Module):
    """Wraps model to torchdyn compatible format."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, t, x, *args, **kwargs):
        assert type(x) is WeightSpaceFeatures, f"Input x must be of type WeightSpaceFeatures, it is {type(x)}"
        return self.model(t.repeat(x.batch_size), x)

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
        out = self.model(t, x)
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

class EM(BaseSystem):
    def __init__(self, config, **kwargs):
        super(EM, self).__init__(config)
        self.save_hyperparameters()
        self.sigma = config.system.sigma
        self.grad_clip = config.system.grad_clip

        # ------ Energy Matching specific parameters ------
        self.time_cutoff = config.system.time_cutoff
        self.epsilon_max = config.system.epsilon_max
        self.n_gibbs = config.system.n_gibbs
        self.lambda_cd = config.system.lambda_cd
        self.dt_gibbs = config.system.dt_gibbs
        self.cd_neg_clamp = config.system.cd_neg_clamp
        self.split_negative = config.system.split_negative
        self.same_temperature_scheduler = config.system.same_temperature_scheduler
        self.cd_trim_fraction = config.system.cd_trim_fraction

        # ------ Optional Time Density ------
        if getattr(config.system, "time_density", None) is not None:
            print("Using custom time density function:", config.system.time_density)
            self.time_density = hydra.utils.call(config.system.time_density)
        else:
            self.time_density = lambda size: torch.rand(size)

    def build_model(self):
        # Model built during setup
        pass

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
        # t = pad_t_like_x(t, x0)
        return x1 * t + x0 * (1 - t)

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
        # sigma_t = pad_t_like_x(sigma_t, x0)
        return mu_t + epsilon * sigma_t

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

    def sample_noise_like(self, x: WeightSpaceFeatures) -> WeightSpaceFeatures:
        return x.clone().map(torch.randn_like)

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
            x0_type = x0.dtype
            t = self.time_density(x0.batch_size).to(x0.device, dtype=x0_type)
        assert len(t) == x0.batch_size, "t has to have batch size dimension"

        eps = self.sample_noise_like(x0)
        xt = self.sample_xt(x0, x1, t, eps)
        ut = self.compute_conditional_flow(x0, x1, t, xt)
        if return_noise:
            return t, xt, ut, eps
        else:
            return t, xt, ut

    def plot_epsilon(self, t, at_data=False):
        """
        A piecewise function for epsilon(t) in the *plotting* SDE:
        - 0 for t < self.time_cutoff
        - linearly from 0..epsilon_max as t goes from self.time_cutoff..1.0
        - constant epsilon_max for t >= 1.0

        If at_data is True, always return epsilon_max (ignore time).
        """
        eps_max = self.epsilon_max
        cutoff = self.time_cutoff

        # If at_data is True, always return eps_max
        if at_data:
            return eps_max

        if t < cutoff:
            return 0.0
        elif t < 1.0:
            frac = (t - cutoff) / (1.0 - cutoff)  # goes from 0..1
            return frac * eps_max
        else:
            return eps_max
        
    def gibbs_sampling_time_sweep(
        self,
        x_init: WeightSpaceFeatures,
        at_data_mask: torch.Tensor,
        n_steps: int = 150,
        dt: float = 0.01
    ):
        """
        Perform a time-dependent MALA (Gibbs) sampling:
        x_{k+1} = x_k - dt * ∂V/∂x + sqrt(2 * dt * epsilon(t)) * Normal(0, I),
        where epsilon(t) either follows piecewise-lin or is always eps_max
        depending on 'at_data_mask'.

        at_data_mask[i] = True => sample i always uses epsilon=FLAGS.epsilon_max
        at_data_mask[i] = False => sample i uses the piecewise schedule
        """
        device = x_init.device
        samples = x_init.clone().detach().to(device)

        for step in range(n_steps):
            t_val = step * dt  # e.g., 0.0, 0.01, 0.02, ...

            # Time tensor
            t_tensor = torch.full(
                (samples.batch_size,),
                t_val,
                device=device,
                dtype=samples.dtype
            )
            grad_V, V = self.model_velocity(t_tensor, samples, return_potential=True)

            # MALA update
            with torch.no_grad():
                samples = samples - grad_V * dt

                # For each sample in the batch, compute epsilon(t)
                # and thus the noise_std for that sample
                e_vals = []
                for i in range(samples.batch_size):
                    e_vals.append(self.plot_epsilon(t_val, at_data=bool(at_data_mask[i].item())))
                e_vals = torch.tensor(e_vals, device=device, dtype=samples.dtype)

                noise_std = (2.0 * dt * e_vals).sqrt()
                noise = samples.clone().map(torch.randn_like)
                samples += noise * noise_std

        return samples.detach()

    def gibbs_sampling_n_steps_fast(self, x_init: WeightSpaceFeatures, t, n_steps, dt, epsilon):
        """
        Perform n_steps of MALA/Langevin using potential(x, t), then clamp once at the end:

        x_{k+1} = x_k - dt*grad_x(V(x_k, t)) + sqrt(2*dt*epsilon)*N(0,I)
        """
        device = x_init.device
        samples = x_init.clone().detach().to(device)
        noise_std = (2.0 * dt * epsilon) ** 0.5

        for _ in range(n_steps):
            grad_V, V = self.model_velocity(t, samples, return_potential=True)
            with torch.no_grad():
                samples = samples - grad_V * dt
                samples += samples.clone().map(torch.randn_like) * noise_std

        return samples.detach()

    def flow_weight(self, t, cutoff=0.8):
        """
        Flow weighting function:
        - w_flow = 1 for t < cutoff
        - linearly from 1 down to 0 as t goes from cutoff..1
        - 0 for t >= 1
        """
        w = torch.ones_like(t)
        decay_region = (t >= cutoff) & (t < 1.0)
        w[decay_region] = 1.0 - (t[decay_region] - cutoff) / (1.0 - cutoff)
        w[t >= 1.0] = 0.0
        return w

    def sample_from_gaussian(self, batch):
        return torch.randn_like(batch)
    

    def forward(self, x0_flow, x_real_flow, x_real_cd, **kwargs):
        device = x0_flow.device
        # Self.model is a potential model, outputs a scalar.
        # ----------------------------------------------------------
        # 1) Flow matching (using x_real_flow)
        # ----------------------------------------------------------
        t, xt, ut = self.sample_location_and_conditional_flow(x0_flow, x_real_flow)
        vt = self.model_velocity(t, xt) 
        flow_mse = (vt - ut) ** 2
        w_flow = self.flow_weight(t, cutoff=self.time_cutoff)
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
        flow_loss = torch.mean(w_flow * flow_mse.parameter_sum())

        # ----------------------------------------------------------
        # 2) Optional CD loss (using x_real_cd)
        # ----------------------------------------------------------
        cd_loss = torch.tensor(0.0, device=device)
        pos_energy = torch.tensor(0.0, device=device)
        neg_energy = torch.tensor(0.0, device=device)
        if self.lambda_cd > 0.0:
            pos_energy = self.model(torch.ones_like(t), x_real_cd)

            ### NEW/CHANGED: Conditionally split negative samples based on flag.
            if self.split_negative:
                # 50/50 split: half from x_real_cd, half from noise
                B = x_real_cd.batch_size
                half_b = B // 2

                real_half = x_real_cd.batch_slice(0, half_b)
                noise_half = x_real_cd.clone().map(torch.randn_like).batch_slice(half_b, B)
                x_neg_init = combine_two_wsfeats(real_half, noise_half)

                at_data_mask = torch.zeros(B, dtype=torch.bool, device=device)
                at_data_mask[:half_b] = True
            else:
                # Original approach: all negative samples from noise
                x_neg_init = x_real_cd.clone().map(torch.randn_like)
                at_data_mask = torch.zeros(x_real_cd.batch_size, dtype=torch.bool, device=device)

            if self.same_temperature_scheduler:
                at_data_mask = torch.zeros_like(at_data_mask)

            x_neg = self.gibbs_sampling_time_sweep(
                x_init=x_neg_init,
                at_data_mask=at_data_mask,
                n_steps=self.n_gibbs,
                dt=self.dt_gibbs
            )

            neg_energy = self.model(torch.ones_like(t), x_neg)

            # Optionally use a trimmed mean for the negative energies
            if self.cd_trim_fraction > 0.0:
                B = neg_energy.size(0)
                k = int(self.cd_trim_fraction * B)
                if k > 0:
                    neg_sorted, _ = neg_energy.sort()
                    neg_trimmed = neg_sorted[: B - k]
                    neg_stat = neg_trimmed.mean()
                else:
                    neg_stat = neg_energy.mean()
            else:
                neg_stat = neg_energy.mean()

            cd_val = pos_energy.mean() - neg_stat

            cd_val_scaled = self.lambda_cd * cd_val
            if self.cd_neg_clamp > 0:
                cd_val_scaled = torch.maximum(
                    cd_val_scaled,
                    torch.tensor(-self.cd_neg_clamp, device=device)
                )
            cd_loss = cd_val_scaled

        total_loss = flow_loss + cd_loss

        # # Image loss if provided
        # if 'img' in kwargs:
        #     img = kwargs['img']
        #     x1_hat = x0_flow + vt
        #     img_hat = self.task.sample_diffble(x1_hat)
        #     img_loss = torch.nn.functional.mse_loss(img_hat, img)
        #     total_loss = img_loss
        #     self.log("loss/train/img_loss", img_loss.item(), prog_bar=True, on_step=True, on_epoch=False)

        return total_loss, flow_loss, cd_loss, pos_energy, neg_energy
    
    def pre_process(self, batch):
        if hasattr(self, 'data_transform') and self.data_transform is not None:
            batch = self.data_transform.pre_process(batch)
        return batch
    
    def post_process(self, outputs):
        if hasattr(self, 'data_transform') and self.data_transform is not None:
            outputs = self.data_transform.post_process(outputs)
        return outputs
    
    def training_step(self, batch, batch_idx):
        x_real_flow, x_real_cd, img = batch
        x0_flow = self.task.get_initial_params(img.shape[0])
        # Param setup
        x_real_flow = WeightSpaceFeatures(*x_real_flow).to(self.device)
        x_real_cd = WeightSpaceFeatures(*x_real_cd).to(self.device)
        x0_flow = WeightSpaceFeatures(*x0_flow).to(self.device)
        # x0_flow = x_real_flow.clone().map(torch.zeros_like)

        opt = self.optimizers()
        opt.zero_grad()

        # Forward pass through the model
        loss, flow_loss, cd_loss, pos_energy, neg_energy = self.forward(
            x0_flow=x0_flow,
            x_real_flow=x_real_flow,
            x_real_cd=x_real_cd,
            img=img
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
        self.log("flow_loss/train", flow_loss.item(), prog_bar=True, on_step=True, on_epoch=False)
        if self.lambda_cd > 0.0:
            self.log("cd_loss/train", cd_loss.item(), prog_bar=True, on_step=True, on_epoch=False)
            self.log("pos_energy/train", pos_energy.mean().item(), prog_bar=True, on_step=True, on_epoch=False)
            self.log("neg_energy/train", neg_energy.mean().item(), prog_bar=True, on_step=True, on_epoch=False)

        return loss

    def model_velocity(self, t, xt: WeightSpaceFeatures, return_potential=False):
        """
        Compute the model velocity for the given time t and sample xt.
        Model is a potential model, outputs a scalar.
        """
        with torch.enable_grad():
            xt = xt.clone().detach().requires_grad_(True)
            V = self.model(t, xt)
            weights_grad = torch.autograd.grad(
                outputs=V, inputs=xt.weights, grad_outputs=torch.ones_like(V), create_graph=True
            )
            biases_grad = torch.autograd.grad(
                outputs=V, inputs=xt.biases, grad_outputs=torch.ones_like(V), create_graph=True
            )
            dVdx = WeightSpaceFeatures(weights_grad, biases_grad)

        if return_potential:
            return dVdx, V
        
        return dVdx

    def euler_solver(self, model_fn, x0, t_span):
        """
        Simple Euler solver for the ODE defined by model_fn.
        """
        x = x0.clone()
        trajectory = [x.clone()]

        for t0, t1 in zip(t_span[:-1], t_span[1:]):
            dt = t1 - t0
            with torch.enable_grad():
                dVdx = model_fn(t0, x)
            x = x + dVdx * dt
            trajectory.append(x.clone())

        return trajectory


    def guided_euler_solver(self, img, x0, t_span):
        """
        Euler solver with image guidance term.
        """
        x = x0.clone()
        trajectory = [x.clone()]

        for t0, t1 in zip(t_span[:-1], t_span[1:]):
            dt = t1 - t0
            with torch.enable_grad():
                x = x.requires_grad_(True)
                V = self.model(t0.repeat(img.shape[0]), x)
                img_hat = self.task.sample_diffble(x)
                img_loss = torch.nn.functional.mse_loss(img_hat, img)
                u = V - img_loss * guidance_scalar(t0)
                weights_grad = torch.autograd.grad(
                    outputs=u, inputs=x.weights, grad_outputs=torch.ones_like(u), create_graph=True
                )
                biases_grad = torch.autograd.grad(
                    outputs=u, inputs=x.biases, grad_outputs=torch.ones_like(u), create_graph=True
                )
            dVdx = WeightSpaceFeatures(weights_grad, biases_grad)
            x = x + dVdx * dt
            trajectory.append(x.clone())

        return trajectory

    def on_validation_epoch_start(self):
        self.real_images = []
        self.gen_images = []
        return

    def validation_step(self, batch, batch_idx, **kwargs: Any):
        mode = 'test' if kwargs.get('is_test', False) else 'val'

        #### EMA model
        if isinstance(self.model, EMA):
            self.model.set_use_ema(True)

        x_real_flow, x_real_cd, img = batch
        device = img.device
        x0_flow = self.task.get_initial_params(img.shape[0])

        # Param setup
        x_real_flow = WeightSpaceFeatures(*x_real_flow).to(device)
        x_real_cd = WeightSpaceFeatures(*x_real_cd).to(device)
        x0_flow = WeightSpaceFeatures(*x0_flow).to(device)
        # x0_flow = x_real_flow.clone().map(torch.zeros_like)

        dt = self.config.sample_dt
        save_every = self.config.save_every_dt
        save_every_idx = int(save_every / dt)
        # Sample from the model
        with torch.no_grad():
            # Sample times = 0 to 3.0
            t_span = torch.arange(0, self.config.sample_time + dt, dt, device=device)
            steps_to_save = t_span[::save_every_idx]
            # traj = self.euler_solver(torch_wrapper(self.model_velocity), x0_flow, t_span)  # list (T) of tensors (B, dim)
            traj = self.guided_euler_solver(img, x0_flow, t_span)  # list (T) of tensors (B, dim)

        # FID storage
        out = traj[-1]  # Last time step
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

            # Positive samples
            steps_to_show = [0, 1, 10, 100]
            for i, step in enumerate(steps_to_show):
                gibbs_batch = self.gibbs_sampling_n_steps_fast(
                    x_init=x_real_flow,
                    t=torch.ones(img.size(0), device=device),
                    n_steps=step,
                    dt=self.dt_gibbs,
                    epsilon=self.epsilon_max
                )
                _, new_siren = self.task.sample(x_real_flow, gibbs_batch)
                new_imgs = [wandb.Image(Image.fromarray(x)) for x in new_siren]
                save_dict[f"pos_img_samples/{mode}/{step}"] = new_imgs
                
            # Negative samples
            x_neg_init = x_real_cd.clone().map(torch.randn_like)
            at_data_mask = torch.zeros(img.size(0), dtype=torch.bool, device=device)
            x_neg = self.gibbs_sampling_time_sweep(
                x_init=x_neg_init,
                at_data_mask=at_data_mask,
                n_steps=self.n_gibbs,
                dt=self.dt_gibbs
            )

            orig_siren, neg_siren = self.task.sample(x_real_flow, x_neg)
            neg_imgs = [wandb.Image(Image.fromarray(x)) for x in neg_siren]
            save_dict[f"neg_img_samples/{mode}"] = neg_imgs
            save_dict[f"orig_siren_samples/{mode}"] = [wandb.Image(Image.fromarray(x)) for x in orig_siren]

            # Log
            self.logger.experiment.log(save_dict, step=self.global_step)

        #### EMA model
        if isinstance(self.model, EMA):
            self.model.set_use_ema(False)

    def on_validation_epoch_end(self):
        if not getattr(self.train_cfg, 'fid_eval', False):
            print("Skipping FID evaluation as fid_eval is set to False.")
            self.log("FID/val", 400.0, prog_bar=True, on_epoch=True)
            return
        assert hasattr(self, 'real_images') and hasattr(self, 'gen_images'), "real_images and gen_images must be set in validation_step"
        assert len(self.real_images) > 0 and len(self.gen_images) > 0, "real_images and gen_images must not be empty"
        # Concatenate all images, converting from numpy to torch if needed
        def to_tensor_image(imgs):
            if isinstance(imgs[0], np.ndarray):
                out = torch.from_numpy(np.concatenate(imgs, axis=0))
            else:
                out = torch.cat(imgs, dim=0)

            if out.ndim == 3:  # (N, H, W)
                out = out.unsqueeze(1)  # (N, 1, H, W)
                out = out.repeat(1, 3, 1, 1)  # (N, 3, H, W)

            out = out.clamp(0, 255)
            return out.to(torch.uint8).cpu()

        MAX_IMAGES = 256
        real_imgs = to_tensor_image(self.real_images)[:MAX_IMAGES]
        gen_imgs = to_tensor_image(self.gen_images)[:MAX_IMAGES]
        img_shape = real_imgs.shape[1:]  # (C, H, W)
        # Compute FID (using torchmetrics or pytorch-fid)
        fid = FrechetInceptionDistance(feature=2048, input_img_size=img_shape).to(real_imgs.device)
        fid.update(gen_imgs, real=False)
        fid.update(real_imgs, real=True)
        fid_score = fid.compute()

        self.log("FID/val", fid_score, prog_bar=True, on_epoch=True)

        # Print FID score
        print(f"\nImage set size: {len(real_imgs)}")
        print(f"Validation FID score: {fid_score.item()}")

        # Clear lists for next epoch
        del real_imgs, gen_imgs
        self.real_images.clear()
        self.gen_images.clear()

    def test_step(self, batch, batch_idx, **kwargs: Any):
        kwargs.update({'is_test': True})
        self.validation_step(batch, batch_idx, **kwargs)

    def on_test_epoch_start(self):
        self.on_validation_epoch_start()  

    def on_test_epoch_end(self):
        self.on_validation_epoch_end()