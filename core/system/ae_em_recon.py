import torch
from typing import Any

from .em_recon import EM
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
from core.data.nfn_data import network_spec_from_wsfeat, WeightSpaceFeatures, combine_two_wsfeats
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



class AE_EM(EM):
    def __init__(self, config, **kwargs):
        super(AE_EM, self).__init__(config)
        
        self.use_ae = getattr(self.config, "use_ae", False)
        self.split_step = self.train_cfg.get("split_step", 0)

    def build_model(self):
        # Model built during setup
        pass

    def setup(self, stage: str):
        spec = network_spec_from_wsfeat(
            WeightSpaceFeatures(*next(iter(self.trainer.datamodule.train_dataloader()))[0]).to("cpu"),
            set_all_dims=True
        )
        if self.use_ae:
            self.ae_model = hydra.utils.instantiate(self.config.ae_model, spec).to(self.device)
        # Check if the model config is for EMA
        if getattr(self.model_cfg, "arch", False) and getattr(self.model_cfg.arch, "_target_", "").endswith("EMA"):
            # Instantiate the inner model with spec
            model_cfg = self.model_cfg.arch.model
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
    
    def ae_forward(self, input, img):
        output, posterior = self.ae_model(input, sample_posterior=True)
        # loss = self.ae_model.loss(input, output, posterior)
        img_hat = self.task.sample_diffble(output)
        img_loss = torch.nn.functional.mse_loss(img_hat, img)
        loss = img_loss
        self.log("train/img_loss", img_loss.item(), prog_bar=True, on_step=True, on_epoch=False)
        self.log(
            "train/ae_loss",
            loss.cpu().detach().mean().item(),
            on_step=True,
            on_epoch=False,
            prog_bar=True,
            logger=True,
        )
        return loss

    
    def training_step(self, batch, batch_idx):
        x_real_flow, x_real_cd, img = batch
        opt, ae_opt = self.optimizers()

        if self.use_ae and self.global_step < self.split_step:
            x_real_flow = WeightSpaceFeatures(*x_real_flow).to(self.device)
            loss = self.ae_forward(x_real_flow, img)
            ae_opt.zero_grad()
            self.manual_backward(loss)      
            ae_opt.step()
            return loss

        x0_flow = self.task.get_initial_params(img.shape[0])
        # Param setup
        x_real_flow = WeightSpaceFeatures(*x_real_flow).to(self.device)
        x_real_cd = WeightSpaceFeatures(*x_real_cd).to(self.device)
        x0_flow = WeightSpaceFeatures(*x0_flow).to(self.device) * 0.1
        # x0_flow = x_real_flow.clone().map(torch.zeros_like)


        # Forward pass through the model
        loss, flow_loss, cd_loss, pos_energy, neg_energy = self.forward(
            x0_flow=x0_flow,
            x_real_flow=x_real_flow,
            x_real_cd=x_real_cd
        )
        opt.zero_grad()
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
        self.log("cd_loss/train", cd_loss.item(), prog_bar=True, on_step=True, on_epoch=False)
        self.log("pos_energy/train", pos_energy.mean().item(), prog_bar=True, on_step=True, on_epoch=False)
        self.log("neg_energy/train", neg_energy.mean().item(), prog_bar=True, on_step=True, on_epoch=False)

        return loss


    def on_validation_epoch_start(self):
        self.real_images = []
        self.gen_images = []
        return

    def ae_validation_step(self, batch, batch_idx, **kwargs: Any):
        x_real_flow, x_real_cd, img = batch
        x_real_flow = WeightSpaceFeatures(*x_real_flow).to(self.device)
        out, _ = self.ae_model(x_real_flow)

        orig_siren, new_siren = self.task.sample(x_real_flow, out)
        self.real_images.append(unprocess_img_arr(img.cpu().numpy()))
        self.gen_images.append(new_siren)
        
        if batch_idx == 0:
            save_dict = {}
            save_dict[f"orig_siren_samples/ae_val"] = [wandb.Image(Image.fromarray(x)) for x in orig_siren]
            save_dict[f"new_siren_samples/ae_val"] = [wandb.Image(Image.fromarray(x)) for x in new_siren]

            self.logger.experiment.log(save_dict, step=self.global_step)

    def validation_step(self, batch, batch_idx, **kwargs: Any):
        mode = 'test' if kwargs.get('is_test', False) else 'val'

        if self.use_ae and self.global_step < self.split_step:
            return self.ae_validation_step(batch, batch_idx, **kwargs)

        #### EMA model
        if isinstance(self.model, EMA):
            self.model.set_use_ema(True)

        x_real_flow, x_real_cd, img = batch
        device = img.device
        x0_flow = self.task.get_initial_params(img.shape[0])

        # Param setup
        x_real_flow = WeightSpaceFeatures(*x_real_flow).to(device)
        x_real_cd = WeightSpaceFeatures(*x_real_cd).to(device)
        x0_flow = WeightSpaceFeatures(*x0_flow).to(device) * 0.1
        # x0_flow = x_real_flow.clone().map(torch.zeros_like)

        dt = self.config.sample_dt
        save_every = self.config.save_every_dt
        save_every_idx = int(save_every / dt)
        # Sample from the model
        with torch.no_grad():
            # Sample times = 0 to 3.0
            t_span = torch.arange(0, self.config.sample_time + dt, dt, device=device)
            steps_to_save = t_span[::save_every_idx]
            traj = self.euler_solver(torch_wrapper(self.model_velocity), x0_flow, t_span)  # list (T) of tensors (B, dim)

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
                new_params = traj[i]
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


    def configure_optimizers(self):
        ae_parmas = self.ae_model.parameters()
        params = self.model.parameters()

        self.optimizer = hydra.utils.instantiate(self.train_cfg.optimizer, params)
        self.ae_optimizer = hydra.utils.instantiate(self.train_cfg.ae_optimizer, ae_parmas)

        if 'lr_scheduler' in self.train_cfg and self.train_cfg.lr_scheduler is not None:
            self.lr_scheduler = hydra.utils.instantiate(self.train_cfg.lr_scheduler, optimizer=self.optimizer)

        return self.optimizer, self.ae_optimizer