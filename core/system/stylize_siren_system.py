import os

import hydra
import torch
import wandb
from PIL import Image

from core.data.nfn_data import network_spec_from_wsfeat, WeightSpaceFeatures
from core.module.modules.siren_utils import unprocess_img_arr

from .base import BaseSystem



class StylizeSirenSystem(BaseSystem):
    def __init__(self, cfg):
        super().__init__(cfg)
        # print(cfg)

    def forward(self, params):
        delta = self.nfnet(params)
        return params + delta

    def setup(self, stage=None):
        spec = network_spec_from_wsfeat(
            WeightSpaceFeatures(*next(iter(self.trainer.datamodule.train_dataloader()))[0]).to("cpu"),
            set_all_dims=True
        )
        self.nfnet = hydra.utils.instantiate(self.model_cfg, spec)

    def training_step(self, batch, batch_idx):
        wts_and_bs, img, _ = batch
        params = WeightSpaceFeatures(*wts_and_bs).to(self.device)
        img = img.to(self.device)
        new_params = self(params)
        recon_loss = self.task.get_recon_loss(new_params, img)

        opt = self.optimizers()
        opt.zero_grad()
        self.manual_backward(recon_loss)
        opt.step()
        self.log("recon_loss/train", recon_loss.item(), prog_bar=True, on_step=True, on_epoch=False)
        # Step the scheduler
        scheduler = self.lr_schedulers()
        scheduler.step()
        return recon_loss
    
    @torch.no_grad()
    def log_samples(self, mode='val'):
        loader = self.trainer.datamodule.val_dataloader() if mode == 'val' else self.trainer.datamodule.test_dataloader()

        # Sample images for logging
        self.nfnet.eval()
        wts_and_bs, true_img, _ = next(iter(loader))
        params = WeightSpaceFeatures(*wts_and_bs).to(self.device)
        delta = self.nfnet(params)
        orig_siren, new_siren = self.task.sample(params, params + delta)
        true_img = unprocess_img_arr(true_img.cpu().numpy())

        # Convert arrays to wandb.Image
        orig_imgs = [wandb.Image(Image.fromarray(x)) for x in orig_siren]
        new_imgs = [wandb.Image(Image.fromarray(x)) for x in new_siren]
        true_imgs = [wandb.Image(Image.fromarray(x)) for x in true_img]

        # Log to wandb using the logger's experiment object
        self.logger.experiment.log({
            f"orig_siren_samples/{mode}": orig_imgs,
            f"new_siren_samples/{mode}": new_imgs,
            f"true_img_samples/{mode}": true_imgs,
        })

    def validation_step(self, batch, batch_idx):
        wts_and_bs, img, _ = batch
        params = WeightSpaceFeatures(*wts_and_bs).to(self.device)
        img = img.to(self.device)
        new_params = self(params)
        recon_loss = self.task.get_recon_loss(new_params, img)
        self.log("recon_loss/val", recon_loss, prog_bar=True, on_epoch=True, on_step=False, batch_size=img.shape[0])
        if batch_idx == 0:
            self.log_samples()
        return recon_loss

    def test_step(self, batch, batch_idx):
        wts_and_bs, img, _ = batch
        params = WeightSpaceFeatures(*wts_and_bs).to(self.device)
        img = img.to(self.device)
        new_params = self(params)
        recon_loss = self.task.get_recon_loss(new_params, img)
        self.log("recon_loss/test", recon_loss, prog_bar=True, on_epoch=True, on_step=False, batch_size=img.shape[0])
        if batch_idx == 0:
            self.log_samples()
        return recon_loss

    def configure_optimizers(self):
        opt = hydra.utils.instantiate(self.train_cfg.optimizer, self.nfnet.parameters())
        sched = hydra.utils.call(self.train_cfg.scheduler, optimizer=opt)
        return [opt], [sched]

