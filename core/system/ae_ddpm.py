import pdb

import hydra.utils
import pytorch_lightning as pl
import torch
from typing import Any
import numpy as np
import torch.nn as nn
import time
from .base import BaseSystem
from core.utils.ddpm import *
from core.utils.utils import *
from core.module.prelayer.latent_transformer import Param2Latent
from .ddpm import DDPM
from core.module.modules.encoder_D2N import AutoencoderKL

class AE_DDPM(DDPM):
    def __init__(self, config, **kwargs):
        self.use_ae = config.system.use_ae
        ae_model =  hydra.utils.instantiate(config.system.ae_model)
        input_dim = config.system.ae_model.in_dim
        if self.use_ae:
            try:
                input_noise = torch.randn((1, input_dim))
                latent_dim = ae_model.encode(input_noise).shape
                # if len(latent_dim) == 3:
                #     config.system.model.arch.model.in_dim = latent_dim[-1] * latent_dim[-2]
                # elif len(latent_dim) == 4:
                #     config.system.model.arch.model.in_dim = latent_dim[-1] * latent_dim[-2] * latent_dim[-3]
                print("Normal VAE")
            except:
                print(f"Autoencoder is graph based")
                config.system.model.arch.model.in_dim = config.system.ae_model.graph_embed_dim

        super(AE_DDPM, self).__init__(config)

        if self.use_ae and hasattr(ae_model, "loss"):
            self.loss_func = ae_model.loss
        else:
            self.loss_func = nn.MSELoss()
        self.normalize = getattr(config.task, 'normalize', False)
        if self.use_ae:
            self.ae_model = ae_model
            self.split_epoch = self.train_cfg.split_epoch
        else:
            self.ae_model = None
            self.split_epoch = 0
            self.latent_shape = None
        self.base_config = config

    def setup(self, stage=None):
        if self.use_ae:
            self.ae_model.to(self.device)
        self.model.to(self.device)

    def ae_forward(self, batch, **kwargs):
        # TODO: If graph, decompose output: (input, dec, posterior)
        # Feed into loss as that.
        if isinstance(self.ae_model, AutoencoderKL):
            inputs, reconstructions, posteriors = self.ae_model(batch)
            if type(inputs) != torch.Tensor:
                inputs = inputs.pdata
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

    def training_step(self, batch, batch_idx, **kwargs):
        train_step_start_time = time.time()
        ddpm_optimizer, ae_optimizer = self.optimizers()
        if  self.current_epoch < self.split_epoch:
            params, times =  batch
            ae_batch = params.reshape(-1, params.shape[-1])
            loss = self.ae_forward(ae_batch, **kwargs)
            ae_optimizer.zero_grad()
            self.manual_backward(loss)
            ae_optimizer.step()
            self.log('ae_train_step_time', time.time() - train_step_start_time)
        else:
            loss = self.forward(batch, **kwargs)
            ddpm_optimizer.zero_grad()
            self.manual_backward(loss)
            ddpm_optimizer.step()
            self.log('generative_train_step_time', time.time() - train_step_start_time)

        if hasattr(self, 'lr_scheduler') and self.current_epoch >= self.split_epoch:
            # Only step when training DDPM
            # MultiStep scheduler
            if isinstance(self.lr_scheduler, torch.optim.lr_scheduler.MultiStepLR):
                if batch_idx == 0:
                    # Only step the scheduler at the first batch of each epoch
                    self.lr_scheduler.step()
            else:
                self.lr_scheduler.step()
        # Log lr. Check ddpm / ae optimizer depending on epoch
        if self.current_epoch < self.split_epoch:
            self.log('lr', ae_optimizer.param_groups[0]['lr'], prog_bar=True, logger=True)
        else:
            self.log('lr', ddpm_optimizer.param_groups[0]['lr'], prog_bar=True, logger=True)
        return {'loss': loss}

    def pre_process(self, batch):
        if self.use_ae:
            latent =  self.ae_model.encode(batch)
            self.latent_shape = latent.shape[-len(latent.shape) + 1:]
            return latent
        else:
            return batch

    def post_process(self, outputs):
        if self.use_ae:
            outputs = outputs.reshape(-1, *self.latent_shape)
            return self.ae_model.decode(outputs)
        elif self.normalize:
            # We must un-normalize the outputs
            if outputs.ndim == 2:
                outputs = self.trainer.datamodule.unnormalize(outputs)
            elif outputs.ndim >= 3:
                outputs = outputs.squeeze()
                outputs = self.trainer.datamodule.unnormalize_traj(outputs)
            return outputs
        else:
            return outputs

    
    def validation_step(self, batch, batch_idx, **kwargs: Any):
        if self.current_epoch < self.split_epoch:
            valid_step_start_time = time.time()
            # # todo
            # if type(batch) == torch.Tensor:
            #     good_param = batch[:val_split]
            # else:
            #     print(f"Batch is {batch}")
            #     print(f"shape is {batch.pdata.shape}")
            #     good_param = batch.pdata[:val_split]
            #     print(f"good_param shape: {good_param.shape}")
            good_param = batch

            input_accs = []
            for i, param in enumerate(good_param):
                acc, test_loss, output_list = self.task_func(param)
                input_accs.append(acc)
            print("input model accuracy:{}".format(input_accs))
            good_param = batch.to(self.device)

            """
            AE reconstruction parameters
            """
            print('---------------------------------')
            print('Validate AE model')
            # good_param = torch.zeros_like(good_param)
            # print(good_param)
            ae_rec_accs = []
            latent = self.ae_model.encode(good_param)
            # print("latent shape:{}".format(latent.shape))
            ae_params = self.ae_model.decode(latent)
            # print("ae params shape:{}".format(ae_params.shape))
            ae_params = ae_params.cpu()
            for i, param in enumerate(ae_params):
                param = param.to(self.device)
                acc, test_loss, output_list = self.task_func(param)
                ae_rec_accs.append(acc)

            best_ae = max(ae_rec_accs)
            print(f'AE reconstruction models accuracy:{ae_rec_accs}')
            print(f'AE reconstruction models best accuracy:{best_ae}')
            print('---------------------------------')
            self.log('ae_acc', best_ae)
            self.log('best_g_acc', 0)
            self.log('ae_valid_step_time', time.time() - valid_step_start_time)
        else:
            dict = super(AE_DDPM, self).validation_step(batch, batch_idx, **kwargs)
            self.log('ae_acc', 94.3)
            self.log('ae_loss', 0 )
            return dict
    
    # def on_train_end(self):
    #     torch.save(self.ae_model.state_dict(), os.path.abspath(os.path.join(self.base_config.output_dir, self.base_config.system.name, 'ae_model.pth')))
    #     torch.save(self.model.model.state_dict(), os.path.abspath(os.path.join(self.base_config.output_dir, self.base_config.system.name, f'generative.pth')))

    def configure_optimizers(self, **kwargs):
        ddpm_params = self.model.parameters()
        self.ddpm_optimizer = hydra.utils.instantiate(self.train_cfg.optimizer, ddpm_params)

        if self.use_ae:
            ae_params = self.ae_model.parameters()
            self.ae_optimizer = hydra.utils.instantiate(self.train_cfg.ae_optimizer, ae_params)

        if 'lr_scheduler' in self.train_cfg and self.train_cfg.lr_scheduler is not None:
            self.lr_scheduler = hydra.utils.instantiate(self.train_cfg.lr_scheduler, optimizer=self.ddpm_optimizer)

        return self.ddpm_optimizer, self.ae_optimizer if self.use_ae else self.ddpm_optimizer