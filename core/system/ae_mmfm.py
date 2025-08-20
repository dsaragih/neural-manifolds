import pdb

import hydra.utils
import pytorch_lightning as pl
import torch
from typing import Any
import numpy as np
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import time
from .base import BaseSystem
from core.utils.ddpm import *
from core.utils.utils import *
from .mmfm import MMFM
from core.module.modules.encoder import AutoencoderKL
import json
import traceback

class CustomDataset(Dataset):

    def __init__(self, data):
        self.data = data
    
    def __len__(self):
        return len(self.data) - 1
    
    def __getitem__(self, idx):
        if idx >= len(self.data) - 1:
            return None, None
        
        sample1, sample2= self.data[idx], self.data[idx + 1]
        if not isinstance(sample1, torch.Tensor):
            sample1 = torch.tensor(sample1, dtype=torch.float32)
        if not isinstance(sample2, torch.Tensor):
            sample2 = torch.tensor(sample2, dtype=torch.float32)
        return sample1, sample2

class AE_MMFM(MMFM):
    def __init__(self, config, **kwargs):
        self.use_ae = config.system.use_ae
        input_dim = config.system.ae_model.in_dim

        if self.use_ae:
            ae_model = hydra.utils.instantiate(config.system.ae_model)
            try:
                input_noise = torch.randn((1, input_dim))
                latent_dim = ae_model.encode(input_noise).shape
                config.system.model.arch.model.in_dim = int(torch.prod(torch.tensor(latent_dim[1:])))
                print(f"Normal VAE")
            except Exception as e:
                print(e)
                print(traceback.format_exc())
                print(f"Autoencoder is graph based")
                config.system.model.arch.model.in_dim = config.system.ae_model.graph_embed_dim

        super(AE_MMFM, self).__init__(config)

        self.save_hyperparameters()
        if hasattr(config.system.ae_model, 'loss_fn'):
            self.loss_func = hydra.utils.instantiate(config.system.ae_model.loss_fn)
        else:
            self.loss_func = nn.MSELoss()

        if self.use_ae:
            self.ae_model = ae_model
            self.ae_epochs = self.train_cfg.ae_epochs        
        else:
            self.ae_epochs = 0
        self.base_config = config
        self.normalize = getattr(config.task, 'normalize', False)
        if self.use_ae:
            self.use_pretrained_ae = getattr(config.system, 'use_pretrained_ae', False)
            if self.use_pretrained_ae:
                ae_state_dict = torch.load(config.system.pretrained_ae_model_path)
                self.ae_model.load_state_dict(state_dict=ae_state_dict)

        if getattr(config.system, 'use_pretrained_model', False):
            pretrained_model_path = config.system.pretrained_model_path
            print(f"Loading pretrained model from {pretrained_model_path}")
            self.model.load_state_dict(torch.load(pretrained_model_path, map_location=self.device))

        if not os.path.exists(os.path.abspath(os.path.join(self.base_config.output_dir, self.base_config.system.name))):
            os.makedirs(os.path.abspath(os.path.join(self.base_config.output_dir, self.base_config.system.name)))   

        with open(os.path.abspath(os.path.join(self.base_config.output_dir, self.base_config.system.name, 'validation_accs.json')), 'w') as f:
            json.dump([], f)   

    def setup(self, stage=None):
        if self.use_ae:
            if self.use_pretrained_ae:
                ae_state_dict = torch.load(self.base_config.system.pretrained_ae_model_path)
                self.ae_model.load_state_dict(state_dict=ae_state_dict)
            else:
                self.ae_model.to(self.device)
        self.model.to(self.device)
            
    def ae_forward(self, batch, ae_model, **kwargs):
        # TODO: If graph, decompose output: (input, dec, posterior)
        # Feed into loss as that.
        if isinstance(ae_model, AutoencoderKL):
            inputs, reconstructions, posteriors = ae_model(batch)
            # print("POST SHAPE:", posteriors.mean.shape)
            if type(inputs) != torch.Tensor:
                inputs = inputs.pdata
            loss = self.loss_func(inputs, reconstructions, posteriors)
        else:
            output = ae_model(batch)
            loss = self.loss_func(batch, output)
            self.log(
                "ae_loss",
                loss.cpu().detach().mean().item(),
                on_epoch=True,
                prog_bar=True,
                logger=True,
            )
        return loss

    # def ae_forward(self, batch, **kwargs):
    #     input, dec, posterior = self.ae_model(batch)
    #     loss = self.loss_func(input, dec, posterior)
    #     self.log('ae_loss', loss.cpu().detach().mean().item(), on_epoch=True, prog_bar=True, logger=True)
    #     return loss

    def training_step(self, batch, batch_idx, **kwargs):
        train_step_start_time = time.time()
        # print(f"Batch {batch_idx}: {batch}")
        # if self.use_ae:
        #     cfm_optimizer, ae_optimizer = self.optimizers()
        # else:
        #     cfm_optimizer = self.optimizers()
        if self.current_epoch < self.ae_epochs and not self.use_pretrained_ae:
            loss = self.ae_forward(batch, self.ae_model, **kwargs)
            self.log('ae_loss', loss.item())
            self.ae_optimizer.zero_grad()
            self.manual_backward(loss)
            self.ae_optimizer.step()
            if hasattr(self, 'ae_lr_scheduler'):
                if batch_idx == 0:
                    self.ae_lr_scheduler.step()
            self.log('ae_train_step_time', time.time() - train_step_start_time)
        else:
            # with torch.no_grad():
            #     x, timepoints = batch
            #     # x = x[:,-1,:]
            #     accs = []
            #     task_func_times = []
            #     for i in range(5):
            #         # param = x[i].to(batch.device)
            #         task_func_start_time = time.time()
            #         # acc, test_loss, output_list = self.task_func(param)
            #         print("SHAPE:", x.shape)
            #         acc, test_loss, output_list = self.task_func(x[i, 0])
            #         task_func_times.append(time.time() - task_func_start_time)
            #         accs.append(acc)
            #     self.log('task_func_time', sum(task_func_times)/len(task_func_times))

            #     best_acc = np.max(accs)
            #     print("generated models accuracy:", accs)
            #     print("generated models mean accuracy:", np.mean(accs))
            #     print("generated models best accuracy:", best_acc)


            loss = self.forward(batch, **kwargs)
            self.log('flow_loss', loss.item(), prog_bar=True)
            self.cfm_optimizer.zero_grad()
            self.manual_backward(loss)
            if self.train_cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.cfm_optimizer.param_groups[0]["params"],
                    self.train_cfg.grad_clip,
                )
            
            self.cfm_optimizer.step()
            if hasattr(self, 'cfm_lr_scheduler'):
                if batch_idx == 0:
                    self.cfm_lr_scheduler.step()
                self.log('cfm_lr', self.cfm_lr_scheduler.get_last_lr()[0], prog_bar=True)
            self.log('generative_train_step_time', time.time() - train_step_start_time)

        return {'loss': loss}

    def on_train_end(self):
        if self.use_ae:
            torch.save(self.ae_model.state_dict(), os.path.abspath(os.path.join(self.base_config.output_dir, self.base_config.system.name, 'ae_model.pth')))
        torch.save(self.model.model.state_dict(), os.path.abspath(os.path.join(self.base_config.output_dir, self.base_config.system.name, f'generative.pth')))


    def pre_process(self, batch, ae_model=None):
        if self.use_ae:
            if ae_model is None:
                ae_model = self.ae_model
            latent = ae_model.encode(batch)
            # self.latent_shape = latent.shape[-2:]
            self.latent_shape = latent.shape[-len(latent.shape) + 1:]
            return latent
        else:
            return batch

    def post_process(self, outputs, ae_model=None):
        if self.use_ae:
            if ae_model is None:
                ae_model = self.ae_model
            outputs = outputs.reshape(-1, *self.latent_shape)
            return ae_model.decode(outputs)
        elif self.normalize:
            # We must un-normalize the outputs
            if outputs.ndim == 2:
                outputs = self.trainer.datamodule.unnormalize(outputs)
            elif outputs.ndim >= 3:
                outputs = outputs.squeeze(-2)
                outputs = self.trainer.datamodule.unnormalize_traj(outputs)
            return outputs
        else:
            return outputs
    
    def validation_step(self, batch, batch_idx, **kwargs: Any):
        val_split = self.validation_batch_size
        if self.current_epoch < self.ae_epochs and not self.use_pretrained_ae:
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
                # acc, test_loss, output_list = self.task_func(batch[0].to(param.device))
                input_accs.append(acc)

            print("input model accuracy:{}".format(input_accs))
            good_param = batch.to(self.device)
            """
            AE MFM reconstruction parameters
            """
            print('---------------------------------')
            print('Validate AE MFM model')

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
            print(f'AE MFM reconstruction models accuracy:{ae_rec_accs}')
            print(f'AE MFM reconstruction models losses:{ae_rec_losses}')
            print(f'AE MFM reconstruction models recon errors:{ae_recon_errors}')
            print(f'AE MFM reconstruction models best accuracy:{best_ae}')
            print('---------------------------------')
            self.log('ae_acc', best_ae)
            self.log('best_g_acc', 0.0)
            self.log('ae_valid_step_time', time.time() - valid_step_start_time)

            with open(os.path.abspath(os.path.join(self.base_config.output_dir, self.base_config.system.name, 'validation_accs.json')), 'r+') as f:
                file = json.load(f)
                doc = {
                    'Epoch': self.current_epoch,
                    'Input Model Accuracies': input_accs,
                    'Reconstruction Accuracies': ae_rec_accs
                }
                f.seek(0)
                file.append(doc)
                json.dump(file, f, indent=4)
        else:
            dict = super(AE_MMFM, self).validation_step(batch, batch_idx, **kwargs)
            self.log('ae_acc', 94.3)
            self.log('ae_loss', 0 )
            return dict

    
    def configure_optimizers(self):
        if self.use_ae:
            ae_parmas = self.ae_model.parameters()
        cfm_params = self.model.parameters()

        self.cfm_optimizer = hydra.utils.instantiate(self.train_cfg.optimizer, cfm_params)

        if self.use_ae:
            self.ae_optimizer = hydra.utils.instantiate(self.train_cfg.ae_optimizer, ae_parmas)
        
        if self.use_ae:
            if 'ae_lr_scheduler' in self.train_cfg and self.train_cfg.ae_lr_scheduler is not None:
                self.ae_lr_scheduler = hydra.utils.instantiate(self.train_cfg.ae_lr_scheduler, optimizer=self.ae_optimizer)

        if 'cfm_lr_scheduler' in self.train_cfg and self.train_cfg.cfm_lr_scheduler is not None:
            self.cfm_lr_scheduler = hydra.utils.instantiate(self.train_cfg.cfm_lr_scheduler, optimizer=self.cfm_optimizer)

        if self.use_ae:
            return self.cfm_optimizer, self.ae_optimizer
        else:
            return self.cfm_optimizer