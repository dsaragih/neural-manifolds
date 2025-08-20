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
from core.module.prelayer.latent_transformer import Param2Latent
from .cfm import CFM
from core.module.modules.encoder_D2N import AutoencoderKL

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

class AE_CFM(CFM):
    def __init__(self, config, **kwargs):
        ae_model = hydra.utils.instantiate(config.system.ae_model)
        input_dim = config.system.ae_model.in_dim
        try:
            input_noise = torch.randn((1, input_dim))
            latent_dim = ae_model.encode(input_noise).shape
            if len(latent_dim) == 3:
                config.system.model.arch.model.in_dim = latent_dim[-1] * latent_dim[-2]
            elif len(latent_dim) == 4:
                config.system.model.arch.model.in_dim = latent_dim[-1] * latent_dim[-2] * latent_dim[-3]
            print(f"Normal VAE")
        except:
            print(f"Autoencoder is graph based")
            config.system.model.arch.model.in_dim = config.system.ae_model.graph_embed_dim
        super(AE_CFM, self).__init__(config)
        print(f"The input dim is {config.system.model.arch.model.in_dim}")
        print("THE SAVING DIR IS", os.path.abspath(os.path.join(config.output_dir, config.system.name, 'ae_model.pth')))

        self.save_hyperparameters()
        if hasattr(config.system.ae_model, 'loss_fn'):
            self.loss_func = hydra.utils.instantiate(config.system.ae_model.loss_fn)
        else:
            self.loss_func = nn.MSELoss()
        self.ae_model = ae_model
        # If config.system.ae_model has a loss_fn, instantiate it
        if hasattr(config.system.ae_model, 'loss_fn'):
            self.loss_func = hydra.utils.instantiate(config.system.ae_model.loss_fn)
        else:
            self.loss_func = nn.MSELoss()
        self.split_epoch = self.train_cfg.split_epoch
        self.warmup_complete = False
        self.do_warmup = config.system.do_warmup
        self.base_config = config
        self.input_dim = input_dim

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

    # def ae_forward(self, batch, **kwargs):
    #     input, dec, posterior = self.ae_model(batch)
    #     loss = self.loss_func(input, dec, posterior)
    #     self.log('ae_loss', loss.cpu().detach().mean().item(), on_epoch=True, prog_bar=True, logger=True)
    #     return loss

    def training_step(self, batch, batch_idx, **kwargs):
        train_step_start_time = time.time()
        # print(f"Batch {batch_idx}: {batch}")
        cfm_optimizer, ae_optimizer = self.optimizers()
        if  self.current_epoch < self.split_epoch:
            loss = self.ae_forward(batch, **kwargs)
            ae_optimizer.zero_grad()
            self.manual_backward(loss)
            ae_optimizer.step()
            self.log('ae_train_step_time', time.time() - train_step_start_time)
        else:
            # if self.do_warmup and not self.warmup_complete:
            #     print('\nWarmup start')
            #     warmup_start_time = time.time()
            #     self.warmup()
            #     self.log('warmup_time', time.time() - warmup_start_time)
            #     self.warmup_complete = True
            #     print('\nWarmup complete')
            loss = self.forward(batch, **kwargs)
            cfm_optimizer.zero_grad()
            self.manual_backward(loss)
            cfm_optimizer.step()
            self.log('generative_train_step_time', time.time() - train_step_start_time)

        if hasattr(self, 'lr_scheduler'):
            self.lr_scheduler.step()
        return {'loss': loss}

    def on_train_end(self):
        torch.save(self.ae_model.state_dict(), os.path.abspath(os.path.join(self.base_config.output_dir, self.base_config.system.name, 'ae_model.pth')))
        torch.save(self.model.model.state_dict(), os.path.abspath(os.path.join(self.base_config.output_dir, self.base_config.system.name, f'generative.pth')))


    def warmup(self):
        data = self.task.param_data.pdata
        num_epochs = 10
        dataloader = DataLoader(CustomDataset(data), batch_size=32, shuffle=True)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        for epoch in range(num_epochs):
            cumul_loss = 0 
            for i, (batch, next_batch) in enumerate(dataloader):
                if batch is None:
                    continue
                batch, next_batch = self.pre_process(batch.to(device)), self.pre_process(next_batch.to(device))
                ret = self.model(torch.tensor([i/self.task.cfg.save_num_model] * batch.shape[0]).to(batch.device), batch)
                loss = self.loss_func(ret, next_batch - batch)
                self.log('warmup_loss', loss.item())
                cumul_loss += loss.item()
                self.warmup_optimizer.zero_grad()
                self.manual_backward(loss)
                self.warmup_optimizer.step()
            print(f'Warmup epoch {epoch+1}/{num_epochs}, warmup train loss: {cumul_loss/(data.shape[0]-1)}')



    def pre_process(self, batch):
        latent = self.ae_model.encode(batch)
        self.latent_shape = latent.shape[-len(latent.shape) + 1:]
        return latent

    def post_process(self, outputs):
        outputs = outputs.reshape(-1, *self.latent_shape)
        return self.ae_model.decode(outputs)
    
    def validation_step(self, batch, batch_idx, **kwargs: Any):
        val_split = self.validation_batch_size
        if self.current_epoch < self.split_epoch:
            valid_step_start_time = time.time()
            # todo
            if type(batch) == torch.Tensor:
                good_param = batch[:val_split]
            else:
                print(f"Batch is {batch}")
                print(f"shape is {batch.pdata.shape}")
                good_param = batch.pdata[:val_split]
                print(f"good_param shape: {good_param.shape}")

            input_accs = []
            for i, param in enumerate(good_param):
            #     # print(param)
                
                acc, test_loss, output_list = self.task_func(param)
            #     print(acc, test_loss)
            #     model_params = torch.empty_like(param)
            #     tot_params = 0
            #     for n, p in self.task.model.named_parameters():
            #         model_params[tot_params:tot_params+p.view(-1).shape[0]] = p.flatten()
            #         tot_params += p.view(-1).shape[0]
            #     assert torch.equal(model_params, param), "model_params and param are not equal"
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
            ae_params = self.ae_model.decode(latent)
            ae_params = ae_params.cpu()[:val_split]
            for i, param in enumerate(ae_params):
                param = param.to(self.device)
                acc, test_loss, output_list = self.task_func(param)
                # print("Accuracsy and loss in ae_cfm.py:",acc, test_loss)
                # model_params = torch.empty_like(param)
                # tot_params = 0
                # for n, p in self.task.model.named_parameters():
                #     model_params[tot_params:tot_params+p.view(-1).shape[0]] = p.flatten()
                #     tot_params += p.view(-1).shape[0]
                # print(model_params)
                # print(param)
                ae_rec_accs.append(acc)

            best_ae = max(ae_rec_accs)
            print(f'AE reconstruction models accuracy:{ae_rec_accs}')
            print(f'AE reconstruction models best accuracy:{best_ae}')
            print('---------------------------------')
            self.log('ae_acc', best_ae)
            self.log('best_g_acc', 0.0)
            self.log('ae_valid_step_time', time.time() - valid_step_start_time)
        else:
            dict = super(AE_CFM, self).validation_step(batch, batch_idx, **kwargs)
            self.log('ae_acc', 94.3)
            self.log('ae_loss', 0 )
            return dict

    
    def configure_optimizers(self):
        ae_parmas = self.ae_model.parameters()
        cfm_params = self.model.parameters()
        warmup_params = self.model.parameters()

        self.cfm_optimizer = hydra.utils.instantiate(self.train_cfg.optimizer, cfm_params)
        self.ae_optimizer = hydra.utils.instantiate(self.train_cfg.optimizer, ae_parmas)
        self.warmup_optimizer = hydra.utils.instantiate(self.train_cfg.optimizer, warmup_params)

        if 'lr_scheduler' in self.train_cfg and self.train_cfg.lr_scheduler is not None:
            self.lr_scheduler = hydra.utils.instantiate(self.train_cfg.lr_scheduler)

        return self.cfm_optimizer, self.ae_optimizer