import pdb

import hydra.utils
import pytorch_lightning as pl
import torch
from typing import Any
import numpy as np
import torch.nn as nn

from .base import BaseSystem
from core.utils.ddpm import *
from core.utils.utils import *
from core.module.prelayer.latent_transformer import Param2Latent
from torchdyn.core import NeuralODE

from torchcfm.conditional_flow_matching import *
from torchcfm.models.models import *
from torchcfm.utils import *
import time
# from conditional_flow_matching import *
# from optimal_transport import *



class torch_wrapper(torch.nn.Module):
    """Wraps model to torchdyn compatible format."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, t, x, *args, **kwargs):
        # print("SHAPES", t.shape, x.shape)
        return self.model(t.repeat(x.shape[0]), x)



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

class CFM(BaseSystem):
    def __init__(self, config, **kwargs):
        super(CFM, self).__init__(config)
        self.save_hyperparameters()
        self.sigma = config.system.sigma
        self.validation_batch_size = config.system.validation_batch_size
        self.test_batch_size = config.system.test_batch_size
        self.sample_from = config.system.sample_from
        self.num_timesteps = config.system.num_timesteps
        # self.net = config.net
    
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
    
    # def sample_from_unif(self, batch):
    #     return torch.

    def forward(self, batch, **kwargs):

        '''
        t, xt, ut, eps
        '''
        batch = self.pre_process(batch)
        x1 = batch
        if self.sample_from == 'gaussian':
            x0 = self.sample_from_gassian(x1)
        elif self.sample_from == 'kaiming':
            x0 = self.sample_from_kaiming_normal(x1)
        else:
            raise ValueError("sample_from should be either 'gaussian' or 'kaiming'")
        # t = torch.rand(x0.shape[0]).type_as(x0)
        # xt = self.sample_xt(x0, x1, t, self.sample_noise_like(x0))
        # ut = self.compute_conditional_flow(x0, x1, t, xt)
        t, xt, ut = self.sample_location_and_conditional_flow(x0, x1)
        vt = self.model(t, xt)
        loss = torch.mean((vt - ut) ** 2)

        self.log('train_loss', loss)

        return loss
    
    def pre_process(self, batch):
        if hasattr(self, 'data_transform') and self.data_transform is not None:
            batch = self.data_transform.pre_process(batch)
        return batch
    
    def post_process(self, outputs):
        if hasattr(self, 'data_transform') and self.data_transform is not None:
            outputs = self.data_transform.post_process(outputs)
        return outputs
    
    # def validation_step(self, batch, batch_idx, **kwargs: Any):
    #     batch = self.pre_process(batch)

    #     x1 = batch
    #     x0 = self.sample_from_gassian(x1)
    #     t = torch.rand(x0.shape[0]).type_as(x0)
    #     print(t.shape, x0.shape, x1.shape)
    #     xt = self.sample_xt(x0, x1, t, self.sample_noise_like(x0))
    #     ut = self.compute_conditional_flow(x0, x1, t, xt)
        
    #     # Debug prints to inspect shapes
    #     print(f"xt shape: {xt.shape}")
    #     print(f"t shape: {t.shape}")
    #     print(f"t[:, None, None] shape: {t[:, None].shape}")

    #     # t_expanded = t[:, None].expand(-1, xt.size(1)).unsqueeze(-1)
    #     # vt = self.model(torch.cat([xt, t_expanded], dim=-1))
    #     vt = self.model(xt, t)
    #     loss = torch.mean((vt - ut) ** 2)

    #     return loss 

    # def validation_step(self, batch, batch_idx, **kwargs: Any):
    #     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #     if hasattr(self, 'input_dim'):
    #         batch = torch.nn.init.kaiming_normal_(torch.empty(self.validation_batch_size, self.input_dim)).to(device)
    #     else:
    #         batch = torch.nn.init.kaiming_normal_(torch.empty((self.validation_batch_size, *batch.shape[1:]))).to(device)

    #     batch = self.pre_process(batch)

    #     node = NeuralODE(
    #         torch_wrapper(self.model), solver="euler", sensitivity="adjoint", atol=1e-4, rtol=1e-4
    #     )
    #     # shape = (self.validation_batch_size, 1, batch.shape[1] * batch.shape[2])
    #     # device = batch.device
    #     # batch = torch.randn(shape, dtype=torch.float32)
    #     # print("DEVICE:", device)

    #     traj_start_time = time.time()
    #     with torch.no_grad():
    #         traj = node.trajectory(
    #             batch.to(device),
    #             t_span=torch.linspace(0, 1, self.num_timesteps),
    #         )
    #     self.log('generative_valid_step_time', time.time() - traj_start_time)

    #     outputs = traj[-1]
    #     # print("SHAPES", outputs.shape, batch.shape, batch_orig_shape)

    #     params = self.post_process(outputs)
    #     params = params.cpu()
    #     # print("SHAPES 2.0", params.shape, batch.shape, batch_orig_shape)

    #     accs = []
    #     task_func_times = []
    #     for i in range(params.shape[0]):
    #         param = params[i].to(device)
    #         task_func_start_time = time.time()
    #         acc, test_loss, output_list = self.task_func(param)
    #         task_func_times.append(time.time() - task_func_start_time)
    #         accs.append(acc)
    #     self.log('task_func_time', sum(task_func_times)/len(task_func_times))

    #     best_acc = np.max(accs)
    #     print("generated models accuracy:", accs)
    #     print("generated models mean accuracy:", np.mean(accs))
    #     print("generated models best accuracy:", best_acc)
    #     self.log('best_g_acc', best_acc)
    #     self.log('mean_g_acc', np.mean(accs).item())
    #     self.log('med_g_acc', np.median(accs).item())
    #     return {'best_g_acc': best_acc, 'mean_g_acc': np.mean(accs).item(), 'med_g_acc': np.median(accs).item()}



    def validation_step(self, batch, batch_idx, **kwargs: Any):
        batch = self.pre_process(batch)

        node = NeuralODE(
            torch_wrapper(self.model), solver="dopri5", sensitivity="adjoint", atol=1e-4, rtol=1e-4
        )
        shape = (self.validation_batch_size, 1, int(torch.prod(torch.tensor(batch.shape[1:]))))
        device = batch.device
        batch = torch.randn(shape, dtype=torch.float32)
        # print("DEVICE:", device)

        traj_start_time = time.time()
        with torch.no_grad():
            traj = node.trajectory(
                batch.to(device),
                t_span=torch.linspace(0, 1, self.num_timesteps),
            )
        self.log('generative_valid_step_time', time.time() - traj_start_time)

        outputs = traj[-1]
        # print("SHAPES", outputs.shape, batch.shape, batch_orig_shape)
        
        params = self.post_process(outputs)
        params = params.cpu()
        # print("SHAPES 2.0", params.shape, batch.shape, batch_orig_shape)

        accs = []
        task_func_times = []
        for i in range(params.shape[0]):
            param = params[i].to(device)
            task_func_start_time = time.time()
            acc, test_loss, output_list = self.task_func(param)
            task_func_times.append(time.time() - task_func_start_time)
            accs.append(acc)
        self.log('task_func_time', sum(task_func_times)/len(task_func_times))

        best_acc = np.max(accs)
        print("generated models accuracy:", accs)
        print("generated models mean accuracy:", np.mean(accs))
        print("generated models best accuracy:", best_acc)
        self.log('best_g_acc', best_acc)
        self.log('mean_g_acc', np.mean(accs).item())
        self.log('med_g_acc', np.median(accs).item())
        return {'best_g_acc': best_acc, 'mean_g_acc': np.mean(accs).item(), 'med_g_acc': np.median(accs).item()}


    def test_step(self, batch, batch_idx, **kwargs: Any):
        device = batch.device
        # if hasattr(self, 'input_dim'):
        #     batch = torch.nn.init.kaiming_normal_(torch.empty(self.test_batch_size, self.input_dim)).to(device)
        # else:
        #     batch = torch.nn.init.kaiming_normal_(torch.empty((self.test_batch_size, *batch.shape[1:]))).to(device)

        # # batch = torch.nn.init.kaiming_normal_(torch.empty(batch.shape)).to(device)

        # batch = self.pre_process(batch)

        # using a solver other than euler results in much longer inference times

        generative_start_time = time.time()
        out = eval_vectorfield(self.input_dim, self.ae_model, self.model, self.num_timesteps, device, batch_size=self.test_batch_size, node=None, detach_at=0.4)
        generative_time = time.time() - generative_start_time
        print("generative time", generative_time)
        print("-"*100)
        print("\n\n")
        # print('trajectory time', traj_time)
        return {'best_g_acc':90, 'generative time':generative_time}

    def test_step2(self, batch, batch_idx, **kwargs: Any):
        device = batch.device
        if hasattr(self, 'input_dim'):
            batch = torch.nn.init.kaiming_normal_(torch.empty(self.test_batch_size, self.input_dim)).to(device)
        else:
            batch = torch.nn.init.kaiming_normal_(torch.empty((self.test_batch_size, *batch.shape[1:]))).to(device)

        # batch = torch.nn.init.kaiming_normal_(torch.empty(batch.shape)).to(device)

        batch = self.pre_process(batch)

        # using a solver other than euler results in much longer inference times

        generative_start_time = time.time()
        batch_orig_shape = batch.shape
        node = NeuralODE(
            torch_wrapper(self.model), solver="euler", sensitivity="adjoint", atol=1e-4, rtol=1e-4
        ).to(device)
        node_setup_time = time.time() - generative_start_time
        
        # shape = (self.test_batch_size, 1, batch.shape[1] * batch.shape[2])
        # device = batch.device
        # batch = torch.randn(shape, dtype=torch.float32)

        # print("DEVICE:", device)

        traj_start_time = time.time()
        with torch.no_grad():
            traj = node.trajectory(
                batch,
                t_span=torch.linspace(0, 1, self.num_timesteps).to(device),
            )
        traj_time = time.time() - traj_start_time
        # self.log('trajectory time', traj_time)
        
        

        outputs = traj[-1]
        # print("SHAPES", outputs.shape, batch.shape, batch_orig_shape)
        generative_time = time.time() - generative_start_time
        print("generative time", generative_time)
        print('trajectory time', traj_time)
        print("node setup time",node_setup_time)
        return {'best_g_acc':90, 'generative time':generative_time}
    
        
        params = self.post_process(outputs)
        params = params.cpu()
        print("SHAPES 2.0", params.shape, batch.shape, batch_orig_shape)

        accs = []

        task_func_times = []
        for i in range(params.shape[0]):
            param = params[i].to(device)
            task_func_start_time = time.time()
            acc, test_loss, output_list = self.task_func(param)
            task_func_times.append(time.time() - task_func_start_time)
            accs.append(acc)
        self.log('task_func_time', sum(task_func_times)/len(task_func_times))
        best_acc = np.max(accs)
        print("generated models accuracy:", accs)
        print("generated models mean accuracy:", np.mean(accs))
        print("generated models best accuracy:", best_acc)
        print("generated models median accuracy:", np.median(accs))
        print("generative time", generative_time)
        print('trajectory time', traj_time)
        print("node setup time",node_setup_time)
        self.log('best_g_acc', best_acc)
        self.log('mean_g_acc', np.mean(accs).item())
        self.log('med_g_acc', np.median(accs).item())
        return {'best_g_acc': best_acc, 'mean_g_acc': np.mean(accs).item(), 'med_g_acc': np.median(accs).item(),
                "generative time":generative_time}

