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
from torchdyn.core import NeuralODE
import os

from torchcfm.conditional_flow_matching import *
from torchcfm.models.models import *
from torchcfm.utils import *
import time


class torch_wrapper(torch.nn.Module):
    """Wraps model to torchdyn compatible format."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, t, x, *args, **kwargs):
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

class MMFM_direct(BaseSystem):
    def __init__(self, config, **kwargs):
        super(MMFM_direct, self).__init__(config)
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
        # 100, 1, 10853
        batch, timepoints = batch
        # breakpoint()
        x1 = batch[:,-1,:]
        x1 = self.pre_process(x1)
        if self.sample_from == 'gaussian':
            x0 = self.sample_from_gassian(x1)
        elif self.sample_from == 'kaiming':
            # x0 = self.sample_from_kaiming_normal(x1)
            x0 = batch[:, 0, :]
            x0 = self.pre_process(x0)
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

    def test_wasserstein(self, batch):
        batch = self.pre_process(batch)

        node = NeuralODE(
            torch_wrapper(self.model), solver="euler", sensitivity="adjoint", atol=1e-4, rtol=1e-4
        )
        device = batch.device
        batch = batch.unsqueeze(1)

        traj_start_time = time.time()
        t_span = torch.tensor(self.trainer.datamodule.test_dataset.timestamps.mean(0)).to(device)
        data_t = self.trainer.datamodule.test_dataset.T  # Number of time steps in the data
        with torch.no_grad():
            traj = node.trajectory(
                batch.to(device),
                t_span=t_span,
            )
        print(f"Trajectory time: {time.time() - traj_start_time:.4f} seconds")

        rescaled_traj = self.post_process(traj.detach().permute(1, 0, *range(2, traj.ndim)), is_traj=True).permute(1, 0, *range(2, traj.ndim))
        # rescaled_traj = rescaled_traj.reshape(-1, rescaled_traj.shape[-1])
        rescaled_traj = rescaled_traj.reshape(data_t, -1, rescaled_traj.shape[-1]).to(torch.float32)  # (T, batch_size, num_params)

        error_w_cumulative = self.trainer.datamodule.test_dataset.error_wasserstein_cumulative(
            rescaled_traj
        )
        print(
            f"Epoch {self.current_epoch} | Wasserstein error cumulative: {error_w_cumulative}"
        )

        # Save as numpy array
        np.save(
            os.path.abspath(os.path.join(self.base_config.output_dir, self.base_config.system.name, f"w1_cumulative.npy")),
            error_w_cumulative.cpu().numpy()
        )

    def validation_step(self, batch, batch_idx, **kwargs):
        batch = self.pre_process(batch)

        node = NeuralODE(
            torch_wrapper(self.model), solver="euler", sensitivity="adjoint", atol=1e-4, rtol=1e-4
        )
        device = batch.device
        batch = batch.unsqueeze(1) 

        traj_start_time = time.time()
        with torch.no_grad():
            traj = node.trajectory(
                batch.to(device),
                t_span=torch.linspace(0, 1, self.num_timesteps).to(device),
            )
        print(f"Trajectory time: {time.time() - traj_start_time:.4f} seconds")
        self.log('generative_valid_step_time', time.time() - traj_start_time)

        num_traj_eval = getattr(self.config.train, "num_traj_eval", 1)
        if not kwargs.get('is_test', False):
            num_traj_eval = 1
        if num_traj_eval > 1:
            param_idxs = torch.linspace(0, traj.shape[0] - 1, num_traj_eval).long()
            params = traj[param_idxs]
        else:
            params = traj[-1].unsqueeze(0)

        accs = []
        losses = []
        task_func_times = []
        params = self.post_process(params.permute(1, 0, 2, 3))
        # (batch_size, num_eval, 1, num_features)  
        for i in range(params.shape[0]):
            param_batch = params[i].to(device)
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
        print(f"Accuracies shape: {accs.shape}, Losses shape: {losses.shape}")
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

        best_acc = np.max(accs)
        print("generated models accuracy:", accs)
        print("generated models mean accuracy:", np.mean(accs))
        print("generated models accuracy std:", np.std(accs))
        print("generated models best accuracy:", best_acc)
        self.log('best_g_acc', best_acc)
        self.log('mean_g_acc', np.mean(accs).item())
        self.log('med_g_acc', np.median(accs).item())
        return {'best_g_acc': best_acc, 'mean_g_acc': np.mean(accs).item(), 'med_g_acc': np.median(accs).item()}

    def test_step(self, batch, batch_idx, **kwargs: Any):
        # Update kwargs with {is_test: True}
        kwargs.update({'is_test': True})
        self.validation_step(batch, batch_idx, **kwargs)
        # self.test_wasserstein(batch)

