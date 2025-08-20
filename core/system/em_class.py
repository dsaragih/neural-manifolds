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
from core.data.nfn_data import network_spec_from_wsfeat, WeightSpaceFeatures, combine_two_wsfeats, params_to_state_dicts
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

class EM_CFTask(EM):
    def __init__(self, config, **kwargs):
        super(EM_CFTask, self).__init__(config)

    def build_model(self):
        # Model built during setup
        pass

    def setup(self, stage: str):
        spec = network_spec_from_wsfeat(
            WeightSpaceFeatures(*next(iter(self.trainer.datamodule.train_dataloader()))[0]).to("cpu"),
            set_all_dims=True
        )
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

    
    def training_step(self, batch, batch_idx):
        x_real_flow, x_real_cd, x0_flow = batch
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
            x_real_cd=x_real_cd
        )
        self.manual_backward(loss)

        if self.grad_clip > 0:
            self.clip_gradients(opt, self.grad_clip, gradient_clip_algorithm="norm")

        opt.step()
        if batch_idx == 0:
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

    def on_validation_epoch_end(self):
        pass

    def validation_step(self, batch, batch_idx, **kwargs: Any):
        mode = 'test' if kwargs.get('is_test', False) else 'val'

        #### EMA model
        if isinstance(self.model, EMA):
            self.model.set_use_ema(True)

        x_real_flow, x_real_cd, x0_flow = batch
        device = self.device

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
            # steps_to_save = t_span[::save_every_idx]
            traj = self.euler_solver(torch_wrapper(self.model_velocity), x0_flow, t_span)  # list (T) of tensors (B, dim)

        train_layer = self.trainer.datamodule.get_train_layer()
        param_batch = params_to_state_dicts(train_layer, traj[-1])  # Last time step
        accs, losses = [], []
        for j in range(len(param_batch)):
            param = extract_flattened_params_from_sd(param_batch[j], train_layer)
            acc, test_loss, output_list = self.task_func(param)
            accs.append(acc)
            losses.append(test_loss)

        #### EMA model
        if isinstance(self.model, EMA):
            self.model.set_use_ema(False)

        best_acc = np.max(accs)
        print('\n')
        print("generated models accuracy:", accs)
        print("generated models mean accuracy:", np.mean(accs))
        print("generated models accuracy std:", np.std(accs))
        print("generated models best accuracy:", best_acc)
        self.log(f'best_g_acc/{mode}', best_acc)
        self.log(f'mean_g_acc/{mode}', np.mean(accs).item())
        self.log(f'med_g_acc/{mode}', np.median(accs).item())
        return {'best_g_acc': best_acc, 'mean_g_acc': np.mean(accs).item(), 'med_g_acc': np.median(accs).item()}


    def test_step(self, batch, batch_idx, **kwargs: Any):
        kwargs.update({'is_test': True})
        self.validation_step(batch, batch_idx, **kwargs)