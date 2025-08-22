# from __init__ import systems
from typing import List
import hydra
import torch
import copy
import os
from collections import OrderedDict
import tqdm
import time
from torch.utils.tensorboard import SummaryWriter
import functools
import numpy as np
import sys
sys.path.append('/workspace/neural-manifolds')
from core.tasks import tasks
from core.utils.utils import partial_reverse_tomodel, get_cosine_schedule_with_warmup, extract_flattened_params_from_sd
from core.data.nfn_datasets import SmallCNNData
from core.data.nfn_data import network_spec_from_wsfeat, WeightSpaceFeatures, params_to_state_dicts, state_dict_to_tensors


from core.module.wrapper.ema import EMA
from omegaconf import DictConfig

DEBUG = False

def print_tensor_mem(tensor, name):
    if not DEBUG:
        return
    if tensor.is_cuda:
        size_mb = tensor.element_size() * tensor.nelement() / 1024**2
        print(f"{name}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}, size={size_mb:.2f} MB, device={tensor.device}")

def print_cuda_mem(msg=""):
    if not DEBUG:
        return
    allocated = torch.cuda.memory_allocated() / 1024**2
    reserved = torch.cuda.memory_reserved() / 1024**2
    print(f"{msg} Allocated: {allocated:.2f} MB, Reserved: {reserved:.2f} MB")

def zeroes_like_wsfeat(wsfeat: WeightSpaceFeatures) -> WeightSpaceFeatures:
    zeroed_weights = [torch.zeros_like(w) for w in wsfeat.weights]
    zeroed_biases = [torch.zeros_like(b) for b in wsfeat.biases]
    return WeightSpaceFeatures(zeroed_weights, zeroed_biases)

def get_classification_model(net, train_layer, wsfeat: WeightSpaceFeatures, copy_net=False):
    in_net = copy.deepcopy(net) if copy_net else net

    sds = params_to_state_dicts(train_layer, wsfeat)
    assert len(sds) == 1, "Only support single model state dict for now."
    params = extract_flattened_params_from_sd(sds[0], train_layer)
    model = partial_reverse_tomodel(params, in_net, train_layer)

    return model

def test_base_model_accuracy(net, loader, device, max_samples=1000):
    net.eval()
    net = net.to(device)
    total_acc = 0.0
    total_seen = 0
    with torch.no_grad():
        for i, (batch, target) in enumerate(loader):
            if total_seen >= max_samples:
                break
            batch, target = batch.to(device), target.to(device)
            target = target.to(torch.int64)
            preds = net(batch)
            preds = torch.max(preds, 1)[1]
            accuracy = preds.eq(target.view_as(preds)).sum().item() / loader.batch_size
            total_acc += accuracy
            total_seen += 1
    if total_seen == 0:
        print("No samples evaluated.")
    else:
        print(f"Initial accuracy: {total_acc / total_seen:.4f}")
        return total_acc / total_seen
    

class torch_wrapper(torch.nn.Module):
    """Wraps model to torchdyn compatible format."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, t, x, *args, **kwargs):
        assert type(x) is WeightSpaceFeatures, f"Input x must be of type WeightSpaceFeatures, it is {type(x)}"
        batch_size = x.batch_size
        t_repeated = t.repeat(batch_size)
        if batch_size == 1 and t_repeated.ndim == 0:
            t_repeated = t_repeated.unsqueeze(0)
        return self.model(t_repeated, x)
    
def alpha(t, device):
    if not torch.is_tensor(t):
        return torch.tensor([t]).to(device)
    else:
        return t.to(device)

def d_alpha(t, device):
    return torch.tensor([1]).to(device)

def beta(t, device):
    if not torch.is_tensor(t):
        return torch.tensor([1 - t]).to(device)
    else:
        return (1-t).to(device)

def d_beta(t, device):
    return torch.tensor([-1]).to(device)


def sigma(t, step_size, device):
    sys_sigma = 0.001
    return sys_sigma * torch.sqrt(2 / ((1 - t + step_size) * (t + step_size))).to(device)

class SGDUpdate:
    def __init__(self, lr, weight_decay, momentum):
        self.lr = lr
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.velocity = None

    def __call__(self, traj_batch: WeightSpaceFeatures, grads: WeightSpaceFeatures):
        if self.velocity is None:
            self.velocity = zeroes_like_wsfeat(traj_batch)
        self.velocity = self.momentum * self.velocity + grads
        update = self.lr * (self.weight_decay * traj_batch + self.velocity)
        return update


class FinetuneNFN:
    def __init__(self, cfg, eval_only=False):
        print(f"Creating FinetuneNFN with config: {cfg}")
        self.cfg = cfg
        self.eval_only = eval_only
        self.current_epoch = 0
        self.writer = SummaryWriter(log_dir=os.path.join(cfg.output_dir, cfg.tune.meta_learner.dataset + "_on_" + cfg.task.data.dataset))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ft_cfg = cfg.tune
        self.output_dir = cfg.output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        self.latent_shape = None
        self.ae_model = None

        task_cls = tasks[cfg.task.name]
        self.task = task_cls(cfg)
        self.weights_db = SmallCNNData(
            DictConfig({"data_root": cfg.task.param.data_root})
        )
        self.network_spec = network_spec_from_wsfeat(
            WeightSpaceFeatures(*next(iter(self.weights_db.train_dataloader()))[0]).to("cpu"),
            set_all_dims=True
        )

        generative_state_dict = torch.load(self.ft_cfg.meta_learner.generative_model_path, weights_only=False)
        if 'state_dict' in generative_state_dict:
            generative_state_dict = generative_state_dict['state_dict']
            generative_state_dict = {k.replace('model.ema.', '', 1): v for k, v in generative_state_dict.items() if k.startswith('model.ema.')}
        self.cfm_model : EMA = hydra.utils.instantiate(cfg.system.model.arch.model, self.network_spec)
        self.cfm_model.load_state_dict(state_dict=generative_state_dict)
        self.cfm_model_copy = copy.deepcopy(self.cfm_model).to(self.device)
        self.cfm_model_finetune = copy.deepcopy(self.cfm_model).to(self.device)
        del self.cfm_model

        try:
            self.net = torch.load(cfg.task.param.data_root, weights_only=False)['model'].to(self.device)
        except (FileNotFoundError, KeyError):
            self.net = hydra.utils.instantiate(cfg.task.model).model.to(self.device)

        self.train_layer = cfg.task.train_layer
        if self.train_layer == 'all':
            self.train_layer = [name for name, module in self.net.named_parameters()]

        total_params = sum(torch.numel(param) for name, param in self.net.named_parameters())
        print(f"Total number of parameters in the model: {total_params}")
        self.total_params = total_params
        
        self.train_loader = self.task.train_loader
        self.val_loader = self.task.test_loader
        self.max_train_samples = self.ft_cfg.tune.max_train_samples
        self.am_step_every_n_batches = getattr(self.ft_cfg.tune, 'am_step_every_n_batches', 1)
        self.pre_process_reward = SGDUpdate(
            lr=self.ft_cfg.adjoint_matching.reward_lr,
            weight_decay=self.ft_cfg.adjoint_matching.reward_weight_decay,
            momentum=self.ft_cfg.adjoint_matching.reward_momentum
        )
        self.deterministic = getattr(self.ft_cfg.tune, 'deterministic', False)
        print(f"Deterministic mode: {self.deterministic}")
        self.ema_value = None
        self.ema_alpha = getattr(self.ft_cfg.tune, 'ema_alpha', 0.99)

        self.net.eval()
        self.cfm_model_copy.eval()
        self.cfm_model_finetune.train()
        self.loss_fn = torch.nn.CrossEntropyLoss()
        self.meta_param_groups = [{'params': list(self.cfm_model_finetune.parameters())}]
        self.meta_optimizer = hydra.utils.instantiate(self.ft_cfg.tune.optimizer, params=self.cfm_model_finetune.parameters())
        self.step_size = self.cfg.tune.adjoint_matching.step_size
        self.am_batch_size = self.ft_cfg.adjoint_matching.m
        self.pad_to = -1
        self.init_weights_fn = functools.partial(self.get_init_weights, bs=self.am_batch_size, pad_to=self.pad_to)
        self.single_init_weights_fn = functools.partial(self.get_init_weights, bs=1, pad_to=self.pad_to)
        self.n_steps = int(self.cfg.system.sample_time // self.cfg.system.sample_dt)

        if self.ft_cfg.tune.scheduler.type == 'torch':
            # Set T_max only if it exists in the config
            if hasattr(self.ft_cfg.tune.scheduler.config, 'T_max'):
                self.ft_cfg.tune.scheduler.config.T_max = self.ft_cfg.tune.num_epochs * (self.ft_cfg.tune.max_train_samples // self.am_step_every_n_batches)
            self.meta_scheduler = hydra.utils.instantiate(self.ft_cfg.tune.scheduler.config, optimizer=self.meta_optimizer)
        elif self.ft_cfg.tune.scheduler.type == 'cosine_schedule_with_warmup':
            self.meta_scheduler = get_cosine_schedule_with_warmup(
                self.meta_optimizer,
                num_warmup_steps=self.ft_cfg.tune.scheduler.config.num_warmup_epochs,
                num_training_steps=self.ft_cfg.tune.num_epochs * (self.ft_cfg.tune.max_train_samples // self.am_step_every_n_batches),
                num_cycles=self.ft_cfg.tune.scheduler.config.num_cycles,
                min_lr=self.ft_cfg.tune.scheduler.config.min_lr
            )
        else:
            raise ValueError(f"Unknown scheduler type: {self.ft_cfg.tune.scheduler.type}")
        
    def ema_update(self, value, alpha=0.99):
        """Exponential moving average update."""
        if self.ema_value is None:
            self.ema_value = value
            return value
        self.ema_value = alpha * self.ema_value + (1 - alpha) * value
        return self.ema_value


    @torch.no_grad()
    def traj_solve(self, cfm_model_finetune, init_weights_fn) -> List[WeightSpaceFeatures]:
        trajectories = [init_weights_fn().to(self.device)]
        M = trajectories[-1].batch_size
        det_start = -1 if self.deterministic else 0.9999
        epsilon = trajectories[-1].clone().map(torch.randn_like)

        t = torch.tensor([self.step_size]).to(self.device)
        # Trajectories final shape: len(num_timesteps), el shape (m, *dim)
        while t < 0.9999:
            if t + self.step_size >= det_start:
                # Noiseless update on the last step
                next_traj = trajectories[-1] + self.step_size * cfm_model_finetune(t.repeat(M), trajectories[-1].to(self.device))
            else:
                next_traj = trajectories[-1] + self.step_size * (2 * cfm_model_finetune(t.repeat(M), trajectories[-1].to(self.device)) - d_alpha(t, self.device) * trajectories[-1] / alpha(t, self.device)) + torch.sqrt(torch.tensor([self.step_size]).to(self.device)) * sigma(t, self.step_size, self.device) * epsilon

            # next_traj[:, self.total_params:] = 0.0  # Zero out the padding part
            trajectories.append(next_traj)
            t += self.step_size

        return [traj.detach().cpu() for traj in trajectories]

    @staticmethod
    def euler_solver(model_fn, x0, t_span):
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

    @torch.no_grad()
    def _eval_vectorfield(self, cfm_model, init_weights_fn, return_traj=False) -> WeightSpaceFeatures:
        init_weights = init_weights_fn().to(self.device)

        traj_start = time.time()
        
        traj = self.euler_solver(torch_wrapper(cfm_model), init_weights, torch.linspace(0, 1, self.n_steps).to(self.device))
        print(f"Trajectory computed in {time.time() - traj_start:.2f} seconds")
        if return_traj:
            return traj
        cfm_out = traj[-1]
        del traj
        return cfm_out

    @torch.no_grad()
    def get_init_weights(self, bs, pad_to=-1):
        out = None
        for _ in range(bs):
            weights, biases = self.weights_db.dset.get_weight_init()
            weights = [weight.unsqueeze(0) for weight in weights]
            biases = [bias.unsqueeze(0) for bias in biases]
            if out is None:
                out = WeightSpaceFeatures(weights, biases)
            else:
                out = out.concatenate(WeightSpaceFeatures(weights, biases))
        return out

    @torch.enable_grad()
    def wsfeat_autograd_grad(self, outputs: WeightSpaceFeatures, inputs: WeightSpaceFeatures, grad_outputs=None, **autograd_kwargs) -> WeightSpaceFeatures:
        # Apply autograd to wsfeat objects
        if not isinstance(grad_outputs, WeightSpaceFeatures):
            grad_outputs_weights = grad_outputs_biases = grad_outputs
        else:
            grad_outputs_weights, grad_outputs_biases = grad_outputs.weights, grad_outputs.biases

        # Ensure grad is on
        assert inputs.weights[0].requires_grad, "Inputs must require grad"

        weights_grad = torch.autograd.grad(
            outputs=outputs.weights, inputs=inputs.weights, grad_outputs=grad_outputs_weights, **autograd_kwargs
        )
        biases_grad = torch.autograd.grad(
            outputs=outputs.biases, inputs=inputs.biases, grad_outputs=grad_outputs_biases, **autograd_kwargs
        )

        return WeightSpaceFeatures(weights_grad, biases_grad)

    def am_step(self, trajectories, a):
        traj_meta_loss = 0
        self.meta_optimizer.zero_grad()
        traj_length = len(trajectories)
        assert traj_length > 10, "Trajectories must have more than ten timesteps."
        assert traj_length % 4 == 0, "Trajectories length must be 4n for adjoint matching."
        num_grad_eval = traj_length // 2
        num_halves = num_grad_eval // 2
        first_half = torch.arange(1, num_halves + 1)
        last_half = torch.randperm(traj_length - num_halves - 1, dtype=torch.long)[:num_halves] + 1 + num_halves
        last_half = torch.sort(last_half)[0]
        js = torch.cat([first_half, last_half], dim=0)
        print_cuda_mem("Before adjoint matching batch processing")
        traj_sub = [trajectories[-j].to(self.device).requires_grad_(True) for j in js.tolist()]
        a_sub = []
        for j in js.tolist():
            if a[-j] is None:
                a_sub.append(None)
            else:
                a_sub.append(a[-j].to(self.device))

        am_time = time.time()
        for idx in range(js.shape[0]):
            print(f"Processing adjoint matching step {idx + 1}/{js.shape[0]} (timestep {js[idx].item()})")
            t = (1 - js[idx] * self.step_size).to(self.device)
            t_batch = t.repeat(self.am_batch_size).unsqueeze(-1)
            traj: WeightSpaceFeatures = traj_sub[idx]
            a_prev: WeightSpaceFeatures = a_sub[idx]
            if a_prev is None:
                print(f"Warning: a_prev is all zeros at timestep {js[idx].item()}. This may lead to zero gradients.")

            print_cuda_mem(f"Before adjoint matching model calls (timestep {js[idx].item()})")

            with torch.enable_grad():
                cfm_copy_out: WeightSpaceFeatures = self.cfm_model_copy(t_batch.squeeze(-1), traj)
                print_cuda_mem(f"After first adjoint matching model call (timestep {js[idx].item()})")
                print_cuda_mem(f"After second adjoint matching model call (timestep {js[idx].item()})")
                d_alpha_val = d_alpha(t_batch, self.device)
                alpha_val = alpha(t_batch, self.device)

                if self.deterministic:
                    intermediate_expr = cfm_copy_out
                else:
                    intermediate_expr = 2 * cfm_copy_out - d_alpha_val / alpha_val * traj
                weights_grad = torch.autograd.grad(
                    outputs=intermediate_expr.weights, inputs=traj.weights, grad_outputs=a_prev.weights, retain_graph=True, allow_unused=True
                )
                biases_grad = torch.autograd.grad(
                    outputs=intermediate_expr.biases, inputs=traj.biases, grad_outputs=a_prev.biases, retain_graph=False, allow_unused=True
                )
                grads = WeightSpaceFeatures(weights_grad, biases_grad)

            cfm_copy_out = cfm_copy_out.detach()  # Detach to free the computation graph, but keep the tensor for later use
            with torch.no_grad():
                if idx != js.shape[0] - 1:
                    a_update = a_prev + self.step_size * grads
                    a_sub[idx + 1] = a_update

            cfm_finetune_out: WeightSpaceFeatures = self.cfm_model_finetune(t_batch.squeeze(-1), traj.detach())
            sigma_val = sigma(t_batch, self.step_size, self.device) / 0.001
            loss_vec = (cfm_finetune_out - cfm_copy_out.detach()) + a_prev.detach() if self.deterministic else 2 / sigma_val * (cfm_finetune_out - cfm_copy_out.detach()) + sigma_val * a_prev.detach()

            loss = (loss_vec ** 2).parameter_sum()
            loss = loss.mean()
            traj_meta_loss += loss

        traj_meta_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.cfm_model_finetune.parameters(), self.ft_cfg.tune.max_grad_norm)
        self.meta_optimizer.step()
        self.meta_scheduler.step()
        print(f"Adjoint matching step took {(time.time() - am_time)/js.shape[0]:.2f} seconds on average.")
        return traj_meta_loss.item() / js.shape[0]

    def run(self):
        best_val_acc = 0.0
        # with torch.no_grad():
        #     copy_out = self._eval_vectorfield(self.cfm_model_copy, self.single_init_weights_fn).detach().cpu()
        #     copy_model = get_classification_model(self.net, self.train_layer, copy_out, copy_net=True)
        #     copy_model.eval()

        #     test_base_model_accuracy(copy_model, self.val_loader, self.device)
        #     test_base_model_accuracy(self.net, self.val_loader, self.device)
        #     del copy_model

        print(f"Running for {self.ft_cfg.tune.num_epochs} epochs")
        torch.autograd.set_detect_anomaly(True)
        for epoch in range(self.ft_cfg.tune.num_epochs):
            self.current_epoch = epoch
            running_backward_time = 0.0
            running_prop_time = 0.0
            running_batch_time = 0.0
            with torch.no_grad():
                # Trajectories outside means that cfm_model_finetune is being updated more than once per epoch.
                trajectories: List[WeightSpaceFeatures] = self.traj_solve(self.cfm_model_finetune, init_weights_fn=self.init_weights_fn)
                ema_trajectories = self.ema_update(trajectories, alpha=self.ema_alpha)
                a = [None] * len(trajectories)
                
            init_adj_time = time.time()
            with tqdm.tqdm(self.train_loader, leave=True, desc=f"Epoch {epoch}; Classifier", postfix={'classifier_loss': 0.0, 'classifier_accuracy': 0.0}) as pbar:
                running_accuracy = 0
                running_loss = 0.0
                for i, (batch, target) in enumerate(pbar):
                    if i >= self.max_train_samples: break
                    
                    batch_start = time.time()
                    batch, target = batch.to(self.device), target.to(self.device)
                    
                    for j in range(self.am_batch_size):
                        temp_traj = ema_trajectories[-1].batch_idx(j)
                        classification_model = get_classification_model(self.net, self.train_layer, temp_traj, copy_net=True).to(self.device)
                        preds = classification_model(batch)
                        accuracy = (preds.argmax(1) == target).sum().item() / self.train_loader.batch_size
                        loss = self.loss_fn(preds, target)
                        running_loss += loss.item()
                        loss.backward()

                        with torch.no_grad():
                            grad_state_dict = OrderedDict()
                            for name, param in classification_model.named_parameters():
                                if name in self.train_layer:
                                    grad_state_dict[name] = param.grad
                            grad_wsfeat = WeightSpaceFeatures(*state_dict_to_tensors(grad_state_dict)).cpu().detach()
                            if a[-1] is None:
                                a[-1] = grad_wsfeat
                            else:
                                a[-1].concatenate(grad_wsfeat)
                        running_accuracy += accuracy
                        pbar.set_postfix({'classifier_loss': running_loss / ((j + 1) + i * self.am_batch_size), 'classifier_accuracy': running_accuracy / ((j + 1) + i * self.am_batch_size)})
                    
                    if (i + 1) % self.am_step_every_n_batches == 0:
                        # Perform adjoint matching step every am_step_every_n_batches
                        tqdm.tqdm.write(f"Performing adjoint matching step at batch {i}...")
                        a[-1] = a[-1] * (1/self.am_step_every_n_batches)
                        if a[-1] is None:
                            tqdm.tqdm.write(f"Warning: a[-1] is all zeros at batch {i}. This may lead to zero gradients.")
                        a[-1] = self.pre_process_reward(ema_trajectories[-1], a[-1])

                        # after_classifier = get_classification_model(self.net, self.train_layer, temp_traj - a[-1, -1], copy_net=True).to(self.device)
                        # after_preds = after_classifier(batch)
                        # ac_acc = (after_preds.argmax(1) == target).sum().item() / self.train_loader.batch_size
                        ac_acc = 0.

                        a_start_norm = (a[-1] ** 2).parameter_sum().mean().item()
                        loss_item = self.am_step(trajectories, a)
                        tqdm.tqdm.write(f"Batch {i}; meta_loss: {loss_item}; lr: {self.meta_optimizer.param_groups[0]['lr']}; a_start_norm: {a_start_norm:.4f}; after_clf_acc: {ac_acc:.4f}")
                        a = [None] * len(trajectories)
                    

            del classification_model, grad_state_dict, preds, temp_traj
            torch.cuda.empty_cache()
            print_cuda_mem("After adjoint matching")

            end_init_adj_time = time.time() - init_adj_time
            print(f"Adjoint time per batch: {end_init_adj_time / self.am_batch_size:.2f} seconds")
            tqdm.tqdm.write("\n")      

            if epoch % self.ft_cfg.tune.val_every_n_epochs != 0 and epoch != self.ft_cfg.tune.num_epochs - 1:
                div = self.max_train_samples * self.am_batch_size
                tqdm.tqdm.write(f"\nEpoch {epoch} - train_loss: {running_loss / div} - train_accuracy: {running_accuracy / div}\n")
                tqdm.tqdm.write("-"*50 + "\n")
                continue

            print(f"Validating epoch {epoch}...")
            batch_time = time.time() - batch_start
            running_batch_time += batch_time
            tqdm.tqdm.write("\n")

            val_loss, val_acc, val_copy_acc = self.validation_step(init_weights_fn=self.single_init_weights_fn)
            if (val_acc / len(self.val_loader)) > best_val_acc and getattr(self.ft_cfg.tune, 'save_best_model', True):
                best_val_acc = val_acc / len(self.val_loader)
                print(f"New best validation accuracy: {best_val_acc:.4f} at epoch {epoch}")
                print(f"Saving cfm_model_finetune state at epoch {self.current_epoch}...")
                torch.save(self.cfm_model_finetune.state_dict(), os.path.join(self.output_dir, f"cfm_model_finetune_best.pth"))

            tqdm.tqdm.write(f"\nEpoch {self.current_epoch} - train_loss: {running_loss / (len(self.train_loader) * self.am_batch_size)} - train_accuracy: {running_accuracy / (len(self.train_loader) * self.am_batch_size)} - val_loss: {val_loss / len(self.val_loader)} - val_accuracy: {val_acc / len(self.val_loader)} - val_copy_accuracy: {val_copy_acc / len(self.val_loader)}\n")
            tqdm.tqdm.write("-"*50 + "\n")
            self.writer.add_scalar("val_loss", val_loss / len(self.val_loader), self.current_epoch)
            self.writer.add_scalar("val_accuracy", val_acc / len(self.val_loader), self.current_epoch)
            self.writer.add_scalar("val_copy_accuracy", val_copy_acc / len(self.val_loader), self.current_epoch)
            self.writer.add_scalar("running_batch_time", running_batch_time / len(self.val_loader), self.current_epoch)
            
        self.writer.close()

    def validation_step(self, init_weights_fn):
        running_val_loss = 0.0
        running_val_accuracy = 0.0
        running_copy_accuracy = 0.0

        with tqdm.tqdm(self.val_loader, leave=True, desc=f"Epoch {self.current_epoch}; Val", postfix={'val_loss': 0.0, 'val_accuracy': 0.0, 'val_copy_accuracy': 0.0}) as pbar:
            with torch.no_grad():
                out = self._eval_vectorfield(self.cfm_model_finetune, init_weights_fn=init_weights_fn).detach().cpu()
                classification_model = get_classification_model(self.net, self.train_layer, out, copy_net=True).to(self.device)

                copy_out = self._eval_vectorfield(self.cfm_model_copy, init_weights_fn=init_weights_fn).detach().cpu()
                copy_model = get_classification_model(self.net, self.train_layer, copy_out, copy_net=True).to(self.device)
                assert not torch.allclose(out, copy_out), "out and copy_out are the same."
                
                for i, (batch, target) in enumerate(pbar):
                    batch, target = batch.to(self.device), target.to(self.device)
                    loss = self.loss_fn(classification_model(batch.to(self.device)), target.to(self.device)).item()
                    accuracy = (classification_model(batch).argmax(1) == target).sum().item()/self.val_loader.batch_size
                    copy_accuracy = (copy_model(batch).argmax(1) == target).sum().item()/self.val_loader.batch_size
                    running_val_loss += loss
                    running_val_accuracy += accuracy
                    running_copy_accuracy += copy_accuracy
                    pbar.set_postfix({'val_loss': running_val_loss / (i + 1), 'val_accuracy': 100 * running_val_accuracy / (i + 1), 'val_copy_accuracy': 100 * running_copy_accuracy / (i + 1)})


        return running_val_loss, running_val_accuracy, running_copy_accuracy

    def eval_step(self, eval_net=False):
        print("Evaluation only mode. Skipping training.")
        if eval_net:
            self.net, _, _ = self.retrain_base_model(trials=50)

        self.cfm_model_finetune.load_state_dict(torch.load(self.ft_cfg.meta_learner.finetuned_model_path, map_location=self.device))
        print(f"CFM model finetuned loaded from {self.ft_cfg.meta_learner.finetuned_model_path}")
        
        self.test_cfm_model_finetune(
            self.single_init_weights_fn,
            trials=15,
            eval_net=eval_net
        )
        return

    @torch.enable_grad()
    def retrain_base_model(
        self,
        trials=50,
    ):
        """
        Retrain the base model for multiple trials and report mean/std.
        """
        self.net.train()
        val_every_n_epochs = 10
        net = self.net.to(self.device)
        if self.loss_fn is None:
            loss_fn = torch.nn.CrossEntropyLoss()
        else:
            loss_fn = self.loss_fn

        for name, param in net.named_parameters():
            if name not in self.train_layer:
                param.requires_grad = False
            else:
                param.requires_grad = True

        for trial in range(trials):
            print(f"Trial {trial + 1}/{trials} - Retraining base model...")

            running_train_loss = 0.0
            running_train_acc = 0.0

            with tqdm.tqdm(self.train_loader, leave=True, desc=f"Training (trial {trial+1}/{trials})", postfix={'train_loss': 0.0, 'train_accuracy': 0.0}) as pbar:
                for i, (batch, target) in enumerate(pbar):
                    batch, target = batch.to(self.device), target.to(self.device)

                    preds = net(batch)
                    loss = loss_fn(preds, target)
                    loss.backward()
                    with torch.no_grad():
                        accuracy = (preds.argmax(1) == target).sum().item() / self.train_loader.batch_size
                        running_train_loss += loss.item()
                        running_train_acc += accuracy
                        pbar.set_postfix({'train_loss': running_train_loss / (i + 1), 'train_accuracy': 100 * running_train_acc / (i + 1)})

                    net.optimizer.step()
                    net.optimizer.zero_grad()
            train_loss = running_train_loss / len(self.train_loader)
            train_acc = running_train_acc / len(self.train_loader)
            print(f"\nTrial {trial+1}/{trials} - train_loss: {train_loss} - train_accuracy: {train_acc}\n")
            if trial % val_every_n_epochs != 0 and trial != trials - 1:
                continue
            # Validate the model
            running_val_loss = 0.0
            running_val_accuracy = 0.0
            with tqdm.tqdm(self.val_loader, leave=True, desc=f"Validation (trial {trial+1}/{trials})", postfix={'val_loss': 0.0, 'val_accuracy': 0.0, 'val_copy_accuracy': 0.0}) as pbar:
                with torch.no_grad():
                    for i, (batch, target) in enumerate(pbar):
                        batch, target = batch.to(self.device), target.to(self.device)

                        preds = net(batch)
                        loss = loss_fn(preds, target).item()
                        accuracy = (preds.argmax(1) == target).sum().item() / self.val_loader.batch_size
                        running_val_loss += loss
                        running_val_accuracy += accuracy
                        pbar.set_postfix({'val_loss': running_val_loss / (i + 1), 'val_accuracy': 100 * running_val_accuracy / (i + 1)})

            val_loss = running_val_loss / len(self.val_loader)
            val_acc = running_val_accuracy / len(self.val_loader)
            print(f"\nTrial {trial+1}/{trials} - val_loss: {val_loss} - val_accuracy: {val_acc}\n")
            if trial == 0:
                best_val_loss = val_loss
                best_val_acc = val_acc
                best_model_state = copy.deepcopy(net.state_dict())
            else:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_val_acc = val_acc
                    best_model_state = copy.deepcopy(net.state_dict())

        print(f"\nRetraining over {trials} trials:")
        print(f"Best val_loss: {best_val_loss:.4f}, Best val_accuracy: {best_val_acc:.4f}\n")
        # Load the best model state
        net.load_state_dict(best_model_state)
        # Save the best model state
        torch.save(net.state_dict(), os.path.join(self.output_dir, 'best_base_model.pth'))
        return net, best_val_loss, best_val_acc
    
    @torch.no_grad()
    def test_cfm_model_finetune(
        self,
        single_init_weights_fn,
        trials=3,
        eval_net=False
    ):
        """
        Validate a pre-trained cfm_model_finetune for multiple trials and report mean/std.
        """

        if self.loss_fn is None:
            loss_fn = torch.nn.CrossEntropyLoss()
        else:
            loss_fn = self.loss_fn

        val_losses = []
        val_accuracies = []
        val_copy_accuracies = []
        val_net_accuracies = []

        # Load the finetuned model
        cfm_model_finetune = self.cfm_model_finetune.to(self.device)
        cfm_model_finetune.eval()
        net = self.net.to(self.device)
        net.eval()
        

        for trial in range(trials):

            running_val_loss = 0.0
            running_val_accuracy = 0.0
            running_copy_accuracy = 0.0
            running_net_accuracy = 0.0

            with tqdm.tqdm(self.val_loader, leave=True, desc=f"Validation (trial {trial+1}/{trials})", postfix={'val_loss': 0.0, 'val_accuracy': 0.0, 'val_copy_accuracy': 0.0}) as pbar:
                with torch.no_grad():
                    out = self._eval_vectorfield(
                        cfm_model_finetune,
                        single_init_weights_fn
                    ).detach().cpu()
                    # out = self.traj_solve(cfm_model_finetune, init_weights_fn=single_init_weights_fn).detach().cpu()
                    # out = out[-1].unsqueeze(0)  # Get the last timestep outpu
                    classification_model = get_classification_model(net, self.train_layer, out, copy_net=True).to(self.device)
                    copy_out = self._eval_vectorfield(self.cfm_model_copy, init_weights_fn=self.single_init_weights_fn).detach().cpu()
                    copy_model = get_classification_model(net, self.train_layer, copy_out, copy_net=True).to(self.device)

                    # Check that out and copy_out are not the same
                    assert not torch.allclose(out, copy_out), "out and copy_out are the same."

                    for i, (batch, target) in enumerate(pbar):
                        batch, target = batch.to(self.device), target.to(self.device)
                        # if batch.shape[1] == 1:
                        #     batch = torch.cat([batch, batch, batch], dim=1)

                        loss = loss_fn(classification_model(batch), target).item()
                        accuracy = (classification_model(batch).argmax(1) == target).sum().item() / self.val_loader.batch_size
                        copy_accuracy = (copy_model(batch).argmax(1) == target).sum().item() / self.val_loader.batch_size
                        running_val_loss += loss
                        running_val_accuracy += accuracy
                        running_copy_accuracy += copy_accuracy

                        if eval_net:
                            net = net.to(self.device)
                            net_preds = net(batch)
                            net_accuracy = (net_preds.argmax(1) == target).sum().item() / self.val_loader.batch_size
                            running_net_accuracy += net_accuracy
                            pbar.set_postfix({
                                'val_loss': running_val_loss / (i + 1),
                                'val_accuracy': 100 * running_val_accuracy / (i + 1),
                                'val_copy_accuracy': 100 * running_copy_accuracy / (i + 1),
                                'net_accuracy': 100 * running_net_accuracy / (i + 1)
                            })
                        pbar.set_postfix({
                            'val_loss': running_val_loss / (i + 1),
                            'val_accuracy': 100 * running_val_accuracy / (i + 1),
                            'val_copy_accuracy': 100 * running_copy_accuracy / (i + 1)
                        })

            val_loss = running_val_loss / len(self.val_loader)
            val_acc = running_val_accuracy / len(self.val_loader)
            val_copy_acc = running_copy_accuracy / len(self.val_loader)

            if eval_net:
                net_acc = running_net_accuracy / len(self.val_loader)
                print(f"\nTrial {trial+1}/{trials} - val_loss: {val_loss} - val_accuracy: {val_acc} - val_copy_accuracy: {val_copy_acc} - val_net_accuracy: {net_acc}\n")
                val_net_accuracies.append(net_acc)

            val_losses.append(val_loss)
            val_accuracies.append(val_acc)
            val_copy_accuracies.append(val_copy_acc)
            print(f"\nTrial {trial+1}/{trials} - val_loss: {val_loss} - val_accuracy: {val_acc} - val_copy_accuracy: {val_copy_acc}\n")

        print(f"\nValidation over {trials} trials:")
        print(f"val_loss: mean={np.mean(val_losses):.4f}, std={np.std(val_losses):.4f}")
        print(f"val_accuracy: mean={np.mean(val_accuracies):.4f}, std={np.std(val_accuracies):.4f}")
        print(f"val_copy_accuracy: mean={np.mean(val_copy_accuracies):.4f}, std= {np.std(val_copy_accuracies):.4f}\n")
        if eval_net:
            print(f"val_net_accuracy: mean={np.mean(val_net_accuracies):.4f}, std={np.std(val_net_accuracies):.4f}\n")

    
# Previous interface compatibility
def finetune(cfg, eval_only=False):
    """
    Finetune the model using the given configuration.
    """
    finetune_instance = FinetuneNFN(cfg, eval_only=eval_only)
    if eval_only:
        finetune_instance.eval_step(eval_net=True)
    else:
        finetune_instance.run()

@hydra.main(config_path='../../configs', config_name='base', version_base='1.2')
def main(cfg):
    finetune(cfg)

if __name__ == '__main__':
    main()