# from __init__ import systems
import hydra
import torch
import copy
import os
from torchdyn.core import NeuralODE
import tqdm
import time
from torch.utils.tensorboard import SummaryWriter
import functools
import numpy as np
import sys
sys.path.append('/workspace/flow-to-learn')
from core.tasks import tasks
from core.utils.utils import partial_reverse_tomodel, extract_flattened_params, update_param_with_gradients, get_cosine_schedule_with_warmup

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

def matpadder(x, max_in=512):
    if x.ndim == 1:
        x = x.unsqueeze(0)  # Convert to 2D for padding
    elif x.ndim != 2:
        raise ValueError("Input tensor must be 1D or 2D")
    shape = x.shape
    delta2 = max_in - shape[1]
    if delta2 < 0:
        return x.squeeze(0) if x.shape[0] == 1 else x

    out = torch.nn.functional.pad(x, (0, delta2, 0, 0), "constant", 0)
    return out.squeeze(0) if x.shape[0] == 1 else out

def get_classification_model(net, train_layer, param, copy_net=False):
    in_net = copy.deepcopy(net) if copy_net else net

    target_num = 0
    for name, module in in_net.named_parameters():
        if name in train_layer:
            target_num += torch.numel(module)
    param = torch.squeeze(param)
    params_num = param.shape[0]
    if params_num > target_num:
        # Assume it's padded, take only the first target_num elements
        param = param[:target_num]
    assert (target_num == param.shape[0]), f"target_num: {target_num}, params_num: {param.shape[0]}"
    # decoded weights, resnet, batchnorms
    model = partial_reverse_tomodel(param, in_net, train_layer).to(param.device)

    return model

def test_base_model_accuracy(net, loader, device, max_samples=1000):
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
        # print("SHAPES", t.shape, x.shape)
        return self.model(t.repeat(x.shape[0]), x)
    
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

# def sigma(t, device):
#     return torch.sqrt(2 * beta(t, device) * (d_alpha(t, device) * beta(t, device) / alpha(t, device) - d_beta(t, device))).to(device)

# def sigma(t, step_size, device):
#     return torch.sqrt(2 * (1 - t + step_size) / (t + step_size)).to(device)

def sigma(t, step_size, device):
    sys_sigma = 0.001
    return sys_sigma * torch.sqrt(2 / ((1 - t + step_size) * (t + step_size))).to(device)

class SGDUpdate:
    def __init__(self, lr, weight_decay, momentum):
        self.lr = lr
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.velocity = None

    def __call__(self, tensor, grads):
        if self.velocity is None:
            self.velocity = torch.zeros_like(tensor)
        self.velocity = self.momentum * self.velocity + grads
        update = self.lr * (self.weight_decay * tensor + self.velocity)
        return update


class Finetune:
    def __init__(self, cfg, eval_only=False):
        self.cfg = cfg
        self.eval_only = eval_only
        self.current_epoch = 0
        self.use_ae = cfg.system.use_ae
        self.writer = SummaryWriter(log_dir=os.path.join(cfg.output_dir, cfg.tune.meta_learner.dataset + "_on_" + cfg.task.data.dataset))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ft_cfg = cfg.tune
        self.output_dir = cfg.output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        self.latent_shape = None
        self.ae_model = None

        if self.use_ae:
            self.ae_model = hydra.utils.instantiate(cfg.system.ae_model.arch.model).to(self.device)
            self.ae_model.load_state_dict(torch.load(self.ft_cfg.meta_learner.ae_model_path, map_location=self.device))
            self.ae_model.eval()
            print(f"AE model loaded from {self.ft_cfg.meta_learner.ae_model_path}")
            test_input = torch.randn(1, *cfg.system.ae_model.in_dim).to(self.device)
            with torch.no_grad():
                ae_out = self.ae_model.encode(test_input)
                print(f"AE output shape: {ae_out.shape}")
                self.latent_shape = ae_out.shape

        generative_state_dict = torch.load(self.ft_cfg.meta_learner.generative_model_path, weights_only=False)
        if 'state_dict' in generative_state_dict:
            generative_state_dict = generative_state_dict['state_dict']
            generative_state_dict = {k: v for k, v in generative_state_dict.items() if k.startswith('model.')}
        self.cfm_model = hydra.utils.instantiate(cfg.system.model.arch.model)
        self.cfm_model.load_state_dict(state_dict=generative_state_dict)

        try:
            self.net = torch.load(cfg.task.param.data_root, weights_only=False)['model'].to(self.device)
        except (FileNotFoundError, KeyError):
            self.net = hydra.utils.instantiate(cfg.task.model).model.to(self.device)

        self.cfm_model_copy = copy.deepcopy(self.cfm_model).to(self.device)
        self.cfm_model_finetune = copy.deepcopy(self.cfm_model).to(self.device)
        del self.cfm_model

        total_params = sum(torch.numel(param) for name, param in self.net.named_parameters())
        print(f"Total number of parameters in the model: {total_params}")
        self.total_params = total_params

        self.train_layer = cfg.task.train_layer
        if self.train_layer == 'all':
            self.train_layer = [name for name, module in self.net.named_parameters()]
        task_cls = tasks[cfg.task.name]
        self.task = task_cls(cfg)
        self.train_loader = self.task.train_loader
        self.val_loader = self.task.test_loader
        self.max_train_samples = self.ft_cfg.tune.max_train_samples
        self.am_step_every_n_batches = getattr(self.ft_cfg.tune, 'am_step_every_n_batches', 1)
        self.init_type = getattr(self.ft_cfg.tune, 'init_type', 'kaiming_uniform')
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
        self.pad_to = self.cfg.system.ae_model.in_dim if self.use_ae else self.cfg.system.model.arch.model.in_dim
        self.init_weights_fn = functools.partial(self.get_prepend_vector, bs=self.am_batch_size, pad_to=self.pad_to)
        self.single_init_weights_fn = functools.partial(self.get_prepend_vector, bs=1, pad_to=self.pad_to)
        self.n_steps = self.cfg.system.num_timesteps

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
    
    def pre_process(self, batch):
        if self.use_ae:
            assert self.ae_model is not None, "ae_model must be provided when use_ae is True"
            latent = self.ae_model.encode(batch)
            return latent
        else:
            return batch

    def post_process(self, outputs):
        if self.use_ae:
            assert self.ae_model is not None, "ae_model must be provided when use_ae is True"
            assert self.latent_shape is not None, "latent_shape must be provided when use_ae is True"
            outputs = outputs.reshape(-1, *self.latent_shape)
            return self.ae_model.decode(outputs)
        else:
            return outputs

    def get_weight_init(self):
        init_weights = copy.deepcopy(self.net)
        # init_weights = hydra.utils.instantiate(model)

        try:
            init_weights.initialize_weights(self.init_type)
        except AttributeError:
            init_weights.model.initialize_weights(self.init_type)
        except Exception as e:
            raise ValueError(f"Failed to initialize weights with type {self.init_type}: {e}")

        return extract_flattened_params(init_weights, self.train_layer)

    @torch.no_grad()
    def traj_solve(self, cfm_model_finetune, init_weights_fn, epsilon_gen=None):
        trajectories = self.pre_process(init_weights_fn()).to(self.device)
        det_start = -1 if self.deterministic else 0.9999
        if epsilon_gen is None:
            epsilon = torch.randn_like(trajectories)
        else:
            epsilon = epsilon_gen(trajectories.shape).to(self.device)
        trajectories = trajectories.view(1, *trajectories.shape)
        # epsilon = dist.sample(torch.Size([am_batch_size])).to(self.device)
        t = torch.tensor([self.step_size]).to(self.device)
        # Trajectories final shape: num_timesteps * m * in_dim
        while t < 0.9999:
            if t + self.step_size >= det_start:
                # Noiseless update on the last step
                next_traj = trajectories[-1] + self.step_size * cfm_model_finetune(t.repeat(trajectories[-1].shape[0]), trajectories[-1].to(self.device))
            else:
                next_traj = trajectories[-1] + self.step_size * (2 * cfm_model_finetune(t.repeat(trajectories[-1].shape[0]), trajectories[-1].to(self.device)) - d_alpha(t, self.device) * trajectories[-1] / alpha(t, self.device)) + torch.sqrt(torch.tensor([self.step_size]).to(self.device)) * sigma(t, self.step_size, self.device) * epsilon

            next_traj = self.post_process(next_traj)
            # next_traj[:, self.total_params:] = 0.0  # Zero out the padding part
            trajectories = torch.cat([trajectories, next_traj.view(1, *next_traj.shape)])
            t += self.step_size
        
        return trajectories

    @torch.no_grad()
    def _eval_vectorfield(self, cfm_model, init_weights_fn, return_traj=False):
        init_weights = self.pre_process(init_weights_fn()).to(self.device)

        traj_start = time.time()
        
        node = NeuralODE(
            torch_wrapper(cfm_model), solver='dopri5', sensitivity='adjoint',
            atol=1e-4, rtol=1e-4
        )
        traj = node.trajectory(
            init_weights,
            t_span=torch.linspace(0, 1, self.n_steps).to(self.device),
        )
        # print(f"Trajectory computed in {time.time() - traj_start:.2f} seconds")
        if return_traj:
            return self.post_process(traj)
        cfm_out = traj[-1]
        del traj
        return self.post_process(cfm_out)

    def get_prepend_vector(self, bs, pad_to=-1):
        with torch.no_grad():
            prepend_vector = []
            for i in range(bs):
                prepend_vector.append(
                    matpadder(self.get_weight_init(), max_in=pad_to)
                )
            prepend_vector = torch.stack(prepend_vector)
        return prepend_vector
    
    def am_step(self, trajectories, a):
        traj_meta_loss = 0
        self.meta_optimizer.zero_grad()
        traj_length = trajectories.shape[0]
        assert traj_length > 10, "Trajectories must have more than ten timesteps."
        assert traj_length % 4 == 0, "Trajectories length must be 4n for adjoint matching."
        num_grad_eval = traj_length // 2
        num_halves = num_grad_eval // 2
        first_half = torch.arange(1, num_halves + 1)
        last_half = torch.randperm(traj_length - num_halves - 1, dtype=torch.long)[:num_halves] + 1 + num_halves
        last_half = torch.sort(last_half)[0]
        js = torch.cat([first_half, last_half], dim=0)
        print_cuda_mem("Before adjoint matching batch processing")
        traj_sub = trajectories[-js, :, :].to(self.device)
        a_sub = a[-js, :, :].to(self.device)

        for idx in range(js.shape[0]):
            t = (1 - js[idx] * self.step_size).to(self.device)
            t_batch = t.repeat(self.am_batch_size).unsqueeze(-1)
            traj = traj_sub[idx]
            a_prev = a_sub[idx]
            if torch.all(a_prev == 0):
                print(f"Warning: a_prev is all zeros at timestep {js[idx].item()}. This may lead to zero gradients.")
            print_cuda_mem(f"Before adjoint matching model calls (timestep {js[idx].item()})")
            # with torch.no_grad():
            cfm_copy_out = self.cfm_model_copy(t_batch.squeeze(-1), traj)
            print_cuda_mem(f"After first adjoint matching model call (timestep {js[idx].item()})")
            print_cuda_mem(f"After second adjoint matching model call (timestep {js[idx].item()})")
            d_alpha_val = d_alpha(t_batch, self.device)
            alpha_val = alpha(t_batch, self.device)
            if self.deterministic:
                intermediate_expr = cfm_copy_out.squeeze()
            else:
                intermediate_expr = 2 * cfm_copy_out.squeeze() - d_alpha_val / alpha_val * traj
            grads = torch.autograd.grad(
                intermediate_expr,
                traj,
                grad_outputs=a_prev,
                retain_graph=False,
                allow_unused=True
            )[0]
            cfm_copy_out = cfm_copy_out.detach()  # Detach to free the computation graph, but keep the tensor for later use
            with torch.no_grad():
                if idx != js.shape[0] - 1:
                    a_update = a_prev + self.step_size * grads
                    a_sub[idx + 1] = a_update

            cfm_finetune_out = self.cfm_model_finetune(t_batch.squeeze(-1), traj.detach())
            sigma_val = sigma(t_batch, self.step_size, self.device) / 0.001
            loss_vec = (cfm_finetune_out - cfm_copy_out.detach()) + a_prev.detach() if self.deterministic else 2 / sigma_val * (cfm_finetune_out - cfm_copy_out.detach()) + sigma_val * a_prev.detach()

            # Padding regularization term
            loss = torch.linalg.vector_norm(
                loss_vec,
                dim=1
            ) + self.ft_cfg.adjoint_matching.padding_reg_weight * torch.linalg.vector_norm(
                cfm_finetune_out[:, self.total_params:],
                dim=1
            )
            loss = loss.mean()
            loss.backward()
            traj_meta_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(self.cfm_model_finetune.parameters(), self.ft_cfg.tune.max_grad_norm)
        self.meta_optimizer.step()
        self.meta_scheduler.step()
        return traj_meta_loss / js.shape[0]

    def run(self):
        lct_scalar = getattr(self.ft_cfg.tune, 'lct_scalar', None)
        lct = lct_scalar * (1 / min(self.max_train_samples, len(self.train_loader))) ** 2 if lct_scalar is not None else 100.0
        print("LCT value:", lct)
        best_val_acc = 0.0
        with torch.no_grad():
            copy_out = self._eval_vectorfield(self.cfm_model_copy, self.single_init_weights_fn).detach().cpu()
            copy_model = get_classification_model(self.net, self.train_layer, copy_out, copy_net=True)
            copy_model.eval()
            params_norm = torch.linalg.vector_norm(copy_out, dim=1).mean().item()
            print(f"Initial copy model params norm: {params_norm:.4f}")

            test_base_model_accuracy(copy_model, self.val_loader, self.device)
            test_base_model_accuracy(self.net, self.val_loader, self.device)
            del copy_model

        print(f"Running for {self.ft_cfg.tune.num_epochs} epochs")
        torch.autograd.set_detect_anomaly(True)
        for epoch in range(self.ft_cfg.tune.num_epochs):
            self.current_epoch = epoch
            running_backward_time = 0.0
            running_prop_time = 0.0
            running_batch_time = 0.0
            with torch.no_grad():
                # Trajectories outside means that cfm_model_finetune is being updated more than once per epoch.
                trajectories = self.traj_solve(self.cfm_model_finetune, init_weights_fn=self.init_weights_fn).detach().cpu()
                ema_trajectories = self.ema_update(trajectories, alpha=self.ema_alpha)
                trajectories.requires_grad_(True)
                a = torch.zeros_like(trajectories)
                
            init_adj_time = time.time()
            with tqdm.tqdm(self.train_loader, leave=True, desc=f"Epoch {epoch}; Classifier", postfix={'classifier_loss': 0.0, 'classifier_accuracy': 0.0}) as pbar:
                running_accuracy = 0
                running_loss = 0.0
                for i, (batch, target) in enumerate(pbar):
                    if i >= self.max_train_samples: break
                    
                    batch_start = time.time()
                    batch, target = batch.to(self.device), target.to(self.device)
                    
                    for j in range(self.am_batch_size):
                        temp_traj = ema_trajectories[-1, j].unsqueeze(0)
                        classification_model = get_classification_model(self.net, self.train_layer, temp_traj, copy_net=True).to(self.device)
                        preds = classification_model(batch)
                        accuracy = (preds.argmax(1) == target).sum().item() / self.train_loader.batch_size
                        loss = self.loss_fn(preds, target)
                        running_loss += loss.item()
                        loss.backward()

                        with torch.no_grad():
                            grads = []
                            for name, param in classification_model.named_parameters():
                                if name in self.train_layer:
                                    grads.append(param.grad.view(-1))
                            grads = torch.cat(grads)
                            if grads.shape[0] == a[-1, j].shape[0]:
                                a[-1, j] += grads.cpu().detach()
                            elif a[-1, j].shape[0] > grads.shape[0]:
                                a[-1, j] += matpadder(grads, max_in=a[-1, j].shape[0]).cpu().detach()
                            else:
                                raise ValueError(f"Gradient shape mismatch: a[-1, j].shape={a[-1, j].shape}, grads.shape={grads.shape}")
                        running_accuracy += accuracy
                        pbar.set_postfix({'classifier_loss': running_loss / ((j + 1) + i * self.am_batch_size), 'classifier_accuracy': running_accuracy / ((j + 1) + i * self.am_batch_size)})
                    
                    if (i + 1) % self.am_step_every_n_batches == 0:
                        # Perform adjoint matching step every am_step_every_n_batches
                        tqdm.tqdm.write(f"Performing adjoint matching step at batch {i}...")
                        a[-1, :] /= self.am_step_every_n_batches
                        if torch.all(a[-1, :] == 0):
                            tqdm.tqdm.write(f"Warning: a[-1, :] is all zeros at batch {i}. This may lead to zero gradients.")
                        a[-1, :] = self.pre_process_reward(ema_trajectories[-1, :], a[-1, :])

                        # after_classifier = get_classification_model(self.net, self.train_layer, temp_traj - a[-1, -1], copy_net=True).to(self.device)
                        # after_preds = after_classifier(batch)
                        # ac_acc = (after_preds.argmax(1) == target).sum().item() / self.train_loader.batch_size
                        ac_acc = 0.

                        a_start_norm = torch.linalg.vector_norm(a[-1, :], dim=1).mean().item()
                        loss_item = self.am_step(trajectories, a)
                        tqdm.tqdm.write(f"Batch {i}; meta_loss: {loss_item}; lr: {self.meta_optimizer.param_groups[0]['lr']}; a_start_norm: {a_start_norm:.4f}; after_clf_acc: {ac_acc:.4f}")
                        a = torch.zeros_like(trajectories)
                    

            del classification_model, grads, preds, temp_traj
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

        self.cfm_model_finetune.eval()
        with tqdm.tqdm(self.val_loader, leave=True, desc=f"Epoch {self.current_epoch}; Val", postfix={'val_loss': 0.0, 'val_accuracy': 0.0, 'val_copy_accuracy': 0.0}) as pbar:
            with torch.no_grad():
                # out = self.traj_solve(self.cfm_model_finetune, init_weights_fn=init_weights_fn).detach().cpu()
                # out = out[-1].unsqueeze(0)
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

        self.cfm_model_finetune.train()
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
    finetune_instance = Finetune(cfg, eval_only=eval_only)
    if eval_only:
        finetune_instance.eval_step(eval_net=True)
    else:
        finetune_instance.run()

@hydra.main(config_path='../../configs', config_name='base', version_base='1.2')
def main(cfg):
    finetune(cfg)

if __name__ == '__main__':
    main()