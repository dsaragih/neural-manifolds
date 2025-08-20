
import torch
import os
import torch.nn.functional as F
import time
import copy
import math
from typing import Union, Sequence, Callable
from torch.optim.lr_scheduler import LambdaLR

class MLP_Torch(torch.nn.Module):
    """
    Simple energy model in PyTorch.
    """

    def __init__(
        self, dim_hidden: Sequence[int], act_fn: Callable = torch.nn.Softplus()
    ):
        super().__init__()
        self.act_fn = act_fn
        layers = []
        for i in range(len(dim_hidden) - 1):
            layers.append(torch.nn.Linear(dim_hidden[i], dim_hidden[i + 1]))
            layers.append(self.act_fn)
        layers.append(torch.nn.Linear(dim_hidden[-1], 1))
        self.layers = torch.nn.Sequential(*layers)

    def forward(self, x, s=True):
        y = self.layers(x)
        if s:
            return torch.sum(y, dim=1)
        else:
            return y

class MLP_Time(MLP_Torch):
    """
    Simple energy model in PyTorch.
    """

    def __init__(
        self, dim_hidden: Sequence[int], act_fn: Callable = torch.nn.Softplus()
    ):
        # Add one to the input dimension for time
        dim_hidden = [dim_hidden[0] + 1] + list(dim_hidden[1:])
        super().__init__(dim_hidden, act_fn)

    def forward(self, t, x):
        x = torch.cat([t.unsqueeze(-1), x], dim=1)
        return super().forward(x)
    
def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
    last_epoch: int = -1,
    min_lr: float = 0.0,
) -> LambdaLR:
    """
    Create a learning rate schedule that linearly increases the learning rate from
    0.0 to lr over ``num_warmup_steps``, then decreases to 0.0 on a cosine schedule over
    the remaining ``num_training_steps-num_warmup_steps`` (assuming ``num_cycles`` = 0.5).

    This is based on the Hugging Face implementation
    https://github.com/huggingface/transformers/blob/v4.23.1/src/transformers/optimization.py#L104.

    Args:
        optimizer (torch.optim.Optimizer): The optimizer for which to
            schedule the learning rate.
        num_warmup_steps (int): The number of steps for the warmup phase.
        num_training_steps (int): The total number of training steps.
        num_cycles (float): The number of waves in the cosine schedule. Defaults to 0.5
            (decrease from the max value to 0 following a half-cosine).
        last_epoch (int): The index of the last epoch when resuming training. Defaults to -1

    Returns:
        torch.optim.lr_scheduler.LambdaLR with the appropriate schedule.
    """

    def lr_lambda(current_step: int) -> float:
        # linear warmup phase
        if current_step < num_warmup_steps:
            return current_step / max(1, num_warmup_steps)

        # cosine
        progress = (current_step - num_warmup_steps) / max(
            1, num_training_steps - num_warmup_steps
        )

        cosine_lr_multiple = 0.5 * (
            1.0 + math.cos(math.pi * num_cycles * 2.0 * progress)
        )
        return max(min_lr, cosine_lr_multiple)

    return LambdaLR(optimizer, lr_lambda, last_epoch)

def state_part(train_list, net):
    part_param = {}
    for name, weights in net.named_parameters():
        if name in train_list:
            part_param[name] = weights.detach().cpu()
    return part_param


def fix_partial_model(train_list, net):
    print(train_list)
    for name, weights in net.named_parameters():
        if name not in train_list:
            weights.requires_grad = False
        else:
            weights.requires_grad = True

def euler_solve(cfm_model, t_span, latent_weights, detach_at=-1):
    """Solves the ODE using the Euler method."""
    # t_span is the time points at which the solution is computed
    # latent_weights is the initial condition
    # cfm_model is the model that defines the ODE
    func_start = time.time()
    x = latent_weights
    # for_loop_start = time.time()
    for i, t in enumerate(t_span[:-1]):
        t0, t1 = t_span[i], t_span[i + 1]
        dt = t1 - t0
        if t0 < detach_at * t_span[-1]:
            x = x.detach()
        x = x + dt * cfm_model(t0.repeat_interleave(x.shape[0]), x)
    # print("for loop time:", time.time() - for_loop_start)
    print("func time:", time.time() - func_start)
    return x

def eval_vectorfield(in_dim, ae_model, cfm_model, n_steps, device, detach_at=-1, batch_size=10, node=None):

    weight_init_start = time.time()
    weight_init = torch.nn.init.kaiming_normal_(torch.empty((batch_size, in_dim))).to(device)
    print("weight init time:", time.time() - weight_init_start)
    print(weight_init.shape)

    encode_start = time.time()
    x = ae_model.encode(weight_init)
    print("encode time:", time.time() - encode_start)
    
    euler_start = time.time()
    # test_traj = euler_solve(cfm_model, torch.linspace(0, 1, n_steps).to(device), latent_weights, detach_at=detach_at)
    
    t_span_start = time.time()
    t_span = torch.linspace(0, 1, n_steps).to(device)
    print("t_span time:", time.time() - t_span_start, t_span)
    for_loop_start = time.time()
    for i, t in enumerate(t_span[:-1]):
        t0, t1 = t_span[i], t_span[i + 1]
        dt = t1 - t0
        if t0 < detach_at * t_span[-1]:
            x = x.detach()
        x = x + dt * cfm_model(t0.repeat_interleave(x.shape[0]), x)
    # cfm_out = x
    print("for loop time:", time.time() - for_loop_start)
    print("trajectory time:", time.time() - euler_start)
    cfm_out = x

    decode_start = time.time()
    out = ae_model.decode(cfm_out)
    print("decode time:", time.time() - decode_start)
    return out


def get_classification_model(net, train_layer, param, copy_net=False):
    in_net = copy.deepcopy(net) if copy_net else net

    target_num = 0
    for name, module in in_net.named_parameters():
        if name in train_layer:
            target_num += torch.numel(module)
    params_num = torch.squeeze(param).shape[0]  # + 30720
    assert (target_num == params_num), f"target_num: {target_num}, params_num: {params_num}"
    param = torch.squeeze(param)
    # decoded weights, resnet, batchnorms
    model = partial_reverse_tomodel(param, in_net, train_layer).to(param.device)

    return model

def partial_reverse_tomodel(flattened, model, train_layer, copy_model=True):
    if copy_model:
        model = copy.deepcopy(model)
    layer_idx = 0
    for name, pa in model.named_parameters():
        # print(name)
        if name in train_layer:
            pa_shape = pa.shape
            pa_length = pa.view(-1).shape[0]

            pa.requires_grad_(True)
            with torch.no_grad():
                pa.copy_(flattened[layer_idx:layer_idx + pa_length].view(pa_shape))
            # pa.data = flattened[layer_idx:layer_idx + pa_length].view(pa_shape).to(pa.device)
            layer_idx += pa_length
    return model

def update_param_with_gradients(param, model, train_layer):
    """
    Update `param` with gradients extracted from the model.
    
    Args:
        param (torch.Tensor): The flattened tensor of generated parameters.
        model (nn.Module): The neural network where gradients are computed.
        train_layer (list): List of named layers whose gradients are relevant.
    """
    # Initialize a zero gradient tensor for `param`
    param = torch.squeeze(param)
    param_grad = torch.zeros_like(param)
    # print(f"shape of param_grad: {param_grad.shape}")
    layer_idx = 0

    for name, pa in model.named_parameters():
        if name in train_layer:
            pa_grad = pa.grad  # Get the gradient of the parameter
            # print(f"Gradient {pa_grad} of {name}")
            if pa_grad is not None:
                pa_grad_flat = pa_grad.view(-1)  # Flatten the gradient
                pa_length = pa.numel()  # Get the number of elements in the parameter
                # Assign the gradient back to the corresponding section of `param`
                param_grad[layer_idx:layer_idx + pa_length] = pa_grad_flat
                layer_idx += pa_length

    # Assign the computed gradients to `param.grad`
    param.grad = param_grad
    return param

def extract_flattened_params(model, train_layer):
    """
    Extract the flattened parameters from the model.
    
    Args:
        model (nn.Module): The neural network from which parameters are extracted.
        train_layer (list): List of named layers whose parameters are relevant.
        
    Returns:
        torch.Tensor: The flattened tensor of parameters.
    """
    # Initialize an empty list to store the parameters
    params = []
    for name, pa in model.named_parameters():
        if name in train_layer:
            params.append(pa.view(-1))  # Flatten the parameter and append it to the list
    # Concatenate the list of flattened parameters
    return torch.cat(params)

def extract_flattened_params_from_sd(state_dict, train_layer):
    """
    Extract the flattened parameters from the model.
    
    Args:
        state_dict (dict): The state dictionary from which parameters are extracted.
        train_layer (list): List of named layers whose parameters are relevant.
        
    Returns:
        torch.Tensor: The flattened tensor of parameters.
    """
    # Initialize an empty list to store the parameters
    params = []
    for name, pa in state_dict.items():
        if name in train_layer:
            params.append(pa.view(-1))  # Flatten the parameter and append it to the list
    # Concatenate the list of flattened parameters
    return torch.cat(params)

def test_generated_partial(net, param, train_layer, dataloader, fea_path=None):
    target_num = 0
    for name, module in net.named_parameters():
        if name in train_layer:
            target_num += torch.numel(module)
    params_num = torch.squeeze(param).shape[0]  # + 30720
    assert (target_num == params_num)
    param = torch.squeeze(param)
    net = partial_reverse_tomodel(param, net, train_layer).to(param.device)
    acc, loss, output_list = test(net, dataloader, fea_path=fea_path)
    del net
    return acc, output_list


def test(model, test_loader,fea_path=None):
    model.eval()
    test_loss = 0
    correct = 0
    total = 0

    output_list = []

    with torch.no_grad():
        if fea_path is not None:
            expert_files = os.listdir(fea_path)
            for m in expert_files:
                models = fea_path + m
                fea_targets = torch.load(models)
                targets = fea_targets[1].to('cuda')
                inputs = fea_targets[0].to('cuda')
                outputs = model.forward_norm(inputs)
                _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            acc = 100.*correct/total
            return acc, _
        for data, target in test_loader:
            data, target = data.cuda(), target.cuda()
            output = model(data)
            target=target.to(torch.int64)
            test_loss += F.cross_entropy(output, target, size_average=False).item()  # sum up batch loss

            total += data.shape[0]
            pred = torch.max(output, 1)[1]
            output_list += pred.cpu().numpy().tolist()
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= total
    acc = 100. * correct / total
    del model
    return acc, test_loss, output_list


def top_acc_params(self, accs, params, topk):
    sorted_list = sorted(accs, reverse=True)[:topk]
    max_indices = [accs.index(element) for element in sorted_list]
    best_params = params[max_indices, :]
    del params
    return best_params

def _warmup_beta(start, end, n_timestep, warmup_frac):

    betas               = end * torch.ones(n_timestep, dtype=torch.float64)
    warmup_time         = int(n_timestep * warmup_frac)
    betas[:warmup_time] = torch.linspace(start, end, warmup_time, dtype=torch.float64)

    return betas

def make_beta_schedule(schedule, start, end, n_timestep):
    if schedule == "quad":
        betas = torch.linspace(start ** 0.5, end ** 0.5, n_timestep, dtype=torch.float64) ** 2
    elif schedule == 'linear':
        betas = torch.linspace(start, end, n_timestep, dtype=torch.float64)
    elif schedule == 'warmup10':
        betas = _warmup_beta(start, end, n_timestep, 0.1)
    elif schedule == 'warmup50':
        betas = _warmup_beta(start, end, n_timestep, 0.5)
    elif schedule == 'const':
        betas = end * torch.ones(n_timestep, dtype=torch.float64)
    elif schedule == 'jsd':  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1. / (torch.linspace(n_timestep, 1, n_timestep, dtype=torch.float64))
    else:
        raise NotImplementedError(schedule)

    return betas

def guidance_scalar(t):
    # return 0.5 (1 + (1-t/t) ** 2)
    t = t + 1e-6
    return min(100.0, 0.5 * (1 + ((1 - t) / t) ** 2))

def get_power_density(alpha=2.0):
    """
    Returns a function that samples from the power density distribution.
    
    Args:
        alpha (float): The exponent for the power density distribution.
        
    Returns:
        Callable: A function that takes a size and returns a tensor sampled from the power density.
    """
    def power_density(size):
        t = torch.rand(size)
        return (1 - (1 - t) ** alpha)
    
    return power_density


def accumulate(model1, model2, decay=0.9999):
    par1 = dict(model1.named_parameters())
    par2 = dict(model2.named_parameters())

    for k in par1.keys():
        par1[k].data.mul_(decay).add_(par2[k].data, alpha=1 - decay)


import os
import shutil

def get_storage_usage(path):
    list1 = []
    fileList = os.listdir(path)
    for filename in fileList:
        pathTmp = os.path.join(path,filename)  
        if os.path.isdir(pathTmp):   
            get_storage_usage(pathTmp)
        elif os.path.isfile(pathTmp):  
            filesize = os.path.getsize(pathTmp)  
            list1.append(filesize) 
    usage_gb = sum(list1)/1024/1024/1024
    return usage_gb

def reverse_tomodel(flattened, model):
    example_parameters = [p for p in model.parameters()]
    length = 0
    reversed_params = []

    for p in example_parameters:
        flattened_params = flattened[length: length+p.numel()]
        reversed_params.append(flattened_params.reshape(p.shape))
        length += p.numel()

    layer_idx = 0
    for p in model.parameters():
        p.data = reversed_params[layer_idx]
        p.data.to(flattened.device)
        p.data.requires_grad_(True)
        layer_idx += 1
    return model

def test_ensem(self, best_params, net):
    stacked = torch.stack(list(torch.squeeze(best_params)))
    mean = torch.mean(stacked, dim = 0)
    ensemble_model = reverse_tomodel(mean, net)
    acc,_= test(ensemble_model.cuda(), self.testloader)
    del best_params
    return acc

def test_ensem_partial(self, best_params,dataloader,fea_path=None):
    stacked = torch.stack(list(torch.squeeze(best_params)))
    mean = torch.mean(stacked, dim = 0)
    acc = test_generated_partial(self, mean,dataloader,fea_path=fea_path)
    del best_params
    return acc