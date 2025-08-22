from collections import defaultdict, OrderedDict
from typing import NamedTuple
import logging
import torch
from scipy.optimize import linear_sum_assignment
import numpy as np
import copy
from torch import nn

class PermutationSpec(NamedTuple):
    perm_to_axes: dict
    axes_to_perm: dict

    

def get_permuted_param(ps: PermutationSpec, perm, k: str, params, except_axis=None):
    """Get parameter `k` from `params`, with the permutations applied."""
    w = params[k]
    for axis, p in enumerate(ps.axes_to_perm[k]):
        # Skip the axis we're trying to permute.
        if axis == except_axis:
            continue

        # None indicates that there is no permutation relevant to that axis.
        if p is not None:
            # New: catch cases, where axis don't match 1-1 (i.e, after flatten operation of output of several channels.)
            if not w.shape[axis] == perm[p].shape[0]:
                # we have a missmatch between the axis we're trying to permute and the permutation map we're given
                logging.debug(
                    f"missmatch between w.shape[axis]: {w.shape[axis]} and permutation map {perm[p]} with {perm[p].shape[0]} entries"
                )
                # if entries of w can be devided by permutation map without rest -> infer block-wise permutation
                if w.shape[axis] % perm[p].shape[0] == 0:
                    # create new index tensor as basis for permutation
                    index = torch.tensor([range(w.shape[axis])])
                    # reshape to match permutation map
                    index = index.view(perm[p].shape[0], -1)
                    # apply permutation on new index tensor
                    perm_new = torch.index_select(
                        index, 0, perm[p].int()
                    )  # perm new now has indices for all entries of w.shape[axis] permuted on block in shape [perm[p],-1]
                    # flatten perm_new to match original shape of w.shape[axis]
                    perm_new = perm_new.view(-1)
                    # apply new permutation on w
                    w = torch.index_select(w, axis, perm_new.int())
                else:
                    logging.error(
                        f"Missmatch between w of shape {w.shape} for permutation on axis {axis} with permutation map {perm[p]} could not be resolved."
                    )
                    raise NotImplementedError(
                        f"Missmatch between w of shape {w.shape} for permutation on axis {axis} with permutation map {perm[p]} could not be resolved."
                    )
            else:
                # in those cases, one shape is the a multiple of the # of permutations of the other.
                # here - lump axis together and permute in bulk
                w = torch.index_select(w, axis, perm[p].int())

    return w


def apply_permutation(ps: PermutationSpec, perm, params):
    """Apply a `perm` to `params`."""
    return {k: get_permuted_param(ps, perm, k, params) for k in params.keys()}


def weight_matching(
    ps: PermutationSpec, params_a, params_b, max_iter=100, init_perm=None
):
    """Find a permutation of `params_b` to make them match `params_a`."""
    perm_sizes = {
        p: params_a[axes[0][0]].shape[axes[0][1]] for p, axes in ps.perm_to_axes.items()
    }

    perm = (
        {p: torch.arange(n) for p, n in perm_sizes.items()}
        if init_perm is None
        else init_perm
    )
    perm_names = list(perm.keys())

    for iteration in range(max_iter):
        progress = False
        for p_ix in torch.randperm(len(perm_names)):
            p = perm_names[p_ix]
            n = perm_sizes[p]
            A = torch.zeros((n, n))
            for wk, axis in ps.perm_to_axes[p]:
                logging.debug(f"layer {wk} - axis {axis}")
                w_a = params_a[wk]
                w_b = get_permuted_param(ps, perm, wk, params_b, except_axis=axis)
                logging.debug(f"w_a.shape: {w_a.shape} - w_b.shape:{w_b.shape}")
                w_a = torch.moveaxis(w_a, axis, 0).reshape((n, -1))
                w_b = torch.moveaxis(w_b, axis, 0).reshape((n, -1))

                A += w_a @ w_b.T

            ri, ci = linear_sum_assignment(A.detach().numpy(), maximize=True)
            assert (torch.tensor(ri) == torch.arange(len(ri))).all()
            oldL = torch.einsum("ij,ij->i", A, torch.eye(n)[perm[p].long()]).sum()
            newL = torch.einsum("ij,ij->i", A, torch.eye(n)[ci, :]).sum()
            logging.debug(f"{iteration}/{p}: {newL - oldL}")
            progress = progress or newL > oldL + 1e-12

            perm[p] = torch.Tensor(ci)

        if not progress:
            break

    return perm

def compute_single_canon_form(reference_model, data_curr, perm_spec):
    # get second
    model_curr = data_curr[-1]
    # find permutation to match params_b to params_a
    logging.debug(
        f"compute canonical form: params a {type(reference_model)} params b {type(model_curr)}"
    )
    match_permutation = weight_matching(
        ps=perm_spec, params_a=reference_model, params_b=model_curr
    )
    # apply permutation on all epochs
    for jdx in range(len(data_curr)):
        model_curr = data_curr[jdx]
        model_curr_perm = apply_permutation(
            ps=perm_spec, perm=match_permutation, params=model_curr
        )
        # put back in data
        data_curr[jdx] = model_curr_perm

    # return list
    return data_curr

def make_cnn():
    """Define a small CNN whose weight space we will process with an NFN."""
    return nn.Sequential(
        nn.Conv2d(1, 16, 3), nn.Tanh(),
        nn.Conv2d(16, 16, 3), nn.Tanh(),
        nn.Conv2d(16, 16, 3), nn.Tanh(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 10)
    )

def check_same(cnn1, cnn2, ch=None):
    # Determine input channels from the first Conv2d layer
    def get_in_channels(model):
        for layer in model.modules():
            if isinstance(layer, nn.Conv2d):
                return layer.in_channels
        return 1  # Default to 1 if not found

    channel = ch if ch is not None else get_in_channels(cnn1)
    try:
        inp = torch.randn(20, channel, 32, 32)
        out1 = cnn1(inp)
        out2 = cnn2(inp)
        return torch.allclose(out1, out2), (out1, out2)
    except Exception:
        print(f"Error occurred while checking equality between CNNs")
        return False, (out1, out2)

def old_check_perm_scale_symmetry(state_dict, scale_low=-1.0, scale_high=1.0):
    # Sanity check that we are permuting CNN channels properly.
    cnn_1, cnn_2 = make_cnn(), make_cnn()
    
    cnn_1.load_state_dict(state_dict)
    
    cnn_2.load_state_dict(sample_perm_scale(state_dict, scale_low=scale_low, scale_high=scale_high))
    
    return check_same(cnn_1, cnn_2, ch=1)

def check_perm_scale_symmetry(fix_model, state_dict, permuted_sd=None):
    # Sanity check that we are permuting CNN channels properly.

    cnn_1, cnn_2 = copy.deepcopy(fix_model), copy.deepcopy(fix_model)
    
    cnn_1.load_state_dict(state_dict)
    permuted_sd = permuted_sd or sample_perm_scale(state_dict, scale_low=-1.0, scale_high=1.0)
    cnn_2.load_state_dict(permuted_sd)

    return check_same(cnn_1, cnn_2)

def state_dict_to_shapes(state_dict: OrderedDict):
    """Convert state_dict to a dictionary of shapes."""
    shapes = {}
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor):
            shapes[k] = v.shape
        else:
            shapes[k] = tuple(v.shape)  # Handle non-tensor values
    return shapes

def sample_perm_scale(state_dict: OrderedDict, scale_low: float, scale_high: float):
    prev_perm = None
    prev_scale = None
    i = 0
    sd_list = list(state_dict.items())
    # Find end of conv layers and start of linear layers
    conv_lin_break = 0
    for j in range(len(sd_list)-1):
        # Ensure j+1 is within bounds and both entries have 'weight' and expected shapes
        if (
            'weight' in sd_list[j][0]
            and hasattr(sd_list[j][1], 'shape') and len(sd_list[j][1].shape) == 4
            and 'weight' in sd_list[j+2][0]
            and hasattr(sd_list[j+2][1], 'shape') and len(sd_list[j+2][1].shape) == 2
        ):
            conv_lin_break = j + 2
            break
    permuted_sd = OrderedDict()
    
    # Permute convolutional layers
    i = 0
    prev_perm = None
    prev_scale = None
    while i < conv_lin_break:
        weight_key, weight = sd_list[i]
        bias_key, bias = sd_list[i + 1]

        if prev_perm is not None and prev_scale is not None:
            weight = weight[:, prev_perm]
            weight = (weight.transpose(1, -1) * prev_scale**(-1)).transpose(1, -1)

        if i + 2 < conv_lin_break:
            this_perm = torch.randperm(weight.shape[0])
            if scale_low < 0:
                this_scale = torch.from_numpy(np.random.choice([-1.0, 1.0], weight.shape[0])).float()
            else:
                this_scale = torch.abs((scale_high - scale_low) * torch.rand(weight.shape[0]) + scale_low)
            weight = weight[this_perm]
            weight = (weight.transpose(0, -1) * this_scale).transpose(0, -1)
            
            bias = bias[this_perm]
            bias = (bias.transpose(0, -1) * this_scale).transpose(0, -1)
            
            prev_perm = this_perm
            prev_scale = this_scale

        permuted_sd[weight_key] = weight
        permuted_sd[bias_key] = bias
        i += 2

    # Permute linear layers
    prev_perm = None
    prev_scale = None
    while i < len(state_dict):
        weight_key, weight = sd_list[i]
        bias_key, bias = sd_list[i + 1]

        if prev_perm is not None and prev_scale is not None:
            weight = weight[:, prev_perm]
            weight = (weight.transpose(1, -1) * prev_scale**(-1)).transpose(1, -1)

        if i + 2 < len(state_dict):
            this_perm = torch.randperm(weight.shape[0])
            if scale_low < 0:
                this_scale = torch.from_numpy(np.random.choice([-1.0, 1.0], weight.shape[0])).float()
            else:
                this_scale = torch.abs((scale_high - scale_low) * torch.rand(weight.shape[0]) + scale_low)
            weight = weight[this_perm]
            weight = (weight.transpose(0, -1) * this_scale).transpose(0, -1)
            
            bias = bias[this_perm]
            bias = (bias.transpose(0, -1) * this_scale).transpose(0, -1)
            
            prev_perm = this_perm
            prev_scale = this_scale

        permuted_sd[weight_key] = weight
        permuted_sd[bias_key] = bias
        i += 2

    return permuted_sd

def lazy_compute_single_canon_form(reference_model, data_curr, perm_spec):
    # get second
    model_curr = data_curr[-1]
    # find permutation to match params_b to params_a
    logging.debug(
        f"compute canonical form: params a {type(reference_model)} params b {type(model_curr)}"
    )
    match_permutation = weight_matching(
        ps=perm_spec, params_a=reference_model, params_b=model_curr
    )
    # apply permutation on all epochs
    for jdx in range(len(data_curr)):
        model_curr = data_curr[jdx]
        model_curr_perm = apply_permutation(
            ps=perm_spec, perm=match_permutation, params=model_curr
        )
        # put back in data
        yield model_curr_perm

def permutation_spec_from_axes_to_perm(axes_to_perm: dict) -> PermutationSpec:
    perm_to_axes = defaultdict(list)
    for wk, axis_perms in axes_to_perm.items():
        for axis, perm in enumerate(axis_perms): # axis in 0,1
            if perm is not None:
                perm_to_axes[perm].append((wk, axis)) # key:val - P_bg0: (module0.weight, 0)
    return PermutationSpec(perm_to_axes=dict(perm_to_axes), axes_to_perm=axes_to_perm)

def zoo_cnn_large_permutation_spec() -> PermutationSpec:
    #   conv = lambda name, p_in, p_out: {f"{name}.weight": (p_out, p_in, None, None, )}
    conv = (
        lambda name, p_in, p_out, bias=True: {
            f"{name}.weight": (p_out, p_in),
            f"{name}.bias": (p_out,),
        }
        if bias
        else {f"{name}.weight": (p_out, p_in)}
    )
    dense = (
        lambda name, p_in, p_out, bias=True: {
            f"{name}.weight": (p_out, p_in),
            f"{name}.bias": (p_out,),
        }
        if bias
        else {f"{name}.weight": (p_out, p_in)}
    )

    return permutation_spec_from_axes_to_perm(
        {
            **conv("model.module_list.0", None, "P_bg0"),
            **conv("model.module_list.4", "P_bg0", "P_bg1"),
            **conv("model.module_list.8", "P_bg1", "P_bg2"),
            **dense("model.module_list.13", "P_bg2", "P_bg3"),
            **dense("model.module_list.16", "P_bg3", None),
        }
    )