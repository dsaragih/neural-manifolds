from dataclasses import dataclass
from typing import List, Tuple
import collections
from collections import OrderedDict
from einops import rearrange
import torch


@dataclass(frozen=True)
class ArraySpec:
    shape: Tuple[int, ...]


@dataclass(frozen=True)
class NetworkSpec:
    weight_spec: List[ArraySpec]
    bias_spec: List[ArraySpec]
    layer_in_weight_shape: ArraySpec
    layer_out_weight_shape: ArraySpec

    def get_io(self):
        # n_in, n_out
        return self.weight_spec[0].shape[1], self.weight_spec[-1].shape[0]
    
    def get_io_matrices_shape(self):
        return self.layer_in_weight_shape, self.layer_out_weight_shape
    
    def get_num_params(self):
        """Returns the number of parameters in the network."""
        num_params = 0
        for w, b in zip(self.weight_spec, self.bias_spec):
            num_weights = 1
            for dim in w.shape:
                assert dim != -1
                num_weights *= dim
            num_biases = 1
            for dim in b.shape:
                assert dim != -1
                num_biases *= dim
            num_params += num_weights+num_biases
        return num_params

    def __len__(self):
        return len(self.weight_spec)

def _broadcast_to_match(x, ref):
    """
    Broadcasts x to match the number of dimensions of ref.
    If x is a scalar or already matches, returns as is.
    """
    if not torch.is_tensor(x):
        return x
    while x.dim() < ref.dim():
        x = x.unsqueeze(-1)
    return x

class WeightSpaceFeatures(collections.abc.Sequence):
    def __init__(self, weights, biases):
        # No mutability
        if isinstance(weights, list): weights = tuple(weights)
        if isinstance(biases, list): biases = tuple(biases)
        self.weights = weights
        self.biases = biases

    def __len__(self):
        return len(self.weights)

    def __iter__(self):
        return zip(self.weights, self.biases)

    def __getitem__(self, idx):
        return (self.weights[idx], self.biases[idx])

    def __add__(self, other):
        out_weights = tuple(w1 + w2 for w1, w2 in zip(self.weights, other.weights))
        out_biases = tuple(b1 + b2 for b1, b2 in zip(self.biases, other.biases))
        return WeightSpaceFeatures(out_weights, out_biases)

    def __sub__(self, other):
        out_weights = tuple(w1 - w2 for w1, w2 in zip(self.weights, other.weights))
        out_biases = tuple(b1 - b2 for b1, b2 in zip(self.biases, other.biases))
        return WeightSpaceFeatures(out_weights, out_biases)

    def __mul__(self, other):
        if isinstance(other, WeightSpaceFeatures):
            weights = tuple(w1 * w2 for w1, w2 in zip(self.weights, other.weights))
            biases = tuple(b1 * b2 for b1, b2 in zip(self.biases, other.biases))
            return WeightSpaceFeatures(weights, biases)
        # If other is a tensor or array, broadcast to each weight/bias
        assert isinstance(other, (torch.Tensor, float, int)), "Can only multiply by a tensor or scalar."
        return self.map(lambda x: x * _broadcast_to_match(other, x))

    def __rmul__(self, other):
        # Handles left-multiplication: other * self
        return self.__mul__(other)
    
    def __pow__(self, power):
        """Element-wise power operation."""
        if isinstance(power, WeightSpaceFeatures):
            weights = tuple(w1 ** w2 for w1, w2 in zip(self.weights, power.weights))
            biases = tuple(b1 ** b2 for b1, b2 in zip(self.biases, power.biases))
            return WeightSpaceFeatures(weights, biases)
        # If power is a scalar or tensor, broadcast to each weight/bias
        assert isinstance(power, (torch.Tensor, float, int)), "Can only raise to a tensor or scalar."
        return self.map(lambda x: x ** power)
    
    # Print formatting
    def __repr__(self):
        assert len(self.weights) == len(self.biases)
        layer_strs = []
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            layer_strs.append(f"  Layer {i}: weight shape {tuple(w.shape)}, bias shape {tuple(b.shape)}")
        return "WeightSpaceFeatures:\n" + "\n".join(layer_strs)

    def clone(self):
        """Returns a copy of the object with detached tensors."""
        return WeightSpaceFeatures(tuple(w.clone() for w in self.weights), tuple(b.clone() for b in self.biases))

    def detach(self):
        """Returns a copy with detached tensors."""
        return WeightSpaceFeatures(tuple(w.detach() for w in self.weights), tuple(b.detach() for b in self.biases))
    
    def map(self, func):
        """Applies func to each weight and bias tensor."""
        return WeightSpaceFeatures(tuple(func(w) for w in self.weights), tuple(func(b) for b in self.biases))

    def to(self, device):
        """Moves all tensors to device."""
        return WeightSpaceFeatures(tuple(w.to(device, non_blocking=True) for w in self.weights), tuple(b.to(device, non_blocking=True) for b in self.biases))
    
    def cpu(self):
        """Moves all tensors to CPU."""
        return WeightSpaceFeatures(tuple(w.cpu() for w in self.weights), tuple(b.cpu() for b in self.biases))

    def requires_grad_(self, requires_grad=True):
        """Sets requires_grad for all tensors."""
        return WeightSpaceFeatures(tuple(w.requires_grad_(requires_grad) for w in self.weights), tuple(b.requires_grad_(requires_grad) for b in self.biases))

    def batch_slice(self, start, end):
        """Returns a new WeightSpaceFeatures with a slice of the batch dimension."""
        sliced_weights = [w[start:end] for w in self.weights]
        sliced_biases = [b[start:end] for b in self.biases]
        return WeightSpaceFeatures(sliced_weights, sliced_biases)

    def batch_idx(self, idx):
        """Returns a new WeightSpaceFeatures with a slice of the batch dimension."""
        return self.batch_slice(idx, idx + 1)

    def parameter_mean(self):
        """Takes the mean across weights and biases, reducing to a tensor of shape (batch_size,)."""
        layer_means = []
        for w, b in zip(self.weights, self.biases):
            # Mean across all dimensions except the first (batch dimension)
            w_mean = w.mean(dim=list(range(1, w.dim())))
            b_mean = b.mean(dim=list(range(1, b.dim())))
            layer_means.append((w_mean + b_mean) / 2)
        # Stack the means to return a single tensor
        return torch.stack(layer_means, dim=0).mean(dim=0)

    def parameter_sum(self):
        """Takes the sum across weights and biases, reducing to a tensor of shape (batch_size,)."""
        layer_sums = []
        for w, b in zip(self.weights, self.biases):
            # Sum across all dimensions except the first (batch dimension)
            w_sum = w.sum(dim=list(range(1, w.dim())))
            b_sum = b.sum(dim=list(range(1, b.dim())))
            layer_sums.append((w_sum + b_sum))
        # Stack the sums to return a single tensor
        return torch.stack(layer_sums, dim=0).sum(dim=0)

    def concatenate(self, other):
        """Concatenates two WeightSpaceFeatures objects along the batch dimension."""
        assert isinstance(other, WeightSpaceFeatures), "Can only concatenate with another WeightSpaceFeatures."
        assert len(self) == len(other), "Cannot concatenate WeightSpaceFeatures of different lengths."
        concatenated_weights = [torch.cat((w1, w2), dim=0) for w1, w2 in zip(self.weights, other.weights)]
        concatenated_biases = [torch.cat((b1, b2), dim=0) for b1, b2 in zip(self.biases, other.biases)]
        return WeightSpaceFeatures(concatenated_weights, concatenated_biases)

    @classmethod
    def from_zipped(cls, weight_and_biases):
        """Converts a list of (weights, biases) into a WeightSpaceFeatures object."""
        weights, biases = zip(*weight_and_biases)
        return cls(weights, biases)
    
    @property
    def device(self):
        """Returns the device of the first weight tensor."""
        return self.weights[0].device if self.weights else None
    
    @property
    def batch_size(self):
        """Returns the batch size of the first weight tensor."""
        return self.weights[0].shape[0] if self.weights else 0
    
    @property
    def dtype(self):
        """Returns the dtype of the first weight tensor."""
        return self.weights[0].dtype if self.weights else None


def combine_two_wsfeats(src: WeightSpaceFeatures, tgt: WeightSpaceFeatures) -> WeightSpaceFeatures:
    src_bs = src.batch_size
    tgt_bs = tgt.batch_size
    weights = [torch.cat([src.weights[i], tgt.weights[i]], dim=0) for i in range(len(src.weights))]
    biases = [torch.cat([src.biases[i], tgt.biases[i]], dim=0) for i in range(len(src.biases))]
    return WeightSpaceFeatures(weights, biases)


def state_dict_to_tensors(state_dict):
    """Converts a state dict into two lists of equal length:
    1. list of weight tensors
    2. list of biases, or None if no bias
    Assumes the state_dict key order is [0.weight, 0.bias, 1.weight, 1.bias, ...]
    """
    weights, biases = [], []
    keys = list(state_dict.keys())
    i = 0
    while i < len(keys):
        weights.append(state_dict[keys[i]][None])
        i += 1
        assert keys[i].endswith("bias")
        biases.append(state_dict[keys[i]][None])
        i += 1
    return weights, biases


def params_to_state_dicts(keys, wsfeat: WeightSpaceFeatures) -> List[OrderedDict]:
    """Converts a list of weight tensors and a list of biases into a state dict.
    Assumes the state_dict key order is [0.weight, 0.bias, 1.weight, 1.bias, ...]
    """
    batch_size = wsfeat.weights[0].shape[0]
    assert wsfeat.weights[0].shape[1] == 1
    state_dicts = [OrderedDict() for _ in range(batch_size)]
    layer_idx = 0
    while layer_idx < len(keys):
        for batch_idx in range(batch_size):
            state_dicts[batch_idx][keys[layer_idx]] = wsfeat.weights[layer_idx // 2][batch_idx].squeeze(0)
        layer_idx += 1
        for batch_idx in range(batch_size):
            state_dicts[batch_idx][keys[layer_idx]] = wsfeat.biases[layer_idx // 2][batch_idx].squeeze(0)
        layer_idx += 1
    return state_dicts

def get_generic_keys(wsfeat: WeightSpaceFeatures) -> List[str]:
    """Generates a list of keys for the state dict based on the weights and biases."""
    keys = []
    for i in range(len(wsfeat)):
        keys.append(f"{i}.weight")
        keys.append(f"{i}.bias")
    return keys

def network_spec_from_wsfeat(wsfeat: WeightSpaceFeatures, set_all_dims=False) -> NetworkSpec:
    assert len(wsfeat.weights) == len(wsfeat.biases)
    weight_specs = []
    bias_specs = []
    L = len(wsfeat.weights)
    for i, (weight, bias) in enumerate(zip(wsfeat.weights, wsfeat.biases)):
        # -1 means the dimension has symmetry, hence summed/broadcast over.
        # Recall that weight has two leading dimension (BS, channels, ...)
        if i == 0:
            if len(weight.shape) == 4:
                layer_in_weight_shape = weight.shape
            elif len(weight.shape) == 6:
                layer_in_weight_shape = rearrange(weight, "b c o i h w -> b (c h w) o i").shape
        elif i == L -1:
            if len(weight.shape) == 4:
                layer_out_weight_shape = weight.shape
            elif len(weight.shape) == 6:
                layer_out_weight_shape = rearrange(weight, "b c o i h w -> b (c h w) o i").shape

        if weight.dim() == 4:
            weight_shape = [-1, -1]
        elif weight.dim() == 6:
            weight_shape = [-1, -1, weight.shape[-2], weight.shape[-1]]
        else:
            raise ValueError(f"Unsupported weight dim: {weight.dim()}")

        if i == 0 or set_all_dims: weight_shape[1] = weight.shape[3]
        if i == len(wsfeat) - 1 or set_all_dims: weight_shape[0] = weight.shape[2]
        weight_specs.append(ArraySpec(tuple(weight_shape)))
        bias_shape = (-1,)
        if i == len(wsfeat) - 1 or set_all_dims:
            bias_shape = (bias.shape[-1],)
        bias_specs.append(ArraySpec(bias_shape))
    return NetworkSpec(weight_specs, bias_specs, layer_in_weight_shape, layer_out_weight_shape)


def params_to_func_params(params: WeightSpaceFeatures):
    """Convert our WeightSpaceFeatures object to a tuple of parameters for the functional model."""
    out_params = []
    for weight, bias in params:
        if weight.shape[1] == 1:
            weight, bias = weight.squeeze(1), bias.squeeze(1)
        out_params.append(weight)
        out_params.append(bias)
    return tuple(out_params)

def scale_edge_layers(params: WeightSpaceFeatures, mult=1.0):
    """Scales the first and last layer weights and biases by a given multiplier."""
    weights = list(params.weights)
    biases = list(params.biases)
    weights[0] = weights[0] * mult
    biases[0] = biases[0] * mult
    weights[-1] = weights[-1] * mult
    biases[-1] = biases[-1] * mult
    return WeightSpaceFeatures(tuple(weights), tuple(biases))