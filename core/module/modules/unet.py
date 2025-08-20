## Adopted from https://github.com/NUS-HPC-AI-Lab/Neural-Network-Diffusion/tree/main

import math

import torch
from torch import nn
import torch.nn.functional as F


def swish(input):
    return input * torch.sigmoid(input)


@torch.no_grad()
def variance_scaling_init_(tensor, scale=1, mode="fan_avg", distribution="uniform"):
    fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(tensor)

    if mode == "fan_in":
        scale /= fan_in

    elif mode == "fan_out":
        scale /= fan_out

    else:
        scale /= (fan_in + fan_out) / 2

    if distribution == "normal":
        std = math.sqrt(scale)

        return tensor.normal_(0, std)

    else:
        bound = math.sqrt(3 * scale)

        return tensor.uniform_(-bound, bound)


def conv2d(
        in_channel,
        out_channel,
        kernel_size,
        stride=1,
        padding=0,
        bias=True,
        scale=1,
        mode="fan_avg",
):
    conv = nn.Conv2d(
        in_channel, out_channel, kernel_size, stride=stride, padding=padding, bias=bias
    )

    variance_scaling_init_(conv.weight, scale, mode=mode)

    if bias:
        nn.init.zeros_(conv.bias)

    return conv


def linear(in_channel, out_channel, scale=1, mode="fan_avg"):
    lin = nn.Linear(in_channel, out_channel)

    variance_scaling_init_(lin.weight, scale, mode=mode)
    nn.init.zeros_(lin.bias)

    return lin

class TimeModule(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear1 = nn.Linear(in_dim, out_dim)
        self.swish = nn.SiLU()  # Swish activation
        self.linear2 = nn.Linear(out_dim, out_dim)

    def forward(self, time):
        x = self.linear1(time)
        x = self.swish(x)
        x = self.linear2(x)
        return x
    
class Swish(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input):
        return swish(input)


class Upsample(nn.Sequential):
    def __init__(self, channel):
        layers = [
            nn.Upsample(scale_factor=2, mode="nearest"),
            conv2d(channel, channel, 3, padding=1),
        ]

        super().__init__(*layers)


class Downsample(nn.Sequential):
    def __init__(self, channel):
        layers = [conv2d(channel, channel, 3, stride=2, padding=1)]

        super().__init__(*layers)


class ResBlock(nn.Module):
    def __init__(self, in_channel, out_channel, time_dim, dropout):
        super().__init__()

        self.norm1 = nn.GroupNorm(32, in_channel)
        self.activation1 = Swish()
        self.conv1 = conv2d(in_channel, out_channel, 3, padding=1)

        self.time = nn.Sequential(Swish(), linear(time_dim, out_channel))

        self.norm2 = nn.GroupNorm(32, out_channel)
        self.activation2 = Swish()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = conv2d(out_channel, out_channel, 3, padding=1, scale=1e-10)

        if in_channel != out_channel:
            self.skip = conv2d(in_channel, out_channel, 1)

        else:
            self.skip = None

    def forward(self, input, time):
        batch = input.shape[0]

        out = self.conv1(self.activation1(self.norm1(input)))

        out = out + self.time(time).view(batch, -1, 1, 1)

        out = self.conv2(self.dropout(self.activation2(self.norm2(out))))

        if self.skip is not None:
            input = self.skip(input)

        return out + input


class SelfAttention(nn.Module):
    def __init__(self, in_channel):
        super().__init__()

        self.norm = nn.GroupNorm(32, in_channel)
        self.qkv = conv2d(in_channel, in_channel * 4, 1)
        self.out = conv2d(in_channel, in_channel, 1, scale=1e-10)

    def forward(self, input):
        batch, channel, height, width = input.shape

        norm = self.norm(input)
        qkv = self.qkv(norm)
        query, key, value = qkv.chunk(3, dim=1)

        attn = torch.einsum("nchw, ncyx -> nhwyx", query, key).contiguous() / math.sqrt(
            channel
        )
        attn = attn.view(batch, height, width, -1)
        attn = torch.softmax(attn, -1)
        attn = attn.view(batch, height, width, height, width)

        out = torch.einsum("nhwyx, ncyx -> nchw", attn, input).contiguous()
        out = self.out(out)

        return out + input


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.dim = dim
        # half_dim      = self.dim // 2
        half_dim = self.dim
        self.inv_freq = torch.exp(
            torch.arange(half_dim, dtype=torch.float32)
            * (-math.log(10000) / (half_dim - 1))
        )

    def forward(self, input):
        import pdb

        pdb.set_trace()
        shape = input.shape
        input = input.view(-1).to(torch.float32)
        sinusoid_in = torch.ger(input, self.inv_freq.to(input.device))
        pos_emb = torch.cat([sinusoid_in.sin(), sinusoid_in.cos()], dim=-1)
        pos_emb = pos_emb.view(*shape, self.dim)

        return pos_emb


class ResBlockWithAttention(nn.Module):
    def __init__(self, in_channel, out_channel, time_dim, dropout, use_attention=False):
        super().__init__()

        self.resblocks = ResBlock(in_channel, out_channel, time_dim, dropout)

        if use_attention:
            self.attention = SelfAttention(out_channel)

        else:
            self.attention = None

    def forward(self, input, time):
        out = self.resblocks(input, time)

        if self.attention is not None:
            out = self.attention(out)

        return out


class ConditionalConvBlock(nn.Module):
    """
    The definition of a single block in the AE_CNN_bottleneck_flow_conditional model.
    This block fuses the conditional information as scale and shift applied to data, which is inspired by the UNetBlock in the work done by Dao, Quan, et al. "Flow matching in latent space."
    """

    def __init__(
        self,
        in_channel: int,
        out_channel: int,
        emb_dim: int,
        kernel_size: int = 3,
        stride1: int = 1,
        stride2: int = 1,
        padding: int = 1,
        activation: nn.Module = nn.LeakyReLU(),
    ):
        super().__init__()
        self.norm1 = nn.InstanceNorm1d(in_channel)
        self.conv1 = nn.Conv1d(in_channel, out_channel, kernel_size, stride=stride1, padding=padding)
        self.norm2 = nn.InstanceNorm1d(out_channel)
        self.conv2 = nn.Conv1d(out_channel, out_channel, kernel_size, stride=stride2, padding=padding)
        self.affine = nn.Linear(emb_dim, out_channel * 2)
        self.activation = activation

    def apply_scale_and_shift(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        scale_and_shift = self.affine(emb).unsqueeze(-1)
        scale, shift = scale_and_shift.chunk(2, dim=1)

        return (scale + 1) * x + shift

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x)
        x = self.conv1(x)
        x = self.apply_scale_and_shift(x, emb)
        x = self.activation(x)
        x = self.norm2(x)
        x = self.conv2(x)

        return x

def spatial_fold(input, fold):
    if fold == 1:
        return input

    batch, channel, height, width = input.shape
    h_fold = height // fold
    w_fold = width // fold

    return (
        input.view(batch, channel, h_fold, fold, w_fold, fold)
            .permute(0, 1, 3, 5, 2, 4)
            .reshape(batch, -1, h_fold, w_fold)
    )


def spatial_unfold(input, unfold):
    if unfold == 1:
        return input

    batch, channel, height, width = input.shape
    h_unfold = height * unfold
    w_unfold = width * unfold

    return (
        input.view(batch, -1, unfold, unfold, height, width)
            .permute(0, 1, 4, 2, 5, 3)
            .reshape(batch, -1, h_unfold, w_unfold)
    )


class AE_CNN_bottleneck(nn.Module):
    def __init__(
            self,
            in_dim,
            in_channel,
            time_step=1000,
            dec=None
    ):
        super().__init__()

        self.channel_list = [64, 128, 256, 512]  # todo: self.channel_list*2
        # self.channel_list = [128, 256, 512, 1024] 

        # self.enc1 = nn.Sequential(nn.Conv1d(1, 10, 3, stride=1),nn.LeakyReLU(),nn.Conv1d(1, 10, 3, stride=1),)
        self.in_dim = in_dim
        self.fold_rate = 1
        self.kernal_size = 3
        self.dec = dec
        self.real_input_dim = in_dim
        # (
        #     int((in_dim+1000) / self.fold_rate**4 + 1) * self.fold_rate**4
        # )

        self.enc1 = nn.Sequential(
            nn.InstanceNorm1d(self.real_input_dim),
            nn.Conv1d(in_channel, self.channel_list[0], self.kernal_size, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim),
            nn.Conv1d(self.channel_list[0], self.channel_list[0], self.kernal_size, stride=self.fold_rate, padding=1),
            # nn.MaxPool1d(2),
        )
        self.enc2 = nn.Sequential(
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate),
            nn.Conv1d(self.channel_list[0], self.channel_list[1], self.kernal_size, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate),
            nn.Conv1d(self.channel_list[1], self.channel_list[1], self.kernal_size, stride=self.fold_rate, padding=1),
            # nn.MaxPool1d(2),
        )
        self.enc3 = nn.Sequential(
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 2),
            nn.Conv1d(self.channel_list[1], self.channel_list[2], self.kernal_size, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 2),
            nn.Conv1d(self.channel_list[2], self.channel_list[2], self.kernal_size, stride=self.fold_rate, padding=1),
            # nn.MaxPool1d(2),
        )
        self.enc4 = nn.Sequential(
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 3),
            nn.Conv1d(self.channel_list[2], self.channel_list[3], self.kernal_size, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 3),
            nn.Conv1d(self.channel_list[3], self.channel_list[3], self.kernal_size, stride=self.fold_rate, padding=1),
            # nn.MaxPool1d(2),
        )

        self.dec1 = nn.Sequential(
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 4),
            # nn.ConvTranspose1d(
            nn.Conv1d(
                self.channel_list[3], self.channel_list[2], self.kernal_size, stride=self.fold_rate, padding=1
            ),
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 4),
            nn.Conv1d(self.channel_list[2], self.channel_list[2], self.kernal_size, stride=1, padding=1),
        )
        self.dec2 = nn.Sequential(
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 3),
            # nn.ConvTranspose1d(
            nn.Conv1d(
                self.channel_list[2], self.channel_list[1], self.kernal_size, stride=self.fold_rate, padding=1
            ),
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 3),
            nn.Conv1d(self.channel_list[1], self.channel_list[1], self.kernal_size, stride=1, padding=1),
        )
        self.dec3 = nn.Sequential(
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 2),
            # nn.ConvTranspose1d(
            nn.Conv1d(
                self.channel_list[1], self.channel_list[0], self.kernal_size, stride=self.fold_rate, padding=1
            ),
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 2),
            nn.Conv1d(self.channel_list[0], self.channel_list[0], self.kernal_size, stride=1, padding=1),
        )
        self.dec4 = nn.Sequential(
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate),
            # nn.ConvTranspose1d(
            nn.Conv1d(
                self.channel_list[0], self.channel_list[0], self.kernal_size, stride=self.fold_rate, padding=1
            ),
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate),
            nn.Conv1d(self.channel_list[0], in_channel, self.kernal_size, stride=1, padding=1),
        )

        self.time_encode = nn.Embedding(time_step, self.real_input_dim)

    def forward(self, input, time, cond=None):
        # print("INPUT SHAPE IN UNET:", input.shape)
        if len(input.shape) == 3:
            assert input.shape[1] * input.shape[2] == self.in_dim
        elif len(input.shape) == 4:
            assert input.shape[1] * input.shape[2] * input.shape[3] == self.in_dim

        input_shape = input.shape
        input = input.reshape(input.shape[0], 1, -1)
        # import pdb;pdb.set_trace()
        # time_info = self.time_encode(time)[0, None, None]
        # time_info = time_info.repeat((input.shape[0], 1, 1))
        time_info = self.time_encode(time).unsqueeze(1)

        if len(input.size()) == 2:
            input = input.view(input.size(0), 1, -1)

        input = input
        # input = torch.cat(
        #     [
        #         input,
        #         # time_info.repeat((1,input.shape[1],1)),
        #         torch.zeros(input.shape[0], input.shape[1], (self.real_input_dim - self.in_dim)).to(
        #             input.device
        #         ),
        #     ],
        #     dim=2,
        # )
        # import pdb; pdb.set_trace()
        # time_info = torch.cat([time_info, torch.zeros(time_info.shape[0],1,6).to(time_info.device) ], dim=2)
        emb_enc1 = self.enc1(input + time_info)
        emb_enc2 = self.enc2(emb_enc1 + time_info)
        emb_enc3 = self.enc3(emb_enc2 + time_info)
        emb_enc4 = self.enc4(emb_enc3 + time_info)
        # import pdb; pdb.set_trace()

        emb_dec1 = self.dec1(emb_enc4 + time_info) + emb_enc3
        emb_dec2 = self.dec2(emb_dec1 + time_info) + emb_enc2
        emb_dec3 = self.dec3(emb_dec2 + time_info) + emb_enc1
        emb_dec4 = self.dec4(emb_dec3 + time_info)
        # import pdb; pdb.set_trace()

        emb_dec4 = emb_dec4.reshape(input_shape)
        # if self.dec is not None:
        #     emb_dec4 = self.dec.Dec(emb_dec4)

        return emb_dec4


class AE_CNN_bottleneck2(nn.Module):
    def __init__(
            self,
            in_dim,
            in_channel,
            time_step=1000,
            dec=None
    ):
        super().__init__()

        self.channel_list = [64, 128, 256, 512]  # todo: self.channel_list*2
        self.channel_list = [i * 2 for i in self.channel_list]
        print('diffusion ae channel list', self.channel_list)
        # self.enc1 = nn.Sequential(nn.Conv1d(1, 10, 3, stride=1),nn.LeakyReLU(),nn.Conv1d(1, 10, 3, stride=1),)
        self.in_dim = in_dim
        self.fold_rate = 1
        self.kernal_size = 3
        self.dec = dec
        self.real_input_dim = in_dim
        # (
        #     int((in_dim+1000) / self.fold_rate**4 + 1) * self.fold_rate**4
        # )

        self.enc1 = nn.Sequential(
            nn.InstanceNorm1d(self.real_input_dim),
            nn.Conv1d(in_channel, self.channel_list[0], self.kernal_size, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim),
            nn.Conv1d(self.channel_list[0], self.channel_list[0], self.kernal_size, stride=self.fold_rate, padding=1),
            # nn.MaxPool1d(2),
        )
        self.enc2 = nn.Sequential(
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate),
            nn.Conv1d(self.channel_list[0], self.channel_list[1], self.kernal_size, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate),
            nn.Conv1d(self.channel_list[1], self.channel_list[1], self.kernal_size, stride=self.fold_rate, padding=1),
            # nn.MaxPool1d(2),
        )
        self.enc3 = nn.Sequential(
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 2),
            nn.Conv1d(self.channel_list[1], self.channel_list[2], self.kernal_size, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 2),
            nn.Conv1d(self.channel_list[2], self.channel_list[2], self.kernal_size, stride=self.fold_rate, padding=1),
            # nn.MaxPool1d(2),
        )
        self.enc4 = nn.Sequential(
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 3),
            nn.Conv1d(self.channel_list[2], self.channel_list[3], self.kernal_size, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 3),
            nn.Conv1d(self.channel_list[3], self.channel_list[3], self.kernal_size, stride=self.fold_rate, padding=1),
            # nn.MaxPool1d(2),
        )

        self.dec1 = nn.Sequential(
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 4),
            # nn.ConvTranspose1d(
            nn.Conv1d(
                self.channel_list[3], self.channel_list[2], self.kernal_size, stride=self.fold_rate, padding=1
            ),
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 4),
            nn.Conv1d(self.channel_list[2], self.channel_list[2], self.kernal_size, stride=1, padding=1),
        )
        self.dec2 = nn.Sequential(
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 3),
            # nn.ConvTranspose1d(
            nn.Conv1d(
                self.channel_list[2], self.channel_list[1], self.kernal_size, stride=self.fold_rate, padding=1
            ),
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 3),
            nn.Conv1d(self.channel_list[1], self.channel_list[1], self.kernal_size, stride=1, padding=1),
        )
        self.dec3 = nn.Sequential(
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 2),
            # nn.ConvTranspose1d(
            nn.Conv1d(
                self.channel_list[1], self.channel_list[0], self.kernal_size, stride=self.fold_rate, padding=1
            ),
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 2),
            nn.Conv1d(self.channel_list[0], self.channel_list[0], self.kernal_size, stride=1, padding=1),
        )
        self.dec4 = nn.Sequential(
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate),
            # nn.ConvTranspose1d(
            nn.Conv1d(
                self.channel_list[0], self.channel_list[0], self.kernal_size, stride=self.fold_rate, padding=1
            ),
            nn.LeakyReLU(),
            nn.InstanceNorm1d(self.real_input_dim // self.fold_rate),
            nn.Conv1d(self.channel_list[0], in_channel, self.kernal_size, stride=1, padding=1),
        )

        self.time_encode = nn.Embedding(time_step, self.real_input_dim)

    def forward(self, input, time, cond=None):
        # if self.dec is not None:
        #     input = self.dec.Enc(input).detach()
        assert input.shape[1] * input.shape[2] == self.in_dim

        input_shape = input.shape
        input = input.reshape(input.shape[0], 1, -1)
        # import pdb;pdb.set_trace()
        time_info = self.time_encode(time)[0, None, None]
        time_info = time_info.repeat((input.shape[0], 1, 1))

        if len(input.size()) == 2:
            input = input.view(input.size(0), 1, -1)

        input = input
        # input = torch.cat(
        #     [
        #         input,
        #         # time_info.repeat((1,input.shape[1],1)),
        #         torch.zeros(input.shape[0], input.shape[1], (self.real_input_dim - self.in_dim)).to(
        #             input.device
        #         ),
        #     ],
        #     dim=2,
        # )
        # import pdb; pdb.set_trace()
        # time_info = torch.cat([time_info, torch.zeros(time_info.shape[0],1,6).to(time_info.device) ], dim=2)
        emb_enc1 = self.enc1(input + time_info)
        emb_enc2 = self.enc2(emb_enc1 + time_info)
        emb_enc3 = self.enc3(emb_enc2 + time_info)
        emb_enc4 = self.enc4(emb_enc3 + time_info)
        # import pdb; pdb.set_trace()

        emb_dec1 = self.dec1(emb_enc4 + time_info) + emb_enc3
        emb_dec2 = self.dec2(emb_dec1 + time_info) + emb_enc2
        emb_dec3 = self.dec3(emb_dec2 + time_info) + emb_enc1
        emb_dec4 = self.dec4(emb_dec3 + time_info)
        # import pdb; pdb.set_trace()

        emb_dec4 = emb_dec4.reshape(input_shape)
        # if self.dec is not None:
        #     emb_dec4 = self.dec.Dec(emb_dec4)

        return emb_dec4

def fixed_sinusoidal_time_embedding(time, dim):
    """
    time: [batch, 1] or [batch]
    dim: embedding dimension
    Returns: [batch, dim]
    """
    if time.dim() == 1:
        time = time.unsqueeze(1)
    device = time.device
    half_dim = dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
    emb = time * emb  # [batch, half_dim]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if dim % 2 == 1:  # zero pad if odd
        emb = torch.cat([emb, torch.zeros(time.shape[0], 1, device=device)], dim=1)
    return emb  # [batch, dim]

class AE_CNN_bottleneck_flow_new(nn.Module):
    def __init__(
            self,
            in_dim,
            in_channel,
            out_channel=None,
            time_step=1000,
            dec=None,
            dropout=0.00,
            n_layers=3,
            base_channels=256,
            fold_rate=1
    ):
        super().__init__()
        self.n_layers = n_layers
        self.in_channel = in_channel
        self.out_channel = out_channel  
        self.in_dim = in_dim
        self.fold_rate = fold_rate
        self.kernal_size = 3
        self.dec = dec
        self.real_input_dim = in_dim
        act_module = Swish()

        # There will be problems if in_dim is not divisible by fold_rate ** n_layers. Pad the front to make it divisible.
        if in_dim % (fold_rate ** n_layers) != 0:
            padding_size = (fold_rate ** n_layers) - (in_dim % (fold_rate ** n_layers))
            self.real_input_dim = in_dim + padding_size
            print(f"Padding input dimension from {in_dim} to {self.real_input_dim} to make it divisible by {fold_rate ** n_layers}.")

        # Dynamically create channel_list
        self.channel_list = [base_channels * (2 ** i) for i in range(n_layers)]

        # Encoder layers
        self.encoders = nn.ModuleList()
        for i in range(n_layers):
            in_ch = in_channel if i == 0 else self.channel_list[i-1]
            out_ch = self.channel_list[i]
            norm_dim = self.real_input_dim // (self.fold_rate ** i)
            encoder = nn.Sequential(
                act_module if i > 0 else nn.Identity(),
                nn.InstanceNorm1d(in_ch),
                nn.Conv1d(in_ch, out_ch, self.kernal_size, stride=1, padding=1),
                act_module,
                nn.InstanceNorm1d(out_ch),
                nn.Dropout(dropout),
                nn.Conv1d(out_ch, out_ch, self.kernal_size, stride=self.fold_rate, padding=1),
            )
            self.encoders.append(encoder)

        # Mid block
        norm_dim_mid = self.real_input_dim // (self.fold_rate ** n_layers)
        self.mid = nn.Sequential(
            act_module,
            nn.InstanceNorm1d(self.channel_list[-1]),
            nn.Conv1d(self.channel_list[-1], self.channel_list[-1], self.kernal_size, stride=1, padding=1),
            act_module,
            nn.InstanceNorm1d(self.channel_list[-1]),
            nn.Dropout(dropout),
            nn.Conv1d(self.channel_list[-1], self.channel_list[-1], self.kernal_size, stride=1, padding=1),
            nn.Identity()
        )

        # Decoder layers
        self.decoders = nn.ModuleList()
        for i in reversed(range(1, n_layers)):
            in_ch = self.channel_list[i]
            out_ch = self.channel_list[i-1]
            norm_dim = self.real_input_dim // (self.fold_rate ** (i+1))
            decoder = nn.Sequential(
                act_module,
                nn.InstanceNorm1d(in_ch),
                # Upsample if fold_rate > 1
                nn.Upsample(scale_factor=self.fold_rate, mode='nearest') if self.fold_rate > 1 else nn.Identity(),
                nn.Conv1d(in_ch, out_ch, self.kernal_size, stride=1, padding=1),
                act_module,
                nn.InstanceNorm1d(out_ch),
                nn.Dropout(dropout),
                nn.Conv1d(out_ch, out_ch, self.kernal_size, stride=1, padding=1),
            )
            self.decoders.append(decoder)

        # Final decoder layer
        norm_dim_final = self.real_input_dim // self.fold_rate
        if out_channel is None:
            self.final_decoder = nn.Sequential(
            act_module,
                nn.InstanceNorm1d(self.channel_list[0]),
                nn.Upsample(scale_factor=self.fold_rate, mode='nearest') if self.fold_rate > 1 else nn.Identity(),
                nn.Conv1d(self.channel_list[0], self.channel_list[0], self.kernal_size, stride=1, padding=1),
                act_module,
                nn.InstanceNorm1d(self.channel_list[0]),
                nn.Conv1d(self.channel_list[0], in_channel, self.kernal_size, stride=1, padding=1),
            )
        else:
            self.final_decoder = nn.Sequential(
                act_module,
                nn.InstanceNorm1d(self.channel_list[0]),
                nn.Upsample(scale_factor=self.fold_rate, mode='nearest') if self.fold_rate > 1 else nn.Identity(),
                nn.Conv1d(self.channel_list[0], self.channel_list[0], self.kernal_size, stride=1, padding=1),
                act_module,
                nn.InstanceNorm1d(self.channel_list[0]),
                nn.Conv1d(self.channel_list[0], out_channel, self.kernal_size, stride=1, padding=1),
            )

        self.time_encode_enc = nn.Linear(1, self.real_input_dim)
            
        # self.time_encode_mid = nn.Linear(1, self.real_input_dim // (self.fold_rate ** n_layers))
        # self.time_encode_dec = nn.Linear(1, self.real_input_dim // self.fold_rate)
        # self.time_encode_enc = lambda t: fixed_sinusoidal_time_embedding(t, self.real_input_dim)
        # self.time_encode_mid = lambda t: fixed_sinusoidal_time_embedding(t, self.real_input_dim // (self.fold_rate ** n_layers))
        # self.time_encode_dec = lambda t: fixed_sinusoidal_time_embedding(t, self.real_input_dim // self.fold_rate)

        # Check which modules contribute the most parameters
        total_params = sum(p.numel() for p in self.parameters())
        print(f"Total parameters in AE_CNN_bottleneck_flow_new: {total_params}")
        
        encoder_params = sum(p.numel() for p in self.encoders.parameters())
        mid_params = sum(p.numel() for p in self.mid.parameters())
        decoder_params = sum(p.numel() for p in self.decoders.parameters())
        final_decoder_params = sum(p.numel() for p in self.final_decoder.parameters())
        print(f"Encoder parameters: {encoder_params}")
        print(f"Mid block parameters: {mid_params}")
        print(f"Decoder parameters: {decoder_params}")
        print(f"Final decoder parameters: {final_decoder_params}")
        

    def forward(self, time, input, input2=None, cond=None):
        if input2 is not None:
            assert input.shape == input2.shape
        input_shape = input.shape
        if self.out_channel is not None:
            output_shape = (input.shape[0], self.out_channel, *input.shape[2:])
        else:
            output_shape = input_shape
        input = input.reshape(input.shape[0], self.in_channel, -1)

        if input2 is not None:
            input2 = input2.reshape(input2.shape[0], 1, -1)
        time = time.unsqueeze(-1)
        time_info_enc = self.time_encode_enc(time).unsqueeze(1)  # [batch, 1, in_dim]
        # time_info_dec = self.time_encode_dec(time).unsqueeze(1)  # [batch, 1, in_dim]
        time_info_dec = time_info_enc

        if len(input.size()) == 2:
            input = input.view(input.size(0), 1, -1)
        if input2 is not None and len(input2.size()) == 2:
            input2 = input2.view(input2.size(0), 1, -1)
        if input2 is not None:
            input = torch.cat([input, input2], dim=1)

        # Pad input if necessary
        if input.shape[2] < self.real_input_dim:
            padding_size = self.real_input_dim - input.shape[2]
            input = torch.cat([input, torch.zeros(input.shape[0], input.shape[1], padding_size).to(input.device)], dim=2)

        # Encoder forward
        enc_feats = []
        x = input
        for encoder in self.encoders:
            x = encoder(x + time_info_enc)
            enc_feats.append(x)

        # Mid block
        emb_mid = self.mid(enc_feats[-1])

        # Decoder forward
        x = emb_mid
        for i, decoder in enumerate(self.decoders):
            skip = enc_feats[-(i+2)] if (i+1) < len(enc_feats) else 0
            x = decoder(x + time_info_dec)
            if isinstance(skip, torch.Tensor):
                x = x + skip

        # Final decoder
        x = self.final_decoder(x + time_info_dec)
        # Remove padding if it was added
        if output_shape[-1] < self.real_input_dim:
            x = x[:, :, :output_shape[-1]]

        out = x.reshape(output_shape)
        return out

class AE_CNN_bottleneck_flow_old(nn.Module):
    def __init__(
            self,
            in_dim,
            in_channel,
            out_channel=None,
            time_step=1000,
            dec=None,
            dropout=0.00,
            n_layers=3
    ):
        super().__init__()
        self.n_layers = n_layers
        self.in_channel = in_channel
        self.out_channel = out_channel  
        self.in_dim = in_dim
        self.fold_rate = 1
        self.kernal_size = 3
        self.dec = dec
        self.real_input_dim = in_dim
        act_module = Swish()

        # Dynamically create channel_list
        base_channels = 256
        self.channel_list = [base_channels * (2 ** i) for i in range(n_layers)]

        # Encoder layers
        self.encoders = nn.ModuleList()
        for i in range(n_layers):
            in_ch = in_channel if i == 0 else self.channel_list[i-1]
            out_ch = self.channel_list[i]
            norm_dim = self.real_input_dim // (self.fold_rate ** i)
            encoder = nn.Sequential(
                act_module if i > 0 else nn.Identity(),
                nn.InstanceNorm1d(norm_dim),
                nn.Conv1d(in_ch, out_ch, self.kernal_size, stride=1, padding=1),
                act_module,
                nn.InstanceNorm1d(norm_dim),
                nn.Dropout(dropout),
                nn.Conv1d(out_ch, out_ch, self.kernal_size, stride=self.fold_rate, padding=1),
            )
            self.encoders.append(encoder)

        # Mid block
        norm_dim_mid = self.real_input_dim // (self.fold_rate ** n_layers)
        self.mid = nn.Sequential(
            act_module,
            nn.InstanceNorm1d(norm_dim_mid),
            nn.Conv1d(self.channel_list[-1], self.channel_list[-1], self.kernal_size, stride=1, padding=1),
            act_module,
            nn.InstanceNorm1d(norm_dim_mid),
            nn.Dropout(dropout),
            nn.Conv1d(self.channel_list[-1], self.channel_list[-1], self.kernal_size, stride=1, padding=1),
        )

        # Decoder layers
        self.decoders = nn.ModuleList()
        for i in reversed(range(1, n_layers)):
            in_ch = self.channel_list[i]
            out_ch = self.channel_list[i-1]
            norm_dim = self.real_input_dim // (self.fold_rate ** (i+1))
            decoder = nn.Sequential(
                act_module,
                nn.InstanceNorm1d(norm_dim),
                nn.Conv1d(in_ch, out_ch, self.kernal_size, stride=self.fold_rate, padding=1),
                act_module,
                nn.InstanceNorm1d(norm_dim),
                nn.Dropout(dropout),
                nn.Conv1d(out_ch, out_ch, self.kernal_size, stride=1, padding=1),
            )
            self.decoders.append(decoder)

        # Final decoder layer
        norm_dim_final = self.real_input_dim // self.fold_rate
        if out_channel is None:
            self.final_decoder = nn.Sequential(
                act_module,
                nn.InstanceNorm1d(norm_dim_final),
                nn.Conv1d(self.channel_list[0], self.channel_list[0], self.kernal_size, stride=self.fold_rate, padding=1),
                act_module,
                nn.InstanceNorm1d(norm_dim_final),
                nn.Conv1d(self.channel_list[0], in_channel, self.kernal_size, stride=1, padding=1),
            )
        else:
            self.final_decoder = nn.Sequential(
                act_module,
                nn.InstanceNorm1d(norm_dim_final),
                nn.Conv1d(self.channel_list[0], self.channel_list[0], self.kernal_size, stride=self.fold_rate, padding=1),
                act_module,
                nn.InstanceNorm1d(norm_dim_final),
                nn.Conv1d(self.channel_list[0], out_channel, self.kernal_size, stride=1, padding=1),
            )

        self.time_encode1 = TimeModule(
            in_dim=1,
            out_dim=self.real_input_dim,
        )
        self.time_encode2 = TimeModule(
            in_dim=1,
            out_dim=self.real_input_dim,
        )

    def forward(self, time, input, input2=None, cond=None):
        if input2 is not None:
            assert input.shape == input2.shape
        input_shape = input.shape
        if self.out_channel is not None:
            output_shape = (input.shape[0], self.out_channel, *input.shape[2:])
        else:
            output_shape = input_shape
        input = input.reshape(input.shape[0], self.in_channel, -1)

        if input2 is not None:
            input2 = input2.reshape(input2.shape[0], 1, -1)
        time = time.unsqueeze(-1)
        time_info1 = self.time_encode1(time).unsqueeze(1)
        time_info2 = self.time_encode2(time).unsqueeze(1)

        if len(input.size()) == 2:
            input = input.view(input.size(0), 1, -1)
        if input2 is not None and len(input2.size()) == 2:
            input2 = input2.view(input2.size(0), 1, -1)
        if input2 is not None:
            input = torch.cat([input, input2], dim=1)

        # Encoder forward
        enc_feats = []
        x = input + time_info1
        for encoder in self.encoders:
            x = encoder(x)
            enc_feats.append(x)

        # Mid block
        emb_mid = self.mid(enc_feats[-1])

        # Decoder forward
        x = emb_mid + time_info2
        for i, decoder in enumerate(self.decoders):
            skip = enc_feats[-(i+2)] if (i+1) < len(enc_feats) else 0
            x = decoder(x)
            if isinstance(skip, torch.Tensor):
                x = x + skip

        # Final decoder
        x = self.final_decoder(x + time_info2)
        out = x.reshape(output_shape)
        return out


class AE_CNN_bottleneck_flow(nn.Module):
    def __init__(
            self,
            in_dim,
            in_channel,
            out_channel=None,
            time_step=1000,
            dec=None,
            dropout=0.00,
            old=False
    ):
        super().__init__()
        # TODO: halve channels list, use just one time embed, but with second Linear layer preceded by silu.
        self.channel_list = [128, 256, 512, 1024]  # todo: self.channel_list*2
        # self.channel_list = [64, 128, 256, 512]  # todo: self.channel_list*2
        # self.enc1 = nn.Sequential(nn.Conv1d(1, 10, 3, stride=1),nn.LeakyReLU(),nn.Conv1d(1, 10, 3, stride=1),)
        self.in_channel = in_channel
        self.out_channel = out_channel  
        self.in_dim = in_dim
        self.fold_rate = 1
        self.kernal_size = 3
        self.dec = dec
        self.real_input_dim = in_dim # 12
        act_module = Swish()
        # (
        #     int((in_dim+1000) / self.fold_rate**4 + 1) * self.fold_rate**4
        # )
        self.old = old
        self.enc1 = nn.Sequential(
            nn.InstanceNorm1d(in_channel),
            nn.Conv1d(in_channel, self.channel_list[0], self.kernal_size, stride=1, padding=1),
            act_module,
            nn.InstanceNorm1d(self.channel_list[0]),
            nn.Dropout(dropout),
            nn.Conv1d(self.channel_list[0], self.channel_list[0], self.kernal_size, stride=self.fold_rate, padding=1),
            # nn.MaxPool1d(2),
        )
        self.enc2 = nn.Sequential(
            act_module,
            nn.InstanceNorm1d(self.channel_list[0]),
            nn.Conv1d(self.channel_list[0], self.channel_list[1], self.kernal_size, stride=1, padding=1),
            act_module,
            nn.InstanceNorm1d(self.channel_list[1]),
            nn.Dropout(dropout),
            nn.Conv1d(self.channel_list[1], self.channel_list[1], self.kernal_size, stride=self.fold_rate, padding=1),
            # nn.MaxPool1d(2),
        )
        self.enc3 = nn.Sequential(
            act_module,
            nn.InstanceNorm1d(self.channel_list[1]),
            nn.Conv1d(self.channel_list[1], self.channel_list[2], self.kernal_size, stride=1, padding=1),
            act_module,
            nn.InstanceNorm1d(self.channel_list[2]),
            nn.Dropout(dropout),
            nn.Conv1d(self.channel_list[2], self.channel_list[2], self.kernal_size, stride=self.fold_rate, padding=1),
            # nn.MaxPool1d(2),
        )
        self.enc4 = nn.Sequential(
            act_module,
            nn.InstanceNorm1d(self.channel_list[2]),
            nn.Conv1d(self.channel_list[2], self.channel_list[3], self.kernal_size, stride=1, padding=1),
            act_module,
            nn.InstanceNorm1d(self.channel_list[3]),
            nn.Dropout(dropout),
            nn.Conv1d(self.channel_list[3], self.channel_list[3], self.kernal_size, stride=self.fold_rate, padding=1),
            # nn.MaxPool1d(2),
        )

        self.mid = nn.Sequential(
            act_module,
            nn.InstanceNorm1d(self.channel_list[3]),
            nn.Conv1d(self.channel_list[3], self.channel_list[3], self.kernal_size, stride=1, padding=1),
            act_module,
            nn.InstanceNorm1d(self.channel_list[3]),
            nn.Dropout(dropout),
            nn.Conv1d(self.channel_list[3], self.channel_list[3], self.kernal_size, stride=1, padding=1),
        )

        self.dec1 = nn.Sequential(
            act_module,
            nn.InstanceNorm1d(self.channel_list[3]),
            # nn.ConvTranspose1d(
            nn.Conv1d(
                self.channel_list[3], self.channel_list[2], self.kernal_size, stride=self.fold_rate, padding=1
            ),
            act_module,
            nn.InstanceNorm1d(self.channel_list[2]),
            nn.Dropout(dropout),
            nn.Conv1d(self.channel_list[2], self.channel_list[2], self.kernal_size, stride=1, padding=1),
        )
        self.dec2 = nn.Sequential(
            act_module,
            nn.InstanceNorm1d(self.channel_list[2]),
            # nn.ConvTranspose1d(
            nn.Conv1d(
                self.channel_list[2], self.channel_list[1], self.kernal_size, stride=self.fold_rate, padding=1
            ),
            act_module,
            nn.InstanceNorm1d(self.channel_list[1]),
            nn.Dropout(dropout),
            nn.Conv1d(self.channel_list[1], self.channel_list[1], self.kernal_size, stride=1, padding=1),
        )
        self.dec3 = nn.Sequential(
            act_module,
            nn.InstanceNorm1d(self.channel_list[1]),
            # nn.ConvTranspose1d(
            nn.Conv1d(
                self.channel_list[1], self.channel_list[0], self.kernal_size, stride=self.fold_rate, padding=1
            ),
            act_module,
            nn.InstanceNorm1d(self.channel_list[0]),
            nn.Dropout(dropout),
            nn.Conv1d(self.channel_list[0], self.channel_list[0], self.kernal_size, stride=1, padding=1),
        )

        if out_channel is None:
            self.dec4 = nn.Sequential(
                act_module,
                nn.InstanceNorm1d(self.channel_list[0]),
                # nn.ConvTranspose1d(
                nn.Conv1d(
                    self.channel_list[0], self.channel_list[0], self.kernal_size, stride=self.fold_rate, padding=1
                ),
                act_module,
                nn.InstanceNorm1d(self.channel_list[0]),
                nn.Conv1d(self.channel_list[0], in_channel, self.kernal_size, stride=1, padding=1),
            )
        else:
            self.dec4 = nn.Sequential(
                act_module,
                nn.InstanceNorm1d(self.channel_list[0]),
                # nn.ConvTranspose1d(
                nn.Conv1d(
                    self.channel_list[0], self.channel_list[0], self.kernal_size, stride=self.fold_rate, padding=1
                ),
                act_module,
                nn.InstanceNorm1d(self.channel_list),
                nn.Conv1d(self.channel_list[0], out_channel, self.kernal_size, stride=1, padding=1),
            )
        if old:
            print("Using old time encoding method")
            self.time_encode1 = nn.Sequential(
                nn.Linear(1, self.real_input_dim),
            )
            self.time_encode2 = nn.Sequential(
                nn.Linear(1, self.real_input_dim),
            )
        else:
            print("Using new time encoding method")
            self.time_encode1 = nn.Sequential(
                nn.Linear(1, self.real_input_dim),
                nn.SiLU(),
                nn.Linear(self.real_input_dim, self.real_input_dim),
            )
        # self.time_encode2 = nn.Sequential(
        #     nn.Linear(1, self.real_input_dim),
        #     # Swish(),
        #     # nn.Linear(self.real_input_dim//2, self.real_input_dim),
        # )

    def forward(self, time, input, input2=None, cond=None):
        # print(f"IN UNET:: {input.shape}, {self.in_dim}")
        # breakpoint()
        # if len(input.shape) == 3:
        #     assert input.shape[1] * input.shape[2] == self.in_dim
        # elif len(input.shape) == 4:
        #     assert input.shape[1] * input.shape[2] * input.shape[3] == self.in_dim
        if input2 is not None:
            assert input.shape == input2.shape
        input_shape = input.shape
        if self.out_channel is not None:
            output_shape = (input.shape[0], self.out_channel, *input.shape[2:])
        else:
            output_shape = input_shape
        input = input.reshape(input.shape[0], self.in_channel, -1)

        if input2 is not None:
            input2 = input2.reshape(input2.shape[0], 1, -1)
        # import pdb;pdb.set_trace()
        time = time.unsqueeze(-1)
        time_info1 = self.time_encode1(time).unsqueeze(1)
        if self.old:
            time_info2 = self.time_encode2(time).unsqueeze(1)
        else:
            time_info2 = time_info1

        # time_info = time_info.repeat((input.shape[0], 1, 1))

        if len(input.size()) == 2:
            input = input.view(input.size(0), 1, -1)

        if input2 is not None and len(input2.size()) == 2:
            input2 = input2.view(input2.size(0), 1, -1)

        if input2 is not None:
            input = torch.cat([input, input2], dim=1)
        input = input
        # input = torch.cat(
        #     [
        #         input,
        #         # time_info.repeat((1,input.shape[1],1)),
        #         torch.zeros(input.shape[0], input.shape[1], (self.real_input_dim - self.in_dim)).to(
        #             input.device
        #         ),
        #     ],
        #     dim=2,
        # )
        # import pdb; pdb.set_trace()
        # time_info = torch.cat([time_info, torch.zeros(time_info.shape[0],1,6).to(time_info.device) ], dim=2)
        # print("IN UNET")
        # print(input.shape, time_info.shape)
        emb_enc1 = self.enc1(input + time_info1)
        emb_enc2 = self.enc2(emb_enc1 + time_info1)
        emb_enc3 = self.enc3(emb_enc2 + time_info1)
        emb_enc4 = self.enc4(emb_enc3 + time_info1)
        # import pdb; pdb.set_trace()
        # emb_mid = emb_enc4
        emb_mid = self.mid(emb_enc4)    

        emb_dec1 = self.dec1(emb_mid + time_info2) + emb_enc3
        emb_dec2 = self.dec2(emb_dec1 + time_info2) + emb_enc2
        emb_dec3 = self.dec3(emb_dec2 + time_info2) + emb_enc1
        emb_dec4 = self.dec4(emb_dec3 + time_info2)
        # import pdb; pdb.set_trace()

        out = emb_dec4.reshape(output_shape)
        # if self.dec is not None:
        #     out = self.dec.Dec(out)

        return out

class AE_CNN_bottleneck_flow_conditional(nn.Module):
    def __init__(
        self,
        cond_dim,  # length of the conditional input (1d vector)
        in_channel,
        emb_dim=128,
        dec=None,
    ):
        super().__init__()

        self.channel_list = [64, 128, 256, 512]  # todo: self.channel_list*2

        # self.enc1 = nn.Sequential(nn.Conv1d(1, 10, 3, stride=1),nn.LeakyReLU(),nn.Conv1d(1, 10, 3, stride=1),)
        self.cond_dim = cond_dim
        self.fold_rate = 1
        self.kernal_size = 3
        self.dec = dec

        self.enc1 = ConditionalConvBlock(
            in_channel = in_channel,
            out_channel = self.channel_list[0],
            emb_dim = emb_dim,
            kernel_size = self.kernal_size,
            stride1 = 1,
            stride2 = self.fold_rate,
            padding = 1,
            activation = nn.LeakyReLU()
        )

        self.enc2 = ConditionalConvBlock(
            in_channel = self.channel_list[0],
            out_channel = self.channel_list[1],
            emb_dim = emb_dim,
            kernel_size = self.kernal_size,
            stride1 = 1,
            stride2 = self.fold_rate,
            padding = 1,
            activation = nn.LeakyReLU()
        )

        self.enc3 = ConditionalConvBlock(
            in_channel = self.channel_list[1],
            out_channel = self.channel_list[2],
            emb_dim = emb_dim,
            kernel_size = self.kernal_size,
            stride1 = 1,
            stride2 = self.fold_rate,
            padding = 1,
            activation = nn.LeakyReLU()
        )

        self.enc4 = ConditionalConvBlock(
            in_channel = self.channel_list[2],
            out_channel = self.channel_list[3],
            emb_dim = emb_dim,
            kernel_size = self.kernal_size,
            stride1 = 1,
            stride2 = self.fold_rate,
            padding = 1,
            activation = nn.LeakyReLU()
        )

        self.dec1 = ConditionalConvBlock(
            in_channel = self.channel_list[3],
            out_channel = self.channel_list[2],
            emb_dim = emb_dim,
            kernel_size = self.kernal_size,
            stride1 = self.fold_rate,
            stride2 = 1,
            padding = 1,
            activation = nn.LeakyReLU()
        )

        self.dec2 = ConditionalConvBlock(
            in_channel = self.channel_list[2],
            out_channel = self.channel_list[1],
            emb_dim = emb_dim,
            kernel_size = self.kernal_size,
            stride1 = self.fold_rate,
            stride2 = 1,
            padding = 1,
            activation = nn.LeakyReLU()
        )

        self.dec3 = ConditionalConvBlock(
            in_channel = self.channel_list[1],
            out_channel = self.channel_list[0],
            emb_dim = emb_dim,
            kernel_size = self.kernal_size,
            stride1 = self.fold_rate,
            stride2 = 1,
            padding = 1,
            activation = nn.LeakyReLU()
        )

        self.dec4 = ConditionalConvBlock(
            in_channel = self.channel_list[0],
            out_channel = in_channel,
            emb_dim = emb_dim,
            kernel_size = self.kernal_size,
            stride1 = self.fold_rate,
            stride2 = 1,
            padding = 1,
            activation = nn.LeakyReLU()
        )

        # map time to time embedding: (B, 1) -> (B, emb_dim)
        self.map_time = nn.Linear(1, emb_dim)

        # map conditional input to conditional embedding: (B, cond_dim) -> (B, cond_emb_dim)
        self.map_cond = nn.Linear(self.cond_dim, emb_dim)

        # linear layer to transform unified embedding: (B, emb_dim) -> (B, emb_dim)
        self.map_unified = nn.Linear(emb_dim, emb_dim)


    def forward(self, time, input, cond=None):
        input_shape = input.shape
        input = input.reshape(input.shape[0], 1, -1)
        time = time.unsqueeze(-1)
        time_info = F.silu(self.map_time(time)) # (B, 1) -> (B, emb_dim)

        # get conditional embedding
        if cond is not None:
            cond_info = self.map_cond(cond) # (B, cond_dim) -> (B, emb_dim)
            unified_emb = time_info + cond_info # (B, emb_dim)
        else:
            unified_emb = time_info

        unified_emb = F.silu(self.map_unified(unified_emb)) # (B, emb_dim) -> (B, emb_dim)

        if len(input.size()) == 2:
            input = input.view(input.size(0), 1, -1) # (B, emb_dim) -> (B, 1, emb_dim)

        emb_enc1 = self.enc1(input, unified_emb)
        emb_enc2 = self.enc2(emb_enc1, unified_emb)
        emb_enc3 = self.enc3(emb_enc2, unified_emb)
        emb_enc4 = self.enc4(emb_enc3, unified_emb)

        emb_dec1 = self.dec1(emb_enc4, unified_emb) + emb_enc3
        emb_dec2 = self.dec2(emb_dec1, unified_emb) + emb_enc2
        emb_dec3 = self.dec3(emb_dec2, unified_emb) + emb_enc1
        emb_dec4 = self.dec4(emb_dec3, unified_emb)

        emb_dec4 = emb_dec4.reshape(input_shape)
        # if self.dec is not None:
        #     emb_dec4 = self.dec.Dec(emb_dec4)

        return emb_dec4
