import math

import torch
from torch import nn
import torch.nn.functional as F


class Mini_ResBlock1D(nn.Module):
    def __init__(self, inst_norm_size, in_channel, out_channel, kernel_size, dropout, use_attention=False):
        super().__init__()
        self.norm = nn.InstanceNorm1d(inst_norm_size)
        self.activation1 = Swish()
        self.conv1 = nn.Conv1d(in_channel, out_channel, kernel_size, padding=1)
        self.activation2 = Swish()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channel, out_channel, kernel_size, padding=1)
        self.skip = nn.Conv1d(in_channel, out_channel, 1) if in_channel != out_channel else None
        self.attention = SelfAttention1D(out_channel) if use_attention else None

    def forward(self, input):
        out = self.conv1(self.activation1(self.norm(input)))
        # out = self.conv2((self.activation2(self.norm(out))))
        # out = self.conv2(self.dropout(self.norm(self.activation2(out))))
        if self.skip is not None:
            input = self.skip(input)
        out = out + input
        if self.attention is not None:
            out = self.attention(out)

        return self.activation2(self.norm(out))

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

class AE_CNN_bottleneck_potential_old(nn.Module):
    def __init__(
            self,
            in_dim,
            in_channel,
            out_channel=None,
            time_step=1000,
            dec=None,
            fold_rate=1,  # Increased fold_rate for more downsampling
    ):
        super().__init__()

        self.channel_list = [64, 128, 256, 512]
        # self.channel_list = [256, 512, 1024, 2048]
        self.in_dim = in_dim
        self.fold_rate = fold_rate
        self.kernel_size = 3
        self.dec = dec
        self.real_input_dim = in_dim

        # Encoder with increased fold_rate for more aggressive downsampling
        self.enc1 = nn.Sequential(
            # nn.InstanceNorm1d(self.real_input_dim),
            # nn.Conv1d(in_channel, self.channel_list[0], self.kernel_size, stride=1, padding=1),
            # Swish(),
            # nn.InstanceNorm1d(self.real_input_dim),
            Mini_ResBlock1D(self.real_input_dim, in_channel, self.channel_list[0], self.kernel_size, 0.0),
            nn.Conv1d(self.channel_list[0], self.channel_list[0], self.kernel_size, stride=self.fold_rate, padding=1),
        )
        self.enc2 = nn.Sequential(
            Mini_ResBlock1D(self.real_input_dim // self.fold_rate, self.channel_list[0], self.channel_list[1], self.kernel_size, 0.0),
            nn.Conv1d(self.channel_list[1], self.channel_list[1], self.kernel_size, stride=self.fold_rate, padding=1),
        )
        self.enc3 = nn.Sequential(
            # Swish(),
            # nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 2),
            # nn.Conv1d(self.channel_list[1], self.channel_list[2], self.kernel_size, stride=1, padding=1),
            # Swish(),
            # nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 2),
            Mini_ResBlock1D(self.real_input_dim // self.fold_rate ** 2, self.channel_list[1], self.channel_list[2], self.kernel_size, 0.0),
            nn.Conv1d(self.channel_list[2], self.channel_list[2], self.kernel_size, stride=self.fold_rate, padding=1),
        )
        self.enc4 = nn.Sequential(
            # Swish(),
            # nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 3),
            # nn.Conv1d(self.channel_list[2], self.channel_list[3], self.kernel_size, stride=1, padding=1),
            # Swish(),
            # nn.InstanceNorm1d(self.real_input_dim // self.fold_rate ** 3),
            Mini_ResBlock1D(self.real_input_dim // self.fold_rate ** 3, self.channel_list[2], self.channel_list[3], self.kernel_size, 0.0),
            nn.Conv1d(self.channel_list[3], self.channel_list[3], self.kernel_size, stride=self.fold_rate, padding=1),
        )

        self.mid = nn.ModuleList(
            [
                Mini_ResBlock1D(self.real_input_dim // self.fold_rate ** 4, self.channel_list[3], self.channel_list[3], self.kernel_size, 0.0, False),
                Mini_ResBlock1D(self.real_input_dim // self.fold_rate ** 4, self.channel_list[3], self.channel_list[3], self.kernel_size, 0.0, False),
            ]
        )

        # Decoder (upsampling) layers
        self.dec4 = nn.Sequential(
            Mini_ResBlock1D(self.real_input_dim // self.fold_rate ** 3, self.channel_list[3], self.channel_list[2], self.kernel_size, 0.0),
            nn.Conv1d(self.channel_list[2], self.channel_list[2], self.kernel_size, stride=1, padding=1),
        )
        self.dec3 = nn.Sequential(
            Mini_ResBlock1D(self.real_input_dim // self.fold_rate ** 2, self.channel_list[2], self.channel_list[1], self.kernel_size, 0.0),
            nn.Conv1d(self.channel_list[1], self.channel_list[1], self.kernel_size, stride=1, padding=1),
        )
        self.dec2 = nn.Sequential(
            Mini_ResBlock1D(self.real_input_dim // self.fold_rate, self.channel_list[1], self.channel_list[0], self.kernel_size, 0.0),
            nn.Conv1d(self.channel_list[0], self.channel_list[0], self.kernel_size, stride=1, padding=1),
        )
        self.dec1 = nn.Sequential(
            Mini_ResBlock1D(self.real_input_dim, self.channel_list[0], in_channel, self.kernel_size, 0.0),
            nn.Conv1d(in_channel, in_channel, self.kernel_size, stride=1, padding=1),
        )

        # Pooling and Linear layers to reduce to scalar output
        # self.pool = nn.AdaptiveAvgPool1d(1)
        # self.fc1 = nn.Linear(self.channel_list[3], self.channel_list[3]//2)
        # self.fc2 = nn.Linear(self.channel_list[3]//2, 1)

        self.time_encode = nn.Sequential(
            nn.Linear(1, self.real_input_dim)
        )
        # Account for folding with ceiling division
        # self.time_encode2 = nn.Linear(1, math.ceil(self.real_input_dim / fold_rate))
        # self.time_encode3 = nn.Linear(1, math.ceil(self.real_input_dim / (fold_rate ** 2)))
        # self.time_encode4 = nn.Linear(1, math.ceil(self.real_input_dim / (fold_rate ** 3)))

    def forward(self, time, input, input2=None, cond=None):
        if len(input.shape) == 3:
            assert input.shape[1] * input.shape[2] == self.in_dim
        elif len(input.shape) == 4:
            assert input.shape[1] * input.shape[2] * input.shape[3] == self.in_dim

        if input2 is not None:
            assert input.shape == input2.shape

        input = input.reshape(input.shape[0], 1, -1)
        if input2 is not None:
            input2 = input2.reshape(input2.shape[0], 1, -1)

        time = time.unsqueeze(-1)
        time_info1 = self.time_encode(time).unsqueeze(1)
        # time_info2 = self.time_encode2(time).unsqueeze(1)
        # time_info3 = self.time_encode3(time).unsqueeze(1)
        # time_info4 = self.time_encode4(time).unsqueeze(1)

        if len(input.size()) == 2:
            input = input.view(input.size(0), 1, -1)
        if input2 is not None and len(input2.size()) == 2:
            input2 = input2.view(input2.size(0), 1, -1)
        if input2 is not None:
            input = torch.cat([input, input2], dim=1)

        emb1 = self.enc1(input + time_info1)
        emb2 = self.enc2(emb1 + time_info1)
        emb3 = self.enc3(emb2 + time_info1)
        emb4 = self.enc4(emb3 + time_info1)

        for layer in self.mid:
            mid = layer(emb4)

        x = self.dec4(mid + time_info1) + emb3
        x = self.dec3(x + time_info1) + emb2
        x = self.dec2(x + time_info1) + emb1
        x = self.dec1(x + time_info1)

        return x

class AE_CNN_bottleneck_potential_new(nn.Module):
    def __init__(
            self,
            in_dim,
            in_channel,
            out_channel=None,
            time_step=1000,
            dec=None,
            fold_rate=1,  # Increased fold_rate for more downsampling
    ):
        super().__init__()
        self.channel_list = [64, 128, 256, 512]
        # self.channel_list = [128, 256, 512, 1024]
        self.in_dim = in_dim
        self.fold_rate = fold_rate
        self.kernel_size = 3
        self.dec = dec
        self.real_input_dim = in_dim

        # Encoder with increased fold_rate for more aggressive downsampling
        self.enc1 = nn.Sequential(
            Mini_ResBlock1D(self.real_input_dim, in_channel, self.channel_list[0], self.kernel_size, 0.0),
            nn.Conv1d(self.channel_list[0], self.channel_list[0], self.kernel_size, stride=self.fold_rate, padding=1),
        )
        self.enc2 = nn.Sequential(
            Mini_ResBlock1D(self.real_input_dim // self.fold_rate, self.channel_list[0], self.channel_list[1], self.kernel_size, 0.0),
            nn.Conv1d(self.channel_list[1], self.channel_list[1], self.kernel_size, stride=self.fold_rate, padding=1),
        )
        self.enc3 = nn.Sequential(
            Mini_ResBlock1D(self.real_input_dim // self.fold_rate ** 2, self.channel_list[1], self.channel_list[2], self.kernel_size, 0.0),
            nn.Conv1d(self.channel_list[2], self.channel_list[2], self.kernel_size, stride=self.fold_rate, padding=1),
        )
        self.enc4 = nn.Sequential(
            Mini_ResBlock1D(self.real_input_dim // self.fold_rate ** 3, self.channel_list[2], self.channel_list[3], self.kernel_size, 0.0),
            nn.Conv1d(self.channel_list[3], self.channel_list[3], self.kernel_size, stride=self.fold_rate, padding=1),
        )

        self.mid = nn.ModuleList(
            [
                Mini_ResBlock1D(self.real_input_dim // self.fold_rate ** 4, self.channel_list[3], self.channel_list[3], self.kernel_size, 0.0, False),
                Mini_ResBlock1D(self.real_input_dim // self.fold_rate ** 4, self.channel_list[3], self.channel_list[3], self.kernel_size, 0.0, False),
            ]
        )

        # Decoder (upsampling) layers
        mid_channels = self.channel_list[-1]
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(mid_channels, mid_channels // 2)
        self.fc2 = nn.Linear(mid_channels // 2, 1)

        # Pooling and Linear layers to reduce to scalar output
        # self.pool = nn.AdaptiveAvgPool1d(1)
        # self.fc1 = nn.Linear(self.channel_list[3], self.channel_list[3]//2)
        # self.fc2 = nn.Linear(self.channel_list[3]//2, 1)

        # self.time_encode = nn.Sequential(
        #     nn.Linear(1, self.real_input_dim),
        #     nn.SiLU(),  # Swish activation
        #     nn.Linear(self.real_input_dim, self.real_input_dim)
        # )
        # Account for folding with ceiling division
        self.time_encode1 = nn.Linear(1, self.real_input_dim)
        self.time_encode2 = nn.Linear(1, math.ceil(self.real_input_dim / fold_rate))
        self.time_encode3 = nn.Linear(1, math.ceil(self.real_input_dim / (fold_rate ** 2)))
        self.time_encode4 = nn.Linear(1, math.ceil(self.real_input_dim / (fold_rate ** 3)))

    def forward(self, time, input, input2=None, cond=None):
        if len(input.shape) == 3:
            assert input.shape[1] * input.shape[2] == self.in_dim
        elif len(input.shape) == 4:
            assert input.shape[1] * input.shape[2] * input.shape[3] == self.in_dim

        if input2 is not None:
            assert input.shape == input2.shape

        input = input.reshape(input.shape[0], 1, -1)
        if input2 is not None:
            input2 = input2.reshape(input2.shape[0], 1, -1)

        time = time.unsqueeze(-1)
        time_info1 = self.time_encode1(time).unsqueeze(1)
        time_info2 = self.time_encode2(time).unsqueeze(1)
        time_info3 = self.time_encode3(time).unsqueeze(1)
        time_info4 = self.time_encode4(time).unsqueeze(1)

        if len(input.size()) == 2:
            input = input.view(input.size(0), 1, -1)
        if input2 is not None and len(input2.size()) == 2:
            input2 = input2.view(input2.size(0), 1, -1)
        if input2 is not None:
            input = torch.cat([input, input2], dim=1)

        emb1 = self.enc1(input + time_info1)
        emb2 = self.enc2(emb1 + time_info2)
        emb3 = self.enc3(emb2 + time_info3)
        emb4 = self.enc4(emb3 + time_info4)

        for layer in self.mid:
            mid = layer(emb4)

        x = self.pool(mid)
        x = x.squeeze(-1)
        x = self.fc1(x)
        x = F.silu(x)
        x = self.fc2(x)
        x = x.squeeze(-1)  # [batch]

        return x
        
class AE_CNN_bottleneck_potential(nn.Module):
    def __init__(
            self,
            in_dim,
            in_channel,
            out_channel=None,
            time_step=1000,
            dec=None,
            fold_rate=4,  # Increased fold_rate for more downsampling
            num_layers=4, # Number of encoder/decoder layers
            base_channels=64,  # Base channel size for the first layer
            use_conditioning=False,
            cond_dim=0,  # Dimension of conditioning input if used
            start_time_emb_idx=0,
            sin_time_emb=True,  # Use sinusoidal time embeddings
    ):
        super().__init__()

        self.in_dim = in_dim
        self.in_channel = in_channel
        self.fold_rate = fold_rate
        self.kernel_size = 3
        self.dec = dec
        self.real_input_dim = in_dim
        self.num_layers = num_layers
        self.start_time_emb_idx = start_time_emb_idx

        # Define channel list dynamically based on num_layers
        self.channel_list = [base_channels * (2 ** i) for i in range(num_layers)]

        # Encoder blocks
        self.encoders = nn.ModuleList()
        input_channels = in_channel
        input_dim = self.real_input_dim
        for i in range(num_layers):
            out_channels = self.channel_list[i]
            enc = nn.Sequential(
                Mini_ResBlock1D(input_dim, input_channels, out_channels, self.kernel_size, 0.0),
                nn.Conv1d(out_channels, out_channels, self.kernel_size, stride=self.fold_rate, padding=1),
            )
            self.encoders.append(enc)
            input_channels = out_channels
            input_dim = input_dim // self.fold_rate

        # Mid blocks
        mid_dim = self.real_input_dim // (self.fold_rate ** num_layers)
        mid_channels = self.channel_list[-1]
        self.mid = nn.ModuleList([
            Mini_ResBlock1D(mid_dim, mid_channels, mid_channels, self.kernel_size, 0.0, False),
            Mini_ResBlock1D(mid_dim, mid_channels, mid_channels, self.kernel_size, 0.0, False),
        ])

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(mid_channels, mid_channels // 2)
        self.fc2 = nn.Linear(mid_channels // 2, 1)

        self.use_conditioning = use_conditioning
        if use_conditioning:
            assert cond_dim > 0, "Conditioning dimension must be greater than 0"
            self.cond_dim = cond_dim
            self.cond_encoders = nn.ModuleList()
            self.cond_combined_encoders = nn.ModuleList()
            # self.map_conditional = nn.Linear(self.cond_dim, time_embed_dim)
            # self.map_combined = nn.Linear(2 * time_embed_dim, time_embed_dim)

        # Time encodings for each encoder layer and mid
        assert 0 <= start_time_emb_idx < num_layers, "start_time_emb_idx must be less than num_layers"
        print(f"Using {num_layers} layers with start_time_emb_idx={start_time_emb_idx} and fold_rate={fold_rate}")
        print(f"Using {'sinusoidal' if sin_time_emb else 'linear'} time embeddings")
        self.time_encoders = nn.ModuleList() if not sin_time_emb else []
        input_dim = self.real_input_dim / (self.fold_rate ** start_time_emb_idx)
        for i in range(num_layers - start_time_emb_idx):
            dim = math.ceil(input_dim)
            if sin_time_emb:
            # Use fixed_sinusoidal_time_embedding with dimension filled in
                self.time_encoders.append(lambda t, d=dim: fixed_sinusoidal_time_embedding(t, d))
            else:
                self.time_encoders.append(nn.Linear(1, dim))
            if use_conditioning:
                self.cond_encoders.append(nn.Linear(self.cond_dim, dim))
                self.cond_combined_encoders.append(nn.Linear(2 * dim, dim))
            input_dim = input_dim / self.fold_rate
        mid_dim = math.ceil(self.real_input_dim / (self.fold_rate ** num_layers))
        if sin_time_emb:
            self.time_encode_mid = lambda t, d=mid_dim: fixed_sinusoidal_time_embedding(t, d)
        else:
            self.time_encode_mid = nn.Linear(1, mid_dim)
        # Have embedding over the channel dimension instead
        # for i in range(num_layers - start_time_emb_idx):
        #     time_embed_dim = in_channel if (i == 0 and start_time_emb_idx == 0) else self.channel_list[start_time_emb_idx + i - 1]
        #     self.time_encoders.append(TimeModule(1, time_embed_dim))
        #     if use_conditioning:
        #         self.cond_encoders.append(TimeModule(self.cond_dim, time_embed_dim))
        #         self.cond_combined_encoders.append(nn.Linear(time_embed_dim * 2, time_embed_dim))

        # mid_time_embed_dim = self.channel_list[-1]
        # self.time_encode_mid = TimeModule(1, mid_time_embed_dim)

    def forward(self, time, input, input2=None, cond=None):
        # If self.use_conditioning is True, cond must be provided
        assert not (self.use_conditioning and cond is None), "Conditioning input must be provided if use_conditioning is True"

        if input2 is not None:
            assert input.shape == input2.shape

        input = input.reshape(input.shape[0], self.in_channel, -1)
        if input2 is not None:
            input2 = input2.reshape(input2.shape[0], 1, -1)
        batch_size = input.shape[0]

        if cond is not None:
            assert cond.shape[0] == input.shape[0], "Conditioning input must match batch size of input"
            assert cond.shape[-1] == self.cond_dim, f"Conditioning input must have {self.cond_dim} dimensions"
            # Assumes cond of shape [batch_size, cond_dim]
            cond = cond.reshape(cond.shape[0], self.cond_dim)

        time = time.unsqueeze(-1)
        # Prepare time encodings for each encoder layer
        emb_infos = []
        for i in range(self.num_layers - self.start_time_emb_idx):
            # Repeat along channel dimension to match input channels at each layer
            repeat_channels = self.in_channel if i == 0 else self.channel_list[self.start_time_emb_idx + i - 1]
            time_info = self.time_encoders[i](time).unsqueeze(1)
            if self.use_conditioning and cond is not None:
                cond_info = self.cond_encoders[i](cond).unsqueeze(1) 
                time_info = torch.cat([time_info, cond_info], dim=-1)
                time_info = self.cond_combined_encoders[i](time_info)
            emb_infos.append(time_info)
        # Embeddings over the channel dimension instead of input dimension 
        # for i, time_encoder in enumerate(self.time_encoders):
        #     time_info = time_encoder(time) # [batch_size, repeat_channels, 1]
        #     if self.use_conditioning and cond is not None:
        #         cond_info = self.cond_encoders[i](cond).reshape(batch_size, -1)  # [batch_size, repeat_channels]
        #         time_info = torch.cat([time_info, cond_info], dim=1)  # Concatenate along channel dimension
        #         time_info = self.cond_combined_encoders[i](time_info)  # Combine time and conditioning info
        #     emb_infos.append(time_info.unsqueeze(-1))  # Add channel dimension

        # Insert zeroes for layers before start_time_emb_idx
        for i in range(self.start_time_emb_idx):
            repeat_channels = self.in_channel if i == 0 else self.channel_list[i-1]
            emb_infos.insert(0, torch.zeros((batch_size, repeat_channels, 1), device=input.device))
        # Mid time encoding
        time_info_mid = self.time_encode_mid(time).unsqueeze(1)

        if len(input.size()) == 2:
            input = input.view(input.size(0), 1, -1)
        if input2 is not None and len(input2.size()) == 2:
            input2 = input2.view(input2.size(0), 1, -1)
        if input2 is not None:
            input = torch.cat([input, input2], dim=1)

        x = input
        for i, encoder in enumerate(self.encoders):
            x = encoder(x + emb_infos[i])

        for layer in self.mid:
            x = layer(x + time_info_mid)

        # Pool and flatten
        x = self.pool(x)  # [batch, channels, 1]
        x = x.squeeze(-1)  # [batch, channels]
        x = self.fc1(x)
        x = F.silu(x)
        x = self.fc2(x)
        x = x.squeeze(-1)  # [batch]
        return x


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
        half_dim = self.dim // 2
        self.inv_freq = torch.exp(
            torch.arange(half_dim, dtype=torch.float32)
            * (-math.log(10000) / (half_dim - 1))
        )

    def forward(self, input):
        shape = input.shape
        input = input.view(-1).to(torch.float32)
        sinusoid_in = torch.outer(input, self.inv_freq.to(input.device))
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


class UNet(nn.Module):
    def __init__(
        self,
        in_channel,
        channel,
        channel_multiplier,
        n_res_blocks,
        attn_strides,
        dropout=0,
        fold=1,
        num_classes=10,  # for cifar10
    ):
        super().__init__()

        self.fold = fold

        time_dim = channel * 4

        n_block = len(channel_multiplier)

        self.time = nn.Sequential(
            TimeEmbedding(channel),
            linear(channel, time_dim),
            Swish(),
            linear(time_dim, time_dim),
        )

        down_layers = [conv2d(in_channel * (fold**2), channel, 3, padding=1)]
        feat_channels = [channel]
        in_channel = channel
        for i in range(n_block):
            for _ in range(n_res_blocks):
                channel_mult = channel * channel_multiplier[i]

                down_layers.append(
                    ResBlockWithAttention(
                        in_channel,
                        channel_mult,
                        time_dim,
                        dropout,
                        use_attention=2**i in attn_strides,
                    )
                )

                feat_channels.append(channel_mult)
                in_channel = channel_mult

            if i != n_block - 1:
                down_layers.append(Downsample(in_channel))
                feat_channels.append(in_channel)

        self.down = nn.ModuleList(down_layers)

        self.mid = nn.ModuleList(
            [
                ResBlockWithAttention(
                    in_channel,
                    in_channel,
                    time_dim,
                    dropout=dropout,
                    use_attention=True,
                ),
                ResBlockWithAttention(
                    in_channel, in_channel, time_dim, dropout=dropout
                ),
            ]
        )

        # self.out = nn.Sequential(
        #     nn.GroupNorm(32, in_channel),
        #     Swish(),
        #     conv2d(in_channel, 3 * (fold ** 2), 3, padding=1, scale=1e-10),
        # )

        self.out = nn.Sequential(
            nn.GroupNorm(32, in_channel),
            Swish(),
            # conv2d(in_channel, 16, 3, padding=1, scale=1e-10),
            conv2d(in_channel, 3, 3, padding=1, scale=1e-10),
        )

        if num_classes is not None:
            self.label_emb = nn.Embedding(num_classes, time_dim)
        #     self.label_emb = nn.Sequential(
        #     # nn.Linear(num_classes, 256),
        #     nn.ReLU(),
        #     nn.Linear(256, time_dim),
        # )

    def forward(self, input, time, cond=None):
        # import pdb; pdb.set_trace()
        time_embed = self.time(time) + self.label_emb(cond)

        feats = []

        out = spatial_fold(input, self.fold)
        for layer in self.down:
            if isinstance(layer, ResBlockWithAttention):
                out = layer(out, time_embed)

            else:
                out = layer(out)

            feats.append(out)

        for layer in self.mid:
            out = layer(out, time_embed)

        out = self.out(out)
        # out = spatial_unfold(out, self.fold)

        return out

class UNet1D(nn.Module):
    def __init__(
        self,
        in_dim,
        channel,
        channel_multiplier,
        n_res_blocks,
        attn_strides,
        dropout=0,
        num_classes=None,
    ):
        super().__init__()

        self.in_dim = in_dim
        time_dim = channel * 4
        n_block = len(channel_multiplier)

        self.time = nn.Sequential(
            TimeEmbedding(channel),
            linear(channel, time_dim),
            Swish(),
            linear(time_dim, time_dim),
        )

        # Input: [B, dim] -> [B, 1, dim]
        down_layers = [nn.Conv1d(1, channel, 3, padding=1)]
        feat_channels = [channel]
        in_channel = channel
        for i in range(n_block):
            for _ in range(n_res_blocks):
                channel_mult = channel * channel_multiplier[i]
                down_layers.append(
                    ResBlock1D(
                        in_channel,
                        channel_mult,
                        time_dim,
                        dropout,
                        use_attention=2**i in attn_strides,
                    )
                )
                feat_channels.append(channel_mult)
                in_channel = channel_mult
            if i != n_block - 1:
                down_layers.append(Downsample1D(in_channel))
                feat_channels.append(in_channel)

        self.down = nn.ModuleList(down_layers)

        self.mid = nn.ModuleList(
            [
                ResBlock1D(
                    in_channel,
                    in_channel,
                    time_dim,
                    dropout=dropout,
                    use_attention=True,
                ),
                ResBlock1D(
                    in_channel, in_channel, time_dim, dropout=dropout
                ),
            ]
        )

        # Output: [B, C, L] -> [B, C] -> [B, 1]
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(in_channel, in_channel // 2)
        self.fc2 = nn.Linear(in_channel // 2, 1)

        if num_classes is not None:
            self.label_emb = nn.Embedding(num_classes, time_dim)

    def forward(self, time, input, cond=None):
        # input: [B, dim]
        input = input.unsqueeze(1)  # [B, 1, dim]
        time_embed = self.time(time)
        if hasattr(self, "label_emb") and cond is not None:
            time_embed = time_embed + self.label_emb(cond)

        out = input
        for layer in self.down:
            if isinstance(layer, ResBlock1D):
                out = layer(out, time_embed)
            else:
                out = layer(out)

        for layer in self.mid:
            out = layer(out, time_embed)

        out = self.pool(out).squeeze(-1)  # [B, C]
        out = F.softplus(self.fc1(out))
        out = self.fc2(out)
        return out.squeeze(-1)  # [B]

# Helper 1D blocks
class ResBlock1D(nn.Module):
    def __init__(self, in_channel, out_channel, time_dim, dropout, use_attention=False):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channel)
        self.activation1 = Swish()
        self.conv1 = nn.Conv1d(in_channel, out_channel, 3, padding=1)
        self.time = nn.Sequential(Swish(), linear(time_dim, out_channel))
        self.norm2 = nn.GroupNorm(8, out_channel)
        self.activation2 = Swish()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channel, out_channel, 3, padding=1)
        self.skip = nn.Conv1d(in_channel, out_channel, 1) if in_channel != out_channel else None
        self.attention = SelfAttention1D(out_channel) if use_attention else None

    def forward(self, input, time):
        batch = input.shape[0]
        out = self.conv1(self.activation1(self.norm1(input)))
        out = out + self.time(time).view(batch, -1, 1)
        out = self.conv2(self.dropout(self.activation2(self.norm2(out))))
        if self.skip is not None:
            input = self.skip(input)
        out = out + input
        if self.attention is not None:
            out = self.attention(out)
        return out

class Downsample1D(nn.Sequential):
    def __init__(self, channel):
        super().__init__(nn.Conv1d(channel, channel, 3, stride=4, padding=1))

class SelfAttention1D(nn.Module):
    def __init__(self, in_channel):
        super().__init__()
        self.norm = nn.GroupNorm(8, in_channel)
        self.qkv = nn.Conv1d(in_channel, in_channel * 3, 1)
        self.out = nn.Conv1d(in_channel, in_channel, 1)

    def forward(self, x):
        B, C, L = x.shape
        # norm = self.norm(x)
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=1)
        attn = torch.softmax(torch.bmm(q.transpose(1,2), k.transpose(1,2).transpose(1,2)) / (C ** 0.5), dim=-1)
        out = torch.bmm(attn, v.transpose(1,2)).transpose(1,2)
        out = self.out(out)
        return out + x