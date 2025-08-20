import math
from typing import Type, Optional, Union
from torch import nn
from .nfn_layers import HNPLinear, NPLinear, TupleOp, Pointwise, SimpleLayerNorm, LearnedScale, HNPSLinear, HNPS_SirenLinear
from .nfn_layers import HNPTimeLinear, NPTimeLinear, HNPSTimeLinear, HNPSTime_SirenLinear, TimestepBlock
from .nfn_layers import GaussianFourierFeatureTransform, IOSinusoidalEncoding, FlattenWeights, UnflattenWeights, VectorizeWeights, UnvectorizeWeights
from .utils_D2N_stage2 import timestep_embedding
import torch

MODE2LAYER = {
    "PT": Pointwise,
    "NP": NPLinear,
    "NP-PosEmb": lambda *args, **kwargs: NPLinear(*args, io_embed=True, **kwargs),
    "HNP": HNPLinear,
    "HNPS": HNPSLinear
}

TIMEMODE2LAYER = {
    "PT": Pointwise,
    "NP": NPTimeLinear,
    "NP-PosEmb": lambda *args, **kwargs: NPTimeLinear(*args, io_embed=True, **kwargs),
    "HNP": HNPTimeLinear,
    "HNPS": HNPSTimeLinear,
    "HNPSSiren": HNPSTime_SirenLinear,
}

def print_grad_fn_chain(tensor, max_depth=5):
    fn = tensor.grad_fn
    depth = 0
    while fn is not None and depth < max_depth:
        print(f"{'  '*depth}{fn}")
        if hasattr(fn, 'next_functions'):
            fn = fn.next_functions[0][0] if fn.next_functions else None
        else:
            fn = None
        depth += 1
class MLPTransferNet(nn.Module):
    def __init__(
        self,
        network_spec,
        h_size=1000,
        out_scale=0.01,
        hidden_chan= 128,
        hidden_layers= 3,
        mode= "HNP",
        init_type= "pytorch_default"

    ):
        super().__init__()
        num_params = network_spec.get_num_params()
        self.hnet = nn.Sequential(
            FlattenWeights(network_spec),
            nn.Flatten(start_dim=-2),
            nn.Linear(num_params, h_size),
            nn.ReLU(),
            nn.Linear(h_size, h_size),
            nn.ReLU(),
            nn.Linear(h_size, h_size),
            nn.ReLU(),
            nn.Linear(h_size, num_params),
        )
        self.unflatten = UnflattenWeights(network_spec)
        self.scale = LearnedScale(network_spec, out_scale)

    def forward(self, params):
        return self.scale(self.unflatten(self.hnet(params).unsqueeze(-1)))

class MLPTimeTransferNet(nn.Module):
    def __init__(
        self,
        network_spec,
        h_size=1000,
        out_scale=0.01,
        hidden_chan= 128,
        hidden_layers= 3,
        mode= "HNP",
        init_type= "pytorch_default"

    ):
        super().__init__()
        self.h_size = h_size
        time_embed_dim = h_size
        self.time_embed = nn.Sequential(
            nn.Linear(h_size, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        num_params = network_spec.get_num_params()
        print(f"Number of parameters in the network: {num_params}")
        self.hnet = nn.Sequential(
            FlattenWeights(network_spec),
            nn.Flatten(start_dim=-2),
            nn.Linear(num_params, h_size),
            nn.Tanh(),
            nn.Linear(h_size, h_size),
            nn.Tanh(),
            nn.Linear(h_size, h_size),
            nn.Tanh(),
            nn.Linear(h_size, num_params),
        )
        self.unflatten = UnflattenWeights(network_spec)
        self.scale = LearnedScale(network_spec, out_scale)

    def forward(self, time, params):
        emb = timestep_embedding(time, self.h_size)
        emb = self.time_embed(emb)
        x = params
        for i, layer in enumerate(self.hnet):
            if isinstance(layer, nn.Linear) and i != len(self.hnet) - 1:  # Skip the last layer
                x = layer(x) + emb
            else:
                x = layer(x)
        return self.scale(self.unflatten(x.unsqueeze(-1)))

InpEncTypes = Optional[Union[Type[GaussianFourierFeatureTransform], Type[Pointwise]]]
class TransferNet(nn.Module):
    def __init__(
        self,
        network_spec,
        hidden_chan,
        hidden_layers,
        inp_enc_cls: InpEncTypes=None,
        pos_enc_cls: Optional[Type[IOSinusoidalEncoding]]=None,
        mode="full",
        lnorm=False,
        out_scale=0.01,
        dropout=0,
        special=False,
        init_type="pytorch_default",
        hidden_channels=16
    ):
        super().__init__()
        layers = []
        last_channels=1
        in_channels = 1
        if special:
            layers.append(HNPS_SirenLinear(network_spec, in_channels=1, out_channels=hidden_channels,init_type=init_type))
            layers.append(HNPS_SirenLinear(network_spec, in_channels=hidden_channels, out_channels=last_channels,init_type=init_type))
            in_channels = last_channels
        
        if inp_enc_cls is not None:
            inp_enc = inp_enc_cls(network_spec, in_channels)
            layers.append(inp_enc)
            in_channels = inp_enc.out_channels
        if pos_enc_cls is not None:
            pos_enc = pos_enc_cls(network_spec)
            layers.append(pos_enc)
            in_channels = pos_enc.num_out_chan(in_channels)
        layer_cls = MODE2LAYER[mode]
        
        layers.append(layer_cls(network_spec, in_channels=in_channels, out_channels=hidden_chan))
        if lnorm:
            layers.append(SimpleLayerNorm(network_spec, hidden_chan))
        layers.append(TupleOp(nn.ReLU()))   
        if dropout > 0:
            layers.append(TupleOp(nn.Dropout(dropout)))
        
        for _ in range(hidden_layers - 1):
            layers.append(layer_cls(network_spec, in_channels=hidden_chan, out_channels=hidden_chan))
            if lnorm:
                layers.append(SimpleLayerNorm(network_spec, hidden_chan))
            layers.append(TupleOp(nn.ReLU())) 
        layers.append(layer_cls(network_spec, in_channels=hidden_chan, out_channels=1))
        layers.append(LearnedScale(network_spec, out_scale))
        self.hnet = nn.Sequential(*layers)
        print("test")

    def forward(self, params):
        x = params
        for layer in self.hnet:
            x = layer(x)
        return x
    
class TransferTimeNet(nn.Module):
    def __init__(
        self,
        network_spec,
        hidden_chan,
        hidden_layers,
        inp_enc_cls: InpEncTypes=None,
        pos_enc_cls: Optional[Type[IOSinusoidalEncoding]]=None,
        mode="full",
        lnorm=False,
        out_scale=0.01,
        dropout=0,
        special=False,
        init_type="pytorch_default",
        hidden_channels=16
    ):


        super().__init__()
        layers = []
        self.hidden_channels = hidden_channels

        time_embed_dim = hidden_channels * 2
        self.time_embed = nn.Sequential(
            nn.Linear(hidden_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        last_channels = hidden_channels
        in_channels = 1
        if special:
            # layers.append(
            #     HNPSTime_SirenLinear(
            #         network_spec,
            #         in_channels=in_channels,
            #         out_channels=hidden_channels, emb_channels=time_embed_dim,
            #         init_type=init_type,
            #     )
            # )
            # layers.append(TupleOp(torch.sin))
            # layers.append(
            #     HNPSTime_SirenLinear(
            #         network_spec,
            #         in_channels=hidden_channels,
            #         out_channels=hidden_channels, emb_channels=time_embed_dim,
            #         init_type=init_type,
            #     )
            # )
            # layers.append(TupleOp(torch.sin))
            # layers.append(
            #     HNPSTime_SirenLinear(
            #         network_spec,
            #         in_channels=hidden_channels,
            #         out_channels=last_channels, emb_channels=time_embed_dim,
            #         init_type=init_type,
            #     )
            # )
            # layers.append(TupleOp(torch.abs))
            # in_channels = last_channels
            layers.append(
                HNPSLinear(
                    network_spec,
                    in_channels=in_channels,
                    out_channels=hidden_channels,
                    init_type=init_type,
                )
            )
            layers.append(TupleOp(torch.tanh))
            layers.append(
                HNPSLinear(
                    network_spec, in_channels=hidden_channels, out_channels=hidden_channels, init_type=init_type
                )
            )
            layers.append(TupleOp(torch.tanh))
            layers.append(
                HNPSLinear(
                    network_spec, in_channels=hidden_channels, out_channels=last_channels, init_type=init_type
                )
            )

            layers.append(TupleOp(torch.abs))
            in_channels = last_channels

        if inp_enc_cls is not None:
            inp_enc = inp_enc_cls(network_spec, in_channels)
            layers.append(inp_enc)
            in_channels = inp_enc.out_channels
        if pos_enc_cls is not None:
            pos_enc = pos_enc_cls(network_spec, in_channels)
            layers.append(pos_enc)
            # in_channels = pos_enc.num_out_chan(in_channels)
        layer_cls = TIMEMODE2LAYER[mode]
        
        layers.append(layer_cls(network_spec, in_channels=in_channels, out_channels=hidden_chan, emb_channels=time_embed_dim))
        if lnorm:
            layers.append(SimpleLayerNorm(network_spec, hidden_chan))
        layers.append(TupleOp(nn.SiLU()))   
        if dropout > 0:
            layers.append(TupleOp(nn.Dropout(dropout)))
        
        for _ in range(hidden_layers - 1):
            layers.append(layer_cls(network_spec, in_channels=hidden_chan, out_channels=hidden_chan, emb_channels=time_embed_dim))
            if lnorm:
                layers.append(SimpleLayerNorm(network_spec, hidden_chan))
            layers.append(TupleOp(nn.SiLU())) 
        layers.append(layer_cls(network_spec, in_channels=hidden_chan, out_channels=1, emb_channels=time_embed_dim))
        layers.append(LearnedScale(network_spec, out_scale))
        self.hnet = nn.Sequential(*layers)
        # Print number of params in each layer
        for i, layer in enumerate(self.hnet):
            param_count = sum(p.numel() for _, p in layer.named_parameters())
            if param_count > 0:
                print(f"Layer {i}: {layer.__class__.__name__} has {param_count} parameters.")
            else:
                print(f"Layer {i}: {layer.__class__.__name__} has no parameters.")

    def forward(self, time, params):
        emb = timestep_embedding(time, self.hidden_channels)
        emb = self.time_embed(emb)
        x = params
        for layer in self.hnet:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x


class TransferUNet(nn.Module):
    def __init__(
            self,
            network_spec,
            in_channel,
            out_channel=None,
            dec=None,
            dropout=0.00,
            symmetric_reshape=True
    ):
        super().__init__()
        # self.channel_list = [128, 256, 512, 1024]  # todo: self.channel_list*2
        self.channel_list = [64, 128, 256, 512]  # todo: self.channel_list*2
  
        self.in_channel = in_channel
        self.out_channel = out_channel  
        self.in_dim = network_spec.get_num_params()
        self.fold_rate = 1
        self.kernal_size = 3
        self.dec = dec
        self.real_input_dim = self.in_dim # 12
        act_module = nn.SiLU()

        self.flatten = nn.Sequential(
            FlattenWeights(network_spec, symmetric_reshape=symmetric_reshape),
            nn.Flatten(start_dim=-2),
        )

        self.unflatten = UnflattenWeights(network_spec)
  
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
        self.time_encode1 = nn.Sequential(
            nn.Linear(1, self.real_input_dim),
        )
        self.time_encode2 = nn.Sequential(
            nn.Linear(1, self.real_input_dim),
        )


    def forward(self, time, input):
        # Assume time: [batches],
        # input: WeightSpaceFeatures with shape [batches, in_channel, *dimensions]
        time = time.unsqueeze(-1)
        time_info1 = self.time_encode1(time).unsqueeze(1)
        time_info2 = self.time_encode2(time).unsqueeze(1)

        input = self.flatten(input).unsqueeze(1) # [batches, in_channel, in_dim]

        emb_enc1 = self.enc1(input + time_info1)
        emb_enc2 = self.enc2(emb_enc1 + time_info1)
        emb_enc3 = self.enc3(emb_enc2 + time_info1)
        emb_enc4 = self.enc4(emb_enc3 + time_info1)

        emb_mid = self.mid(emb_enc4)    

        emb_dec1 = self.dec1(emb_mid + time_info2) + emb_enc3
        emb_dec2 = self.dec2(emb_dec1 + time_info2) + emb_enc2
        emb_dec3 = self.dec3(emb_dec2 + time_info2) + emb_enc1
        emb_dec4 = self.dec4(emb_dec3 + time_info2)

        out = self.unflatten(emb_dec4.reshape(emb_dec4.shape[0], self.in_dim, 1))

        return out
    

class TransferUNetPotential(nn.Module):
    def __init__(
            self,
            network_spec,
            in_channel,
            fold_rate=3,
            out_channel=None,
            dec=None,
            dropout=0.00,
    ):
        super().__init__()
        # self.channel_list = [128, 256, 512, 1024]  # todo: self.channel_list*2
        self.channel_list = [64, 128, 256, 512]  # todo: self.channel_list*2
        # self.channel_list = [128, 128, 128, 128]
  
        self.in_channel = in_channel
        self.out_channel = out_channel  
        self.in_dim = network_spec.get_num_params()
        self.fold_rate = fold_rate
        self.kernal_size = 3
        self.dec = dec
        self.real_input_dim = self.in_dim  # 12
        act_module = nn.SiLU()

        self.flatten = VectorizeWeights(network_spec)
  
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

        mid_channels = self.channel_list[-1]
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(mid_channels, mid_channels // 2)
        self.fc2 = nn.Linear(mid_channels // 2, 1)
        
        self.time_encode1 = nn.Sequential(
            nn.Linear(1, self.real_input_dim),
        )
        self.time_encode2 = nn.Linear(1, math.ceil(self.real_input_dim / self.fold_rate))
        self.time_encode3 = nn.Linear(1, math.ceil(self.real_input_dim / (self.fold_rate ** 2)))
        self.time_encode4 = nn.Linear(1, math.ceil(self.real_input_dim / (fold_rate ** 3)))


    def forward(self, time, input):
        # Assume time: [batches],
        # input: WeightSpaceFeatures with shape [batches, in_channel, *dimensions]
        time = time.unsqueeze(-1)
        time_info1 = self.time_encode1(time).unsqueeze(1)
        time_info2 = self.time_encode2(time).unsqueeze(1)
        time_info3 = self.time_encode3(time).unsqueeze(1)
        time_info4 = self.time_encode4(time).unsqueeze(1)

        input = self.flatten(input).unsqueeze(1) # [batches, in_channel, in_dim]

        emb_enc1 = self.enc1(input + time_info1)
        emb_enc2 = self.enc2(emb_enc1 + time_info2)
        emb_enc3 = self.enc3(emb_enc2 + time_info3)
        emb_enc4 = self.enc4(emb_enc3 + time_info4)

        emb_mid = self.mid(emb_enc4)  
        pooled = self.pool(emb_mid).squeeze(-1)
        fc_out = self.fc2(torch.nn.functional.silu(self.fc1(pooled)))  

        return fc_out