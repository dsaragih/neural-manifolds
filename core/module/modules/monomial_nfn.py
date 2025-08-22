from typing import Optional, Union, Type
import torch
from torch import nn
import numpy as np
from .nfn_layers import (
    Pointwise,
    NPLinear,
    NPTimeLinear,
    HNPLinear,
    NPPool,
    HNPSLinear,
    HNPSPool,
    HNPSNormalize,
    HNPS_SirenLinear,
    HNPSTime_SirenLinear, HNPSTimeLinear, HNPTimeLinear,
    TimestepBlock,
    ResTimeBlock,
    ResBlock,
    NPAttention
)
from .nfn_layers import (
    TupleOp,
    HNPPool,
    ParamLayerNorm,
    SimpleLayerNorm,
    ChannelDropout,
    LearnedScale,
    FlattenWeights
)
from .nfn_layers import (
    StatFeaturizer,
    GaussianFourierFeatureTransform,
    IOSinusoidalEncoding,
    LearnedPosEmbedding,
    UnflattenWeights
)
from .perceiver_pytorch import Perceiver
from core.data.nfn_data import NetworkSpec, WeightSpaceFeatures, _broadcast_to_match
from einops.layers.torch import Reduce, Rearrange

from .utils_D2N_stage2 import timestep_embedding

MODE2LAYER = {
    "PT": Pointwise,
    "NP": NPLinear,
    "NP-PosEmb": lambda *args, **kwargs: NPLinear(*args, io_embed=True, **kwargs),
    "HNP": HNPLinear,
    "HNPS": HNPSLinear,
    "HNPSSiren": HNPS_SirenLinear,
}

TIMEMODE2LAYER = {
    "PT": Pointwise,
    "NP": NPTimeLinear,
    "NP-PosEmb": lambda *args, **kwargs: NPTimeLinear(*args, io_embed=True, **kwargs),
    "HNP": HNPTimeLinear,
    "HNPS": HNPSTimeLinear,
    "HNPSSiren": HNPSTime_SirenLinear,
}

LN_DICT = {
    "param": ParamLayerNorm,
    "simple": SimpleLayerNorm,
}

POOL_DICT = {
    "HNP": HNPPool,
    "NP": NPPool,
    "HNPS_L1": HNPSPool,
    "HNPS_L2": HNPSPool,
    "HNPS_L2_square": HNPSPool,
    "HNPS_param_mul_L2": HNPSPool,
    "NormalizeHNPS": HNPSNormalize,
}

def append_model_type_layers(layers, model_type, network_spec, prev_channels, hnps_dim, time_embed_dim, init_type):
    if model_type == "S_sin_abs":
        layers.append(
            HNPSTime_SirenLinear(
            network_spec,
            in_channels=prev_channels,
            out_channels=hnps_dim, emb_channels=time_embed_dim,
            init_type=init_type,
            )
        )
        layers.append(TupleOp(torch.sin))
        layers.append(
            HNPSTime_SirenLinear(
            network_spec,
            in_channels=hnps_dim,
            out_channels=hnps_dim, emb_channels=time_embed_dim,
            init_type=init_type,
            )
        )
        layers.append(TupleOp(torch.sin))
        layers.append(
            HNPSTime_SirenLinear(
            network_spec,
            in_channels=hnps_dim,
            out_channels=hnps_dim, emb_channels=time_embed_dim,
            init_type=init_type,
            )
        )
        layers.append(TupleOp(torch.abs))
        return hnps_dim
    elif model_type == "S_abs":
        layers.append(
            HNPSTime_SirenLinear(
            network_spec,
            in_channels=prev_channels,
            out_channels=hnps_dim, emb_channels=time_embed_dim,
            init_type=init_type,
            )
        )
        layers.append(
            HNPSTime_SirenLinear(
            network_spec,
            in_channels=hnps_dim,
            out_channels=hnps_dim, emb_channels=time_embed_dim,
            init_type=init_type,
            )
        )
        layers.append(
            HNPSTime_SirenLinear(
            network_spec,
            in_channels=hnps_dim,
            out_channels=1, emb_channels=time_embed_dim,
            init_type=init_type,
            )
        )
        layers.append(TupleOp(torch.abs))
        return 1
    elif model_type == "S":
        layers.append(
            HNPSTime_SirenLinear(
            network_spec,
            in_channels=prev_channels,
            out_channels=hnps_dim, emb_channels=time_embed_dim,
            init_type=init_type,
            )
        )
        layers.append(
            HNPSTime_SirenLinear(
            network_spec,
            in_channels=hnps_dim,
            out_channels=hnps_dim, emb_channels=time_embed_dim,
            init_type=init_type,
            )
        )
        layers.append(
            HNPSTime_SirenLinear(
            network_spec,
            in_channels=hnps_dim,
            out_channels=1, emb_channels=time_embed_dim,
            init_type=init_type,
            )
        )
        return 1
    elif model_type == "S_abs_gen":
        layers.append(
            HNPSTimeLinear(
            network_spec,
            in_channels=prev_channels,
            out_channels=10, emb_channels=time_embed_dim,
            init_type=init_type,
            )
        )
        layers.append(
            HNPSTimeLinear(
            network_spec, in_channels=10, out_channels=10,  emb_channels=time_embed_dim,init_type=init_type
            )
        )
        layers.append(TupleOp(torch.abs))
        return 10
    elif model_type == "S_sin_abs_gen":
        layers.append(
            HNPSTimeLinear(
            network_spec,
            in_channels=prev_channels,
            out_channels=10, emb_channels=time_embed_dim,
            init_type=init_type,
            )
        )
        layers.append(TupleOp(torch.sin))
        layers.append(
            HNPSTimeLinear(
            network_spec, in_channels=10, out_channels=10, emb_channels=time_embed_dim, init_type=init_type
            )
        )
        layers.append(TupleOp(torch.abs))
        return 10
    elif model_type == "S_tanh_abs_gen":
        layers.append(
            HNPSTimeLinear(
            network_spec,
            in_channels=prev_channels,
            out_channels=hnps_dim, emb_channels=time_embed_dim,
            init_type=init_type,
            )
        )
        layers.append(TupleOp(torch.tanh))
        layers.append(
            HNPSTimeLinear(
            network_spec, in_channels=hnps_dim, out_channels=hnps_dim, emb_channels=time_embed_dim, init_type=init_type
            )
        )
        layers.append(TupleOp(torch.tanh))
        layers.append(
            HNPSTimeLinear(
            network_spec, in_channels=hnps_dim, out_channels=1, emb_channels=time_embed_dim, init_type=init_type
            )
        )
        layers.append(TupleOp(torch.abs))
        return 1
    elif model_type == "gen":
        layers.append(
            HNPSTimeLinear(
            network_spec,
            in_channels=prev_channels,
            out_channels=hnps_dim, emb_channels=time_embed_dim,
            init_type=init_type,
            )
        )
        layers.append(
            HNPSTimeLinear(
            network_spec, in_channels=hnps_dim, out_channels=1, emb_channels=time_embed_dim,init_type=init_type
            )
        )
        return 1
    else:
        return prev_channels
    
def hyper_weight_init(m, in_features_main_net):
    if hasattr(m, 'weight'):
        nn.init.kaiming_normal_(m.weight, a=0.0, nonlinearity='relu', mode='fan_in')
        m.weight.data = m.weight.data / 1.e2

    if hasattr(m, 'bias'):
        with torch.no_grad():
            m.bias.uniform_(-1/in_features_main_net, 1/in_features_main_net)


def hyper_bias_init(m):
    if hasattr(m, 'weight'):
        nn.init.kaiming_normal_(m.weight, a=0.0, nonlinearity='relu', mode='fan_in')
        m.weight.data = m.weight.data / 1.e2

    if hasattr(m, 'bias'):
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
        with torch.no_grad():
            m.bias.uniform_(-1/fan_in, 1/fan_in)
class Block(nn.Module):
    def __init__(
        self,
        network_spec,
        channels,
        ff_factor=2,
        num_heads=8,
        dropout=0.1,
        share_projections=True,
        # These two are for ablations only, should always be False otherwise.
        ablate_crossterm=False,
        ablate_diagonalterm=False,
    ):
        super().__init__()
        self.ln1 = SimpleLayerNorm(network_spec, channels)
        self.ln2 = SimpleLayerNorm(network_spec, channels)
        self.attn = NPAttention(
            network_spec,
            channels,
            num_heads,
            dropout,
            share_projections=share_projections,
            ablate_crossterm=ablate_crossterm,
            ablate_diagonalterm=ablate_diagonalterm,
        )
        self.drop = TupleOp(nn.Dropout(dropout))
        self.ff = nn.Sequential(
            Pointwise(network_spec, channels, ff_factor * channels),
            TupleOp(nn.GELU()),
            Pointwise(network_spec, ff_factor * channels, channels),
            TupleOp(nn.Dropout(dropout)),
        )

    def forward(self, x):
        x = x + self.drop(self.attn(self.ln1(x)))
        return x + self.ff(self.ln2(x))

class TimeBlock(TimestepBlock):
    def __init__(
        self,
        network_spec,
        channels,
        emb_channels,
        ff_factor=2,
        num_heads=8,
        dropout=0.1,
        share_projections=True,
        # These two are for ablations only, should always be False otherwise.
        ablate_crossterm=False,
        ablate_diagonalterm=False,
    ):
        super().__init__()
        self.ln1 = SimpleLayerNorm(network_spec, channels)
        self.ln2 = SimpleLayerNorm(network_spec, channels)
        self.attn = NPAttention(
            network_spec,
            channels,
            num_heads,
            dropout,
            share_projections=share_projections,
            ablate_crossterm=ablate_crossterm,
            ablate_diagonalterm=ablate_diagonalterm,
        )
        self.drop = TupleOp(nn.Dropout(dropout))
        self.ff = nn.Sequential(
            Pointwise(network_spec, channels, ff_factor * channels),
            TupleOp(nn.GELU()),
            Pointwise(network_spec, ff_factor * channels, channels),
            TupleOp(nn.Dropout(dropout)),
        )
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, channels),
        )

    def forward(self, x: WeightSpaceFeatures, emb: torch.Tensor):
        emb = self.emb_layers(emb)
        x = x + self.drop(self.attn(self.ln1(x)))
        x = x.map(lambda t: t + _broadcast_to_match(emb, t))
        return x + self.ff(self.ln2(x))

class HyperNetwork(nn.Module):
    def __init__(self, network_spec: NetworkSpec, embedding_dim, time_embedding_dim = None, hidden_size=256, hidden_layers=1, preprocess=True, **ignore_kwargs):
        super().__init__()
        self.network_spec = network_spec
        self.hnets = nn.ModuleList([])
        self.time_guess_hnets = nn.ModuleList([])
        self.time_embedding_dim = time_embedding_dim
        if time_embedding_dim is not None:
            self.time_embed = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_embedding_dim, embedding_dim),
            )
        # construct a hypernetwork for each weight and bias in each layer
        for i in range(len(network_spec)):
            self.hnets.append(self._get_hnet(embedding_dim, network_spec.weight_spec[i].shape, hidden_size, hidden_layers))
            self.hnets.append(self._get_hnet(embedding_dim, network_spec.bias_spec[i].shape, hidden_size, hidden_layers))
            if time_embedding_dim is not None:
                self.time_guess_hnets.append(self._get_hnet(embedding_dim, network_spec.weight_spec[i].shape, hidden_size, 0))
                self.time_guess_hnets.append(self._get_hnet(embedding_dim, network_spec.bias_spec[i].shape, hidden_size, 0))

        self.preprocess = nn.Sequential(
            Rearrange("b l -> b l ()"),  # ensure input is 3D
            UnflattenWeights(network_spec),
        ) if preprocess else nn.Identity()


    def _get_hnet(self, embedding_dim, out_shape, hidden_size, hidden_layers=1):
        out_size = np.prod(out_shape)
        hnet = [nn.Linear(embedding_dim, hidden_size), nn.ReLU()]
        for _ in range(hidden_layers):
            hnet.extend([nn.Linear(hidden_size, hidden_size), nn.ReLU()])
        hnet.append(nn.Linear(hidden_size, out_size))
        # Following: https://github.com/vsitzmann/siren/blob/master/meta_modules.py#L135
        if len(out_shape) == 1:  # outputting bias
            hnet[-1].apply(hyper_bias_init)
        else:  # outputting weight
            hnet[-1].apply(lambda m: hyper_weight_init(m, out_shape[-1]))
        hnet = nn.Sequential(*hnet)
        return hnet

    def forward(self, x, time=None):
        outs = []
        if self.time_embedding_dim:
            assert time is not None
            time_emb = self.time_embed(time)
            x = x + time_emb
        for i, hnet in enumerate(self.hnets):
            out = x
            out = hnet(out) 
            if self.time_embedding_dim:
                out = out + self.time_guess_hnets[i](time_emb)
            # for i, layer in enumerate(hnet):
            #     if i == len(hnet) - 1 and self.time_embedding_dim:
            #         out = out + layer(time_emb)
            #     else:
            #         out = layer(out)
            outs.append(out)
        outs = torch.cat(outs, dim=1)
        outs = self.preprocess(outs)
        return outs

class PerceiverPooling(nn.Module):
    def __init__(self, network_spec, n_chan, n_latent=64, latent_dim=256, reduce=True, attn_dropout=0.1, ff_dropout=0.1, self_per_cross_attn=2, init_scale=1.0, symmetric_reshape=True, **ignore_kwargs):
        super().__init__()
        self.reduce, self.n_latent = reduce, n_latent
        self.net = nn.Sequential(
            LearnedScale(network_spec, init_scale),
            FlattenWeights(network_spec, symmetric_reshape),
            Perceiver(
                input_channels=n_chan,
                input_axis=1,
                depth=1,  # number of cross-attns
                num_latents=n_latent,  # number of latent vectors
                latent_dim=latent_dim,  # dimension of latent vectors.
                cross_heads=1,  # number of cross-attention heads
                latent_heads=1,  #  number of latent self-attention heads
                cross_dim_head=n_chan,  # per head dim of cross-attention
                latent_dim_head=1,  # per head dim of self attention
                attn_dropout=attn_dropout,
                ff_dropout=ff_dropout,
                weight_tie_layers=False,
                fourier_encode_data=False,
                self_per_cross_attn=self_per_cross_attn,  # number of self-attns per cross-attn
                final_classifier_head=False,
            ),
            Reduce("b n c -> b c", reduction="mean") if reduce else nn.Identity(),
        )
        self.latent_dim = latent_dim

    def forward(self, x):
        return self.net(x)
        # for layer in self.net:
        #     breakpoint()
        #     x = layer(x)
        # return x

    def get_feature_shape(self):
        return (self.latent_dim,) if self.reduce else (self.n_latent, self.latent_dim)

class NormalizingModule(nn.Module):
    def __init__(self, normalize=False):
        super().__init__()
        self.normalize = normalize

    def set_stats(self, mean_std_stats):
        if self.normalize:
            print("Setting stats")
            weight_stats, bias_stats = mean_std_stats
            for i, (w, b) in enumerate(zip(weight_stats, bias_stats)):
                mean_weights, std_weights = w
                mean_bias, std_bias = b
                # wherever std_weights < 1e-5, set to 1
                std_weights = torch.where(
                    std_weights < 1e-5, torch.ones_like(std_weights), std_weights
                )
                std_bias = torch.where(
                    std_bias < 1e-5, torch.ones_like(std_bias), std_bias
                )
                self.register_buffer(f"mean_weights_{i}", mean_weights)
                self.register_buffer(f"std_weights_{i}", std_weights)
                self.register_buffer(f"mean_bias_{i}", mean_bias)
                self.register_buffer(f"std_bias_{i}", std_bias)

    def _normalize(self, params):
        out_weights, out_bias = [], []
        for i, (w, b) in enumerate(params):
            mean_weights_i, std_weights_i = getattr(self, f"mean_weights_{i}"), getattr(
                self, f"std_weights_{i}"
            )
            mean_bias_i, std_bias_i = getattr(self, f"mean_bias_{i}"), getattr(
                self, f"std_bias_{i}"
            )
            out_weights.append((w - mean_weights_i) / std_weights_i)
            out_bias.append((b - mean_bias_i) / std_bias_i)
        return WeightSpaceFeatures(out_weights, out_bias)

    def preprocess(self, params):
        if self.normalize:
            params = self._normalize(params)
        return params


class MlpHead(nn.Module):
    def __init__(
        self,
        network_spec,
        in_channels,
        append_stats,
        num_out=1,
        h_size=1000,
        dropout=0.0,
        lnorm=False,
        pool_mode="HNPS",
        sigmoid=False,
        output_scale=1.0,
        special=0,
    ):
        super().__init__()
        self.sigmoid = sigmoid
        self.output_scale = output_scale
        self.num_out = num_out
        head_layers = []
        pool_cls = POOL_DICT[pool_mode]
        if pool_mode.startswith("HNPS"):
            head_layers.extend(
                [
                    pool_cls(network_spec, in_channels, mode_pooling=pool_mode[5:]),
                    nn.Flatten(start_dim=-2),
                ]
            )
        else:
            head_layers.extend([pool_cls(network_spec), nn.Flatten(start_dim=-2)])
        num_pooled_outs = in_channels * pool_cls.get_num_outs(
            network_spec
        ) + StatFeaturizer.get_num_outs(network_spec) * int(append_stats)
        print(f"Num pooled outs: {num_pooled_outs}")
        head_layers.append(nn.Linear(num_pooled_outs, h_size))
        for i in range(2):
            if lnorm:
                head_layers.append(nn.LayerNorm(h_size))
            head_layers.append(nn.GELU())
            if dropout > 0:
                head_layers.append(nn.Dropout(p=dropout))
            head_layers.append(nn.Linear(h_size, h_size if i == 0 else num_out))
        if sigmoid:
            head_layers.append(nn.Sigmoid())
        self.head = nn.Sequential(*head_layers)

    def forward(self, x):
        return self.head(x) * self.output_scale
    
    def get_feature_shape(self):
        return (self.num_out,)


InpEncTypes = Optional[Union[Type[GaussianFourierFeatureTransform], Type[Pointwise]]]


class InvariantNFN_HNPS(NormalizingModule):
    """Invariant hypernetwork. Outputs a scalar."""

    def __init__(
        self,
        network_spec: NetworkSpec,
        hchannels,
        head_cls,
        mode="HNP",
        feature_dropout=0,
        normalize=False,
        lnorm=None,
        append_stats=False,
        inp_enc_cls: InpEncTypes = None,
        pos_enc_cls: Optional[Type[IOSinusoidalEncoding]] = None,
        in_channels=1,
        special=0,
        hnps_dim=8,
        init_type="pytorch_default",
        model_type="sin_abs",
        concat=False,
    ):
        super().__init__(normalize=normalize)
        self.stats = None
        if append_stats:
            self.stats = nn.Sequential(StatFeaturizer(), nn.Flatten(start_dim=-2))
        layers = []
        prev_channels = in_channels

        if model_type == "S_sin_abs":
            layers.append(
                HNPS_SirenLinear(
                    network_spec,
                    in_channels=prev_channels,
                    out_channels=hnps_dim,
                    init_type=init_type,
                )
            )
            layers.append(TupleOp(torch.sin))
            layers.append(
                HNPS_SirenLinear(
                    network_spec,
                    in_channels=hnps_dim,
                    out_channels=hnps_dim,
                    init_type=init_type,
                )
            )
            layers.append(TupleOp(torch.sin))
            layers.append(
                HNPS_SirenLinear(
                    network_spec,
                    in_channels=hnps_dim,
                    out_channels=1,
                    init_type=init_type,
                )
            )
            layers.append(TupleOp(torch.abs))
            prev_channels = 1
        elif model_type == "S_abs":
            layers.append(
                HNPS_SirenLinear(
                    network_spec,
                    in_channels=prev_channels,
                    out_channels=hnps_dim,
                    init_type=init_type,
                )
            )
            layers.append(
                HNPS_SirenLinear(
                    network_spec,
                    in_channels=hnps_dim,
                    out_channels=hnps_dim,
                    init_type=init_type,
                )
            )
            layers.append(
                HNPS_SirenLinear(
                    network_spec,
                    in_channels=hnps_dim,
                    out_channels=1,
                    init_type=init_type,
                )
            )
            layers.append(TupleOp(torch.abs))
            prev_channels = 1
        elif model_type == "S":
            layers.append(
                HNPS_SirenLinear(
                    network_spec,
                    in_channels=prev_channels,
                    out_channels=hnps_dim,
                    init_type=init_type,
                )
            )
            layers.append(
                HNPS_SirenLinear(
                    network_spec,
                    in_channels=hnps_dim,
                    out_channels=hnps_dim,
                    init_type=init_type,
                )
            )
            layers.append(
                HNPS_SirenLinear(
                    network_spec,
                    in_channels=hnps_dim,
                    out_channels=1,
                    init_type=init_type,
                )
            )
            prev_channels = 1
        elif model_type == "S_abs_gen":
            layers.append(
                HNPSLinear(
                    network_spec,
                    in_channels=prev_channels,
                    out_channels=10,
                    init_type=init_type,
                )
            )
            layers.append(
                HNPSLinear(
                    network_spec, in_channels=10, out_channels=10, init_type=init_type
                )
            )
            layers.append(TupleOp(torch.abs))
            prev_channels = 10
        elif model_type == "S_sin_abs_gen":
            layers.append(
                HNPSLinear(
                    network_spec,
                    in_channels=prev_channels,
                    out_channels=10,
                    init_type=init_type,
                )
            )
            layers.append(TupleOp(torch.sin))
            layers.append(
                HNPSLinear(
                    network_spec, in_channels=10, out_channels=10, init_type=init_type
                )
            )
            layers.append(TupleOp(torch.abs))
            prev_channels = 10
        elif model_type == "S_tanh_abs_gen":
            layers.append(
                HNPSLinear(
                    network_spec,
                    in_channels=prev_channels,
                    out_channels=16,
                    init_type=init_type,
                )
            )
            layers.append(TupleOp(torch.tanh))
            layers.append(
                HNPSLinear(
                    network_spec, in_channels=16, out_channels=16, init_type=init_type
                )
            )
            layers.append(TupleOp(torch.tanh))
            layers.append(
                HNPSLinear(
                    network_spec, in_channels=16, out_channels=5, init_type=init_type
                )
            )

            layers.append(TupleOp(torch.abs))
            prev_channels = 5

        if inp_enc_cls is not None:
            inp_enc = inp_enc_cls(network_spec, in_channels)
            layers.append(inp_enc)
            prev_channels = inp_enc.out_channels
        if pos_enc_cls:
            pos_enc: IOSinusoidalEncoding = pos_enc_cls(network_spec)
            layers.append(pos_enc)
            prev_channels = pos_enc.num_out_chan(prev_channels)
        if concat:
            for num_channels in hchannels:
                layers.append(
                    MODE2LAYER[mode](
                        network_spec,
                        in_channels=prev_channels,
                        out_channels=num_channels,
                    )
                )
                if lnorm is not None:
                    layers.append(LN_DICT[lnorm](network_spec, num_channels))
                layers.append(TupleOp(nn.ReLU()))
                if feature_dropout > 0:
                    layers.append(ChannelDropout(feature_dropout))
                prev_channels = num_channels
        self.nfnet_features = nn.Sequential(*layers)
        self.head = head_cls(network_spec, prev_channels, append_stats, special=special)
        

    def forward(self, params):
        features = self.nfnet_features(self.preprocess(params))
        if self.stats is not None:
            features = torch.cat([features, self.stats(params)], dim=-1)
        return self.head(features)


class InvariantNFNTime_HNPS(NormalizingModule):
    """Invariant hypernetwork. Outputs a scalar."""

    def __init__(
        self,
        network_spec: NetworkSpec,
        hchannels,
        head_cls,
        mode="HNP",
        feature_dropout=0,
        normalize=False,
        lnorm=None,
        append_stats=False,
        inp_enc_cls: InpEncTypes = None,
        pos_enc_cls: Optional[Type[IOSinusoidalEncoding]] = None,
        in_channels=1,
        special=0,
        hnps_dim=8,
        init_type="pytorch_default",
        model_type="sin_abs",
        concat=False,
        learned_scale=False,
    ):
        super().__init__(normalize=normalize)
        self.stats = None
        if append_stats:
            self.stats = nn.Sequential(StatFeaturizer(), nn.Flatten(start_dim=-2))
        layers = []
        prev_channels = in_channels
        self.hnps_dim = hnps_dim

        time_embed_dim = hnps_dim * 2
        self.time_embed = nn.Sequential(
            nn.Linear(hnps_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        prev_channels = append_model_type_layers(
            layers, model_type, network_spec, prev_channels, hnps_dim, time_embed_dim, init_type
        )

        if inp_enc_cls is not None:
            inp_enc = inp_enc_cls(network_spec, prev_channels)
            layers.append(inp_enc)
            prev_channels = inp_enc.out_channels
        if pos_enc_cls:
            pos_enc: IOSinusoidalEncoding = pos_enc_cls(network_spec)
            layers.append(pos_enc)
            prev_channels = pos_enc.num_out_chan(prev_channels)
        if concat:
            for num_channels in hchannels:
                layers.append(
                    TIMEMODE2LAYER[mode](
                        network_spec,
                        in_channels=prev_channels,
                        out_channels=num_channels,
                        emb_channels=time_embed_dim,
                    )
                )
                if lnorm is not None:
                    layers.append(LN_DICT[lnorm](network_spec, num_channels))
                layers.append(TupleOp(nn.GELU()))
                if feature_dropout > 0:
                    layers.append(ChannelDropout(feature_dropout))
                prev_channels = num_channels
        if learned_scale:
            layers.append(LearnedScale(network_spec, 1.0))
        self.nfnet_features = nn.Sequential(*layers)
        self.head = head_cls(network_spec, prev_channels, append_stats, special=special)
        for i, layer in enumerate(self.nfnet_features):
            param_count = sum(p.numel() for _, p in layer.named_parameters())
            if param_count > 0:
                print(f"Layer {i}: {layer.__class__.__name__} has {param_count} parameters.")
            else:
                print(f"Layer {i}: {layer.__class__.__name__} has no parameters.")

    def forward(self, time, params):
        emb = timestep_embedding(time, self.hnps_dim)
        emb = self.time_embed(emb)
        x = self.preprocess(params)
        for layer in self.nfnet_features:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        features = x
        if self.stats is not None:
            features = torch.cat([features, self.stats(params)], dim=-1)
        return self.head(features)

class InvariantResTimeNFN(NormalizingModule):
    """Invariant residual hypernetwork. Outputs a network/vector."""
    def __init__(
        self,
        network_spec: NetworkSpec,
        num_channels,
        num_layers,
        hypernet,
        hn_input_emb=True,
        layer_input_emb=True,
        hnps_dim=16,
        init_type="xavier_normal",
        model_type="null",
        head_cls=None,
        mode="full",
        feature_dropout=0,
        inp_enc_cls=None,
        pos_enc_cls=None,
        special=0,
        normalize=False,
        lnorm=None,
        append_stats=False,
        append_last=True,
        out_scale=0.1,
    ):
        super().__init__(normalize=normalize)
        self.stats = None
        if append_stats:
            self.stats = nn.Sequential(StatFeaturizer(), nn.Flatten(start_dim=-2))
        mfn_layers = []
        layers = []
        prev_channels = 1
        self.num_channels = num_channels
        self.hn_input_emb = hn_input_emb
        self.layer_input_emb = layer_input_emb
        self.inp_enc = nn.Identity()
        self.pos_enc = nn.Identity()

        time_embed_dim = 4 * num_channels
        self.time_embed = nn.Sequential(
            nn.Linear(num_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        prev_channels = append_model_type_layers(
            mfn_layers, model_type, network_spec, prev_channels, hnps_dim, time_embed_dim, init_type
        )
        mfn_layers.append(nn.Identity())
        self.mfn_layers = nn.Sequential(*mfn_layers)

        if inp_enc_cls is not None:
            self.inp_enc = inp_enc_cls(network_spec, prev_channels)
            prev_channels = self.inp_enc.out_channels

        # assert pos_enc_cls present if mode=NP
        if mode == "NP" and pos_enc_cls is None:
            raise ValueError("pos_enc_cls must be provided if mode is NP")
        if pos_enc_cls:
            try:
                self.pos_enc: IOSinusoidalEncoding = pos_enc_cls(network_spec)
                prev_channels = self.pos_enc.num_out_chan(prev_channels)
            except Exception:
                self.pos_enc: LearnedPosEmbedding = pos_enc_cls(network_spec, prev_channels)

        layer_dict = TIMEMODE2LAYER if self.layer_input_emb else MODE2LAYER
        network_block = ResTimeBlock if self.layer_input_emb else ResBlock

        if prev_channels != num_channels:
            # Need to adapt the channel dimension before resnet blocks
            layers.append(
                    layer_dict[mode](
                    network_spec,
                    in_channels=prev_channels,
                    out_channels=num_channels,
                    emb_channels=time_embed_dim,
                ) if self.layer_input_emb else
                layer_dict[mode](
                    network_spec,
                    in_channels=prev_channels,
                    out_channels=num_channels,
                )
            )
            if lnorm is not None:
                    layers.append(LN_DICT[lnorm](network_spec, num_channels))
            layers.append(TupleOp(nn.ReLU()))
            if feature_dropout > 0:
                layers.append(ChannelDropout(feature_dropout))
            prev_channels = num_channels

        for _ in range(num_layers):
            if self.layer_input_emb:
                base_layer = layer_dict[mode](
                    network_spec,
                    in_channels=prev_channels,
                    out_channels=num_channels,
                    emb_channels=time_embed_dim,
                )
            else:
                base_layer = layer_dict[mode](
                    network_spec,
                    in_channels=prev_channels,
                    out_channels=num_channels,
                )

            layernorm = LN_DICT[lnorm](network_spec, num_channels) if lnorm is not None else None
            layers.append(network_block(base_layer, TupleOp(nn.ReLU()), feature_dropout, norm=layernorm))
            prev_channels = num_channels

        if append_last:
            layers.append(
                    layer_dict[mode](
                    network_spec,
                    in_channels=prev_channels,
                    out_channels=1,
                    emb_channels=time_embed_dim,
                ) if self.layer_input_emb else
                layer_dict[mode](
                    network_spec,
                    in_channels=prev_channels,
                    out_channels=1,
                )
            )
            prev_channels = 1
        layers.append(LearnedScale(network_spec, out_scale) if out_scale > 0 else TupleOp(nn.Identity()))

        self.nfnet_features = nn.Sequential(*layers)
        self.hypernet = hypernet(network_spec, time_embed_dim if hn_input_emb else 1)

        self.head = head_cls(network_spec, prev_channels, append_stats, special=special) if head_cls is not None else nn.Identity()
        for i, layer in enumerate(self.nfnet_features):
            param_count = sum(p.numel() for _, p in layer.named_parameters())
            if param_count > 0:
                print(f"Layer {i}: {layer.__class__.__name__} has {param_count} parameters.")
            else:
                print(f"Layer {i}: {layer.__class__.__name__} has no parameters.")
        
        # Total number of params
        total_params = sum(p.numel() for p in self.parameters())
        print(f"Total number of parameters: {total_params}")

    def forward(self, time, params):
        emb = timestep_embedding(time, self.num_channels)
        emb = self.time_embed(emb)
        x = self.preprocess(params)
        hn_input = emb if self.hn_input_emb else time.unsqueeze(-1)
        hn_output = self.hypernet(hn_input)
        for layer in self.mfn_layers:
            if isinstance(layer, TimestepBlock):
                x = layer(x + hn_output, emb)
            else:
                x = layer(x + hn_output)

        x = self.pos_enc(self.inp_enc(x))
        for layer in self.nfnet_features:
            if isinstance(layer, TimestepBlock):
                x = layer(x + hn_output, emb)
            else:
                x = layer(x + hn_output)
        features = x
        if self.stats is not None:
            features = torch.cat([features, self.stats(params)], dim=-1)
        return self.head(features)


class InvariantTimeNFT(NormalizingModule):
    """Invariant residual hypernetwork. Outputs a scalar."""
    def __init__(
        self,
        network_spec: NetworkSpec,
        head_cls=PerceiverPooling,
        num_blocks=3, 
        inp_enc_cls=None,
        pos_enc_cls=None,
        normalize=False,
        append_stats=False,
        **block_kwargs
    ):
        super().__init__(normalize=normalize)
        self.stats = None
        if append_stats:
            self.stats = nn.Sequential(StatFeaturizer(), nn.Flatten(start_dim=-2))
        layers = []
        prev_channels = 1
        
        if inp_enc_cls is not None:
            inp_enc = inp_enc_cls(network_spec, prev_channels)
            layers.append(inp_enc)
            prev_channels = inp_enc.out_channels
        if pos_enc_cls:
            # Assume LearnedPosEmbedding
            pos_enc: LearnedPosEmbedding = pos_enc_cls(network_spec, prev_channels)
            layers.append(pos_enc)

        self.n_chan = prev_channels
        # Max hchannels
        time_embed_dim = 4 * self.n_chan
        self.time_embed = nn.Sequential(
            nn.Linear(self.n_chan, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        for _ in range(num_blocks):
            layers.append(TimeBlock(
                network_spec,
                channels=prev_channels,
                emb_channels=time_embed_dim,
                **block_kwargs
            ))
            # prev channels not changed

        self.nfnet_features = nn.Sequential(*layers)
        self.head = head_cls(network_spec, prev_channels) # reduce true
        for i, layer in enumerate(self.nfnet_features):
            param_count = sum(p.numel() for _, p in layer.named_parameters())
            if param_count > 0:
                print(f"Layer {i}: {layer.__class__.__name__} has {param_count} parameters.")
            else:
                print(f"Layer {i}: {layer.__class__.__name__} has no parameters.")

    def forward(self, time, params):
        emb = timestep_embedding(time, self.n_chan)
        emb = self.time_embed(emb)
        x = self.preprocess(params)
        for layer in self.nfnet_features:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        features = x
        if self.stats is not None:
            features = torch.cat([features, self.stats(params)], dim=-1)
        return self.head(features)