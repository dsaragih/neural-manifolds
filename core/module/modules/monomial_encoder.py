from typing import Optional, Union, Type
import torch
from torch import nn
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
    ResBlock
)
from .nfn_layers import (
    TupleOp,
    HNPPool,
    ParamLayerNorm,
    SimpleLayerNorm,
    ChannelDropout,
)
from .nfn_layers import (
    StatFeaturizer,
    GaussianFourierFeatureTransform,
    IOSinusoidalEncoding,
    UnflattenWeights,
    LearnedPosEmbedding,
)
from .monomial_nfn import NormalizingModule, PerceiverPooling, TimeBlock, TimestepBlock, HyperNetwork
from core.data.nfn_data import NetworkSpec, WeightSpaceFeatures
from .utils_D2N_stage2 import timestep_embedding
import numpy as np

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



InpEncTypes = Optional[Union[Type[GaussianFourierFeatureTransform], Type[Pointwise]]]

class TimedAutoEncoder(nn.Module):
    def __init__(
        self, network_spec: NetworkSpec,
        pool_cls=PerceiverPooling,
        num_blocks=3, spatial=False,
        enc_scale=3, enc_map_size=128,  # scalen and dimension of gaussian fourier features
        dec_hidden_size=256, dec_hidden_layers=1,
        **block_kwargs,
    ):
        super().__init__()
        self.network_spec = network_spec
        self.spatial = spatial
        n_chan = 2 * enc_map_size
        self.n_chan = n_chan
        time_embed_dim = n_chan * 2
        self.time_embed = nn.Sequential(
            nn.Linear(n_chan, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        self.encoder = nn.Sequential(
            GaussianFourierFeatureTransform(network_spec, 1, mapping_size=enc_map_size, scale=enc_scale),
            LearnedPosEmbedding(network_spec, n_chan),
            *[TimeBlock(network_spec, n_chan, time_embed_dim, **block_kwargs) for _ in range(num_blocks)],
            pool_cls(network_spec, n_chan, reduce=not spatial),
        )
        self.latent_shape = self.encoder[-1].get_feature_shape()
        # self.decoder = nn.Sequential(
        #     HyperNetwork(network_spec, self.latent_shape[-1], time_embed_dim, dec_hidden_size, dec_hidden_layers),
        #     Rearrange("b l -> b l ()"),
        #     UnflattenWeights(network_spec),
        # )
        self.decoder = HyperNetwork(network_spec, self.latent_shape[-1], time_embed_dim, dec_hidden_size, dec_hidden_layers)
        # Print number of params
        print("Total number of encoder params:", sum(p.numel() for p in self.encoder.parameters()))
        print("Total number of decoder params:", sum(p.numel() for p in self.decoder.parameters()))

    def encode(self, x):
        return self.encoder(x)

    def _forward_helper(self, x, emb):
        """Functorch prevents compiling the entire forward method, but this helper can be compiled."""
        for layer in self.encoder:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)

        z = x
        if self.spatial:
            bs, num_latents = z.shape[:2]
            z = torch.flatten(z, end_dim=1)
            emb = torch.repeat_interleave(emb, num_latents, dim=0)  # Repeat embedding for each latent
        # If first index, input z, emb
        z = self.decoder(z, emb)
        out = z
        if self.spatial:
            def unflatten(arr):
                # remove singleton channel dim
                return arr.reshape(bs, num_latents, *arr.shape[1:]).squeeze(2)
            out = out.map(unflatten)
        return out

    def forward(self, t, x):
        emb = timestep_embedding(t, self.n_chan)
        emb = self.time_embed(emb)
        out = self._forward_helper(x, emb)
        return out

    def sample(self, num_samples):
        device = next(self.parameters()).device
        z = torch.randn(num_samples, *self.latent_shape).to(device)
        if self.spatial:
            _, num_latents = z.shape[:2]
            z = torch.flatten(z, end_dim=1)
        out = self.decoder(z)
        if self.spatial:
            def unflatten(arr):
                # remove singleton channel dim
                return arr.reshape(num_samples, num_latents, *arr.shape[1:]).squeeze(2)
            out = out.map(unflatten)
        return out

class DiagonalGaussianDistribution(object):
    def __init__(self, parameters, deterministic=False):
        self.parameters = parameters
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        self.deterministic = deterministic
        self.std = torch.exp(0.5 * self.logvar)
        self.var = torch.exp(self.logvar)
        if self.deterministic:
            self.var = self.std = torch.zeros_like(self.mean).to(
                device=self.parameters.device
            )

    def sample(self):
        x = self.mean + self.std * torch.randn(self.mean.shape).to(
            device=self.parameters.device
        )
        return x

    def kl(self, other=None):
        if self.deterministic:
            return torch.Tensor([0.0])
        else:
            if other is None:
                return 0.5 * torch.sum(
                    torch.pow(self.mean, 2) + self.var - 1.0 - self.logvar,
                    dim=[1],
                )
            else:
                return 0.5 * torch.sum(
                    torch.pow(self.mean - other.mean, 2) / other.var
                    + self.var / other.var
                    - 1.0
                    - self.logvar
                    + other.logvar,
                    dim=[1],
                )

    def nll(self, sample, dims=[1]):
        if self.deterministic:
            return torch.Tensor([0.0])
        logtwopi = np.log(2.0 * np.pi)
        return 0.5 * torch.sum(
            logtwopi + self.logvar + torch.pow(sample - self.mean, 2) / self.var,
            dim=dims,
        )

    def mode(self):
        return self.mean

class InvariantNFN_HNPS_AutoEncoder(nn.Module):
    """Invariant hypernetwork autoencoder."""
    def __init__(
        self,
        network_spec: NetworkSpec,
        enc_dec_config,
        input_noise_factor,
        latent_noise_factor,
        kl_weight=1e-2,
        encoder_type="InvariantNFN_ResidualEncoder",
        decoder_type="HyperNetwork",
    ):
        super().__init__()

        self.input_noise_factor = input_noise_factor
        self.latent_noise_factor = latent_noise_factor
        embedding_dim = enc_dec_config.get("embedding_dim", 128)
        self.kl_weight = kl_weight
        # Encoder
        if encoder_type == "InvariantNFN_HNPS_Encoder":
            encoder_class = InvariantNFN_HNPS_Encoder
        elif encoder_type == "InvariantNFN_ResidualEncoder":
            print("Using InvariantNFN_ResidualEncoder")
            encoder_class = InvariantNFN_ResidualEncoder
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")
        self.encoder = encoder_class(
            network_spec=network_spec,
            **enc_dec_config,
        )
        # Decoder
        if decoder_type == "HyperNetwork":
            decoder_class = HyperNetwork
        elif decoder_type == "InvariantNFN_HNPS_Decoder":
            decoder_class = InvariantNFN_HNPS_Decoder
        else:
            raise ValueError(f"Unknown decoder type: {decoder_type}")

        self.decoder = decoder_class(
            network_spec=network_spec,
            **enc_dec_config,
        )
        self.parameterize = nn.Linear(embedding_dim, 2 * embedding_dim)
        self.post_process = nn.Linear(embedding_dim, embedding_dim)

    def encode(self, x):
        posterior = self.get_posterior(x)
        return posterior.mode()

    def get_posterior(self, x):
        h = self.encoder(x)
        moments = self.parameterize(h)
        posterior = DiagonalGaussianDistribution(moments)
        return posterior

    def decode(self, z):
        z = self.post_process(z)
        dec = self.decoder(z)
        return dec

    def add_noise(self, x, noise_factor):
        if isinstance(x, WeightSpaceFeatures):
            return x.map(lambda t: torch.randn_like(t) * noise_factor + t * (1 - noise_factor))
        else:
            return torch.randn_like(x) * noise_factor + x * (1 - noise_factor)
        
    def loss(self, input: WeightSpaceFeatures, recon: WeightSpaceFeatures, posterior: DiagonalGaussianDistribution):
        loss = (recon - input) ** 2
        loss = torch.mean(loss.parameter_sum())
        kl = torch.mean(posterior.kl())
        loss += kl * self.kl_weight
        return loss

    def forward(self, params: WeightSpaceFeatures, sample_posterior=True) -> WeightSpaceFeatures:
        # Encode input to latent
        params = self.add_noise(params, self.input_noise_factor)
        posterior = self.get_posterior(params)
        if sample_posterior:
            latent = posterior.sample()
        else:
            latent = posterior.mode()
        # Decode latent to output
        output = self.decode(self.add_noise(latent, self.latent_noise_factor))
        return (output, posterior)


class InvariantNFN_HNPS_Encoder(NormalizingModule):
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
        **ignore_kwargs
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


class InvariantNFN_ResidualEncoder(NormalizingModule):
    def __init__(self, network_spec: NetworkSpec,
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
        **ignore_kwargs
    ):
        super().__init__(normalize=normalize)
        self.stats = None
        if append_stats:
            self.stats = nn.Sequential(StatFeaturizer(), nn.Flatten(start_dim=-2))
        layers = []
        prev_channels = in_channels
        self.hchannels = hchannels
        if inp_enc_cls is not None:
            inp_enc = inp_enc_cls(network_spec, prev_channels)
            layers.append(inp_enc)
            prev_channels = inp_enc.out_channels
        if pos_enc_cls:
            pos_enc: LearnedPosEmbedding = pos_enc_cls(network_spec, prev_channels)
            layers.append(pos_enc)
        for num_channels in hchannels:
            base_layer = MODE2LAYER[mode](
                network_spec,
                in_channels=prev_channels,
                out_channels=num_channels,
            )
            
            layernorm = LN_DICT[lnorm](network_spec, num_channels) if lnorm is not None else None
            layers.append(ResBlock(base_layer, TupleOp(nn.SiLU()), feature_dropout, norm=layernorm))
            prev_channels = num_channels

        self.nfnet_features = nn.Sequential(*layers)
        self.head = head_cls(network_spec, prev_channels, append_stats, special=special)

    def forward(self, params):
        features = self.nfnet_features(self.preprocess(params))
        if self.stats is not None:
            features = torch.cat([features, self.stats(params)], dim=-1)
        return self.head(features)


class InvariantNFN_HNPS_Decoder(NormalizingModule):
    """Invariant hypernetwork. Outputs a scalar."""

    def __init__(
        self,
        network_spec: NetworkSpec,
        hchannels,
        embedding_dim: int,
        mode="HNP",
        feature_dropout=0,
        normalize=False,
        lnorm=None,
        append_stats=False,
        inp_enc_cls: InpEncTypes = None,
        pos_enc_cls: Optional[Type[IOSinusoidalEncoding]] = None,
        in_channels=1,
        hnps_dim=8,
        init_type="pytorch_default",
        model_type="sin_abs",
        concat=False,
        **ignore_kwargs
    ):
        super().__init__(normalize=normalize)
        self.stats = None
        if append_stats:
            self.stats = nn.Sequential(StatFeaturizer(), nn.Flatten(start_dim=-2))
        layers = []
        prev_channels = in_channels

        num_params = network_spec.get_num_params()

        layers.append(nn.Linear(embedding_dim, num_params))
        layers.append(nn.ReLU())
        layers.append(nn.Linear(num_params, num_params))
        layers.append(UnflattenWeights(network_spec))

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

        
        self.nfnet_features = nn.Sequential(*layers)


    def forward(self, params):
        features = self.nfnet_features(params)
        if self.stats is not None:
            features = torch.cat([features, self.stats(params)], dim=-1)
        return features