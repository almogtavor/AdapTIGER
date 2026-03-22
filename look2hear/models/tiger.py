import inspect
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import math
from .base_model import BaseModel
from ..layers import activations, normalizations


def GlobLN(nOut):
    return nn.GroupNorm(1, nOut, eps=1e-8)


class ConvNormAct(nn.Module):
    """
    This class defines the convolution layer with normalization and a PReLU
    activation
    """

    def __init__(self, nIn, nOut, kSize, stride=1, groups=1):
        """
        :param nIn: number of input channels
        :param nOut: number of output channels
        :param kSize: kernel size
        :param stride: stride rate for down-sampling. Default is 1
        """
        super().__init__()
        padding = int((kSize - 1) / 2)
        self.conv = nn.Conv1d(
            nIn, nOut, kSize, stride=stride, padding=padding, bias=True, groups=groups
        )
        self.norm = GlobLN(nOut)
        self.act = nn.PReLU()

    def forward(self, input):
        output = self.conv(input)
        output = self.norm(output)
        return self.act(output)


class ConvNorm(nn.Module):
    """
    This class defines the convolution layer with normalization and PReLU activation
    """

    def __init__(self, nIn, nOut, kSize, stride=1, groups=1, bias=True):
        """
        :param nIn: number of input channels
        :param nOut: number of output channels
        :param kSize: kernel size
        :param stride: stride rate for down-sampling. Default is 1
        """
        super().__init__()
        padding = int((kSize - 1) / 2)
        self.conv = nn.Conv1d(
            nIn, nOut, kSize, stride=stride, padding=padding, bias=bias, groups=groups
        )
        self.norm = GlobLN(nOut)

    def forward(self, input):
        output = self.conv(input)
        return self.norm(output)

class ATTConvActNorm(nn.Module):
    def __init__(
        self,
        in_chan: int = 1,
        out_chan: int = 1,
        kernel_size: int = -1,
        stride: int = 1,
        groups: int = 1,
        dilation: int = 1,
        padding: int = None,
        norm_type: str = None,
        act_type: str = None,
        n_freqs: int = -1,
        xavier_init: bool = False,
        bias: bool = True,
        is2d: bool = False,
        *args,
        **kwargs,
    ):
        super(ATTConvActNorm, self).__init__()
        self.in_chan = in_chan
        self.out_chan = out_chan
        self.kernel_size = kernel_size
        self.stride = stride
        self.groups = groups
        self.dilation = dilation
        self.padding = padding
        self.norm_type = norm_type
        self.act_type = act_type
        self.n_freqs = n_freqs
        self.xavier_init = xavier_init
        self.bias = bias

        if self.padding is None:
            self.padding = 0 if self.stride > 1 else "same"

        if kernel_size > 0:
            conv = nn.Conv2d if is2d else nn.Conv1d

            self.conv = conv(
                in_channels=self.in_chan,
                out_channels=self.out_chan,
                kernel_size=self.kernel_size,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                groups=self.groups,
                bias=self.bias,
            )
            if self.xavier_init:
                nn.init.xavier_uniform_(self.conv.weight)
        else:
            self.conv = nn.Identity()

        self.act = activations.get(self.act_type)()
        self.norm = normalizations.get(self.norm_type)(
            (self.out_chan, self.n_freqs) if self.norm_type == "LayerNormalization4D" else self.out_chan
        )

    def forward(self, x: torch.Tensor):
        output = self.conv(x)
        output = self.act(output)
        output = self.norm(output)
        return output

    def get_config(self):
        encoder_args = {}

        for k, v in (self.__dict__).items():
            if not k.startswith("_") and k != "training":
                if not inspect.ismethod(v):
                    encoder_args[k] = v

        return encoder_args

class DilatedConvNorm(nn.Module):
    """
    This class defines the dilated convolution with normalized output.
    """

    def __init__(self, nIn, nOut, kSize, stride=1, d=1, groups=1):
        """
        :param nIn: number of input channels
        :param nOut: number of output channels
        :param kSize: kernel size
        :param stride: optional stride rate for down-sampling
        :param d: optional dilation rate
        """
        super().__init__()
        self.conv = nn.Conv1d(
            nIn,
            nOut,
            kSize,
            stride=stride,
            dilation=d,
            padding=((kSize - 1) // 2) * d,
            groups=groups,
        )
        # self.norm = nn.GroupNorm(1, nOut, eps=1e-08)
        self.norm = GlobLN(nOut)

    def forward(self, input):
        output = self.conv(input)
        return self.norm(output)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_size, drop=0.1):
        super().__init__()
        self.fc1 = ConvNorm(in_features, hidden_size, 1, bias=False)
        self.dwconv = nn.Conv1d(
            hidden_size, hidden_size, 5, 1, 2, bias=True, groups=hidden_size
        )
        self.act = nn.ReLU()
        self.fc2 = ConvNorm(hidden_size, in_features, 1, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class InjectionMultiSum(nn.Module):
    def __init__(self, inp: int, oup: int, kernel: int = 1) -> None:
        super().__init__()
        groups = 1
        if inp == oup:
            groups = inp
        self.local_embedding = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.global_embedding = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.global_act = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x_l, x_g):
        """
        x_g: global features
        x_l: local features
        """
        B, N, T = x_l.shape
        local_feat = self.local_embedding(x_l)

        global_act = self.global_act(x_g)
        sig_act = F.interpolate(self.act(global_act), size=T, mode="nearest")
        # sig_act = self.act(global_act)

        global_feat = self.global_embedding(x_g)
        global_feat = F.interpolate(global_feat, size=T, mode="nearest")

        out = local_feat * sig_act + global_feat
        return out

class InjectionMulti(nn.Module):
    def __init__(self, inp: int, oup: int, kernel: int = 1) -> None:
        super().__init__()
        groups = 1
        if inp == oup:
            groups = inp
        self.local_embedding = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.global_act = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x_l, x_g):
        """
        x_g: global features
        x_l: local features
        """
        B, N, T = x_l.shape
        local_feat = self.local_embedding(x_l)

        global_act = self.global_act(x_g)
        sig_act = F.interpolate(self.act(global_act), size=T, mode="nearest")
        # sig_act = self.act(global_act)

        out = local_feat * sig_act
        return out

class UConvBlock(nn.Module):
    """
    This class defines the block which performs successive downsampling and
    upsampling in order to be able to analyze the input features in multiple
    resolutions.
    """

    def __init__(self, out_channels=128, in_channels=512, upsampling_depth=4, model_T=True):
        super().__init__()
        self.proj_1x1 = ConvNormAct(out_channels, in_channels, 1, stride=1, groups=1)
        self.depth = upsampling_depth
        self.spp_dw = nn.ModuleList()
        self.spp_dw.append(
            DilatedConvNorm(
                in_channels, in_channels, kSize=5, stride=1, groups=in_channels, d=1
            )
        )
        for i in range(1, upsampling_depth):
            self.spp_dw.append(
                DilatedConvNorm(
                    in_channels,
                    in_channels,
                    kSize=5,
                    stride=2,
                    groups=in_channels,
                    d=1,
                )
            )

        self.loc_glo_fus = nn.ModuleList([])
        for i in range(upsampling_depth):
            self.loc_glo_fus.append(InjectionMultiSum(in_channels, in_channels))

        self.res_conv = nn.Conv1d(in_channels, out_channels, 1)

        self.globalatt = Mlp(in_channels, in_channels, drop=0.1)
        
        self.last_layer = nn.ModuleList([])
        for i in range(self.depth - 1):
            self.last_layer.append(InjectionMultiSum(in_channels, in_channels, 5))

    def forward(self, x):
        """
        :param x: input feature map
        :return: transformed feature map
        """
        residual = x.clone()
        # Reduce --> project high-dimensional feature maps to low-dimensional space
        output1 = self.proj_1x1(x)
        output = [self.spp_dw[0](output1)]

        # Do the downsampling process from the previous level
        for k in range(1, self.depth):
            out_k = self.spp_dw[k](output[-1])
            output.append(out_k)

        # global features
        global_f = torch.zeros(
            output[-1].shape, requires_grad=True, device=output1.device
        )
        for fea in output:
            global_f = global_f + F.adaptive_avg_pool1d(
                fea, output_size=output[-1].shape[-1]
            )
            # global_f = global_f + fea
        global_f = self.globalatt(global_f)  # [B, N, T]

        x_fused = []
        # Gather them now in reverse order
        for idx in range(self.depth):
            local = output[idx]
            x_fused.append(self.loc_glo_fus[idx](local, global_f))

        expanded = None
        for i in range(self.depth - 2, -1, -1):
            if i == self.depth - 2:
                expanded = self.last_layer[i](x_fused[i], x_fused[i - 1])
            else:
                expanded = self.last_layer[i](x_fused[i], expanded)
        # import pdb; pdb.set_trace()
        return self.res_conv(expanded) + residual

class MultiHeadSelfAttention2D(nn.Module):
    def __init__(
        self,
        in_chan: int,
        n_freqs: int,
        n_head: int = 4,
        hid_chan: int = 4,
        act_type: str = "prelu",
        norm_type: str = "LayerNormalization4D",
        dim: int = 3,
        *args,
        **kwargs,
    ):
        super(MultiHeadSelfAttention2D, self).__init__()
        self.in_chan = in_chan
        self.n_freqs = n_freqs
        self.n_head = n_head
        self.hid_chan = hid_chan
        self.act_type = act_type
        self.norm_type = norm_type
        self.dim = dim

        assert self.in_chan % self.n_head == 0

        self.Queries = nn.ModuleList()
        self.Keys = nn.ModuleList()
        self.Values = nn.ModuleList()

        for _ in range(self.n_head):
            self.Queries.append(
                ATTConvActNorm(
                    in_chan=self.in_chan,
                    out_chan=self.hid_chan,
                    kernel_size=1,
                    act_type=self.act_type,
                    norm_type=self.norm_type,
                    n_freqs=self.n_freqs,
                    is2d=True,
                )
            )
            self.Keys.append(
                ATTConvActNorm(
                    in_chan=self.in_chan,
                    out_chan=self.hid_chan,
                    kernel_size=1,
                    act_type=self.act_type,
                    norm_type=self.norm_type,
                    n_freqs=self.n_freqs,
                    is2d=True,
                )
            )
            self.Values.append(
                ATTConvActNorm(
                    in_chan=self.in_chan,
                    out_chan=self.in_chan // self.n_head,
                    kernel_size=1,
                    act_type=self.act_type,
                    norm_type=self.norm_type,
                    n_freqs=self.n_freqs,
                    is2d=True,
                )
            )

        self.attn_concat_proj = ATTConvActNorm(
            in_chan=self.in_chan,
            out_chan=self.in_chan,
            kernel_size=1,
            act_type=self.act_type,
            norm_type=self.norm_type,
            n_freqs=self.n_freqs,
            is2d=True,
        )

    def forward(self, x: torch.Tensor):
        if self.dim == 4:
            x = x.transpose(-2, -1).contiguous()

        batch_size, _, time, freq = x.size()
        residual = x

        all_Q = [q(x) for q in self.Queries]  # [B, E, T, F]
        all_K = [k(x) for k in self.Keys]  # [B, E, T, F]
        all_V = [v(x) for v in self.Values]  # [B, C/n_head, T, F]

        Q = torch.cat(all_Q, dim=0)  # [B', E, T, F]    B' = B*n_head
        K = torch.cat(all_K, dim=0)  # [B', E, T, F]
        V = torch.cat(all_V, dim=0)  # [B', C/n_head, T, F]

        Q = Q.transpose(1, 2).flatten(start_dim=2)  # [B', T, E*F]
        K = K.transpose(1, 2).flatten(start_dim=2)  # [B', T, E*F]
        V = V.transpose(1, 2)  # [B', T, C/n_head, F]
        old_shape = V.shape
        V = V.flatten(start_dim=2)  # [B', T, C*F/n_head]
        emb_dim = Q.shape[-1]  # C*F/n_head

        attn_mat = torch.matmul(Q, K.transpose(1, 2)) / (emb_dim**0.5)  # [B', T, T]
        attn_mat = F.softmax(attn_mat, dim=2)  # [B', T, T]
        V = torch.matmul(attn_mat, V)  # [B', T, C*F/n_head]
        V = V.reshape(old_shape)  # [B', T, C/n_head, F]
        V = V.transpose(1, 2)  # [B', C/n_head, T, F]
        emb_dim = V.shape[1]  # C/n_head

        x = V.view([self.n_head, batch_size, emb_dim, time, freq])  # [n_head, B, C/n_head, T, F]
        x = x.transpose(0, 1).contiguous()  # [B, n_head, C/n_head, T, F]

        x = x.view([batch_size, self.n_head * emb_dim, time, freq])  # [B, C, T, F]
        x = self.attn_concat_proj(x)  # [B, C, T, F]

        x = x + residual

        if self.dim == 4:
            x = x.transpose(-2, -1).contiguous()

        return x
    

class Recurrent(nn.Module):
    def __init__(
        self, 
        out_channels=128, 
        in_channels=512, 
        nband=8,
        upsampling_depth=3,
        n_head=4,
        att_hid_chan=4,
        kernel_size: int = 8, 
        stride: int = 1,
        _iter=4
    ):
        super().__init__()
        self.nband = nband

        self.freq_path = nn.ModuleList([
            UConvBlock(out_channels, in_channels, upsampling_depth),
            MultiHeadSelfAttention2D(out_channels, 1, n_head=n_head, hid_chan=att_hid_chan, act_type="prelu", norm_type="LayerNormalization4D", dim=4),
            normalizations.get("LayerNormalization4D")((out_channels, 1))
        ])
        
        self.frame_path = nn.ModuleList([
            UConvBlock(out_channels, in_channels, upsampling_depth),
            MultiHeadSelfAttention2D(out_channels, 1, n_head=n_head, hid_chan=att_hid_chan, act_type="prelu", norm_type="LayerNormalization4D", dim=4),
            normalizations.get("LayerNormalization4D")((out_channels, 1))
        ])
        
        self.iter = _iter
        self.concat_block = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, 1, groups=out_channels), nn.PReLU()
        )

    def forward(self, x):
        # B, nband, N, T
        B, nband, N, T = x.shape
        x = x.permute(0, 2, 1, 3).contiguous() # B, N, nband, T
        mixture = x.clone()
        for i in range(self.iter):
            if i == 0:
                x = self.freq_time_process(x, B, nband, N, T) # B, N, nband, T
            else:
                x = self.freq_time_process(self.concat_block(mixture + x), B, nband, N, T) # B, N, nband, T
                
        return x.permute(0, 2, 1, 3).contiguous() # B, nband, N, T
    
    def freq_time_process(self, x, B, nband, N, T):
        # Process Frequency Path
        residual_1 = x.clone()
        x = x.permute(0, 3, 1, 2).contiguous() # B, T, N, nband
        freq_fea = self.freq_path[0](x.view(B*T, N, nband)) # B*T, N, nband
        freq_fea = freq_fea.view(B, T, N, nband).permute(0, 2, 1, 3).contiguous() # B, N, T, nband
        freq_fea = self.freq_path[1](freq_fea) # B, N, T, nband
        freq_fea = self.freq_path[2](freq_fea) # B, N, T, nband
        freq_fea = freq_fea.permute(0, 1, 3, 2).contiguous()
        x = freq_fea + residual_1 # B, N, nband, T
        # Process Frame Path
        residual_2 = x.clone()
        x2 = x.permute(0, 2, 1, 3).contiguous()
        frame_fea = self.frame_path[0](x2.view(B*nband, N, T)) # B*nband, N, T
        frame_fea = frame_fea.view(B, nband, N, T).permute(0, 2, 1, 3).contiguous()
        frame_fea = self.frame_path[1](frame_fea) # B, N, nband, T
        frame_fea = self.frame_path[2](frame_fea) # B, N, nband, T
        x = frame_fea + residual_2 # B, N, nband, T
        return x
        
class BandMix(nn.Module):
    """Learnable cross-band feature mixing via additive residual.
    Each band can borrow from its neighbors: out[k] = x[k] + sum(w * neighbors).
    Initialized to exact identity (all weights = 0) with healthy gradients."""
    def __init__(self, nband, radius=1):
        super().__init__()
        self.nband = nband
        self.radius = radius
        self.width = 2 * radius + 1
        self.mix_weight = nn.Parameter(torch.zeros(nband, self.width))

    def forward(self, x):
        # x: (B, nband, N, T)
        x_pad = F.pad(x, (0, 0, 0, 0, self.radius, self.radius))  # pad band dim
        residual = torch.zeros_like(x)
        for i in range(self.width):
            residual = residual + self.mix_weight[:, i].view(1, -1, 1, 1) * x_pad[:, i:i+self.nband]
        return x + residual


class TIGER(BaseModel):
    def __init__(
        self,
        out_channels=128,
        in_channels=512,
        num_blocks=16,
        upsampling_depth=4,
        att_n_head=4,
        att_hid_chan=4,
        att_kernel_size=8,
        att_stride=1,
        win=2048,
        stride=512,
        num_sources=2,
        sample_rate=44100,
        adaptive_boundaries=False,
        boundary_tau=0.7,
        boundary_router=False,
        router_alpha=0.1,
        router_warmup_epochs=0,
        boundary_warmup_epochs=0,
        band_mix=False,
        band_mix_radius=1,
        share_band_widths=None,
        share_components=None,
        merge_regularizer_widths=None,
        merge_regularizer_components=None,
        merge_regularizer_weight=0.0,
        use_sfc=False,
        sfc_d_inner=64,
        sfc_n_heads=4,
    ):
        super(TIGER, self).__init__(sample_rate=sample_rate)
        
        self.sample_rate = sample_rate
        self.win = win
        self.stride = stride
        self.group = self.win // 2
        self.enc_dim = self.win // 2 + 1
        self.feature_dim = out_channels
        self.num_output = num_sources
        self.eps = torch.finfo(torch.float32).eps

        # 0-1k (25 hop), 1k-2k (100 hop), 2k-4k (250 hop), 4k-8k (500 hop)
        bandwidth_25 = int(np.floor(25 / (sample_rate / 2.) * self.enc_dim))
        bandwidth_100 = int(np.floor(100 / (sample_rate / 2.) * self.enc_dim))
        bandwidth_250 = int(np.floor(250 / (sample_rate / 2.) * self.enc_dim))
        bandwidth_500 = int(np.floor(500 / (sample_rate / 2.) * self.enc_dim))
        self.band_width = [bandwidth_25]*40
        self.band_width += [bandwidth_100]*10
        self.band_width += [bandwidth_250]*8
        self.band_width += [bandwidth_500]*8
        self.band_width.append(self.enc_dim - np.sum(self.band_width))
        self.nband = len(self.band_width)
        print(self.band_width)

        self.adaptive_boundaries = adaptive_boundaries
        self.boundary_router = boundary_router
        self.use_interp_bands = adaptive_boundaries or boundary_router

        if self.use_interp_bands:
            init_widths = torch.tensor(self.band_width, dtype=torch.float32)
            init_logits = torch.log(torch.expm1(init_widths.clamp(min=0.5)))
            if adaptive_boundaries:
                self.boundary_logits = nn.Parameter(init_logits)
            else:
                self.register_buffer('boundary_logits', init_logits)
            self.boundary_tau = boundary_tau
            self.boundary_warmup_epochs = boundary_warmup_epochs
            if boundary_router:
                self.router_alpha = router_alpha
                self.router_warmup_epochs = router_warmup_epochs
                self._warmup_factor = 0.0 if router_warmup_epochs > 0 else 1.0
                self.router = nn.Linear(self.enc_dim, self.nband)
                nn.init.zeros_(self.router.weight)
                nn.init.zeros_(self.router.bias)

        # Per-band encoder/decoder branches (skipped when SFC replaces them)
        if not use_sfc:
            self.BN = nn.ModuleList([])
            for i in range(self.nband):
                self.BN.append(nn.Sequential(nn.GroupNorm(1, self.band_width[i]*2, self.eps),
                                             nn.Conv1d(self.band_width[i]*2, self.feature_dim, 1)
                                            )
                              )
            self.mask = nn.ModuleList([])
            for i in range(self.nband):
                self.mask.append(nn.Sequential(
                                               nn.PReLU(),
                                               nn.Conv1d(self.feature_dim, self.band_width[i]*4*num_sources, 1, groups=num_sources)
                                              )
                                )

        # Optional hard parameter sharing across heads with identical band width.
        # This ties module objects (no added compute at inference or training).
        if share_band_widths:
            components = tuple(share_components or ("BN", "mask"))
            self._apply_hard_head_sharing(share_band_widths, components)

        self.merge_regularizer_widths = tuple(int(w) for w in (merge_regularizer_widths or []))
        self.merge_regularizer_components = tuple(merge_regularizer_components or ("BN", "mask"))
        self.merge_regularizer_weight = float(merge_regularizer_weight)

        self.use_sfc = use_sfc
        if use_sfc:
            from .sfc import SFCEncoder, SFCDecoder
            self.sfc_encoder = SFCEncoder(self.enc_dim, self.nband, self.feature_dim, self.band_width, d_inner=sfc_d_inner, n_heads=sfc_n_heads)
            self.sfc_decoder = SFCDecoder(self.enc_dim, self.nband, self.feature_dim, self.num_output, self.band_width, d_inner=sfc_d_inner, n_heads=sfc_n_heads)

        self.separator = Recurrent(self.feature_dim, in_channels, self.nband, upsampling_depth, att_n_head, att_hid_chan, att_kernel_size, att_stride, num_blocks)

        # Cross-band feature mixing (applied after BN stack, before separator)
        self.band_mix_enabled = band_mix
        if band_mix:
            self.band_mixer = BandMix(self.nband, radius=band_mix_radius)

    def _apply_hard_head_sharing(self, share_band_widths, components):
        widths = {int(w) for w in share_band_widths}
        for comp in components:
            if comp not in ("BN", "mask"):
                raise ValueError(f"Unsupported sharing component: {comp}")
            modules = getattr(self, comp)
            for width in widths:
                idxs = [i for i, bw in enumerate(self.band_width) if int(bw) == width]
                if len(idxs) <= 1:
                    continue
                shared_module = modules[idxs[0]]
                for idx in idxs[1:]:
                    modules[idx] = shared_module

    def get_merge_regularizer(self):
        if self.merge_regularizer_weight <= 0 or not self.merge_regularizer_widths:
            return None

        penalties = []
        widths = set(self.merge_regularizer_widths)
        for comp in self.merge_regularizer_components:
            if comp not in ("BN", "mask"):
                raise ValueError(f"Unsupported merge regularizer component: {comp}")
            modules = getattr(self, comp)
            for width in widths:
                idxs = [i for i, bw in enumerate(self.band_width) if int(bw) == int(width)]
                if len(idxs) <= 1:
                    continue

                vectors = []
                for idx in idxs:
                    params = [p.reshape(-1) for p in modules[idx].parameters() if p.requires_grad]
                    if params:
                        vectors.append(torch.cat(params, dim=0))
                if len(vectors) <= 1:
                    continue

                stacked = torch.stack(vectors, dim=0)
                center = stacked.mean(dim=0, keepdim=True)
                penalties.append(((stacked - center) ** 2).mean())

        if not penalties:
            return None
        return torch.stack(penalties).mean()

    def _compute_boundaries(self, offsets=None):
        """Compute band boundaries from learned width logits.

        Returns boundaries as cumulative sums of softplus widths, normalized to
        cover exactly enc_dim frequency bins.

        Args:
            offsets: (B, K) per-input width corrections from router, or None.
        Returns:
            boundaries: (K+1,) if global, (B, K+1) if per-input
        """
        logits = self.boundary_logits
        if offsets is not None:
            logits = logits.unsqueeze(0) + self.router_alpha * offsets  # (B, K)
        widths = F.softplus(logits)
        widths_norm = self.enc_dim * widths / widths.sum(-1, keepdim=True)
        if offsets is not None:
            zeros = torch.zeros(widths.shape[0], 1, device=widths.device)
            boundaries = torch.cat([zeros, torch.cumsum(widths_norm, -1)], -1)  # (B, K+1)
        else:
            boundaries = torch.cat([torch.zeros(1, device=widths.device), torch.cumsum(widths_norm, 0)])  # (K+1,)
        return boundaries

    def _compute_sample_positions(self, boundaries):
        """Compute interpolation sample positions for all bands.

        For each band k with canonical width C_k, creates C_k evenly-spaced
        sample positions within [b_k, b_{k+1}).  At initialization these are
        exactly the original integer bin indices.

        Returns:
            positions: (sum_C_k,) if global, (B, sum_C_k) if per-input
        """
        per_input = boundaries.dim() == 2
        all_positions = []
        for k in range(self.nband):
            C_k = self.band_width[k]
            if per_input:
                lo = boundaries[:, k:k+1]      # (B, 1)
                hi = boundaries[:, k+1:k+2]    # (B, 1)
                step = (hi - lo) / C_k
                t = torch.arange(C_k, device=boundaries.device, dtype=boundaries.dtype)
                positions = lo + t[None, :] * step  # (B, C_k)
            else:
                lo = boundaries[k]
                hi = boundaries[k + 1]
                step = (hi - lo) / C_k
                t = torch.arange(C_k, device=boundaries.device, dtype=boundaries.dtype)
                positions = lo + t * step  # (C_k,)
            all_positions.append(positions)
        if per_input:
            return torch.cat(all_positions, dim=1).clamp(0, self.enc_dim - 1 - 1e-6)
        else:
            return torch.cat(all_positions).clamp(0, self.enc_dim - 1 - 1e-6)

    def _resample_extract(self, spec_RI, positions):
        """Extract all bands via linear interpolation at sample positions.

        Args:
            spec_RI: (B, 2, F, T)
            positions: (N_total,) or (B, N_total)
        Returns:
            (B, 2, N_total, T) — interpolated spectrum at sample positions
        """
        per_input = positions.dim() == 2
        pos_floor = positions.long().clamp(0, self.enc_dim - 1)
        pos_ceil = (pos_floor + 1).clamp(max=self.enc_dim - 1)
        frac = positions - pos_floor.float()

        if per_input:
            B, _, F, T = spec_RI.shape
            N = positions.shape[1]
            pf = pos_floor[:, None, :, None].expand(B, 2, N, T)
            pc = pos_ceil[:, None, :, None].expand(B, 2, N, T)
            fr = frac[:, None, :, None]
            return spec_RI.gather(2, pf) * (1 - fr) + spec_RI.gather(2, pc) * fr
        else:
            fr = frac[None, None, :, None]
            return spec_RI[:, :, pos_floor] * (1 - fr) + spec_RI[:, :, pos_ceil] * fr

    def _resample_restore(self, est_real, est_imag, positions):
        """Restore spectra to full frequency domain via fractional scatter.

        This is the proper adjoint (transpose) of the linear interpolation
        extraction. Each estimated value is distributed to its two nearest
        frequency bins proportionally to the interpolation weights.

        Args:
            est_real, est_imag: (B, num_src, N_total, T)
            positions: (N_total,) or (B, N_total)
        Returns:
            full_real, full_imag: (B, num_src, F, T)
        """
        per_input = positions.dim() == 2
        B, S, N, T = est_real.shape

        pos_floor = positions.long().clamp(0, self.enc_dim - 1)
        pos_ceil = (pos_floor + 1).clamp(max=self.enc_dim - 1)
        frac = positions - pos_floor.float()

        full_real = est_real.new_zeros(B, S, self.enc_dim, T)
        full_imag = est_imag.new_zeros(B, S, self.enc_dim, T)

        if per_input:
            pf = pos_floor[:, None, :, None].expand_as(est_real)
            pc = pos_ceil[:, None, :, None].expand_as(est_real)
            wf = (1 - frac)[:, None, :, None].expand_as(est_real)
            wc = frac[:, None, :, None].expand_as(est_real)
        else:
            pf = pos_floor[None, None, :, None].expand_as(est_real)
            pc = pos_ceil[None, None, :, None].expand_as(est_real)
            wf = (1 - frac)[None, None, :, None].expand_as(est_real)
            wc = frac[None, None, :, None].expand_as(est_real)

        # Fractional scatter: distribute each estimate to floor and ceil bins
        full_real.scatter_add_(2, pf, est_real * wf)
        full_real.scatter_add_(2, pc, est_real * wc)
        full_imag.scatter_add_(2, pf, est_imag * wf)
        full_imag.scatter_add_(2, pc, est_imag * wc)

        # Normalize by total interpolation weight landing on each bin
        weight = est_real.new_zeros(B, 1, self.enc_dim, 1)
        ones = est_real.new_ones(B, 1, N, 1)
        if per_input:
            pf_w = pos_floor[:, None, :, None].expand(B, 1, N, 1)
            pc_w = pos_ceil[:, None, :, None].expand(B, 1, N, 1)
            wf_w = (1 - frac)[:, None, :, None].expand(B, 1, N, 1)
            wc_w = frac[:, None, :, None].expand(B, 1, N, 1)
        else:
            pf_w = pos_floor[None, None, :, None].expand(B, 1, N, 1)
            pc_w = pos_ceil[None, None, :, None].expand(B, 1, N, 1)
            wf_w = (1 - frac)[None, None, :, None].expand(B, 1, N, 1)
            wc_w = frac[None, None, :, None].expand(B, 1, N, 1)

        weight.scatter_add_(2, pf_w, ones * wf_w)
        weight.scatter_add_(2, pc_w, ones * wc_w)
        weight = weight.clamp(min=1e-8)

        return full_real / weight, full_imag / weight

    def get_learned_boundaries(self):
        with torch.no_grad():
            widths = F.softplus(self.boundary_logits)
            widths_norm = self.enc_dim * widths / widths.sum()
            boundaries = torch.cat([torch.zeros(1, device=widths.device), torch.cumsum(widths_norm, 0)])
        return {"widths": widths_norm.cpu().tolist(), "boundaries": boundaries.cpu().tolist(), "tau": self.boundary_tau}

    def pad_input(self, input, window, stride):
        """
        Zero-padding input according to window/stride size.
        """
        batch_size, nsample = input.shape

        # pad the signals at the end for matching the window/stride size
        rest = window - (stride + nsample % window) % window
        if rest > 0:
            pad = torch.zeros(batch_size, rest).type(input.type())
            input = torch.cat([input, pad], 1)
        pad_aux = torch.zeros(batch_size, stride).type(input.type())
        input = torch.cat([pad_aux, input, pad_aux], 1)

        return input, rest
        
    def forward(self, input):
        # input shape: (B, C, T)
        was_one_d = False
        if input.ndim == 1:
            was_one_d = True
            input = input.unsqueeze(0).unsqueeze(1)
        if input.ndim == 2:
            was_one_d = True
            input = input.unsqueeze(1)
        if input.ndim == 3:
            input = input
        batch_size, nch, nsample = input.shape
        input = input.view(batch_size*nch, -1)

        # frequency-domain separation
        spec = torch.stft(input, n_fft=self.win, hop_length=self.stride,
                          window=torch.hann_window(self.win).to(input.device).type(input.type()),
                          return_complex=True)

        spec_RI = torch.stack([spec.real, spec.imag], 1)  # B*nch, 2, F, T

        if self.use_sfc:
            subband_feature = self.sfc_encoder(spec_RI)
            sep_output = self.separator(subband_feature).view(batch_size*nch, self.nband, self.feature_dim, -1)
            mr, mi = self.sfc_decoder(sep_output)
            est_spec = torch.complex(spec.real.unsqueeze(1)*mr - spec.imag.unsqueeze(1)*mi,
                                     spec.real.unsqueeze(1)*mi + spec.imag.unsqueeze(1)*mr)
            output = torch.istft(est_spec.view(batch_size*nch*self.num_output, self.enc_dim, -1),
                                 n_fft=self.win, hop_length=self.stride,
                                 window=torch.hann_window(self.win).to(input.device).type(input.type()), length=nsample)
        elif self.use_interp_bands:
            # Learned/routed boundaries with interpolation-based band extraction
            offsets = None
            if self.boundary_router:
                mag = spec.abs().mean(dim=-1)  # B*nch, F
                offsets = self.router(mag)      # B*nch, K
                offsets = offsets * self._warmup_factor
                self._offset_reg = (offsets ** 2).mean()
            else:
                self._offset_reg = torch.tensor(0.0, device=input.device)

            boundaries = self._compute_boundaries(offsets)
            positions = self._compute_sample_positions(boundaries)

            # Extract bands via linear interpolation to canonical widths
            extracted = self._resample_extract(spec_RI, positions)  # B*nch, 2, N_total, T

            # Per-band normalization and bottleneck
            subband_feature = []
            band_spec_real = []
            band_spec_imag = []
            idx = 0
            for i in range(self.nband):
                bw = self.band_width[i]
                band_ri = extracted[:, :, idx:idx+bw]  # B*nch, 2, bw, T
                band_spec_real.append(band_ri[:, 0])   # B*nch, bw, T
                band_spec_imag.append(band_ri[:, 1])
                subband_feature.append(self.BN[i](band_ri.reshape(batch_size*nch, bw*2, -1)))
                idx += bw
            subband_feature = torch.stack(subband_feature, 1)  # B*nch, nband, N, T

            # Cross-band feature mixing (stabilizes adaptive boundary learning)
            if self.band_mix_enabled:
                subband_feature = self.band_mixer(subband_feature)

            # separator
            sep_output = self.separator(subband_feature)
            sep_output = sep_output.view(batch_size*nch, self.nband, self.feature_dim, -1)

            # Per-band mask estimation and complex masking in canonical space
            all_est_real = []
            all_est_imag = []
            for i in range(self.nband):
                bw = self.band_width[i]
                this_output = self.mask[i](sep_output[:,i]).view(batch_size*nch, 2, 2, self.num_output, bw, -1)
                this_mask = this_output[:,0] * torch.sigmoid(this_output[:,1])
                this_mask_real = this_mask[:,0]  # B*nch, num_src, BW, T
                this_mask_imag = this_mask[:,1]
                # force mask sum to 1
                this_mask_real = this_mask_real - (this_mask_real.sum(1, keepdim=True) - 1) / self.num_output
                this_mask_imag = this_mask_imag - this_mask_imag.sum(1, keepdim=True) / self.num_output
                # complex masking in canonical space
                bsr = band_spec_real[i].unsqueeze(1)   # B*nch, 1, BW, T
                bsi = band_spec_imag[i].unsqueeze(1)
                est_real = bsr * this_mask_real - bsi * this_mask_imag
                est_imag = bsr * this_mask_imag + bsi * this_mask_real
                all_est_real.append(est_real)
                all_est_imag.append(est_imag)

            all_est_real = torch.cat(all_est_real, 2)  # B*nch, num_src, N_total, T
            all_est_imag = torch.cat(all_est_imag, 2)

            # Restore to full frequency domain via scatter-interpolation
            full_real, full_imag = self._resample_restore(all_est_real, all_est_imag, positions)
            sep_spec = torch.complex(full_real, full_imag)  # B*nch, num_src, F, T

            output = torch.istft(sep_spec.reshape(batch_size*nch*self.num_output, self.enc_dim, -1),
                                 n_fft=self.win, hop_length=self.stride,
                                 window=torch.hann_window(self.win).to(input.device).type(input.type()), length=nsample)
        else:
            # Original fixed band split
            subband_spec_RI = []
            subband_spec = []
            band_idx = 0
            for i in range(len(self.band_width)):
                subband_spec_RI.append(spec_RI[:,:,band_idx:band_idx+self.band_width[i]].contiguous())
                subband_spec.append(spec[:,band_idx:band_idx+self.band_width[i]])  # B*nch, BW, T
                band_idx += self.band_width[i]

            # normalization and bottleneck
            subband_feature = []
            for i in range(len(self.band_width)):
                subband_feature.append(self.BN[i](subband_spec_RI[i].view(batch_size*nch, self.band_width[i]*2, -1)))
            subband_feature = torch.stack(subband_feature, 1)  # B, nband, N, T

            # Cross-band feature mixing (Method 3: BandMix)
            if self.band_mix_enabled:
                subband_feature = self.band_mixer(subband_feature)

            # separator
            sep_output = self.separator(subband_feature.view(batch_size*nch, self.nband, self.feature_dim, -1))  # B, nband, N, T
            sep_output = sep_output.view(batch_size*nch, self.nband, self.feature_dim, -1)

            sep_subband_spec = []
            for i in range(self.nband):
                this_output = self.mask[i](sep_output[:,i]).view(batch_size*nch, 2, 2, self.num_output, self.band_width[i], -1)
                this_mask = this_output[:,0] * torch.sigmoid(this_output[:,1])  # B*nch, 2, K, BW, T
                this_mask_real = this_mask[:,0]  # B*nch, K, BW, T
                this_mask_imag = this_mask[:,1]  # B*nch, K, BW, T
                # force mask sum to 1
                this_mask_real_sum = this_mask_real.sum(1).unsqueeze(1)  # B*nch, 1, BW, T
                this_mask_imag_sum = this_mask_imag.sum(1).unsqueeze(1)  # B*nch, 1, BW, T
                this_mask_real = this_mask_real - (this_mask_real_sum - 1) / self.num_output
                this_mask_imag = this_mask_imag - this_mask_imag_sum / self.num_output
                est_spec_real = subband_spec[i].real.unsqueeze(1) * this_mask_real - subband_spec[i].imag.unsqueeze(1) * this_mask_imag  # B*nch, K, BW, T
                est_spec_imag = subband_spec[i].real.unsqueeze(1) * this_mask_imag + subband_spec[i].imag.unsqueeze(1) * this_mask_real  # B*nch, K, BW, T
                sep_subband_spec.append(torch.complex(est_spec_real, est_spec_imag))
            sep_subband_spec = torch.cat(sep_subband_spec, 2)

            output = torch.istft(sep_subband_spec.view(batch_size*nch*self.num_output, self.enc_dim, -1),
                                 n_fft=self.win, hop_length=self.stride,
                                 window=torch.hann_window(self.win).to(input.device).type(input.type()), length=nsample)
        output = output.view(batch_size*nch, self.num_output, -1)
        return output

    def get_model_args(self):
        model_args = {"n_sample_rate": 2}
        return model_args