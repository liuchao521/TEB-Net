"""TEB-Net reconstructed from Figures 2–4 and the associated equations.
"""

from __future__ import annotations

from functools import partial
import math
from typing import Callable, Type

import torch
from torch import nn
import torch.nn.functional as F
from timm.layers import DropPath

from .teb_net import (
    TEBNet as LegacyTEBNet, WindowAttentionWrapper,
    PatchEmbed2D, PatchMerging2D, DecoderBlock,
)


class DirectionalDifferenceConv2d(nn.Module):
    """Learn eight neighbor-difference coefficients per input/output channel.

    central: sum_d W[d] * (x[p+d] - x[p])
    radial:  sum_d W[d] * (x[p+2d] - x[p+d])

    Dense channel mixing is the default. Replicate padding makes constant
    images give zero response at the border as well as in the interior.
    Only eight coefficients are learned: no cancelled/dead center weight.
    """

    directions = ((-1, -1), (-1, 0), (-1, 1), (0, -1),
                  (0, 1), (1, -1), (1, 0), (1, 1))

    def __init__(self, channels: int, kind: str, groups: int = 1):
        super().__init__()
        if channels < 1 or groups < 1 or channels % groups:
            raise ValueError("Positive channels divisible by groups are required")
        if kind not in ("central", "radial"):
            raise ValueError("kind must be central or radial")
        self.channels = channels
        self.kind = kind
        self.groups = groups
        self.radius = 1 if kind == "central" else 2
        self.weight = nn.Parameter(torch.empty(channels, channels // groups, 8))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        width = 2 * self.radius + 1
        outer = [(self.radius + self.radius * y) * width + self.radius + self.radius * x
                 for y, x in self.directions]
        inner = ([self.radius * width + self.radius] * 8 if kind == "central" else
                 [(self.radius + y) * width + self.radius + x for y, x in self.directions])
        self.register_buffer("outer_indices", torch.tensor(outer), persistent=False)
        self.register_buffer("inner_indices", torch.tensor(inner), persistent=False)

    def effective_kernel(self) -> torch.Tensor:
        width = 2 * self.radius + 1
        kernel = self.weight.new_zeros(self.channels, self.channels // self.groups, width * width)
        kernel = kernel.index_add(2, self.outer_indices, self.weight)
        kernel = kernel.index_add(2, self.inner_indices, -self.weight)
        return kernel.reshape(self.channels, self.channels // self.groups, width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError("Difference convolution requires matching BCHW channels")
        x = F.pad(x, (self.radius,) * 4, mode="replicate")
        return F.conv2d(x, self.effective_kernel(), groups=self.groups)


class TBM(nn.Module):
    """Reconstructed TBM: T = Z + central(Z) * radial(Z), in BHWC."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.central = DirectionalDifferenceConv2d(dim, "central")
        self.radial = DirectionalDifferenceConv2d(dim, "radial")

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim != 4 or z.shape[-1] != self.dim:
            raise ValueError("TBM requires matching BHWC channels")
        spatial = z.permute(0, 3, 1, 2)
        response = self.central(spatial) * self.radial(spatial)
        return z + response.permute(0, 2, 3, 1)


class LearnableGatedFusion(nn.Module):
    """Spatial softmax-weighted branch sum, following manuscript Eqs. 4--6.

    The block adds the input residual after this weighted sum.
    """

    def __init__(self, dim: int, drop_path: float = 0.0):
        super().__init__()
        self.dim = dim
        self.gate_mlp = nn.Sequential(nn.Linear(3 * dim, dim), nn.GELU(), nn.Linear(dim, 3))
        self.gate_softmax = nn.Softmax(dim=-1)
        self.drop_path = DropPath(drop_path) if drop_path else nn.Identity()

    def forward(self, m: torch.Tensor, a: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if m.ndim != 4 or m.shape[-1] != self.dim or m.shape != a.shape or m.shape != t.shape:
            raise ValueError("Fusion requires three matching BHWC tensors")
        combined = torch.cat((m, a, t), dim=-1)
        logits = self.gate_mlp(combined)
        weights = self.gate_softmax(logits.float()).to(m.dtype)
        fused = weights[..., 0:1] * m + weights[..., 1:2] * a + weights[..., 2:3] * t
        return self.drop_path(fused)


class ThreeBranchTEBBlock(nn.Module):
    """Three pre-normalized branches with one input residual (Eq. 6)."""

    def __init__(self, dim: int, ss2d_cls: Type, num_heads: int = 4,
                 window_size: int = 7, mlp_ratio: float = 4.0,
                 drop_path: float = 0.0, attn_drop: float = 0.0,
                 d_state: int = 16,
                 norm_layer: Callable = partial(nn.LayerNorm, eps=1e-6)):
        super().__init__()
        self.norm_mamba = norm_layer(dim)
        self.ss2d = ss2d_cls(d_model=dim, d_state=d_state, dropout=0.0)
        self.norm_attn = norm_layer(dim)
        self.win_attn = WindowAttentionWrapper(dim, num_heads, window_size, attn_drop=attn_drop)
        self.norm_tbm = norm_layer(dim)
        self.tbm = TBM(dim)
        self.fusion = LearnableGatedFusion(dim, drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = self.ss2d(self.norm_mamba(x))
        a = self.win_attn(self.norm_attn(x))
        t = self.tbm(self.norm_tbm(x))
        return x + self.fusion(m, a, t)


class OrdinaryConvolutionTBM(nn.Module):
    """Replace both difference operators with dense 3x3 convolutions."""

    def __init__(self, dim: int):
        super().__init__()
        self.central = nn.Conv2d(dim, dim, 3, padding=1, padding_mode="replicate", bias=False)
        self.radial = nn.Conv2d(dim, dim, 3, padding=1, padding_mode="replicate", bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        spatial = z.permute(0, 3, 1, 2)
        return z + (self.central(spatial) * self.radial(spatial)).permute(0, 2, 3, 1)


class AblationTEBBlock(nn.Module):
    """Matched PCF controls with only the selected branches instantiated."""

    def __init__(self, dim, ss2d_cls, num_heads, window_size, mlp_ratio,
                 drop_path, d_state, norm_layer, *, branches, fusion, ordinary_tbm=False):
        super().__init__()
        builders = {
            "mamba": lambda: ss2d_cls(d_model=dim, d_state=d_state, dropout=0.0),
            "attention": lambda: WindowAttentionWrapper(dim, num_heads, window_size),
            "tbm": lambda: OrdinaryConvolutionTBM(dim) if ordinary_tbm else TBM(dim),
        }
        self.branches = nn.ModuleList([
            nn.Sequential(norm_layer(dim), builders[name]()) for name in branches
        ])
        self.fusion_mode = fusion
        if fusion in ("spatial", "global"):
            self.projection = nn.Sequential(
                nn.Linear(len(branches) * dim, dim), nn.GELU(), nn.Linear(dim, len(branches))
            )
        elif fusion == "concat":
            self.projection = nn.Linear(len(branches) * dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = [branch(x) for branch in self.branches]
        if self.fusion_mode == "concat":
            fused = self.projection(torch.cat(parts, dim=-1))
        elif self.fusion_mode in ("spatial", "global"):
            if self.fusion_mode == "global":
                context = [part.mean(dim=(1, 2), keepdim=True) for part in parts]
            else:
                context = parts
            logits = self.projection(torch.cat(context, dim=-1))
            weights = logits.float().softmax(dim=-1).to(parts[0].dtype)
            fused = sum(weight * part for weight, part in zip(weights.split(1, dim=-1), parts))
        else:
            fused = sum(parts)
            if self.fusion_mode == "mean":
                fused = fused / len(parts)
        return x + self.drop_path(fused)


class UncertaintyGuidedRefinement(nn.Module):
    """URM from manuscript Eqs. 7--12, accepting and returning BHWC.

    The three softmax responses weight foreground, background and contrast
    features. Segmentation loss supervises the output mask. The response
    weights have no separate uncertainty calibration.
    """

    def __init__(self, dim: int, dilation_rates=(1, 3, 5, 7)):
        super().__init__()
        rates = tuple(dilation_rates)
        if (dim < 1 or not rates or any(type(r) is not int or r < 1 for r in rates) or
                len(set(rates)) != len(rates)):
            raise ValueError("URM requires positive channels and distinct positive integer dilation rates")
        self.dim = dim
        self.dilation_rates = rates
        self.context_branches = nn.ModuleList([
            nn.Conv2d(dim, dim, 3, padding=r, dilation=r, groups=dim, bias=False)
            for r in rates
        ])
        self.context_fusion = nn.Sequential(
            nn.Conv2d(len(rates) * dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim), nn.ReLU(),
        )
        self.mask_predictor = nn.Conv2d(dim, 3, 1, bias=True)
        self.response_softmax = nn.Softmax(dim=1)
        self.refinement = nn.Sequential(
            nn.Conv2d(4 * dim, dim, 1, bias=False), nn.ReLU(),
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False), nn.ReLU(),
            nn.Conv2d(dim, dim, 1, bias=True),
        )
        self.output_activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[-1] != self.dim:
            raise ValueError("URM requires matching BHWC channels")
        skip = x.permute(0, 3, 1, 2)
        context = self.context_fusion(torch.cat([layer(skip) for layer in self.context_branches], dim=1))
        response = self.response_softmax(self.mask_predictor(context).float()).to(context.dtype)
        foreground, background, uncertain = (context * response[:, i:i + 1] for i in range(3))
        contrast = (foreground - background).abs() * (1 + response[:, 2:3])
        delta = self.refinement(torch.cat((foreground, background, uncertain, contrast), dim=1))
        return self.output_activation(skip + delta).permute(0, 2, 3, 1)


class TEBNet(nn.Module):
    """Four PCF stages with URM refinement on the first three skip connections."""

    reconstruction_id = "teb_manuscript_pcf_urm_cd_rd_v2"

    def __init__(self, ss2d_cls: Type, in_chans: int = 3, num_classes: int = 1,
                 embed_dim: int = 96, dims=None, depths=(2, 2, 2, 2),
                 num_heads_per_stage=(3, 6, 12, 24), window_size: int = 7,
                 mlp_ratio: float = 4.0, drop_path_rate: float = 0.2,
                 d_state: int = 16, patch_size: int = 4,
                 norm_layer: Callable = partial(nn.LayerNorm, eps=1e-6),
                 urm_dilations=(1, 3, 5, 7), use_urm: bool = True,
                 block_factory: Callable = ThreeBranchTEBBlock):
        super().__init__()
        dims = tuple(dims or (embed_dim, 2 * embed_dim, 4 * embed_dim, 8 * embed_dim))
        if (len(dims) != 4 or len(depths) != 4 or len(num_heads_per_stage) != 4 or
                dims[0] != embed_dim or any(dims[i + 1] != 2 * dims[i] for i in range(3)) or
                any(type(d) is not int or d < 1 for d in depths)):
            raise ValueError("TEB-Net requires four doubling channel stages with positive depths")
        if any(c % h for c, h in zip(dims, num_heads_per_stage)):
            raise ValueError("Stage channels must be divisible by attention heads")
        self.dims, self.depths = dims, tuple(depths)
        self.use_urm = bool(use_urm)
        self.patch_embed = PatchEmbed2D(patch_size, in_chans, embed_dim, norm_layer)
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        self.urm_modules = nn.ModuleList([
            UncertaintyGuidedRefinement(c, urm_dilations) if use_urm else nn.Identity()
            for c in dims[:3]
        ])
        schedule = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        offset = 0
        for stage, (dim, depth, heads) in enumerate(zip(dims, depths, num_heads_per_stage)):
            self.stages.append(nn.ModuleList([
                block_factory(dim, ss2d_cls, num_heads=heads, window_size=window_size,
                              mlp_ratio=mlp_ratio, drop_path=schedule[offset + j],
                              d_state=d_state, norm_layer=norm_layer)
                for j in range(depth)
            ]))
            offset += depth
            self.downsamples.append(PatchMerging2D(dim, norm_layer) if stage < 3 else nn.Identity())
        self.norm = norm_layer(dims[-1])
        self.decoder3 = DecoderBlock(dims[3], dims[2], dims[2])
        self.decoder2 = DecoderBlock(dims[2], dims[1], dims[1])
        self.decoder1 = DecoderBlock(dims[1], dims[0], dims[0])
        self.head = nn.Conv2d(dims[0], num_classes, 1)
        LegacyTEBNet._init_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        x = self.patch_embed(x)
        skips = []
        for stage, blocks in enumerate(self.stages):
            for block in blocks:
                x = block(x)
            if stage < 3:
                skips.append(self.urm_modules[stage](x).permute(0, 3, 1, 2).contiguous())
                x = self.downsamples[stage](x)
        x = self.norm(x).permute(0, 3, 1, 2).contiguous()
        x = self.decoder3(x, skips[2])
        x = self.decoder2(x, skips[1])
        x = self.decoder1(x, skips[0])
        return self.head(F.interpolate(x, size=size, mode="bilinear", align_corners=False))


# Both public class names resolve to the manuscript architecture.
TEBNetReconstructed = TEBNet


def ablation_options(variant: str) -> dict:
    """Architecture changes for the manuscript's matched comparisons."""
    branches = ("mamba", "attention", "tbm")
    subsets = {
        "B1": (branches[0],), "B2": (branches[1],), "B3": (branches[2],),
        "B4": branches[1:], "B5": (branches[0], branches[2]), "B6": branches[:2],
    }
    fusions = {"F1": "mean", "F2": "sum", "F3": "concat", "F4": "global"}
    dilations = {"U2": (1, 3), "U3": (3, 5), "U4": (1, 3, 5), "U5": (3, 5, 7)}
    if variant == "B0":
        return {}
    if variant == "U1":
        return {"use_urm": False}
    if variant in dilations:
        return {"urm_dilations": dilations[variant]}
    if variant in subsets or variant in fusions or variant == "T1":
        selected = subsets.get(variant, branches)
        mode = "sum" if len(selected) == 1 else fusions.get(variant, "spatial")
        return {"block_factory": partial(AblationTEBBlock, branches=selected,
                                         fusion=mode, ordinary_tbm=variant == "T1")}
    raise ValueError(f"Unknown TEB architecture variant: {variant}")
