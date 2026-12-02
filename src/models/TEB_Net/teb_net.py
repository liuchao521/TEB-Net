"""Shared encoder/decoder components and the earlier two-branch architecture.

The manuscript model imports the patch, attention and decoder layers from this module.

Architecture (from diagram):
    Encoder: PatchEmbed -> 4 stages of Hybrid Mamba-Transformer Blocks
             with Patch Merging between stages.
    Skip:    MSSA (Multi-Scale Self-Attention) applied to each encoder stage output.
    Decoder: Bilinear upsampling + concat skip + Double Conv + BN + GELU + SE Attention.
    Head:    Final upsampling + 1x1 conv segmentation head.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Callable, Type

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath


# ---------------------------------------------------------------------------
# Window partition / reverse utilities (shared pattern)
# ---------------------------------------------------------------------------

def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """Partition feature map into non-overlapping windows.

    Args:
        x: (B, H, W, C)
        window_size: window size
    Returns:
        windows: (B * num_windows, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """Reverse window partition.

    Args:
        windows: (B * num_windows, window_size, window_size, C)
        window_size: window size
        H, W: original spatial dims
    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


# ---------------------------------------------------------------------------
# Windowed Multi-Head Self-Attention
# ---------------------------------------------------------------------------

class WindowAttention(nn.Module):
    """Windowed multi-head self-attention with relative position bias."""

    def __init__(self, dim: int, num_heads: int, window_size: int = 7,
                 qkv_bias: bool = True, attn_drop: float = 0., proj_drop: float = 0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # Relative position bias table
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # Compute relative position index
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'))  # (2, ws, ws)
        coords_flatten = torch.flatten(coords, 1)  # (2, ws*ws)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # (2, ws*ws, ws*ws)
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # (ws*ws, ws*ws, 2)
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = relative_coords.sum(-1)  # (ws*ws, ws*ws)
        self.register_buffer('relative_position_index', relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (num_windows * B, window_size * window_size, C)
        Returns:
            (num_windows * B, window_size * window_size, C)
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each (B_, heads, N, head_dim)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)  # (B_, heads, N, N)

        # Add relative position bias
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(self.window_size * self.window_size, self.window_size * self.window_size, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # (heads, N, N)
        attn = attn + relative_position_bias.unsqueeze(0)

        attn = attn.float().softmax(dim=-1).type_as(x)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class WindowAttentionWrapper(nn.Module):
    """Apply windowed attention on (B, H, W, C) spatial features with padding."""

    def __init__(self, dim: int, num_heads: int, window_size: int = 7,
                 attn_drop: float = 0., proj_drop: float = 0.):
        super().__init__()
        self.window_size = window_size
        self.attn = WindowAttention(dim, num_heads, window_size,
                                    attn_drop=attn_drop, proj_drop=proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, H, W, C)
        Returns:
            (B, H, W, C)
        """
        B, H, W, C = x.shape
        ws = self.window_size

        # Pad if needed
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        Hp, Wp = H + pad_h, W + pad_w

        # Partition into windows
        x_windows = window_partition(x, ws)  # (B*nW, ws, ws, C)
        x_windows = x_windows.view(-1, ws * ws, C)  # (B*nW, ws*ws, C)

        # Attention
        attn_windows = self.attn(x_windows)  # (B*nW, ws*ws, C)

        # Reverse
        attn_windows = attn_windows.view(-1, ws, ws, C)
        x = window_reverse(attn_windows, ws, Hp, Wp)  # (B, Hp, Wp, C)

        # Remove padding
        if pad_h > 0 or pad_w > 0:
            x = x[:, :H, :W, :].contiguous()

        return x


# ---------------------------------------------------------------------------
# Feed-Forward Network
# ---------------------------------------------------------------------------

class FFN(nn.Module):
    """Simple feed-forward network with GELU."""

    def __init__(self, dim: int, hidden_dim: int | None = None, drop: float = 0.):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


# ---------------------------------------------------------------------------
# Squeeze-and-Excitation block (channel attention)
# ---------------------------------------------------------------------------

class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 4)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 4), channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        y = self.pool(x).view(B, C)
        y = self.fc(y).view(B, C, 1, 1)
        return x * y


# ---------------------------------------------------------------------------
# Hybrid Mamba-Transformer Block
# ---------------------------------------------------------------------------

class HybridMambaTransformerBlock(nn.Module):
    """Parallel Mamba + Windowed Attention with gated fusion.

    Branch A: LayerNorm -> SS2D (Mamba scan)
    Branch B: LayerNorm -> WindowAttention
    Fusion:   gate = sigmoid(Linear(2C -> C))
              fused = gate * mamba + (1-gate) * attn
    FFN:      LayerNorm -> FFN -> residual
    """

    def __init__(self, dim: int, ss2d_cls: Type, num_heads: int = 4,
                 window_size: int = 7, mlp_ratio: float = 4.0,
                 drop_path: float = 0., attn_drop: float = 0.,
                 d_state: int = 16, norm_layer: Callable = partial(nn.LayerNorm, eps=1e-6)):
        super().__init__()

        # Mamba branch
        self.norm_mamba = norm_layer(dim)
        self.ss2d = ss2d_cls(d_model=dim, d_state=d_state, dropout=0.)

        # Attention branch
        self.norm_attn = norm_layer(dim)
        self.win_attn = WindowAttentionWrapper(dim, num_heads, window_size,
                                               attn_drop=attn_drop)

        # Gated fusion
        self.gate_proj = nn.Linear(dim * 2, dim)

        # FFN
        self.norm_ffn = norm_layer(dim)
        self.ffn = FFN(dim, int(dim * mlp_ratio))

        # Drop path
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, H, W, C)
        Returns:
            (B, H, W, C)
        """
        # Parallel branches
        mamba_out = self.ss2d(self.norm_mamba(x))       # (B, H, W, C)
        attn_out = self.win_attn(self.norm_attn(x))     # (B, H, W, C)

        # Gated fusion
        gate = torch.sigmoid(self.gate_proj(torch.cat([mamba_out, attn_out], dim=-1)))
        fused = gate * mamba_out + (1 - gate) * attn_out

        x = x + self.drop_path(fused)

        # FFN
        x = x + self.drop_path(self.ffn(self.norm_ffn(x)))
        return x


# ---------------------------------------------------------------------------
# Patch Embedding
# ---------------------------------------------------------------------------

class PatchEmbed2D(nn.Module):
    """Image to Patch Embedding."""

    def __init__(self, patch_size: int = 4, in_chans: int = 3,
                 embed_dim: int = 96, norm_layer: Callable | None = None):
        super().__init__()
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x).permute(0, 2, 3, 1)  # (B, H, W, C)
        if self.norm is not None:
            x = self.norm(x)
        return x


# ---------------------------------------------------------------------------
# Patch Merging
# ---------------------------------------------------------------------------

class PatchMerging2D(nn.Module):
    """Patch Merging Layer. Halves spatial resolution and doubles channels."""

    def __init__(self, dim: int, norm_layer: Callable = nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape

        pad_h = (2 - H % 2) % 2
        pad_w = (2 - W % 2) % 2
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))

        x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C
        x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
        x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
        x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C
        x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C
        x = self.norm(x)
        x = self.reduction(x)
        return x


class ChannelExpand(nn.Module):
    """Channel expansion without spatial downsampling (for same-resolution stages)."""

    def __init__(self, in_dim: int, out_dim: int, norm_layer: Callable = nn.LayerNorm):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=False)
        self.norm = norm_layer(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(x))


# ---------------------------------------------------------------------------
# MSSA: Multi-Scale Self-Attention
# ---------------------------------------------------------------------------

class MSSA(nn.Module):
    """Multi-Scale Self-Attention for skip connection enhancement.

    Combines global self-attention with a local multi-scale convolutional branch
    to enrich encoder features before passing them to the decoder.
    """

    def __init__(self, dim: int, num_heads: int = 4, reduction: int = 16):
        super().__init__()
        self.norm_attn = nn.LayerNorm(dim)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)

        # Local multi-scale branch
        self.local_branch = nn.Sequential(
            nn.Conv2d(dim, dim // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim // 2),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim // 2, kernel_size=3, padding=1, groups=dim // 2, bias=False),
            nn.BatchNorm2d(dim // 2),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )

        # Fusion gate
        self.fuse = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
        )

        # Channel attention
        self.se = SEBlock(dim, reduction=reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, H, W, C)
        Returns:
            (B, H, W, C)
        """
        B, H, W, C = x.shape

        # --- Global self-attention branch ---
        x_norm = self.norm_attn(x)
        qkv = self.qkv(x_norm).reshape(B, H * W, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)
        attn_out = (attn @ v).transpose(1, 2).reshape(B, H, W, C)
        attn_out = self.proj(attn_out)

        # --- Local multi-scale branch ---
        local = self.local_branch(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

        # --- Fuse ---
        fused = self.fuse(torch.cat([attn_out, local], dim=-1))
        x = x + fused

        # --- SE channel attention ---
        x = self.se(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return x


# ---------------------------------------------------------------------------
# Decoder Block
# ---------------------------------------------------------------------------

class DecoderBlock(nn.Module):
    """Bilinear Upsampling + Concat + Double Conv + BN + GELU + SE Attention."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.se = SEBlock(out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C_in, H, W)  - from deeper stage
            skip: (B, C_skip, H_target, W_target)  - skip connection from encoder
        Returns:
            (B, C_out, H_target, W_target)
        """
        x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        x = self.se(x)
        return x


# ---------------------------------------------------------------------------
# TEB-Net: main model
# ---------------------------------------------------------------------------

class TEBNet(nn.Module):
    """TEB-Net for medical image segmentation.

    Encoder: PatchEmbed -> Hybrid Mamba-Transformer stages -> bottleneck
    Skip:    MSSA applied to each encoder stage output
    Decoder: Conv-based with skip connections and SE attention
    """

    def __init__(
        self,
        ss2d_cls: Type,
        in_chans: int = 3,
        num_classes: int = 1,
        embed_dim: int = 96,
        depths: tuple[int, ...] = (2, 2, 2, 2),
        num_heads_per_stage: tuple[int, ...] = (3, 6, 12, 12),
        window_size: int = 7,
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.2,
        d_state: int = 16,
        patch_size: int = 4,
        norm_layer: Callable = partial(nn.LayerNorm, eps=1e-6),
        block_cls: Type = None,
        dims: list[int] | None = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.depths = depths
        self.num_stages = len(depths)

        # Allow caller to override channel dims (e.g. for wide/deep ablations).
        # The two-branch defaults use (96, 192, 384, 384) channels.
        if dims is None:
            dims = [96, 192, 384, 384]

        # Default encoder block class; ablation variants pass a custom class.
        if block_cls is None:
            block_cls = HybridMambaTransformerBlock

        # --- Patch embedding ---
        self.patch_embed = PatchEmbed2D(
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer,
        )

        # --- Stochastic depth schedule ---
        total_blocks = sum(depths)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, total_blocks)]
        block_idx = 0

        # --- Encoder stages ---
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        self.mssa_modules = nn.ModuleList()

        for i, (depth, dim) in enumerate(zip(depths, dims)):
            # Encoder blocks (class is configurable for ablation variants)
            blocks = nn.ModuleList()
            for _ in range(depth):
                blocks.append(block_cls(
                    dim=dim,
                    ss2d_cls=ss2d_cls,
                    num_heads=num_heads_per_stage[i],
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                    drop_path=dpr[block_idx],
                    d_state=d_state,
                    norm_layer=norm_layer,
                ))
                block_idx += 1
            self.stages.append(blocks)

            # MSSA for skip connections (applied to every stage output)
            self.mssa_modules.append(MSSA(dim=dim, num_heads=max(num_heads_per_stage[i] // 2, 1)))

            # Downsample between stages
            if i < self.num_stages - 1:
                if dims[i + 1] == dim:
                    # Same resolution, different channel expectation: use projection
                    self.downsamples.append(ChannelExpand(dim, dims[i + 1], norm_layer=norm_layer))
                else:
                    self.downsamples.append(PatchMerging2D(dim, norm_layer=norm_layer))
            else:
                self.downsamples.append(nn.Identity())

        # --- Encoder output norm ---
        self.norm = norm_layer(dims[-1])

        # --- Decoder ---
        # 3 decoder blocks corresponding to the 3 non-bottleneck stages.
        # Decoder path: dims[3] -> dims[2] -> dims[1] -> dims[0]
        self.decoder3 = DecoderBlock(dims[3], dims[2], dims[2])
        self.decoder2 = DecoderBlock(dims[2], dims[1], dims[1])
        self.decoder1 = DecoderBlock(dims[1], dims[0], dims[0])

        # --- Output head ---
        self.head = nn.Conv2d(dims[0], num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        # Skip SS2D submodules which have their own init
        ss2d_children: set[int] = set()
        for mod in self.modules():
            if type(mod).__name__ == "SS2D":
                for child in mod.modules():
                    ss2d_children.add(id(child))

        for m in self.modules():
            if id(m) in ss2d_children:
                continue
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) where C=3 (or 1 repeated to 3 externally)
        Returns:
            logits: (B, num_classes, H_orig, W_orig)
        """
        input_size = x.shape[2:]

        # Patch embedding: (B, C, H, W) -> (B, H/4, W/4, embed_dim)
        x = self.patch_embed(x)

        # Encoder with skip connections (via MSSA)
        skips = []
        for i, (stage_blocks, downsample, mssa) in enumerate(zip(self.stages, self.downsamples, self.mssa_modules)):
            for block in stage_blocks:
                x = block(x)

            # Apply MSSA and save skip
            skip = mssa(x)
            skips.append(skip)

            # Downsample for next stage (except last)
            if i < self.num_stages - 1:
                x = downsample(x)

        x = self.norm(x)

        # Convert to (B, C, H, W) for decoder
        x = x.permute(0, 3, 1, 2).contiguous()

        # Convert skips to (B, C, H, W)
        skips = [s.permute(0, 3, 1, 2).contiguous() for s in skips]

        # Decoder (skip[-1] is bottleneck, skip[-2] is stage 3, etc.)
        # We use skips[2] (stage 3), skips[1] (stage 2), skips[0] (stage 1)
        x = self.decoder3(x, skips[2])  # bottleneck + stage 3 -> 384
        x = self.decoder2(x, skips[1])  # 384 + stage 2 -> 192
        x = self.decoder1(x, skips[0])  # 192 + stage 1 -> 96

        # Final upsample to input resolution
        x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=False)
        x = self.head(x)

        return x
