"""Cascaded Spectral-Spatial Attention architectures for RGB (P4 RTK) -> 4-band Mavic 3M."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectral_physics import VisibleVIStem


def local_mean(x: torch.Tensor, cell: int) -> torch.Tensor:
    """Smooth local average (window ~3 cells) at full resolution — translation-friendly replacement of
    the global ``x.mean((2, 3))`` so predictions do not depend on the inference tile size."""
    h, w = x.shape[-2:]
    cell = max(1, min(cell, h, w))
    ph, pw = (-h) % cell, (-w) % cell
    xp = F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x
    m = F.avg_pool2d(xp, cell, cell)
    m = F.avg_pool2d(m, 3, 1, 1, count_include_pad=False)
    m = F.interpolate(m, size=xp.shape[-2:], mode="bilinear", align_corners=False)
    return m[..., :h, :w]


class SpectralChannelAttention(nn.Module):
    """Lightweight Squeeze-Excitation channel attention for spectral feature recalibration.

    ``cell > 0`` -> local (windowed) squeeze instead of the global average (model v2, Drawing #21).
    """

    def __init__(self, channels: int, reduction: int = 4, cell: int = 0) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc1 = nn.Conv2d(channels, mid, 1, bias=True)
        self.fc2 = nn.Conv2d(mid, channels, 1, bias=True)
        self.cell = cell

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = local_mean(x, self.cell) if self.cell else x.mean(dim=(2, 3), keepdim=True)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w))))
        return x * w


class SpectralResBlock(nn.Module):
    """Depthwise-separable residual block with spectral channel attention."""

    def __init__(self, in_ch: int, out_ch: int, cell: int = 0) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        self.dw1 = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False)
        self.pw1 = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.dw2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, groups=out_ch, bias=False)
        self.pw2 = nn.Conv2d(out_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.attn = SpectralChannelAttention(out_ch, cell=cell)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.proj(x)
        h = F.silu(self.bn1(self.pw1(self.dw1(x))))
        h = self.bn2(self.pw2(self.dw2(h)))
        h = self.attn(h)
        return F.silu(h + res)


class SpectralSelfAttention(nn.Module):
    """Spectral-wise multi-head self-attention (MST++ style) over channel tokens.

    ``window > 0`` -> channel Gram matrices computed per spatial window (model v2) instead of the whole tile.
    """

    def __init__(self, dim: int, num_heads: int = 4, window: int = 0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.dw = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=True)
        self.temp = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.window = window

    def _attend(self, qkv: torch.Tensor) -> torch.Tensor:
        b, c3, h, w = qkv.shape
        q, k, v = qkv.chunk(3, dim=1)
        q = F.normalize(q.reshape(b, self.num_heads, self.head_dim, h * w), dim=-1)
        k = F.normalize(k.reshape(b, self.num_heads, self.head_dim, h * w), dim=-1)
        v = v.reshape(b, self.num_heads, self.head_dim, h * w)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.temp
        attn = attn.softmax(dim=-1)
        return torch.matmul(attn, v).reshape(b, c3 // 3, h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.dw(self.qkv(x))
        ws = self.window
        if not ws or (h <= ws and w <= ws):
            return x + self.proj(self._attend(qkv))
        ph, pw = (-h) % ws, (-w) % ws
        qp = F.pad(qkv, (0, pw, 0, ph), mode="replicate") if (ph or pw) else qkv
        H, W = qp.shape[-2:]
        nh, nw = H // ws, W // ws
        win = qp.reshape(b, 3 * c, nh, ws, nw, ws).permute(0, 2, 4, 1, 3, 5).reshape(b * nh * nw, 3 * c, ws, ws)
        out = self._attend(win).reshape(b, nh, nw, c, ws, ws).permute(0, 3, 1, 4, 2, 5).reshape(b, c, H, W)
        return x + self.proj(out[..., :h, :w])


class PhenoPhysSpectralNet(nn.Module):
    """Physics-Guided Cascaded RGB -> 4-band DJI Mavic 3 Multispectral Network.

    Input:  RGB (B, 3, H, W) in [0, 1] ordered [R, G, B]
    Output: MS4 (B, 4, H, W) in [0, 1] ordered [G_560, R_650, RE_730, NIR_860]

    Design highlights:
      - VisibleVIStem expands RGB into 8 physically meaningful features (ExG, VARI, GLI, NGRDI, ExR)
      - 4-scale Spectral-Spatial U-Net with MST++-style spectral self-attention at bottleneck
      - Triple Cascaded Heads:
          1) Narrowband G (560nm) & R (650nm) refined from visible G/R
          2) Red Edge (730nm) conditioned on decoder + predicted (G, R)
          3) NIR (860nm) conditioned on decoder + predicted (G, R, RE)
      - 100% ONNX opset-17 & WebGPU friendly (no dynamic ops outside static resize)
    """

    def __init__(self, base_ch: int = 32, use_spectral_transformer: bool = True, local_context: bool = False) -> None:
        super().__init__()
        # local_context=True (model v2, Drawing #21): every global squeeze / Gram matrix becomes local
        # (~3x32 px full-res neighbourhood) so the output no longer depends on the inference tile size.
        # Parameter set is identical -> v1 checkpoints load strictly.
        k1, k2, k3, k4 = (32, 16, 8, 4) if local_context else (0, 0, 0, 0)
        win = 8 if local_context else 0
        self.vi_stem = VisibleVIStem()

        c1 = base_ch
        c2 = base_ch * 2
        c3 = base_ch * 4
        c4 = base_ch * 4

        self.stem = nn.Sequential(
            nn.Conv2d(8, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
        )

        # Encoder
        self.enc1 = SpectralResBlock(c1, c1, cell=k1)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False)
        self.enc2 = SpectralResBlock(c2, c2, cell=k2)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1, bias=False)
        self.enc3 = SpectralResBlock(c3, c3, cell=k3)
        self.down3 = nn.Conv2d(c3, c4, 3, stride=2, padding=1, bias=False)

        # Bottleneck with MST++ spectral self-attention
        self.bot1 = SpectralResBlock(c4, c4, cell=k4)
        self.spec_attn = SpectralSelfAttention(c4, num_heads=4, window=win) if use_spectral_transformer else nn.Identity()
        self.bot2 = SpectralResBlock(c4, c4, cell=k4)

        # Decoder
        self.dec3 = SpectralResBlock(c4 + c3, c3, cell=k3)
        self.dec2 = SpectralResBlock(c3 + c2, c2, cell=k2)
        self.dec1 = SpectralResBlock(c2 + c1, c1, cell=k1)

        # Physics-guided linear spectral prior directly from 8 visible/VI channels -> 4 M3M logits
        self.linear_prior = nn.Conv2d(8, 4, 1, bias=True)
        with torch.no_grad():
            self.linear_prior.weight.mul_(0.15)
            # Physical rice reflectance logit priors: G~0.215, R~0.159, RE~0.250, NIR~0.233
            self.linear_prior.bias.copy_(torch.tensor([-1.29, -1.67, -1.10, -1.19]))

        # Cascaded Head 1: Narrowband Green (560nm) & Red (650nm) residual logit refinement
        self.head_gr = nn.Sequential(
            nn.Conv2d(c1 + 2, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 2, 1),
        )

        # Cascaded Head 2: Red Edge (730nm) conditioned on features + predicted (G, R)
        self.head_re = nn.Sequential(
            nn.Conv2d(c1 + 2, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            SpectralChannelAttention(c1, cell=k1),
            nn.Conv2d(c1, 1, 1),
        )

        # Cascaded Head 3: NIR (860nm) conditioned on features + predicted (G, R, RE)
        self.head_nir = nn.Sequential(
            nn.Conv2d(c1 + 3, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            SpectralChannelAttention(c1, cell=k1),
            nn.Conv2d(c1, 1, 1),
        )

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        x_vi = self.vi_stem(rgb)
        prior_logits = self.linear_prior(x_vi)

        e1 = self.enc1(self.stem(x_vi))
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))

        b = self.bot2(self.spec_attn(self.bot1(self.down3(e3))))

        d3 = self.dec3(torch.cat([F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))

        # Residual anchor for visible narrowband G (rgb[:,1]) and R (rgb[:,0])
        vis_gr = torch.cat([rgb[:, 1:2], rgb[:, 0:1]], dim=1)
        gr = torch.sigmoid(prior_logits[:, 0:2] + self.head_gr(torch.cat([d1, vis_gr], dim=1)))
        re = torch.sigmoid(prior_logits[:, 2:3] + self.head_re(torch.cat([d1, gr], dim=1)))
        nir = torch.sigmoid(prior_logits[:, 3:4] + self.head_nir(torch.cat([d1, gr, re], dim=1)))

        return torch.cat([gr, re, nir], dim=1)


def build_model(arch: str = "phenophys_lite", base_ch: int = 32) -> nn.Module:
    if arch == "phenophys_lite":
        return PhenoPhysSpectralNet(base_ch=base_ch, use_spectral_transformer=True)
    if arch == "phenophys_gpu":
        return PhenoPhysSpectralNet(base_ch=64, use_spectral_transformer=True)
    if arch == "phenophys_local":
        return PhenoPhysSpectralNet(base_ch=base_ch, use_spectral_transformer=True, local_context=True)
    if arch == "unet_cnn":
        return PhenoPhysSpectralNet(base_ch=base_ch, use_spectral_transformer=False)
    raise ValueError(f"Unknown arch: {arch}")
