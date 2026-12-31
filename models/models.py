"""Standalone Tardigrade-MNIST model definitions and exact binary loaders."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nf4_qat import NF4Conv2d, NF4Linear


def _ste_int4_per_row(w: torch.Tensor) -> torch.Tensor:
    flat = w.view(w.size(0), -1)
    max_abs = flat.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-6)
    scale = (max_abs / 7.0).to(torch.float16).to(w.dtype)
    q = torch.clamp(torch.round(flat / scale.clamp(min=1e-7)), -7.0, 7.0)
    w_q = (q * scale).view_as(w)
    return w + (w_q - w).detach()


class QATConv2d(nn.Conv2d):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wq = _ste_int4_per_row(self.weight)
        bq = self.bias.to(torch.float16).to(x.dtype) if self.bias is not None else None
        return F.conv2d(x, wq, bq, self.stride, self.padding, self.dilation, self.groups)


class QATLinear(nn.Linear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wq = _ste_int4_per_row(self.weight)
        bq = self.bias.to(torch.float16).to(x.dtype) if self.bias is not None else None
        return F.linear(x, wq, bq)


class TardigradeS1(nn.Module):
    """7,368-byte (13,074-param) INT4+FP16 Stage-1 Invariant-FiLM + Spatial HVC Gatekeeper."""

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv0 = QATConv2d(19, 16, kernel_size=3, stride=2, padding=1, bias=False)
        self.gn0 = nn.GroupNorm(4, 16)
        self.conv1 = QATConv2d(16, 20, kernel_size=3, stride=1, padding=0, bias=False)
        self.gn1 = nn.GroupNorm(4, 20)

        c6 = torch.linspace(-1.0, 1.0, 6)
        gy, gx = torch.meshgrid(c6, c6, indexing="ij")
        self.register_buffer("coord6", torch.stack([gx, gy], dim=0).unsqueeze(0), persistent=False)

        self.conv2 = QATConv2d(22, 24, kernel_size=3, stride=1, padding=0, bias=False)
        self.gn2 = nn.GroupNorm(4, 24)
        self.film = QATLinear(12, 48, bias=True)
        self.cap = QATConv2d(24, 48, kernel_size=4, groups=24, bias=True)
        self.ln = nn.LayerNorm(48)
        self.drop = nn.Dropout(dropout)
        self.fc = QATLinear(104, 10, bias=True)

    def forward_from_fields20(self, fields20: torch.Tensor, inv16: torch.Tensor) -> torch.Tensor:
        """Expects fields20/inv16 extracted with include_homology=0 (so inv16[:, 10] is bot_shear)."""
        B = fields20.size(0)
        f19 = torch.cat([fields20[:, :16], fields20[:, 17:20]], dim=1)
        inv12 = torch.cat([inv16[:, :10], inv16[:, 10:11], inv16[:, 15:16]], dim=1)

        h0 = F.silu(self.gn0(self.conv0(f19)))
        h1 = F.silu(self.gn1(self.conv1(h0)))
        p1 = 0.5 * F.max_pool2d(h1, 2) + 0.5 * F.avg_pool2d(h1, 2)
        in2 = torch.cat([p1, self.coord6.expand(B, -1, -1, -1)], dim=1)
        h2 = F.silu(self.gn2(self.conv2(in2)))

        gb = self.film(inv12)
        sc = (1.0 + 0.5 * torch.tanh(gb[:, :24])).unsqueeze(-1).unsqueeze(-1)
        bi = (0.5 * gb[:, 24:]).unsqueeze(-1).unsqueeze(-1)
        h2 = h2 * sc + bi

        cap = F.silu(self.ln(self.cap(h2).flatten(1)))
        feat = self.drop(torch.cat([cap, p1.amax((2, 3)), h2.amax((2, 3)), inv12], dim=1))
        return self.fc(feat)


def load_s1_int4_binary(model: TardigradeS1, bin_path: Path) -> int:
    blob = bin_path.read_bytes()
    assert len(blob) == 7368 and blob[:8] == b"AZAW8K01", f"Unexpected S1 binary: {len(blob)}"
    pos = 16

    def read_fp16(shape) -> torch.Tensor:
        nonlocal pos
        n = int(np.prod(shape))
        arr = np.frombuffer(blob, dtype=np.float16, count=n, offset=pos).astype(np.float32).copy()
        pos += n * 2
        return torch.from_numpy(arr.reshape(shape))

    def read_int4(shape) -> torch.Tensor:
        nonlocal pos
        rows = shape[0]
        cols = int(np.prod(shape[1:]))
        scales = np.frombuffer(blob, dtype=np.float16, count=rows, offset=pos).astype(np.float32).copy()
        pos += rows * 2
        n_bytes = (rows * cols + 1) // 2
        packed = np.frombuffer(blob, dtype=np.uint8, count=n_bytes, offset=pos)
        pos += n_bytes
        q = np.empty(n_bytes * 2, dtype=np.float32)
        q[0::2] = (packed & 0x0F).astype(np.int8) - 8
        q[1::2] = ((packed >> 4) & 0x0F).astype(np.int8) - 8
        return torch.from_numpy((q[: rows * cols].reshape(rows, cols) * scales[:, None]).reshape(shape).copy())

    with torch.no_grad():
        model.conv0.weight.copy_(read_int4(model.conv0.weight.shape))
        model.gn0.weight.copy_(read_fp16(model.gn0.weight.shape))
        model.gn0.bias.copy_(read_fp16(model.gn0.bias.shape))
        model.conv1.weight.copy_(read_int4(model.conv1.weight.shape))
        model.gn1.weight.copy_(read_fp16(model.gn1.weight.shape))
        model.gn1.bias.copy_(read_fp16(model.gn1.bias.shape))
        model.conv2.weight.copy_(read_int4(model.conv2.weight.shape))
        model.gn2.weight.copy_(read_fp16(model.gn2.weight.shape))
        model.gn2.bias.copy_(read_fp16(model.gn2.bias.shape))
        model.film.weight.copy_(read_int4(model.film.weight.shape))
        model.film.bias.copy_(read_fp16(model.film.bias.shape))
        model.cap.weight.copy_(read_int4(model.cap.weight.shape))
        model.cap.bias.copy_(read_fp16(model.cap.bias.shape))
        model.ln.weight.copy_(read_fp16(model.ln.weight.shape))
        model.ln.bias.copy_(read_fp16(model.ln.bias.shape))
        model.fc.weight.copy_(read_int4(model.fc.weight.shape))
        model.fc.bias.copy_(read_fp16(model.fc.bias.shape))
    assert pos == len(blob)
    return len(blob)


class TardigradeS2(nn.Module):
    """15,966-byte (27,082-param) Zero-Pool NF4_G32 Stage-2 Arbiter (full 28x28 stem)."""

    def __init__(self, stem_kernel: int = 3, dropout: float = 0.0) -> None:
        super().__init__()
        pad0 = stem_kernel // 2
        if stem_kernel == 3:
            c0, c1, c2, c3 = 16, 24, 28, 32
        elif stem_kernel == 5:
            c0, c1, c2, c3 = 16, 20, 24, 28
        else:
            c0, c1, c2, c3 = 12, 16, 20, 24

        self.c0 = NF4Conv2d(20, c0, kernel_size=stem_kernel, stride=1, padding=pad0, bias=False)
        self.gn0 = nn.GroupNorm(4, c0)
        self.c1 = NF4Conv2d(c0, c1, kernel_size=3, stride=1, padding=0, bias=False)
        self.gn1 = nn.GroupNorm(4, c1)
        self.c2 = NF4Conv2d(c1, c2, kernel_size=3, stride=1, padding=0, bias=False)
        self.gn2 = nn.GroupNorm(4, c2)

        c12 = torch.linspace(-1.0, 1.0, 12)
        gy, gx = torch.meshgrid(c12, c12, indexing="ij")
        self.register_buffer("coord12", torch.stack([gx, gy], dim=0).unsqueeze(0), persistent=False)

        self.c3 = NF4Conv2d(c2 + 2, c3, kernel_size=3, stride=1, padding=0, bias=False)
        self.gn3 = nn.GroupNorm(4, c3)
        self.film0 = NF4Linear(16, c3, bias=True)
        self.film1 = NF4Linear(c3, 2 * c3, bias=True)
        self.cap = NF4Conv2d(c3, 2 * c3, kernel_size=5, groups=c3, bias=True)
        self.ln = nn.LayerNorm(2 * c3)
        self.drop = nn.Dropout(dropout)
        self.fc = NF4Linear(2 * c3 + c2 + c3 + 16, 10, bias=True)
        self.c3_ch = c3

    def forward_from_fields20(self, fields20: torch.Tensor, inv16: torch.Tensor) -> torch.Tensor:
        """Expects fields20/inv16 extracted with include_homology=0 (so inv16[:, 10] is bot_shear)."""
        B = fields20.size(0)
        h0 = F.silu(self.gn0(self.c0(fields20)))
        h1 = F.silu(self.gn1(self.c1(h0)))
        h2 = F.silu(self.gn2(self.c2(h1)))
        p2 = 0.5 * F.max_pool2d(h2, 2) + 0.5 * F.avg_pool2d(h2, 2)
        in3 = torch.cat([p2, self.coord12.expand(B, -1, -1, -1)], dim=1)
        h3 = F.silu(self.gn3(self.c3(in3)))

        gb = self.film1(F.silu(self.film0(inv16)))
        sc = (1.0 + 0.5 * torch.tanh(gb[:, : self.c3_ch])).unsqueeze(-1).unsqueeze(-1)
        bi = (0.5 * gb[:, self.c3_ch :]).unsqueeze(-1).unsqueeze(-1)
        h3 = h3 * sc + bi

        p3 = 0.5 * F.max_pool2d(h3, 2) + 0.5 * F.avg_pool2d(h3, 2)
        cap = F.silu(self.ln(self.cap(p3).flatten(1)))
        feat = self.drop(torch.cat([cap, h2.amax((2, 3)), h3.amax((2, 3)), inv16], dim=1))
        return self.fc(feat)


class TardigradePureMicro(nn.Module):
    """6,646-byte (11,022-param) zero-organ raw-pixel NF4_G32 micro-CNN (0 B C99 frontend)."""

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.c0 = NF4Conv2d(1, 12, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn0 = nn.GroupNorm(4, 12)
        self.c1 = NF4Conv2d(12, 16, kernel_size=3, stride=1, padding=0, bias=False)
        self.gn1 = nn.GroupNorm(4, 16)
        self.c2 = NF4Conv2d(16, 20, kernel_size=3, stride=1, padding=0, bias=False)
        self.gn2 = nn.GroupNorm(4, 20)
        self.c3 = NF4Conv2d(20, 24, kernel_size=3, stride=1, padding=0, bias=False)
        self.gn3 = nn.GroupNorm(4, 24)
        self.cap = NF4Conv2d(24, 48, kernel_size=4, groups=24, bias=True)
        self.ln = nn.LayerNorm(48)
        self.drop = nn.Dropout(dropout)
        self.fc = NF4Linear(48 + 20 + 24, 10, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = F.silu(self.gn0(self.c0(x)))
        h1 = F.silu(self.gn1(self.c1(h0)))
        p1 = F.max_pool2d(h1, 2)
        h2 = F.silu(self.gn2(self.c2(p1)))
        h3 = F.silu(self.gn3(self.c3(h2)))
        p3 = 0.5 * F.max_pool2d(h3, 2) + 0.5 * F.avg_pool2d(h3, 2)
        cap = F.silu(self.ln(self.cap(p3).flatten(1)))
        return self.fc(self.drop(torch.cat([cap, h2.amax((2, 3)), h3.amax((2, 3))], dim=1)))
