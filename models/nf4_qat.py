"""Clean-room NF4_G32 (NormalFloat 4-bit, group size 32) QAT & exact binary loader/packer."""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NF4_LEVELS_NP = np.array(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=np.float32,
)


def _ste_nf4_g32(w: torch.Tensor, levels: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    flat = w.reshape(-1)
    n = flat.numel()
    pad = (group_size - (n % group_size)) % group_size
    flat_p = F.pad(flat, (0, pad)) if pad else flat
    g = flat_p.view(-1, group_size)
    max_abs = g.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-6)
    scales = max_abs.to(torch.float16).to(w.dtype).clamp(min=1e-7)
    wn = (g / scales).clamp(-1.0, 1.0)
    idx = (wn.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    wq = levels[idx] * scales
    wq_flat = wq.view(-1)[:n].view_as(w)
    return w + (wq_flat - w).detach()


class NF4Conv2d(nn.Conv2d):
    def __init__(self, *args, group_size: int = 32, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.group_size = group_size
        self.register_buffer("_nf4_levels", torch.from_numpy(NF4_LEVELS_NP), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wq = _ste_nf4_g32(self.weight, self._nf4_levels.to(x.dtype), self.group_size)
        bq = self.bias.to(torch.float16).to(x.dtype) if self.bias is not None else None
        return F.conv2d(x, wq, bq, self.stride, self.padding, self.dilation, self.groups)


class NF4Linear(nn.Linear):
    def __init__(self, *args, group_size: int = 32, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.group_size = group_size
        self.register_buffer("_nf4_levels", torch.from_numpy(NF4_LEVELS_NP), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wq = _ste_nf4_g32(self.weight, self._nf4_levels.to(x.dtype), self.group_size)
        bq = self.bias.to(torch.float16).to(x.dtype) if self.bias is not None else None
        return F.linear(x, wq, bq)


def load_nf4_binary(model: nn.Module, bin_path: Path, group_size: int = 32) -> int:
    """Load exact serialized NF4_G32 binary into model parameters."""
    blob = bin_path.read_bytes()
    assert blob[:8] == b"AZNF4G32", f"Unexpected NF4 magic in {bin_path}"
    n_params, total_len = struct.unpack("<II", blob[8:16])
    assert total_len == len(blob), f"Size mismatch: header={total_len}, actual={len(blob)}"
    assert n_params == sum(p.numel() for p in model.parameters()), f"Param count mismatch: {n_params}"
    pos = 16

    with torch.no_grad():
        for _, mod in model.named_modules():
            if isinstance(mod, (NF4Conv2d, NF4Linear)):
                n_w = mod.weight.numel()
                n_groups = (n_w + group_size - 1) // group_size
                pad = n_groups * group_size - n_w
                scales32 = np.frombuffer(blob, dtype=np.float16, count=n_groups, offset=pos).astype(np.float32).copy()
                pos += n_groups * 2
                n_bytes = (n_w + 1) // 2
                packed = np.frombuffer(blob, dtype=np.uint8, count=n_bytes, offset=pos)
                pos += n_bytes
                unpacked = np.empty(n_bytes * 2, dtype=np.uint8)
                unpacked[0::2] = packed & 0x0F
                unpacked[1::2] = (packed >> 4) & 0x0F
                unpacked = unpacked[:n_w]
                unpacked_pad = np.pad(unpacked, (0, pad)) if pad else unpacked
                uq = NF4_LEVELS_NP[unpacked_pad.reshape(n_groups, group_size)] * scales32[:, None]
                mod.weight.copy_(torch.from_numpy(uq.reshape(-1)[:n_w].reshape(mod.weight.shape).copy()))
                if mod.bias is not None:
                    n_b = mod.bias.numel()
                    b = np.frombuffer(blob, dtype=np.float16, count=n_b, offset=pos).astype(np.float32).copy()
                    pos += n_b * 2
                    mod.bias.copy_(torch.from_numpy(b.reshape(mod.bias.shape)))
            elif isinstance(mod, (nn.GroupNorm, nn.LayerNorm)):
                if mod.weight is not None:
                    n_w = mod.weight.numel()
                    w = np.frombuffer(blob, dtype=np.float16, count=n_w, offset=pos).astype(np.float32).copy()
                    pos += n_w * 2
                    mod.weight.copy_(torch.from_numpy(w.reshape(mod.weight.shape)))
                if mod.bias is not None:
                    n_b = mod.bias.numel()
                    b = np.frombuffer(blob, dtype=np.float16, count=n_b, offset=pos).astype(np.float32).copy()
                    pos += n_b * 2
                    mod.bias.copy_(torch.from_numpy(b.reshape(mod.bias.shape)))

    assert pos == len(blob), f"Unread trailing bytes: {len(blob) - pos}"
    return len(blob)
