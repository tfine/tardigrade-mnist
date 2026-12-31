#!/usr/bin/env python3
"""Standalone verifier for tardigrade-mnist (zero external repo dependencies)."""
from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import platform
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "models"))

from models import TardigradePureMicro, TardigradeS1, TardigradeS2, load_s1_int4_binary
from nf4_qat import load_nf4_binary

MNIST_URLS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]
EXPECTED_SHA256 = {
    "t10k-images-idx3-ubyte": "0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7",
    "t10k-labels-idx1-ubyte": "ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mnist_test(data_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, want_hash in EXPECTED_SHA256.items():
        dst = data_dir / name
        if not dst.exists():
            gz_name = name + ".gz"
            for base in MNIST_URLS:
                try:
                    with urllib.request.urlopen(base + gz_name, timeout=30) as resp:
                        dst.write_bytes(gzip.decompress(resp.read()))
                    break
                except Exception:
                    continue
        assert dst.exists(), f"Missing {dst}"
        got = sha256_file(dst)
        assert got == want_hash, f"SHA-256 mismatch for {name}: {got} != {want_hash}"

    imgs = np.frombuffer((data_dir / "t10k-images-idx3-ubyte").read_bytes(), dtype=np.uint8, offset=16)
    imgs = imgs.reshape(10000, 1, 28, 28).astype(np.float32) / 255.0
    lbls = np.frombuffer((data_dir / "t10k-labels-idx1-ubyte").read_bytes(), dtype=np.uint8, offset=8).copy()
    return torch.from_numpy(imgs), torch.from_numpy(lbls.astype(np.int64))


def compile_organ() -> ctypes.CDLL:
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    lib_path = HERE / f"libtardigrade_organ{ext}"
    src_path = HERE / "src" / "tardigrade_organ.c"
    if not lib_path.exists() or src_path.stat().st_mtime > lib_path.stat().st_mtime:
        cc = "clang" if platform.system() == "Darwin" else "cc"
        flag = "-dynamiclib" if platform.system() == "Darwin" else "-shared"
        cmd = [cc, "-std=c99", "-O3", "-fPIC", flag]
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            cmd.append("-mcpu=native")
        cmd += [str(src_path), "-lm", "-pthread", "-o", str(lib_path)]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(lib_path))
    lib.az_extract_batch_organ.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.az_extract_batch_organ.restype = None
    p_f = ctypes.c_void_p
    lib.az_infer_aw8k_single.argtypes = [p_f, ctypes.c_float, ctypes.c_int] + [p_f] * 17 + [p_f]
    lib.az_infer_aw8k_single.restype = ctypes.c_int
    lib.az_infer_aw8k_batch.argtypes = [p_f, ctypes.c_int, ctypes.c_float, ctypes.c_int] + [p_f] * 17 + [p_f, p_f]
    lib.az_infer_aw8k_batch.restype = None
    return lib


def extract_c99(lib: ctypes.CDLL, x: torch.Tensor, include_homology: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    n = x.size(0)
    x_np = np.ascontiguousarray(x.numpy().reshape(n, 784), dtype=np.float32)
    f20 = np.zeros((n, 20, 28, 28), dtype=np.float32)
    inv16 = np.zeros((n, 16), dtype=np.float32)
    rc = np.zeros(n, dtype=np.int32)
    lib.az_extract_batch_organ(
        x_np.ctypes.data, n, 4, ctypes.c_float(0.80), 2, include_homology,
        0, None, f20.ctypes.data, inv16.ctypes.data, rc.ctypes.data,
    )
    assert int((rc != 0).sum()) == 0, f"C99 frontend returned non-zero ABSTAIN status on {(rc != 0).sum()} inputs"
    return torch.from_numpy(f20), torch.from_numpy(inv16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=HERE / "data")
    ap.add_argument("--bench-c99", action="store_true", help="Also benchmark pure-C99 single-core B=1 latency for S1")
    args = ap.parse_args()

    test_x, test_y = load_mnist_test(args.data_dir)
    lib = compile_organ()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[tardigrade-mnist] official MNIST SHA-256 OK | device={dev}")

    # 1. Pure zero-organ micro-CNN (6,646 B, 0 B C99 organ)
    pure = TardigradePureMicro().to(dev).eval()
    b_pure = load_nf4_binary(pure, HERE / "weights" / "tardigrade_pure_micro_nf4.bin")
    with torch.no_grad():
        lp = torch.cat([pure(test_x[i : i + 512].to(dev)).cpu() for i in range(0, 10000, 512)], dim=0)
    err_p = int((lp.argmax(1) != test_y).sum().item())
    print(f"  Tardigrade-Pure (0 B C99 organ): {b_pure} B | {100*(1-err_p/10000):.2f}% ({err_p} err)")

    # 2. Stage-1 INT4 (7,368 B + fixed C99 organ)
    s1 = TardigradeS1().to(dev).eval()
    b_s1 = load_s1_int4_binary(s1, HERE / "weights" / "tardigrade_s1_int4.bin")
    s1_logits = []
    with torch.no_grad():
        for i in range(0, 10000, 512):
            f20, inv16 = extract_c99(lib, test_x[i : i + 512], include_homology=0)
            s1_logits.append(s1.forward_from_fields20(f20.to(dev), inv16.to(dev)).cpu())
    ls1 = torch.cat(s1_logits, dim=0)
    err_s1 = int((ls1.argmax(1) != test_y).sum().item())
    print(f"  Tardigrade-MNIST S1 (+ C99):     {b_s1} B | {100*(1-err_s1/10000):.2f}% ({err_s1} err)")

    # 3. Cascade S1 + S2-k3 (margin < 0.85, 2.40% routed)
    s2 = TardigradeS2(stem_kernel=3).to(dev).eval()
    b_s2 = load_nf4_binary(s2, HERE / "weights" / "tardigrade_s2_zp_k3_nf4.bin")
    p1 = F.softmax(ls1, dim=1)
    top2 = p1.topk(2, dim=1).values
    route_idx = torch.nonzero((top2[:, 0] - top2[:, 1]) < 0.85, as_tuple=False).squeeze(1)
    with torch.no_grad():
        f20_r, inv16_r = extract_c99(lib, test_x[route_idx], include_homology=1)
        p2_r = F.softmax(s2.forward_from_fields20(f20_r.to(dev), inv16_r.to(dev)).cpu(), dim=1)
    pred_c = ls1.argmax(1).clone()
    pred_c[route_idx] = (0.35 * p1[route_idx] + 0.65 * p2_r).argmax(1)
    err_c = int((pred_c != test_y).sum().item())
    print(f"  Tardigrade Cascade (S1+S2-k3):   {b_s1+b_s2} B | {100*(1-err_c/10000):.2f}% ({err_c} err, {route_idx.numel()/100:.2f}% routed)")

    if args.bench_c99:
        arrs = [
            np.ascontiguousarray(t.detach().cpu().numpy().astype(np.float32).reshape(-1))
            for t in [
                s1.conv0.weight, s1.gn0.weight, s1.gn0.bias,
                s1.conv1.weight, s1.gn1.weight, s1.gn1.bias,
                s1.conv2.weight, s1.gn2.weight, s1.gn2.bias,
                s1.film.weight, s1.film.bias,
                s1.cap.weight, s1.cap.bias,
                s1.ln.weight, s1.ln.bias,
                s1.fc.weight, s1.fc.bias,
            ]
        ]
        ptrs = [a.ctypes.data for a in arrs]
        x_np = np.ascontiguousarray(test_x.numpy().reshape(10000, 784), dtype=np.float32)
        out1 = np.zeros(10, dtype=np.float32)
        for i in range(50):
            lib.az_infer_aw8k_single(x_np[i].ctypes.data, ctypes.c_float(0.80), 2, *ptrs, out1.ctypes.data)
        times_us = []
        for i in range(500):
            t0 = time.perf_counter_ns()
            lib.az_infer_aw8k_single(x_np[i].ctypes.data, ctypes.c_float(0.80), 2, *ptrs, out1.ctypes.data)
            times_us.append((time.perf_counter_ns() - t0) / 1000.0)
        out_all = np.zeros((10000, 10), dtype=np.float32)
        st_all = np.zeros(10000, dtype=np.int32)
        t0 = time.perf_counter()
        lib.az_infer_aw8k_batch(x_np.ctypes.data, 10000, ctypes.c_float(0.80), 2, *ptrs, out_all.ctypes.data, st_all.ctypes.data)
        dt = time.perf_counter() - t0
        err_c99 = int((out_all.argmax(1) != test_y.numpy()).sum())
        assert int((st_all != 0).sum()) == 0
        print(f"  [C99+NEON S1 1-core B=1] median={np.median(times_us):.1f} us | 10k sustained={dt*100:.1f} us/glyph ({10000/dt:.0f} glyphs/s) | {100*(1-err_c99/10000):.2f}% ({err_c99} err)")


if __name__ == "__main__":
    main()
