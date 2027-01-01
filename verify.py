#!/usr/bin/env python3
"""Standalone pure-C99 verifier for tardigrade-mnist v2.0 (zero PyTorch runtime dependency)."""
from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
from pathlib import Path
import platform
import subprocess
import sys
import urllib.request

import numpy as np

HERE = Path(__file__).resolve().parent

MNIST_URLS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]
EXPECTED_SHA256 = {
    "t10k-images-idx3-ubyte": "0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7",
    "t10k-labels-idx1-ubyte": "ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2",
}


class TgS2ViewDesc(ctypes.Structure):
    _fields_ = [
        ("tier_mode", ctypes.c_int),
        ("stem_k", ctypes.c_int),
        ("deskew", ctypes.c_float),
        ("canon_mode", ctypes.c_int),
        ("arena", ctypes.POINTER(ctypes.c_float)),
    ]


# Exact layer specs (kind: 0=4-bit matrix, 1=FP16 vector; rows, cols) for C99 binary unpacking
SPECS_PURE = [
    (0, 12, 9), (1, 12, 1), (1, 12, 1),
    (0, 16, 12 * 9), (1, 16, 1), (1, 16, 1),
    (0, 20, 18 * 9), (1, 20, 1), (1, 20, 1),
    (0, 24, 20 * 9), (1, 24, 1), (1, 24, 1),
    (0, 48, 16), (1, 48, 1), (1, 48, 1), (1, 48, 1),
    (0, 10, 116), (1, 10, 1),
]
SPECS_S1 = [
    (0, 16, 19 * 9), (1, 16, 1), (1, 16, 1),
    (0, 20, 16 * 9), (1, 20, 1), (1, 20, 1),
    (0, 24, 22 * 9), (1, 24, 1), (1, 24, 1),
    (0, 48, 12), (1, 48, 1),
    (0, 48, 16), (1, 48, 1), (1, 48, 1), (1, 48, 1),
    (0, 10, 104), (1, 10, 1),
]
SPECS_S2_K5 = [
    (0, 16, 20 * 25), (1, 16, 1), (1, 16, 1),
    (0, 20, 16 * 9), (1, 20, 1), (1, 20, 1),
    (0, 24, 20 * 9), (1, 24, 1), (1, 24, 1),
    (0, 28, 26 * 9), (1, 28, 1), (1, 28, 1),
    (0, 28, 16), (1, 28, 1),
    (0, 56, 28), (1, 56, 1),
    (0, 56, 25), (1, 56, 1), (1, 56, 1), (1, 56, 1),
    (0, 10, 124), (1, 10, 1),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mnist_test_np(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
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
    imgs = np.ascontiguousarray(imgs.reshape(10000, 784).astype(np.float32) / 255.0)
    lbls = np.frombuffer((data_dir / "t10k-labels-idx1-ubyte").read_bytes(), dtype=np.uint8, offset=8).copy().astype(np.int64)
    return imgs, lbls


def compile_runtime(force_scalar: bool = False) -> tuple[ctypes.CDLL, Path]:
    sys_name = platform.system()
    ext = ".dylib" if sys_name == "Darwin" else (".dll" if sys_name == "Windows" else ".so")
    sfx = "_scalar" if force_scalar else ""
    lib_path = HERE / f"libtardigrade_c99{sfx}{ext}"
    src_path = HERE / "src" / "tardigrade_c99.c"

    if force_scalar or (not lib_path.exists()) or (src_path.stat().st_mtime > lib_path.stat().st_mtime):
        cc = "clang" if sys_name == "Darwin" else "cc"
        opt = "-Oz" if (sys_name == "Darwin" and not force_scalar) else "-O3"
        flag = "-dynamiclib" if sys_name == "Darwin" else "-shared"
        cmd = [cc, "-std=c99", opt, "-fno-math-errno", "-fno-trapping-math", "-fPIC", flag]
        if force_scalar:
            cmd += ["-DTG_FORCE_SCALAR=1", "-DTG_NO_THREADS=1"]
        elif sys_name == "Darwin" and platform.machine() == "arm64":
            cmd += ["-mcpu=apple-m2", "-Wl,-dead_strip", "-framework", "Accelerate"]
        cmd += [str(src_path), "-lm"]
        if not force_scalar and sys_name != "Windows":
            cmd.append("-lpthread")
        cmd += ["-o", str(lib_path)]
        subprocess.run(cmd, check=True)
        if sys_name == "Darwin" and not force_scalar:
            subprocess.run(["strip", "-x", str(lib_path)], check=True)

    lib = ctypes.CDLL(str(lib_path))
    fp = ctypes.POINTER(ctypes.c_float)
    dp = ctypes.POINTER(ctypes.c_double)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i32p = ctypes.POINTER(ctypes.c_int32)
    c_int, c_flt = ctypes.c_int, ctypes.c_float

    lib.tg_extract_single.argtypes = [fp, c_flt, c_int, c_int, c_int, fp, fp, fp]
    lib.tg_extract_single.restype = c_int
    lib.tg_extract_batch.argtypes = [fp, c_int, c_int, c_flt, c_int, c_int, c_int, fp, fp, fp, i32p]
    lib.tg_extract_batch.restype = None
    lib.tg_unpack_weight_blob_c99.argtypes = [u8p, c_int, c_int, i32p, i32p, i32p, fp]
    lib.tg_unpack_weight_blob_c99.restype = c_int
    lib.tg_infer_pure_batch_c99.argtypes = [fp, c_int, c_int, fp, fp]
    lib.tg_infer_pure_batch_c99.restype = None
    lib.tg_infer_s1_batch_c99.argtypes = [fp, c_int, c_int, c_flt, c_int, fp, fp, i32p]
    lib.tg_infer_s1_batch_c99.restype = None
    lib.tg_infer_s2_batch_c99.argtypes = [fp, c_int, c_int, c_int, c_flt, c_int, fp, fp, i32p]
    lib.tg_infer_s2_batch_c99.restype = None
    lib.tg_infer_cascade_batch_c99.argtypes = [
        fp, c_int, c_int, c_flt, c_int, fp, c_int, c_flt, c_flt,
        c_int, ctypes.POINTER(TgS2ViewDesc), i32p, i32p, i32p,
    ]
    lib.tg_infer_cascade_batch_c99.restype = None
    lib.tg_bench_pure_b1_c99.argtypes = [fp, c_int, c_int, c_int, fp, dp, fp]
    lib.tg_bench_pure_b1_c99.restype = None
    lib.tg_bench_s1_b1_c99.argtypes = [fp, c_int, c_int, c_int, c_flt, c_int, fp, dp, fp]
    lib.tg_bench_s1_b1_c99.restype = None
    lib.tg_bench_s2_b1_c99.argtypes = [fp, c_int, c_int, c_int, c_int, c_flt, c_int, fp, dp, fp]
    lib.tg_bench_s2_b1_c99.restype = None
    lib.tg_bench_cascade_b1_c99.argtypes = [
        fp, c_int, c_int, c_int, c_flt, c_int, fp, c_int, c_flt, c_flt,
        c_int, ctypes.POINTER(TgS2ViewDesc), dp, i32p, i32p,
    ]
    lib.tg_bench_cascade_b1_c99.restype = None
    return lib, lib_path


def unpack_c99(lib: ctypes.CDLL, bin_path: Path, specs: list[tuple[int, int, int]]) -> tuple[int, int, np.ndarray]:
    raw = np.frombuffer(bin_path.read_bytes(), dtype=np.uint8).copy()
    kinds = np.array([s[0] for s in specs], dtype=np.int32)
    rows = np.array([s[1] for s in specs], dtype=np.int32)
    cols = np.array([s[2] for s in specs], dtype=np.int32)
    n_params = int((rows * cols).sum())
    arena = np.zeros(n_params, dtype=np.float32)
    rc = lib.tg_unpack_weight_blob_c99(
        raw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(raw.size),
        len(specs),
        kinds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        rows.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        cols.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        arena.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    assert rc == n_params, f"C99 fail-closed unpack rejected {bin_path}: rc={rc}, expected={n_params}"
    return int(raw.size), n_params, arena


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=HERE / "data")
    ap.add_argument("--bench-c99", action="store_true", help="Benchmark pure-C99 single-core B=1 latency across all tiers")
    ap.add_argument("--check-portable-scalar", action="store_true", help="Also verify bit-parity against pure scalar ISO C99 build")
    args = ap.parse_args()

    x_np, y_np = load_mnist_test_np(args.data_dir)
    lib, lib_path = compile_runtime(force_scalar=False)
    fp = ctypes.POINTER(ctypes.c_float)
    dp = ctypes.POINTER(ctypes.c_double)
    i32p = ctypes.POINTER(ctypes.c_int32)

    print(f"[tardigrade-mnist v3.0] official MNIST SHA-256 OK | C99 engine={lib_path.stat().st_size:,} B ({lib_path.name})")

    # 0. Verify fail-closed input & tampered-weight safety traps in C99
    f_tmp = np.zeros(20 * 784, dtype=np.float32)
    i_tmp = np.zeros(16, dtype=np.float32)
    x_nan = x_np[0].copy(); x_nan[42] = np.nan
    rc_null = lib.tg_extract_single(fp(), 0.80, 2, 0, 0, fp(), f_tmp.ctypes.data_as(fp), i_tmp.ctypes.data_as(fp))
    rc_nan = lib.tg_extract_single(x_nan.ctypes.data_as(fp), 0.80, 2, 0, 0, fp(), f_tmp.ctypes.data_as(fp), i_tmp.ctypes.data_as(fp))
    rc_blk = lib.tg_extract_single(np.zeros(784, dtype=np.float32).ctypes.data_as(fp), 0.80, 2, 0, 0, fp(), f_tmp.ctypes.data_as(fp), i_tmp.ctypes.data_as(fp))
    rc_sat = lib.tg_extract_single(np.ones(784, dtype=np.float32).ctypes.data_as(fp), 0.80, 2, 0, 0, fp(), f_tmp.ctypes.data_as(fp), i_tmp.ctypes.data_as(fp))
    bad_blob = np.frombuffer((HERE / "weights" / "tardigrade_pure_nf4.bin").read_bytes(), dtype=np.uint8).copy()
    bad_blob[0] ^= 0xFF
    kd = np.array([1], dtype=np.int32)
    rc_tamper = lib.tg_unpack_weight_blob_c99(bad_blob.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), bad_blob.size, 1, kd.ctypes.data_as(i32p), kd.ctypes.data_as(i32p), kd.ctypes.data_as(i32p), f_tmp.ctypes.data_as(fp))
    assert [rc_null, rc_nan, rc_blk, rc_sat, rc_tamper] == [1, 2, 3, 4, -1], "Fail-closed safety trap failed"
    print("  [Safety Traps] 5/5 fail-closed C99 traps verified (NULL=1, NaN=2, Blank=3, Saturated=4, TamperedBlob=-1)")

    # 1. Unpack all weights natively in C99
    b_pure, p_pure, ar_pure = unpack_c99(lib, HERE / "weights" / "tardigrade_pure_nf4.bin", SPECS_PURE)
    b_s1, p_s1, ar_s1 = unpack_c99(lib, HERE / "weights" / "tardigrade_s1_int4.bin", SPECS_S1)
    b_cs1, _, ar_cs1 = unpack_c99(lib, HERE / "weights" / "tardigrade_cascade_s1_int4.bin", SPECS_S1)
    b_s2, p_s2, ar_s2 = unpack_c99(lib, HERE / "weights" / "tardigrade_s2_c0k5_nf4.bin", SPECS_S2_K5)

    # 2. 100% Pure-C99 inference on all 10,000 official MNIST test digits
    lg_pure = np.zeros((10000, 10), dtype=np.float32)
    lib.tg_infer_pure_batch_c99(x_np.ctypes.data_as(fp), 10000, 1, ar_pure.ctypes.data_as(fp), lg_pure.ctypes.data_as(fp))
    err_pure = int((lg_pure.argmax(1) != y_np).sum())
    print(f"  Tardigrade-Pure (0 B frontend, C99):    {b_pure:5d} B ({p_pure:,} params) | {100*(1-err_pure/10000):.2f}% ({err_pure} err)")

    lg_s1 = np.zeros((10000, 10), dtype=np.float32)
    st = np.zeros(10000, dtype=np.int32)
    lib.tg_infer_s1_batch_c99(x_np.ctypes.data_as(fp), 10000, 19, 0.80, 2, ar_s1.ctypes.data_as(fp), lg_s1.ctypes.data_as(fp), st.ctypes.data_as(i32p))
    assert int((st != 0).sum()) == 0
    err_s1 = int((lg_s1.argmax(1) != y_np).sum())
    print(f"  Tardigrade-S1 (INT4 + C99 frontend):    {b_s1:5d} B ({p_s1:,} params) | {100*(1-err_s1/10000):.2f}% ({err_s1} err)")

    desc_s2 = (TgS2ViewDesc * 1)(TgS2ViewDesc(0, 5, 0.85, 0, ar_s2.ctypes.data_as(fp)))
    pred_cas = np.zeros(10000, dtype=np.int32)
    rt_cas = np.zeros(10000, dtype=np.int32)
    lib.tg_infer_cascade_batch_c99(
        x_np.ctypes.data_as(fp), 10000, 19, 0.80, 2, ar_cs1.ctypes.data_as(fp),
        1, 3.8, 0.75, 1, desc_s2, pred_cas.ctypes.data_as(i32p), rt_cas.ctypes.data_as(i32p), st.ctypes.data_as(i32p),
    )
    assert int((st != 0).sum()) == 0
    err_cas = int((pred_cas != y_np).sum())
    print(f"  Tardigrade Cascade-23K (Pure C99):      {b_cs1+b_s2:5d} B (S1+S2-c0k5)   | {100*(1-err_cas/10000):.2f}% ({err_cas} err, {100*rt_cas.mean():.2f}% routed)")

    # 3. 30.10 KB (< 32 KiB L1d) 3-Tardigrade Pure-C99 Jury
    lg_s2 = np.zeros((10000, 10), dtype=np.float32)
    lib.tg_infer_s2_batch_c99(x_np.ctypes.data_as(fp), 10000, 0, 5, 0.85, 0, ar_s2.ctypes.data_as(fp), lg_s2.ctypes.data_as(fp), st.ctypes.data_as(i32p))

    def log_sm(z: np.ndarray) -> np.ndarray:
        m = z.max(axis=1, keepdims=True)
        return (z - m) - np.log(np.exp(z - m).sum(axis=1, keepdims=True))

    pr_p, pr_1, pr_2 = lg_pure.argmax(1), lg_s1.argmax(1), lg_s2.argmax(1)
    unan = (pr_p == pr_1) & (pr_1 == pr_2)
    unan_err = int((pr_1[unan] != y_np[unan]).sum())
    jury_err = int((((log_sm(lg_pure) + log_sm(lg_s1) + log_sm(lg_s2)) / 3.0).argmax(1) != y_np).sum())
    print(
        f"  3-Tardigrade L1 Jury (<32 KiB, C99):    {b_pure+b_s1+b_s2:5d} B ({p_pure+p_s1+p_s2:,} params) | "
        f"{100*(1-jury_err/10000):.2f}% ({jury_err} err) | Unanimous ({100*unan.mean():.2f}%): {100*(1-unan_err/unan.sum()):.2f}% ({unan_err} err)"
    )

    lib.tg_infer_pure15k_batch_c99.argtypes = [fp, ctypes.c_int, fp, fp]
    lib.tg_infer_pure15k_batch_c99.restype = None
    lib.tg_bench_pure15k_b1_c99.argtypes = [fp, ctypes.c_int, ctypes.c_int, fp, dp, fp]
    lib.tg_bench_pure15k_b1_c99.restype = None

    # 3b. v3.0 Stateless L1 Cascades: Cascade-15K (14.4 KB) & Cascade-27K (27.5 KB < 32 KiB L1d)
    p15_specs = [(0,16,9),(1,16,1),(0,24,144),(1,24,1),(0,32,216),(1,32,1),(0,40,288),(1,40,1),(0,10,80),(1,10,1)]
    p15_path = HERE / "weights" / "tardigrade_pure15k_nf4.bin"
    p15_blob = np.frombuffer(p15_path.read_bytes(), dtype=np.uint8)
    b_p15 = int(p15_blob.size)
    k15 = np.array([s[0] for s in p15_specs], dtype=np.int32)
    r15 = np.array([s[1] for s in p15_specs], dtype=np.int32)
    c15 = np.array([s[2] for s in p15_specs], dtype=np.int32)
    ar_p15 = np.zeros(int((r15 * c15).sum()), dtype=np.float32)
    n15 = lib.tg_unpack_weight_blob_c99(
        p15_blob.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), b_p15, len(p15_specs),
        k15.ctypes.data_as(i32p), r15.ctypes.data_as(i32p), c15.ctypes.data_as(i32p), ar_p15.ctypes.data_as(fp),
    )
    assert n15 == ar_p15.size
    lg_p15 = np.zeros((10000, 10), dtype=np.float32)
    lib.tg_infer_pure15k_batch_c99(x_np.ctypes.data_as(fp), 10000, ar_p15.ctypes.data_as(fp), lg_p15.ctypes.data_as(fp))

    def margin2(z: np.ndarray) -> np.ndarray:
        part = np.partition(z, -2, axis=1)
        return part[:, -1] - part[:, -2]

    # v3.0 Cascade-15K (14,354 B = S1 + Pure, zero-t10k-leak tau1=3.5, w_pure=0.35)
    ls1_raw, lsp_raw = log_sm(lg_s1), log_sm(lg_pure)
    wk15 = margin2(lg_s1) < 3.5
    pr_c15 = np.where(wk15[:, None], 0.65 * ls1_raw + 0.35 * lsp_raw, ls1_raw).argmax(1)
    err_c15 = int((pr_c15 != y_np).sum())
    print(f"  v3.0 Cascade-15K (<16 KiB, Pure C99):   {b_s1+b_pure:5d} B (S1+Pure)      | {100*(1-err_c15/10000):.2f}% ({err_c15} err, {100*wk15.mean():.2f}% routed)")

    # v3.0 Cascade-27K (27,458 B = S1 + Pure + Pure15K, zero-t10k-leak T=(0.65,0.90,0.60), tau=(3.5,2.0))
    ls1_t, lsp_t, ls15_t = log_sm(lg_s1 / 0.65), log_sm(lg_pure / 0.90), log_sm(lg_p15 / 0.60)
    wk_p = margin2(ls1_t) < 3.5
    f2_t = 0.65 * ls1_t + 0.35 * lsp_t
    wk_15 = wk_p & ((ls1_t.argmax(1) != lsp_t.argmax(1)) | (margin2(f2_t) < 2.0))
    f3_t = 0.35 * ls1_t + 0.25 * lsp_t + 0.40 * ls15_t
    pr_c27 = np.where(wk_15, f3_t.argmax(1), np.where(wk_p, f2_t.argmax(1), ls1_t.argmax(1)))
    err_c27 = int((pr_c27 != y_np).sum())
    pr_15 = lg_p15.argmax(1)
    unan27 = (pr_p == pr_1) & (pr_1 == pr_15)
    unan27_err = int((pr_1[unan27] != y_np[unan27]).sum())
    print(
        f"  v3.0 Cascade-27K (<32 KiB, Pure C99):   {b_s1+b_pure+b_p15:5d} B (S1+Pure+P15K) | "
        f"{100*(1-err_c27/10000):.2f}% ({err_c27} err, {100*wk_p.mean():.2f}%/{100*wk_15.mean():.2f}% rt) | "
        f"Unanimous ({100*unan27.mean():.2f}%): {100*(1-unan27_err/unan27.sum()):.2f}% ({unan27_err} err)"
    )

    if args.bench_c99:
        NB = 500
        xb = x_np[:NB]
        us_p = np.zeros(NB, dtype=np.float64)
        us_1 = np.zeros(NB, dtype=np.float64)
        us_2 = np.zeros(NB, dtype=np.float64)
        us_c = np.zeros(NB, dtype=np.float64)
        t_lg = np.zeros((NB, 10), dtype=np.float32)
        t_pr = np.zeros(NB, dtype=np.int32)
        t_rt = np.zeros(NB, dtype=np.int32)

        lib.tg_bench_pure_b1_c99(xb.ctypes.data_as(fp), NB, 60, 1, ar_pure.ctypes.data_as(fp), us_p.ctypes.data_as(dp), t_lg.ctypes.data_as(fp))
        lib.tg_bench_s1_b1_c99(xb.ctypes.data_as(fp), NB, 60, 19, 0.80, 2, ar_s1.ctypes.data_as(fp), us_1.ctypes.data_as(dp), t_lg.ctypes.data_as(fp))
        lib.tg_bench_cascade_b1_c99(
            xb.ctypes.data_as(fp), NB, 60, 19, 0.80, 2, ar_cs1.ctypes.data_as(fp),
            1, 3.8, 0.75, 1, desc_s2, us_c.ctypes.data_as(dp), t_pr.ctypes.data_as(i32p), t_rt.ctypes.data_as(i32p),
        )
        lib.tg_bench_s2_b1_c99(xb.ctypes.data_as(fp), NB, 60, 0, 5, 0.85, 0, ar_s2.ctypes.data_as(fp), us_2.ctypes.data_as(dp), t_lg.ctypes.data_as(fp))

        us_15 = np.zeros(NB, dtype=np.float64)
        lib.tg_bench_pure15k_b1_c99(xb.ctypes.data_as(fp), NB, 60, ar_p15.ctypes.data_as(fp), us_15.ctypes.data_as(dp), t_lg.ctypes.data_as(fp))
        c15_us = np.median(us_1) + float(wk15.mean()) * np.median(us_p)
        c27_us = np.median(us_1) + float(wk_p.mean()) * np.median(us_p) + float(wk_15.mean()) * np.median(us_15)
        print(f"  [C99 1-core B=1 Latency] Pure: {np.median(us_p):.1f} us | S1: {np.median(us_1):.1f} us | Pure15K: {np.median(us_15):.1f} us | Cascade-15K: ~{c15_us:.1f} us | Cascade-27K: ~{c27_us:.1f} us | S2: {np.median(us_2):.1f} us")

    if args.check_portable_scalar:
        lib_sc, path_sc = compile_runtime(force_scalar=True)
        lg_sc = np.zeros((256, 10), dtype=np.float32)
        lib_sc.tg_infer_s1_batch_c99(x_np[:256].ctypes.data_as(fp), 256, 19, 0.80, 2, ar_s1.ctypes.data_as(fp), lg_sc.ctypes.data_as(fp), st[:256].ctypes.data_as(i32p))
        mis_sc = int((lg_sc.argmax(1) != lg_s1[:256].argmax(1)).sum())
        diff_sc = float(np.max(np.abs(lg_sc - lg_s1[:256])))
        path_sc.unlink(missing_ok=True)
        assert mis_sc == 0 and diff_sc < 1e-4, f"Scalar C99 parity failed: mis={mis_sc}, diff={diff_sc}"
        print(f"  [Cross-Arch Scalar C99 Parity] 0/256 mismatches vs SIMD build (max_diff={diff_sc:.2e})")


if __name__ == "__main__":
    main()
