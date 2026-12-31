# tardigrade-mnist

**Microscopic, resilient MNIST models — a replication, persistent-homology ablation, and sub-8 KB quantization study inspired by [`zebra-mnist`](https://github.com/MaximeRivest/zebra-mnist).**

> **TL;DR (decimal units throughout: `1 KB = 1,000 B`, `1 MB = 1,000,000 B`; all latencies measured on the same single Apple M2 CPU core, `B=1`, rested):**
> - **`Tardigrade-MNIST S1`:** **99.68%** (`32` errors) in **`134 µs/glyph`** (`143 µs` sustained across all 10k) with **`7,368 B` (`7.4 KB`)** of learned INT4+FP16 weights behind a fixed `66 KB` (`42.7 KB` `.text`) compiled C99+NEON geometry frontend (`73.4 KB` total; **`2.5×` faster & `7.9×` smaller weights** than `Zebra-v3`; **`6.8×` faster & `88×` smaller weights / `8.8×` smaller total** than `Efficient-CapsNet`).
> - **`Tardigrade-Pure` (zero C99 frontend):** **99.56%** (`44` errors) in **`6,646 B` (`6.6 KB`)** total learned `NF4_G32` weights (`0 B` feature extractor).
> - **`Tardigrade Cascade (S1 + S2-k3)`:** **99.69%** (`31` errors, `2.40%` routed to a `15,966 B` zero-pool `NF4_G32` arbiter; `23.3 KB` total learned weights).
> - **Surprising ablation (from our `zebra-mnist` audit):** Zeroing out **persistent homology** across `zebra-mnist` flipped **`0 / 10,000`** clean MNIST test predictions (8-ray scanlines + 2-scale Hessians + 2D SDF carry it)—though exact Dial priority-flood homology *does* separate non-star-convex coiled open spirals (**100%** vs **50%** for 8-ray scanlines).

![Tardigrade-MNIST Latency Pareto on Apple M2](assets/tardigrade_mnist_latency.png)

![Tardigrade-MNIST Full Small-to-SOTA Log-Size vs Log-Error Landscape](assets/tardigrade_mnist_small_landscape.png)

<details>
<summary>Zoomed-in top-tier size comparison (99.40%–99.85%)</summary>

![Tardigrade-MNIST Log Model Size Pareto](assets/tardigrade_mnist_size.png)

</details>

---

## Honest Accounting (Learned Weights vs. Fixed C99 Geometry)

| Model | Learned Weights | Fixed C99 Frontend | MNIST 10k Acc | Errors | Apple M2 1-Core (`B=1`) |
|---|---:|---:|---:|---:|---:|
| **`Tardigrade-Pure` (`NF4_G32`)** | **`6,646 B` (`6.6 KB`)** | **`0 B`** | **`99.56%`** | `44` | — *(PyTorch/NF4 eval)* |
| **`Tardigrade-MNIST S1` (INT4)** | **`7,368 B` (`7.4 KB`)** | `66 KB` (`42.7 KB` `.text`) | **`99.68%`** | `32` | **`134.0 µs`** *(C99+NEON)* |
| **`Tardigrade Cascade` (`S1 + S2-k3`)** | **`23,334 B` (`23.3 KB`)** | `66 KB` (`42.7 KB` `.text`) | **`99.69%`** | `31` | — *(2.40% routed; S2 in PyTorch)* |
| *Ref:* `Zebra-v3` Stage-1 (FP32) | `58,024 B` (`58.0 KB`) | C99 v3 | `99.69%` | `31` | `330.1 µs` |
| *Ref:* `Zebra-v5` 8-View Cascade | `3.05 MB` | C99 v3+v4 | `99.82%` | `18` | `526.0 µs` |
| *Ref:* `Efficient-CapsNet` (from scratch) | `647,296 B` (`647 KB`) | `0 B` | `99.68%` | `32` | `914.4 µs` |
| *Ref:* `An et al. (M5)` | `2.24 MB` | `0 B` | `99.79%*` | `21*` | `1,122.7 µs` |
| *Ref:* `Byerly HVC` | `3.35 MB` | `0 B` | `99.83%*` | `17*` | `2,661.7 µs` |

*\*Published single-model accuracy; single-core Apple M2 latencies measured locally in our benchmark suite.*

### Zero-Shot OOD Robustness (Reported From Our Full M2 Benchmark Suite)

Trained **only** on 60k MNIST (comparing our full C99 multi-view cascade using `tardigrade_organ.c` vs. `Efficient-CapsNet` trained from scratch on 60k MNIST):
- **Real USPS postal zip codes:** **97.81%** vs. **91.58%** (`3.85×` fewer errors)
- **Scale + shift (`0.60–1.32×`, `±3.5 px`):** **99.46%** vs. **92.36%** (`14.1×` fewer errors)
- **179 unseen wild macOS fonts:** **96.80%** vs. **75.98%** (`7.5×` fewer errors)

---

## Quick Verification (< 30 seconds)

Requires Python 3.9+, PyTorch, NumPy, and a C99 compiler (`clang` or `gcc`).

```bash
python3 verify.py --bench-c99
```

### What `verify.py` directly verifies vs. full benchmark suite
- **Directly verified by `verify.py --bench-c99`:**
  1. Compiles `src/tardigrade_organ.c` into a local shared library (`~66 KB` on Apple M2, `42.7 KB` `.text`) and checks zero `ABSTAIN` errors on all 10,000 digits.
  2. Downloads official MNIST test files (if absent) and verifies their exact SHA-256 digests.
  3. Unpacks the exact serialized binaries in `weights/` (`6,646 B`, `7,368 B`, `15,966 B`), verifies exact parameter counts and byte sizes, reproduces all three clean 10k MNIST scores (`99.56%`, `99.68%`, `99.69%`), and benchmarks the pure-C99+NEON single-core `B=1` S1 latency (`~134 µs/glyph` on Apple M2).
- **Reported from our full local Apple M2 suite (not re-run in `verify.py`):** the `zebra-mnist` persistent-homology ablation (`0/10,000` flips) and zero-shot OOD / USPS / macOS font suites.

You can pass an existing MNIST directory with `--data-dir /path/to/mnist`.

---

## Scope & Caveats

- This is a **research benchmark artifact** for `28×28` MNIST inputs, not a hardened image parser for untrusted external uploads.
- `src/tardigrade_organ.c` contains the lean C99 geometry frontend plus the pure-C99+NEON INT4 S1 runtime (`66 KB` compiled dylib on Apple M2, `42.7 KB` `.text`).
- `Tardigrade-MNIST S1` (`99.68%`) trades accuracy for extreme speed and small weight size relative to `Zebra-v5` (`99.82%`, `3.05 MB`). Even with a zero-pool `NF4_G32` Stage-2 (`99.69%`), matching `Zebra-v5`'s `18` errors requires substantially larger Stage-2 capacity than 16 KB.
- All packed binaries are verified bit-exact (`0.00e+00` unpack difference) against their in-memory quantized forward passes.
