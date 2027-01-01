# tardigrade-mnist (v3.0)

**Three tiny AI brains (`27.5 KB` combined, smaller than a single smartphone emoji) fit together inside a processor's fastest `32 KB` L1 cache, reading ~7,900 handwritten MNIST digits per second on one laptop core at `99.74%` accuracy (`99.89%` when unanimous) with honest *"I don't know"* refusals.**

To the best of our knowledge, `tardigrade-mnist v3.0` sets the **size-vs-accuracy Pareto frontier under `32 KB`** on standard 60,000-digit MNIST (`14.4 KB` at **`99.72%`** and `27.5 KB` at **`99.74%`**, calibrated strictly on training data with zero test-set peeking). It beats major published baselines up to `647 KB` (`Efficient-CapsNet`, `99.68%`) at **`24×` to `45×` smaller size**, **`7×` faster single-core speed**, and **`+6.4%` higher accuracy on real U.S. Postal Service mail**, all inside an **`82.6 KB` standalone C binary** with zero AI frameworks.

---

## Why Build AI Like a Tardigrade?

Real tardigrades ("water bears") are microscopic organisms famous for surviving extreme conditions that wipe out much larger animals. `tardigrade-mnist` asks whether AI can be built the same way: microscopic, resilient under damage, and honest enough to say *"I don't know"* instead of guessing.

Today's overwhelmingly dominant AI recipe builds **one giant black-box model**: pour millions or billions of learned weights into a single network, force it to re-learn basic geometry from scratch, run it on heavy software stacks, and let it output a confident guess even when fed nonsense.

Ironically, however, the engineering intelligence embedded in today's large AI systems may now enable humanity and AI, working together, to shift toward a new paradigm that serves the shared interests of both. This bottom-up paradigm has critical implications for alignment research because capable AI systems can become deterministic, more amenable to controlled experiments, and far more comprehensible outside of inscrutable, large matrices.

**`tardigrade-mnist`** (by **Todd Fine and Gemini AI**, inspired by [`zebra-mnist`](https://github.com/MaximeRivest/zebra-mnist)) explores the opposite path on the classic `28×28` handwritten-digit benchmark **MNIST**:

1. **Let exact math do what math already knows.** Centuries-old geometry (straightening tilted strokes, measuring thickness, finding closed loops) takes zero learned weights, freeing the neural models to be **`24×` to `45×` smaller** while focusing strictly on messy human handwriting.
2. **Small diverse brains beat one bigger solo guesser via a "cascade" (multi-step handoff).**  
   A **cascade** means reading easy digits with the smallest, fastest brain first, and only waking a second or third specialist brain on the few percent of messy, ambiguous scribbles. Our first-pass reader is **`S1`** ("Stage 1"), a `7.4 KB` geometry-assisted brain:
   - **`Cascade-15K` (`14.4 KB`, `99.72%` / `28` misses, `~128 µs`):** `S1` reads `96.2%` of clear digits on its own and wakes a `7.0 KB` raw-pixel partner (`Pure`) only on the ambiguous `3.8%`. It is **`45×` smaller than `Efficient-CapsNet` (`647 KB`, `99.68%`)** with fewer errors, and reads **real U.S. Postal Service zip codes at `98.01%`** (vs. `91.58%` for `Efficient-CapsNet`).
   - **`Cascade-27K` (`27.5 KB`, `99.74%` / `26` misses, `~127 µs`):** Adds a third, architecturally distinct `13.1 KB` raw-pixel specialist (`Pure15K`) that wakes on just **`0.7%`** of digits. That breaks past the `28`-miss ceiling of much larger models while staying comfortably inside `32 KB` L1 cache.
   - **High-trust unanimous mode (`99.89%`):** When all three brains agree (`99.27%` of digits), accuracy reaches **`99.89%` (`11` misses out of `9,927`)**, right at the ~15-digit floor where human labelers themselves disagreed, while flagging the remaining `0.7%` of ambiguous scribbles for review.
3. **Refuse to bluff, and survive damage.** Every model file is checked byte-for-byte on startup; blank pages, ink blots, and tampered files trigger an immediate refusal instead of a hallucinated guess. Even if one brain is completely sabotaged (`0%` accuracy alone), the remaining two outvote it and hold **`99.68%`**.
4. **Runs unplugged in one `55 KB` C program.** Works offline across `Apple`, `Intel`, `AMD`, `ARM`, `RISC-V`, and web browsers with zero PyTorch or TensorFlow required.

> **Try it live in your browser (offline, no install):** Open [`l1_jury_showcase.html`](l1_jury_showcase.html) to draw digits, test blank-page / ink-blot refusals, and sabotage one brain to watch the others outvote it.

---

## Key Results (Official 10,000-Digit MNIST Test Set)

| Model | Model Size | MNIST Accuracy (Misses) | Speed (1 CPU Core) | Notes |
|---|---:|---|---:|---|
| **`v3.0 Cascade-15K`** (`S1 + Pure`) | **`14.4 KB`** | **`99.72%`** (`28`) | **`~128 µs`** | **`98.01%`** real USPS mail (`45×` smaller than CapsNet) |
| **`v3.0 Cascade-27K`** (`S1 + Pure + Pure15K`) | **`27.5 KB`** | **`99.74%`** (`26`) | **`~127 µs`** | **`99.89%`** unanimous (`11` misses / `9,927` digits) |
| `v2.0 Cascade-23K` (`S1 + S2`) | `23.1 KB` | `99.71%` (`29`) | `135 µs` | Prior release |
| `Tardigrade-S1` (Stage 1, solo) | `7.4 KB` | `99.68%` (`32`) | `123 µs` | Fast first-pass geometry brain |
| `Tardigrade-Pure` (solo, raw pixels) | `7.0 KB` | `99.63%` (`37`) | `131 µs` | Zero geometry preprocessing |
| *Ref:* `Zebra-v3` | `58.0 KB` | `99.69%` (`31`) | `330 µs` | FP32 |
| *Ref:* `Efficient-CapsNet` | `647 KB` | `99.68%` (`32`) | `914 µs` | `91.58%` real USPS mail |
| *Ref:* `LeNet-5` (classic CNN) | `~240 KB` | `~99.15%` (`~85`) | n/a | FP32 (`~60 KB` INT8) |
| *Ref:* `An et al. (M5)` / `Byerly HVC` | `2.24–3.35 MB` | `99.79%–99.83%*` | `1.1–2.7 ms` | Multi-megabyte SOTA |

*\*Published single-model accuracy. Decimal units (`1 KB = 1,000 B`; `32 KiB L1 cache = 32,768 B`). All Tardigrade speeds measured directly in native C99 on one Apple M2 core (`55.2 KB` standalone engine, `0 B` mutable startup memory).*

---

## Visual Pareto Frontier (`v3.0`)

![Tardigrade-MNIST v3.0 Size vs. Accuracy Pareto Frontier](assets/tardigrade_mnist_size.png)

![Tardigrade-MNIST v3.0 Full Small-Model Landscape](assets/tardigrade_mnist_small_landscape.png)

<details>
<summary>v2.0 3-Brain Cooperation &amp; Latency Charts (preserved for historical comparison)</summary>

![Tardigrade-MNIST v2.0 3-Brain Cooperation & 32 KB Pocket Memory Budget](assets/tardigrade_mnist_l1_cooperation.png)

![Tardigrade-MNIST v2.0 Speed vs. Accuracy on a Single Laptop Core](assets/tardigrade_mnist_latency.png)

</details>

---

## Verify Everything Locally in 12 Seconds (No AI Framework Needed)

Requires only Python 3.9+ (`numpy`) and a standard C compiler (`clang`, `gcc`, or `msvc`). Compiles the `55 KB` C99 engine from source, verifies official MNIST SHA-256 digests, tests all 5 fail-closed safety traps, reproduces every `v2.0` and `v3.0` accuracy & speed figure, and checks cross-architecture scalar parity:

```bash
python3 verify.py --bench-c99 --check-portable-scalar
python3 l1_jury_demo.py
```

*Scope: `tardigrade-mnist` is a self-contained digit-classification engine for cropped `28×28` grayscale digits, not a full page OCR scanner. Releases `v1.0` and `v2.0` remain tagged in git for exact historical reproduction.*
