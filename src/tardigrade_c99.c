/*
 * tardigrade_c99.c — Tardigrade-MNIST v2.0 C99 Geometry Frontend & Neural Inference Runtime
 *
 * Self-contained, zero-PyTorch C99 inference engine:
 *   1. Zero writable static state (0 B __DATA segment; ROM/flash & multi-thread safe);
 *      fail-closed status codes on NaN/Inf, blank, saturated, or corrupted weight files.
 *   2. Parameter-free O(N) geometry frontend:
 *        - Catmull-Rom moment canonicalization (mode 0: full mu11/mu02 deskew, mode 1: pixel-native
 *          zero-warp frame, mode 2: PDE minmod stem-consistent deskew) + single-pass physics warp
 *        - 8-ray optical enclosure (L8, L7, E_avg) & 4 directional open cavities
 *        - 2-scale closed-form 2x2 Gaussian Hessian jets (sigma=1.05 & 2.00)
 *        - Exact O(N) 256-bucket Dial priority-flood 0D persistent homology H(x,y) = B(x,y)-I(x,y)
 *        - Exact O(N) 2D Felzenszwalb-Huttenlocher signed Euclidean distance field (SDF) + medial core
 *        - 3x3 isotropic crispness Laplacian + 16 geometric invariants
 *   3. Native C99 fail-closed 4-bit weight unpacker (TGI4R002 INT4+FP16, TGN4G032 / TGN4G064 NF4+FP16).
 *   4. End-to-end pure-C99 inference across all Tardigrade-MNIST v2.0 tiers:
 *        - Tardigrade-Pure     (0 B geometry frontend, 6,986 B NF4_G32 micro-CNN)
 *        - Tardigrade-S1       (19-ch C99 frontend + 7,368 B INT4 FiLM+HVC gatekeeper)
 *        - Tardigrade-S2       (20-ch + Dial homology + 15,748 B Zero-Pool NF4_G32 specialist)
 *        - Tardigrade-Cascade  (lazy logit-margin gated log-odds cascade, 23,116 B total)
 *   5. Cross-Processor Portability:
 *        - 64-bit ARM (Apple Silicon, Snapdragon, Graviton, Raspberry Pi): AArch64 NEON SIMD
 *        - Intel/AMD x86_64, RISC-V, 32-bit ARM, WebAssembly, Windows MSVC: portable ISO C99
 */

#if !defined(_WIN32) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(TG_NO_THREADS) && !defined(_WIN32) && !defined(__wasm__)
#include <pthread.h>
#define TG_HAS_PTHREADS 1
#else
#define TG_HAS_PTHREADS 0
#endif

#if defined(__APPLE__) && !defined(TG_FORCE_SCALAR)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#if TG_HAS_PTHREADS
#include <pthread/qos.h>
#endif
#define TG_HAS_ACCELERATE 1
#else
#define TG_HAS_ACCELERATE 0
#endif

#if !defined(TG_FORCE_SCALAR) && (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
#include <arm_neon.h>
#define TG_HAS_NEON 1
#else
#define TG_HAS_NEON 0
#endif

#if defined(_MSC_VER)
#define TG_NOINLINE __declspec(noinline)
#define TG_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define TG_NOINLINE __attribute__((noinline))
#define TG_RESTRICT restrict
#else
#define TG_NOINLINE
#define TG_RESTRICT
#endif

#define H 28
#define W 28
#define NPIX 784
#define TG_N_CH 20
#define TG_N_INV 16

/* Fail-closed status codes */
#define TG_OK                      0
#define TG_ABSTAIN_NULL_OR_SHAPE   1
#define TG_ABSTAIN_NAN_INF         2
#define TG_ABSTAIN_BLANK_CANVAS    3
#define TG_ABSTAIN_SATURATED_BG    4
#define TG_ABSTAIN_LOW_MARGIN      5
#define TG_ERR_BAD_WEIGHT_BLOB    -1

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

/* Immutable IEEE-754 float32 Gaussian derivative kernels (sigma=1.05 rad=2, sigma=2.00 rad=4) */
static const float kG1_0[5] = {
    6.2767028809e-02f, 2.4468566477e-01f, 3.8509467244e-01f, 2.4468566477e-01f, 6.2767028809e-02f
};
static const float kG1_1[5] = {
    -1.1386311054e-01f, -2.2193714976e-01f, 0.0000000000e+00f, 2.2193714976e-01f, 1.1386311054e-01f
};
static const float kG1_2[5] = {
    1.4962284267e-01f, -2.0633582026e-02f, -3.4929224849e-01f, -2.0633582026e-02f, 1.4962284267e-01f
};

static const float kG2_0[9] = {
    2.7630548924e-02f, 6.6282242537e-02f, 1.2383153290e-01f, 1.8017381430e-01f, 2.0416368544e-01f,
    1.8017381430e-01f, 1.2383153290e-01f, 6.6282242537e-02f, 2.7630548924e-02f
};
static const float kG2_1[9] = {
    -2.7630548924e-02f, -4.9711681902e-02f, -6.1915766448e-02f, -4.5043453574e-02f, 0.0000000000e+00f,
    4.5043453574e-02f, 6.1915766448e-02f, 4.9711681902e-02f, 2.7630548924e-02f
};
static const float kG2_2[9] = {
    2.0722910762e-02f, 2.0713200793e-02f, 0.0000000000e+00f, -3.3782590181e-02f, -5.1040921360e-02f,
    -3.3782590181e-02f, 0.0000000000e+00f, 2.0713200793e-02f, 2.0722910762e-02f
};

/* Standard 16-level NormalFloat4 (NF4) codebook */
static const float kNF4Levels[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float minmodf(float a, float b) {
    if (a * b <= 0.0f) return 0.0f;
    return fabsf(a) < fabsf(b) ? a : b;
}

static inline float get_px_zero(const float img[H][W], int r, int c) {
    if ((unsigned)r >= (unsigned)H || (unsigned)c >= (unsigned)W) return 0.0f;
    return img[r][c];
}

static inline float siluf(float x) {
    return x / (1.0f + expf(-x));
}

/* Exact IEEE-754 half-precision (binary16) -> single-precision (binary32) */
static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

#if TG_HAS_NEON
/* < 2.5 ULP IEEE-range-reduced ARM64 NEON exp(x), tanh(x), SiLU(x) */
static inline float32x4_t tg_vexpq_f32(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3f)), vdupq_n_f32(88.0f));
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo  = vdupq_n_f32(1.428606765330187e-6f);
    float32x4_t z = vmulq_f32(x, inv_ln2);
    float32x4_t fx = vrndnq_f32(z);
    int32x4_t n = vcvtnq_s32_f32(z);
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(vaddq_f32(vdupq_n_f32(1.0f), r), p, vmulq_f32(r, r));
    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}

static inline float32x4_t tg_vtanhq_f32(float32x4_t x) {
    float32x4_t xc = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-10.0f)), vdupq_n_f32(10.0f));
    float32x4_t e2x = tg_vexpq_f32(vaddq_f32(xc, xc));
    return vdivq_f32(vsubq_f32(e2x, vdupq_n_f32(1.0f)), vaddq_f32(e2x, vdupq_n_f32(1.0f)));
}

static inline float32x4_t tg_vsiluq_f32(float32x4_t x) {
    return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), tg_vexpq_f32(vnegq_f32(x))));
}
#endif

/* =========================================================================
 * 1. White-Box C99 Geometry Frontend (20 Fields + 16 Invariants)
 * ========================================================================= */

static inline float sample_bicubic(const float img[H][W], float rf, float cf) {
    if (rf < -1.0f || rf > (float)H || cf < -1.0f || cf > (float)W) return 0.0f;
    int r0 = (int)floorf(rf), c0 = (int)floorf(cf);
    float tr = rf - (float)r0, tc = cf - (float)c0;
    float tr2 = tr * tr, tr3 = tr2 * tr;
    float wr0 = -0.5f * tr + tr2 - 0.5f * tr3;
    float wr1 =  1.0f - 2.5f * tr2 + 1.5f * tr3;
    float wr2 =  0.5f * tr + 2.0f * tr2 - 1.5f * tr3;
    float wr3 = -0.5f * tr2 + 0.5f * tr3;
    float tc2 = tc * tc, tc3 = tc2 * tc;
    float wc0 = -0.5f * tc + tc2 - 0.5f * tc3;
    float wc1 =  1.0f - 2.5f * tc2 + 1.5f * tc3;
    float wc2 =  0.5f * tc + 2.0f * tc2 - 1.5f * tc3;
    float wc3 = -0.5f * tc2 + 0.5f * tc3;

    if ((unsigned)(r0 - 1) <= 23u && (unsigned)(c0 - 1) <= 23u) {
        const float *p0 = &img[r0 - 1][c0 - 1];
        const float *p1 = p0 + W, *p2 = p1 + W, *p3 = p2 + W;
        float a0 = wc0 * p0[0] + wc1 * p0[1] + wc2 * p0[2] + wc3 * p0[3];
        float a1 = wc0 * p1[0] + wc1 * p1[1] + wc2 * p1[2] + wc3 * p1[3];
        float a2 = wc0 * p2[0] + wc1 * p2[1] + wc2 * p2[2] + wc3 * p2[3];
        float a3 = wc0 * p3[0] + wc1 * p3[1] + wc2 * p3[2] + wc3 * p3[3];
        return clampf(wr0 * a0 + wr1 * a1 + wr2 * a2 + wr3 * a3, 0.0f, 1.0f);
    }
    float wr[4] = {wr0, wr1, wr2, wr3}, wc[4] = {wc0, wc1, wc2, wc3}, acc = 0.0f;
    for (int dr = -1; dr <= 2; ++dr) {
        int rr = r0 + dr;
        if ((unsigned)rr >= (unsigned)H) continue;
        float ra = 0.0f;
        for (int dc = -1; dc <= 2; ++dc) ra += wc[dc + 1] * get_px_zero(img, rr, c0 + dc);
        acc += wr[dr + 1] * ra;
    }
    return clampf(acc, 0.0f, 1.0f);
}

static inline float eval_coarse_4x4(const float grid[16], float gx, float gy) {
    float u = (gx + 1.0f) * 1.5f, v = (gy + 1.0f) * 1.5f;
    int iu = (int)floorf(u), iv = (int)floorf(v);
    if (iu < 0) iu = 0; else if (iu > 2) iu = 2;
    if (iv < 0) iv = 0; else if (iv > 2) iv = 2;
    float fu = clampf(u - (float)iu, 0.0f, 1.0f), fv = clampf(v - (float)iv, 0.0f, 1.0f);
    float v00 = grid[iv * 4 + iu], v01 = grid[iv * 4 + iu + 1];
    float v10 = grid[(iv + 1) * 4 + iu], v11 = grid[(iv + 1) * 4 + iu + 1];
    return (v00 * (1.0f - fu) + v01 * fu) * (1.0f - fv) + (v10 * (1.0f - fu) + v11 * fu) * fv;
}

static void conv1d_rows(const float in[H][W], float out[H][W], const float *k, int rad) {
    for (int r = 0; r < H; ++r) {
        float pad[28 + 8];
        for (int i = 0; i < rad; ++i) pad[i] = 0.0f;
        memcpy(pad + rad, in[r], sizeof(float) * W);
        for (int i = 0; i < rad; ++i) pad[rad + W + i] = 0.0f;
#if TG_HAS_NEON
        for (int c = 0; c < W; c += 4) {
            float32x4_t s = vdupq_n_f32(0.0f);
            for (int d = 0; d <= 2 * rad; ++d) s = vfmaq_n_f32(s, vld1q_f32(pad + c + d), k[d]);
            vst1q_f32(&out[r][c], s);
        }
#else
        for (int c = 0; c < W; ++c) {
            float s = 0.0f;
            for (int d = 0; d <= 2 * rad; ++d) s += pad[c + d] * k[d];
            out[r][c] = s;
        }
#endif
    }
}

static void conv1d_cols(const float in[H][W], float out[H][W], const float *k, int rad) {
#if TG_HAS_NEON
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; c += 4) {
            float32x4_t s = vdupq_n_f32(0.0f);
            for (int d = -rad; d <= rad; ++d) {
                int rr = r + d;
                if ((unsigned)rr < (unsigned)H) s = vfmaq_n_f32(s, vld1q_f32(&in[rr][c]), k[d + rad]);
            }
            vst1q_f32(&out[r][c], s);
        }
    }
#else
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            float s = 0.0f;
            for (int d = -rad; d <= rad; ++d) {
                int rr = r + d;
                if ((unsigned)rr < (unsigned)H) s += in[rr][c] * k[d + rad];
            }
            out[r][c] = s;
        }
    }
#endif
}

static void edt_1d(const float *f, float *d, int n) {
    int v[28], k = 0;
    float z[29];
    v[0] = 0; z[0] = -1e20f; z[1] = 1e20f;
    for (int q = 1; q < n; ++q) {
        float fq = f[q] + (float)(q * q);
        while (1) {
            int vk = v[k];
            float s = (fq - (f[vk] + (float)(vk * vk))) / (float)(2 * (q - vk));
            if (s <= z[k]) {
                if (--k < 0) { k = 0; v[0] = q; z[0] = -1e20f; z[1] = 1e20f; break; }
            } else {
                ++k; v[k] = q; z[k] = s; z[k + 1] = 1e20f; break;
            }
        }
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k + 1] < (float)q) ++k;
        float diff = (float)(q - v[k]);
        d[q] = diff * diff + f[v[k]];
    }
}

static void edt_2d(const uint8_t mask[H][W], float out_dist[H][W]) {
    const float INF = 1e6f;
    float tmp[H][W], fin[28], fout[28];
    for (int c = 0; c < W; ++c) {
        int any_zero = 0;
        for (int r = 0; r < H; ++r) { uint8_t m = mask[r][c]; fin[r] = m ? INF : 0.0f; any_zero |= (m == 0); }
        if (!any_zero) { for (int r = 0; r < H; ++r) tmp[r][c] = INF; }
        else { edt_1d(fin, fout, H); for (int r = 0; r < H; ++r) tmp[r][c] = fout[r]; }
    }
    for (int r = 0; r < H; ++r) {
        edt_1d(tmp[r], fout, W);
        for (int c = 0; c < W; ++c) {
            float d2 = fout[c];
            out_dist[r][c] = (d2 > 0.0f && d2 < 1e5f) ? sqrtf(d2) : 0.0f;
        }
    }
}

static void compute_dial_persistent_homology(const float img[H][W], float hole[H][W]) {
    int16_t head[256], next[NPIX];
    uint8_t settled[NPIX];
    float B[NPIX];
    for (int b = 0; b < 256; ++b) head[b] = -1;
    memset(settled, 0, sizeof(settled));

    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            int idx = r * W + c;
            if (r == 0 || r == H - 1 || c == 0 || c == W - 1) {
                float v = clampf(img[r][c], 0.0f, 1.0f);
                B[idx] = v;
                int bk = (int)(v * 255.0f + 0.5f);
                next[idx] = head[bk];
                head[bk] = (int16_t)idx;
            } else {
                B[idx] = 2.0f;
                next[idx] = -1;
            }
        }
    }
    static const int dr4[4] = {-1, 1, 0, 0};
    static const int dc4[4] = {0, 0, -1, 1};
    for (int bk = 0; bk < 256; ++bk) {
        while (head[bk] != -1) {
            int u = head[bk];
            head[bk] = next[u];
            if (settled[u]) continue;
            settled[u] = 1;
            int ur = u / W, uc = u % W;
            float bu = B[u];
            for (int d = 0; d < 4; ++d) {
                int vr = ur + dr4[d], vc = uc + dc4[d];
                if ((unsigned)vr >= (unsigned)H || (unsigned)vc >= (unsigned)W) continue;
                int v = vr * W + vc;
                if (settled[v]) continue;
                float iv = clampf(img[vr][vc], 0.0f, 1.0f);
                float cand = bu > iv ? bu : iv;
                if (cand + 1e-7f < B[v]) {
                    B[v] = cand;
                    int nbk = (int)(cand * 255.0f + 0.5f);
                    if (nbk < bk) nbk = bk;
                    if (nbk > 255) nbk = 255;
                    next[v] = head[nbk];
                    head[nbk] = (int16_t)v;
                }
            }
        }
    }
    for (int r = 1; r < H - 1; ++r) {
        for (int c = 1; c < W - 1; ++c) {
            int idx = r * W + c;
            float nb = B[idx - W];
            if (B[idx + W] < nb) nb = B[idx + W];
            if (B[idx - 1] < nb) nb = B[idx - 1];
            if (B[idx + 1] < nb) nb = B[idx + 1];
            float cand = nb > img[r][c] ? nb : img[r][c];
            if (cand < B[idx]) B[idx] = cand;
        }
    }
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            float d = B[r * W + c] - img[r][c];
            hole[r][c] = d > 0.0f ? d : 0.0f;
        }
    }
}

static void apply_pen_nib_morph(float img[H][W], float delta_w) {
    if (fabsf(delta_w) < 1e-3f) return;
    float src[H][W];
    memcpy(src, img, sizeof(src));
    float alpha = clampf(fabsf(delta_w), 0.0f, 0.75f);
    int dilate = (delta_w > 0.0f);
    float vmax = 0.0f;
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            float v0 = src[r][c], ext = v0;
            float n1 = get_px_zero(src, r - 1, c), n2 = get_px_zero(src, r + 1, c);
            float n3 = get_px_zero(src, r, c - 1), n4 = get_px_zero(src, r, c + 1);
            float d1 = get_px_zero(src, r - 1, c - 1), d2 = get_px_zero(src, r - 1, c + 1);
            float d3 = get_px_zero(src, r + 1, c - 1), d4 = get_px_zero(src, r + 1, c + 1);
            if (dilate) {
                if (n1 > ext) ext = n1;
                if (n2 > ext) ext = n2;
                if (n3 > ext) ext = n3;
                if (n4 > ext) ext = n4;
                float dmax = d1 > d2 ? d1 : d2;
                if (d3 > dmax) dmax = d3;
                if (d4 > dmax) dmax = d4;
                float cd = v0 + 0.65f * (dmax - v0);
                if (cd > ext) ext = cd;
            } else {
                if (n1 < ext) ext = n1;
                if (n2 < ext) ext = n2;
                if (n3 < ext) ext = n3;
                if (n4 < ext) ext = n4;
                float dmin = d1 < d2 ? d1 : d2;
                if (d3 < dmin) dmin = d3;
                if (d4 < dmin) dmin = d4;
                float cd = v0 + 0.55f * (dmin - v0);
                if (cd < ext) ext = cd;
            }
            float out = clampf(v0 + alpha * (ext - v0), 0.0f, 1.0f);
            img[r][c] = out;
            if (out > vmax) vmax = out;
        }
    }
    if (vmax > 1e-4f) {
        float inv = 1.0f / vmax;
        for (int i = 0; i < NPIX; ++i) (&img[0][0])[i] *= inv;
    }
}

int tg_extract_single(
    const float *raw_img,
    float deskew_strength,
    int canon_mode,
    int include_homology,
    int aug_active,
    const float *aug_params,
    float *out_fields,
    float *out_inv
) {
    if (raw_img == NULL || out_fields == NULL || out_inv == NULL) {
        return TG_ABSTAIN_NULL_OR_SHAPE;
    }
    float src[H][W], vmax = 0.0f, vmin = 1e9f;
    for (int i = 0; i < NPIX; ++i) {
        float v = raw_img[i];
        if (!isfinite(v)) {
            memset(out_fields, 0, sizeof(float) * TG_N_CH * NPIX);
            memset(out_inv, 0, sizeof(float) * TG_N_INV);
            return TG_ABSTAIN_NAN_INF;
        }
        if (v < 0.0f) v = 0.0f;
        (&src[0][0])[i] = v;
        if (v > vmax) vmax = v;
        if (v < vmin) vmin = v;
    }
    if (vmax < 1e-4f) {
        memset(out_fields, 0, sizeof(float) * TG_N_CH * NPIX);
        memset(out_inv, 0, sizeof(float) * TG_N_INV);
        return TG_ABSTAIN_BLANK_CANVAS;
    }
    if (vmin >= 0.95f * vmax && vmax >= 0.95f) {
        memset(out_fields, 0, sizeof(float) * TG_N_CH * NPIX);
        memset(out_inv, 0, sizeof(float) * TG_N_INV);
        return TG_ABSTAIN_SATURATED_BG;
    }
    float inv_vmax = 1.0f / vmax;
    for (int i = 0; i < NPIX; ++i) (&src[0][0])[i] *= inv_vmax;

    const float inv_half = 2.0f / 27.0f;
    float m00 = 0.0f, mx = 0.0f, my = 0.0f;
    for (int r = 0; r < H; ++r) {
        float y = (float)r * inv_half - 1.0f;
        for (int c = 0; c < W; ++c) {
            float v = src[r][c];
            if (v > 0.0f) { m00 += v; mx += v * ((float)c * inv_half - 1.0f); my += v * y; }
        }
    }
    if (m00 < 1e-4f) m00 = 1e-4f;
    float cx = mx / m00, cy = my / m00;

    float mu20 = 0.0f, mu11 = 0.0f, mu02 = 0.0f, mb = 0.0f, mxb = 0.0f, myb = 0.0f;
    for (int r = 0; r < H; ++r) {
        float y = (float)r * inv_half - 1.0f, dy = y - cy;
        for (int c = 0; c < W; ++c) {
            float v = src[r][c];
            if (v <= 0.0f) continue;
            float x = (float)c * inv_half - 1.0f, dx = x - cx;
            mu20 += v * dx * dx; mu11 += v * dx * dy; mu02 += v * dy * dy;
            if (y > cy - 0.05f) { mb += v; mxb += v * x; myb += v * y; }
        }
    }
    mu20 /= m00; mu11 /= m00; mu02 /= m00;

    float bot_shear = 0.0f;
    if (mb > 1e-3f) {
        float cxb = mxb / mb, cyb = myb / mb, b11 = 0.0f, b02 = 0.0f;
        for (int r = 0; r < H; ++r) {
            float y = (float)r * inv_half - 1.0f;
            if (y <= cy - 0.05f) continue;
            float dyb = y - cyb;
            for (int c = 0; c < W; ++c) {
                float v = src[r][c];
                if (v > 0.0f) { float dxb = ((float)c * inv_half - 1.0f) - cxb; b11 += v * dxb * dyb; b02 += v * dyb * dyb; }
            }
        }
        bot_shear = clampf((b11 / mb) / ((b02 / mb) + 2e-3f), -0.85f, 0.85f);
    }

    float raw_shear = clampf(mu11 / (mu02 + 2e-3f), -0.85f, 0.85f);
    float eff_raw_shear = raw_shear;
    if (canon_mode == 2) {
        if (raw_shear > 0.0f) eff_raw_shear = minmodf(raw_shear, bot_shear);
        else if (bot_shear > 0.05f) eff_raw_shear = 0.0f;
    }

    float shear = (canon_mode == 1) ? 0.0f : (eff_raw_shear * deskew_strength);
    float mu20_d = mu20 - 2.0f * shear * mu11 + shear * shear * mu02;
    if (mu20_d < 1e-4f) mu20_d = 1e-4f;
    float std_x = sqrtf(mu20_d), std_y = sqrtf(mu02 > 1e-4f ? mu02 : 1e-4f);
    float char_rad = std_y > std_x ? std_y : std_x;
    float scale = (canon_mode == 1) ? 1.0f : clampf(char_rad / 0.40f, 0.35f, 2.40f);
    float eff_cx = (canon_mode == 1) ? 0.0f : cx, eff_cy = (canon_mode == 1) ? 0.0f : cy;

    float canon[H][W], cmax = 0.0f, aug_nib = 0.0f;
    if (canon_mode == 1 && !aug_active) {
        memcpy(canon, src, sizeof(canon));
    } else if (!aug_active) {
        for (int r = 0; r < H; ++r) {
            float ry = (float)r * inv_half - 1.0f;
            float sy_px = (eff_cy + scale * ry + 1.0f) * 13.5f;
            float sx_base = eff_cx + scale * shear * ry;
            for (int c = 0; c < W; ++c) {
                float sx_px = (sx_base + scale * ((float)c * inv_half - 1.0f) + 1.0f) * 13.5f;
                float v = sample_bicubic(src, sy_px, sx_px);
                canon[r][c] = v;
                if (v > cmax) cmax = v;
            }
        }
        if (cmax > 1e-4f) {
            float ic = 1.0f / cmax;
            for (int i = 0; i < NPIX; ++i) (&canon[0][0])[i] *= ic;
        }
    } else {
        float cos_a = 1.0f, sin_a = 0.0f, inv_ax = 1.0f, inv_ay = 1.0f;
        float gamma = 1.0f, aug_tx = 0.0f, aug_ty = 0.0f, aug_sh = 0.0f;
        const float *dx_grid = NULL, *dy_grid = NULL;
        if (aug_params != NULL) {
            cos_a = cosf(aug_params[0]); sin_a = sinf(aug_params[0]);
            inv_ax = 1.0f / aug_params[1]; inv_ay = 1.0f / aug_params[2];
            gamma = aug_params[3]; aug_tx = aug_params[4]; aug_ty = aug_params[5];
            dx_grid = aug_params + 6; dy_grid = aug_params + 22;
            aug_sh = aug_params[38]; aug_nib = aug_params[39];
        }
        int do_gamma = (fabsf(gamma - 1.0f) > 1e-3f);
        for (int r = 0; r < H; ++r) {
            float gy = (float)r * inv_half - 1.0f;
            for (int c = 0; c < W; ++c) {
                float gx = (float)c * inv_half - 1.0f, rx = gx, ry = gy;
                if (dx_grid != NULL) {
                    float ex = eval_coarse_4x4(dx_grid, gx, gy), ey = eval_coarse_4x4(dy_grid, gx, gy);
                    float ux = (gx - aug_tx + ex) * inv_ax, uy = (gy - aug_ty + ey) * inv_ay;
                    ux -= aug_sh * uy;
                    rx = cos_a * ux + sin_a * uy;
                    ry = -sin_a * ux + cos_a * uy;
                }
                float sx_n = eff_cx + scale * (rx + shear * ry), sy_n = eff_cy + scale * ry;
                float v = sample_bicubic(src, (sy_n + 1.0f) * 13.5f, (sx_n + 1.0f) * 13.5f);
                if (do_gamma && v > 1e-5f) v = powf(v, gamma);
                canon[r][c] = v;
                if (v > cmax) cmax = v;
            }
        }
        if (cmax > 1e-4f) {
            float ic = 1.0f / cmax;
            for (int i = 0; i < NPIX; ++i) (&canon[0][0])[i] *= ic;
        }
        if (fabsf(aug_nib) > 1e-3f) apply_pen_nib_morph(canon, aug_nib);
    }

    float rn[H][W], rs[H][W], rw[H][W], re[H][W], rnw[H][W], rse[H][W], rne[H][W], rsw[H][W];
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            float v = canon[r][c];
            rn[r][c]  = (r > 0 && rn[r - 1][c] > v) ? rn[r - 1][c] : v;
            rw[r][c]  = (c > 0 && rw[r][c - 1] > v) ? rw[r][c - 1] : v;
            rnw[r][c] = (r > 0 && c > 0 && rnw[r - 1][c - 1] > v) ? rnw[r - 1][c - 1] : v;
        }
        for (int c = W - 1; c >= 0; --c) {
            float v = canon[r][c];
            re[r][c]  = (c < W - 1 && re[r][c + 1] > v) ? re[r][c + 1] : v;
            rne[r][c] = (r > 0 && c < W - 1 && rne[r - 1][c + 1] > v) ? rne[r - 1][c + 1] : v;
        }
    }
    for (int r = H - 1; r >= 0; --r) {
        for (int c = W - 1; c >= 0; --c) {
            float v = canon[r][c];
            rs[r][c]  = (r < H - 1 && rs[r + 1][c] > v) ? rs[r + 1][c] : v;
            rse[r][c] = (r < H - 1 && c < W - 1 && rse[r + 1][c + 1] > v) ? rse[r + 1][c + 1] : v;
        }
        for (int c = 0; c < W; ++c) {
            float v = canon[r][c];
            rsw[r][c] = (r < H - 1 && c > 0 && rsw[r + 1][c - 1] > v) ? rsw[r + 1][c - 1] : v;
        }
    }

    float *ch[TG_N_CH];
    for (int k = 0; k < TG_N_CH; ++k) ch[k] = out_fields + k * NPIX;
    float loop_sum = 0.0f, loop_top_sum = 0.0f, loop_bot_sum = 0.0f;
#if TG_HAS_NEON
    for (int r = 0; r < H; ++r) {
        float y = (float)r * inv_half - 1.0f, row_l7 = 0.0f;
        for (int c = 0; c < W; c += 4) {
            int idx = r * W + c;
            float32x4_t v = vld1q_f32(&canon[r][c]), one = vdupq_n_f32(1.0f), bg = vsubq_f32(one, v);
            float32x4_t a0 = vld1q_f32(&rn[r][c]), a1 = vld1q_f32(&rs[r][c]), a2 = vld1q_f32(&rw[r][c]), a3 = vld1q_f32(&re[r][c]);
            float32x4_t a4 = vld1q_f32(&rnw[r][c]), a5 = vld1q_f32(&rse[r][c]), a6 = vld1q_f32(&rne[r][c]), a7 = vld1q_f32(&rsw[r][c]);
            float32x4_t rsum = vaddq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)), vaddq_f32(vaddq_f32(a4, a5), vaddq_f32(a6, a7)));
            float32x4_t m1 = vminq_f32(a0, a1), m2 = vmaxq_f32(a0, a1);
            float32x4_t rest[6] = {a2, a3, a4, a5, a6, a7};
            for (int k = 0; k < 6; ++k) { float32x4_t nm1 = vminq_f32(m1, rest[k]); m2 = vminq_f32(m2, vmaxq_f32(m1, rest[k])); m1 = nm1; }
            float32x4_t l7 = vmulq_f32(bg, m2);
            vst1q_f32(&ch[0][idx], v);
            vst1q_f32(&ch[1][idx], vmulq_f32(bg, m1));
            vst1q_f32(&ch[2][idx], l7);
            vst1q_f32(&ch[3][idx], vmulq_n_f32(vmulq_f32(bg, rsum), 0.125f));
            float32x4_t min_we = vminq_f32(a2, a3), min_ns = vminq_f32(a0, a1);
            vst1q_f32(&ch[4][idx], vmulq_f32(vmulq_f32(bg, vsubq_f32(one, a0)), vminq_f32(a1, min_we)));
            vst1q_f32(&ch[5][idx], vmulq_f32(vmulq_f32(bg, vsubq_f32(one, a1)), vminq_f32(a0, min_we)));
            vst1q_f32(&ch[6][idx], vmulq_f32(vmulq_f32(bg, vsubq_f32(one, a3)), vminq_f32(a2, min_ns)));
            vst1q_f32(&ch[7][idx], vmulq_f32(vmulq_f32(bg, vsubq_f32(one, a2)), vminq_f32(a3, min_ns)));
            row_l7 += vaddvq_f32(l7);
        }
        loop_sum += row_l7;
        if (y < 0.05f) loop_top_sum += row_l7;
        if (y > -0.05f) loop_bot_sum += row_l7;
    }
#else
    for (int r = 0; r < H; ++r) {
        float y = (float)r * inv_half - 1.0f;
        for (int c = 0; c < W; ++c) {
            int idx = r * W + c;
            float v = canon[r][c], bg = 1.0f - v;
            float arr[8] = {rn[r][c], rs[r][c], rw[r][c], re[r][c], rnw[r][c], rse[r][c], rne[r][c], rsw[r][c]};
            float m1 = 1e9f, m2 = 1e9f, rsum = 0.0f;
            for (int k = 0; k < 8; ++k) {
                float a = arr[k]; rsum += a;
                if (a < m1) { m2 = m1; m1 = a; } else if (a < m2) { m2 = a; }
            }
            float l7 = bg * m2;
            ch[0][idx] = v; ch[1][idx] = bg * m1; ch[2][idx] = l7; ch[3][idx] = bg * (rsum * 0.125f);
            float cn = arr[0], cs = arr[1], cw = arr[2], ce = arr[3];
            float min_swe = cs < cw ? (cs < ce ? cs : ce) : (cw < ce ? cw : ce);
            float min_nwe = cn < cw ? (cn < ce ? cn : ce) : (cw < ce ? cw : ce);
            float min_nsw = cn < cs ? (cn < cw ? cn : cw) : (cs < cw ? cs : cw);
            float min_nse = cn < cs ? (cn < ce ? cn : ce) : (cs < ce ? cs : ce);
            ch[4][idx] = bg * (1.0f - cn) * min_swe;
            ch[5][idx] = bg * (1.0f - cs) * min_nwe;
            ch[6][idx] = bg * (1.0f - ce) * min_nsw;
            ch[7][idx] = bg * (1.0f - cw) * min_nse;
            loop_sum += l7;
            if (y < 0.05f) loop_top_sum += l7;
            if (y > -0.05f) loop_bot_sum += l7;
        }
    }
#endif

    float tmp0[H][W], tmp1[H][W], tmp2[H][W], ix[H][W], iy[H][W], ixx[H][W], ixy[H][W], iyy[H][W];
    conv1d_rows(canon, tmp0, kG1_0, 2); conv1d_rows(canon, tmp1, kG1_1, 2); conv1d_rows(canon, tmp2, kG1_2, 2);
    conv1d_cols(tmp1, ix, kG1_0, 2); conv1d_cols(tmp0, iy, kG1_1, 2); conv1d_cols(tmp2, ixx, kG1_0, 2);
    conv1d_cols(tmp1, ixy, kG1_1, 2); conv1d_cols(tmp0, iyy, kG1_2, 2);

    float ridge1[H][W], det1[H][W], ocos1[H][W], osin1[H][W], curv1[H][W];
#if TG_HAS_NEON
    float32x4_t vr1_max = vdupq_n_f32(1e-3f), vg_max = vdupq_n_f32(1e-3f);
    for (int i = 0; i < NPIX; i += 4) {
        float32x4_t gx_v = vld1q_f32(&ix[0][0] + i), gy_v = vld1q_f32(&iy[0][0] + i);
        float32x4_t fxx = vld1q_f32(&ixx[0][0] + i), fxy = vld1q_f32(&ixy[0][0] + i), fyy = vld1q_f32(&iyy[0][0] + i);
        float32x4_t tr = vaddq_f32(fxx, fyy), diff = vsubq_f32(fxx, fyy);
        float32x4_t disc = vsqrtq_f32(vfmaq_n_f32(vfmaq_f32(vdupq_n_f32(1e-8f), diff, diff), vmulq_f32(fxy, fxy), 4.0f));
        float32x4_t lam1 = vmulq_n_f32(vsubq_f32(tr, disc), 0.5f), lam2 = vmulq_n_f32(vaddq_f32(tr, disc), 0.5f);
        float32x4_t rd = vmaxq_f32(vnegq_f32(lam1), vdupq_n_f32(0.0f));
        float32x4_t inv_disc = vdivq_f32(vdupq_n_f32(1.0f), disc);
        vst1q_f32(&ridge1[0][0] + i, rd);
        vst1q_f32(&det1[0][0] + i, vmulq_f32(lam1, lam2));
        vst1q_f32(&ocos1[0][0] + i, vmulq_f32(rd, vmulq_f32(diff, inv_disc)));
        vst1q_f32(&osin1[0][0] + i, vmulq_f32(rd, vmulq_f32(vaddq_f32(fxy, fxy), inv_disc)));
        float32x4_t g2 = vfmaq_f32(vmulq_f32(gx_v, gx_v), gy_v, gy_v);
        float32x4_t g2_eps = vaddq_f32(g2, vdupq_n_f32(1e-12f)), gmag = vsqrtq_f32(g2_eps);
        float32x4_t num = vfmaq_f32(vfmsq_f32(vmulq_f32(vmulq_f32(gx_v, gx_v), fyy), vmulq_n_f32(vmulq_f32(gx_v, gy_v), 2.0f), fxy), vmulq_f32(gy_v, gy_v), fxx);
        float32x4_t den = vaddq_f32(g2, vdupq_n_f32(0.02f));
        float32x4_t ratio = vmulq_n_f32(vdivq_f32(num, vmulq_f32(den, vsqrtq_f32(den))), 0.5f);
        vst1q_f32(&curv1[0][0] + i, vmulq_f32(tg_vtanhq_f32(ratio), vsqrtq_f32(vdivq_f32(g2_eps, vaddq_f32(g2, vdupq_n_f32(0.015f))))));
        vr1_max = vmaxq_f32(vr1_max, rd); vg_max = vmaxq_f32(vg_max, gmag);
    }
    float inv_r1 = 1.0f / vmaxvq_f32(vr1_max), inv_g = 1.0f / vmaxvq_f32(vg_max), two_inv_r1_sq = 2.0f * inv_r1 * inv_r1;
    for (int i = 0; i < NPIX; i += 4) {
        vst1q_f32(ch[8] + i,  vmulq_n_f32(vld1q_f32(&ridge1[0][0] + i), inv_r1));
        vst1q_f32(ch[9] + i,  tg_vtanhq_f32(vmulq_n_f32(vld1q_f32(&det1[0][0] + i), two_inv_r1_sq)));
        vst1q_f32(ch[10] + i, vmulq_n_f32(vld1q_f32(&ocos1[0][0] + i), inv_r1));
        vst1q_f32(ch[11] + i, vmulq_n_f32(vld1q_f32(&osin1[0][0] + i), inv_r1));
        vst1q_f32(ch[12] + i, vmulq_n_f32(vld1q_f32(&ix[0][0] + i), inv_g));
        vst1q_f32(ch[13] + i, vmulq_n_f32(vld1q_f32(&iy[0][0] + i), inv_g));
        vst1q_f32(ch[14] + i, vmulq_n_f32(vld1q_f32(&curv1[0][0] + i), 0.7f));
    }
#else
    float r1_max = 1e-3f, g_max = 1e-3f;
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            float gx_v = ix[r][c], gy_v = iy[r][c], fxx = ixx[r][c], fxy = ixy[r][c], fyy = iyy[r][c];
            float tr = fxx + fyy, diff = fxx - fyy;
            float disc = sqrtf(diff * diff + 4.0f * fxy * fxy + 1e-8f);
            float lam1 = 0.5f * (tr - disc), lam2 = 0.5f * (tr + disc);
            float rd = (-lam1 > 0.0f) ? -lam1 : 0.0f;
            ridge1[r][c] = rd; det1[r][c] = lam1 * lam2;
            ocos1[r][c] = rd * (diff / disc); osin1[r][c] = rd * (2.0f * fxy / disc);
            float g2 = gx_v * gx_v + gy_v * gy_v, gmag = sqrtf(g2 + 1e-12f);
            float num = gx_v * gx_v * fyy - 2.0f * gx_v * gy_v * fxy + gy_v * gy_v * fxx, den = g2 + 0.02f;
            curv1[r][c] = tanhf((num / (den * sqrtf(den))) * 0.5f) * sqrtf((g2 + 1e-12f) / (g2 + 0.015f));
            if (rd > r1_max) r1_max = rd;
            if (gmag > g_max) g_max = gmag;
        }
    }
    float inv_r1 = 1.0f / r1_max, inv_g = 1.0f / g_max, two_inv_r1_sq = 2.0f * inv_r1 * inv_r1;
    for (int i = 0; i < NPIX; ++i) {
        ch[8][i] = (&ridge1[0][0])[i] * inv_r1; ch[9][i] = tanhf((&det1[0][0])[i] * two_inv_r1_sq);
        ch[10][i] = (&ocos1[0][0])[i] * inv_r1; ch[11][i] = (&osin1[0][0])[i] * inv_r1;
        ch[12][i] = (&ix[0][0])[i] * inv_g; ch[13][i] = (&iy[0][0])[i] * inv_g; ch[14][i] = (&curv1[0][0])[i] * 0.7f;
    }
#endif

    conv1d_rows(canon, tmp0, kG2_0, 4); conv1d_rows(canon, tmp1, kG2_1, 4); conv1d_rows(canon, tmp2, kG2_2, 4);
    conv1d_cols(tmp2, ixx, kG2_0, 4); conv1d_cols(tmp1, ixy, kG2_1, 4); conv1d_cols(tmp0, iyy, kG2_2, 4);
    float ridge2[H][W];
#if TG_HAS_NEON
    float32x4_t vr2_max = vdupq_n_f32(1e-3f);
    for (int i = 0; i < NPIX; i += 4) {
        float32x4_t fxx = vld1q_f32(&ixx[0][0] + i), fxy = vld1q_f32(&ixy[0][0] + i), fyy = vld1q_f32(&iyy[0][0] + i);
        float32x4_t tr = vaddq_f32(fxx, fyy), diff = vsubq_f32(fxx, fyy);
        float32x4_t disc = vsqrtq_f32(vfmaq_n_f32(vfmaq_f32(vdupq_n_f32(1e-8f), diff, diff), vmulq_f32(fxy, fxy), 4.0f));
        float32x4_t rd = vmaxq_f32(vmulq_n_f32(vsubq_f32(disc, tr), 0.5f), vdupq_n_f32(0.0f));
        vst1q_f32(&ridge2[0][0] + i, rd);
        vr2_max = vmaxq_f32(vr2_max, rd);
    }
    float inv_r2 = 1.0f / vmaxvq_f32(vr2_max);
    for (int i = 0; i < NPIX; i += 4) vst1q_f32(ch[15] + i, vmulq_n_f32(vld1q_f32(&ridge2[0][0] + i), inv_r2));
#else
    float r2_max = 1e-3f;
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            float tr = ixx[r][c] + iyy[r][c], diff = ixx[r][c] - iyy[r][c];
            float disc = sqrtf(diff * diff + 4.0f * ixy[r][c] * ixy[r][c] + 1e-8f);
            float rd = (0.5f * (disc - tr) > 0.0f) ? 0.5f * (disc - tr) : 0.0f;
            ridge2[r][c] = rd;
            if (rd > r2_max) r2_max = rd;
        }
    }
    float inv_r2 = 1.0f / r2_max;
    for (int i = 0; i < NPIX; ++i) ch[15][i] = (&ridge2[0][0])[i] * inv_r2;
#endif

    float hole_mass = 0.0f, hole_peak = 0.0f, hole_top = 0.0f, hole_bot = 0.0f;
    float hole_my = 0.0f, hole_my2 = 0.0f;
    int hole_peaks_cnt = 0;
    if (include_homology) {
        float hole[H][W];
        compute_dial_persistent_homology(canon, hole);
        for (int r = 0; r < H; ++r) {
            float y = (float)r * inv_half - 1.0f;
            for (int c = 0; c < W; ++c) {
                float hv = hole[r][c];
                ch[16][r * W + c] = hv;
                if (hv > 1e-4f) {
                    hole_mass += hv;
                    if (hv > hole_peak) hole_peak = hv;
                    if (y < 0.0f) hole_top += hv; else hole_bot += hv;
                    hole_my += hv * y; hole_my2 += hv * y * y;
                }
                if (hv > 0.18f && r >= 2 && r < H - 2 && c >= 2 && c < W - 2) {
                    int is_max = 1;
                    for (int dr = -2; dr <= 2 && is_max; ++dr) {
                        for (int dc = -2; dc <= 2; ++dc) {
                            if (dr == 0 && dc == 0) continue;
                            float nh = hole[r + dr][c + dc];
                            if (nh > hv || (nh == hv && (dr < 0 || (dr == 0 && dc < 0)))) { is_max = 0; break; }
                        }
                    }
                    if (is_max) hole_peaks_cnt++;
                }
            }
        }
    } else {
        memset(ch[16], 0, sizeof(float) * NPIX);
    }
    float hole_cy = (hole_mass > 1e-3f) ? (hole_my / hole_mass) : 0.0f;
    float hole_var_y = (hole_mass > 1e-3f) ? (hole_my2 / hole_mass - hole_cy * hole_cy) : 0.0f;
    float hole_sep_y = sqrtf(hole_var_y > 0.0f ? hole_var_y : 0.0f);

    uint8_t fg_mask[H][W], bg_mask[H][W];
    for (int i = 0; i < NPIX; ++i) {
        uint8_t fg = ((&canon[0][0])[i] >= 0.28f) ? 1u : 0u;
        (&fg_mask[0][0])[i] = fg; (&bg_mask[0][0])[i] = (uint8_t)(1u - fg);
    }
    float edt_fg[H][W], edt_bg[H][W];
    edt_2d(fg_mask, edt_fg); edt_2d(bg_mask, edt_bg);

    float r_num = 0.0f, r_den = 0.0f, r_max = 0.0f;
    for (int i = 0; i < NPIX; ++i) {
        float df = (&edt_fg[0][0])[i], rw_val = ch[8][i];
        if (df > r_max) r_max = df;
        if (df > 0.0f && rw_val > 0.35f) { r_num += df * rw_val; r_den += rw_val; }
    }
    float r_stroke = (r_den > 1e-3f) ? (r_num / r_den) : (r_max > 0.5f ? r_max : 1.0f);
    if (r_stroke < 1.0f) r_stroke = 1.0f;
    float inv_r_stroke = 1.0f / r_stroke;
#if TG_HAS_NEON
    for (int i = 0; i < NPIX; i += 4) {
        float32x4_t df = vld1q_f32(&edt_fg[0][0] + i), db = vld1q_f32(&edt_bg[0][0] + i);
        vst1q_f32(ch[17] + i, tg_vtanhq_f32(vmulq_n_f32(vsubq_f32(df, db), 0.333333f)));
        vst1q_f32(ch[18] + i, vmulq_n_f32(vminq_f32(vmaxq_f32(vmulq_n_f32(df, inv_r_stroke), vdupq_n_f32(0.0f)), vdupq_n_f32(1.5f)), 0.666667f));
    }
#else
    for (int i = 0; i < NPIX; ++i) {
        ch[17][i] = tanhf(((&edt_fg[0][0])[i] - (&edt_bg[0][0])[i]) * 0.333333f);
        ch[18][i] = clampf((&edt_fg[0][0])[i] * inv_r_stroke, 0.0f, 1.5f) * 0.666667f;
    }
#endif

    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            float s4 = get_px_zero(canon, r - 1, c) + get_px_zero(canon, r + 1, c) + get_px_zero(canon, r, c - 1) + get_px_zero(canon, r, c + 1);
            float sd = get_px_zero(canon, r - 1, c - 1) + get_px_zero(canon, r - 1, c + 1) + get_px_zero(canon, r + 1, c - 1) + get_px_zero(canon, r + 1, c + 1);
            ch[19][r * W + c] = (canon[r][c] - (0.20f * s4 + 0.05f * sd)) * 2.5f;
        }
    }
#if TG_HAS_NEON
    for (int i = 0; i < NPIX; i += 4) vst1q_f32(ch[19] + i, tg_vtanhq_f32(vld1q_f32(ch[19] + i)));
#else
    for (int i = 0; i < NPIX; ++i) ch[19][i] = tanhf(ch[19][i]);
#endif

    float cm00 = 0.0f, c_mu20 = 0.0f, c_mu02 = 0.0f, m30 = 0.0f, m03 = 0.0f;
    float mean_r2 = 0.0f, center_m = 0.0f, top_m = 0.0f, left_m = 0.0f, tv = 0.0f;
    for (int r = 0; r < H; ++r) {
        float y = (float)r * inv_half - 1.0f, y2 = y * y, y3 = y2 * y;
        for (int c = 0; c < W; ++c) {
            float v = canon[r][c], x = (float)c * inv_half - 1.0f, x2 = x * x;
            cm00 += v; c_mu20 += v * x2; c_mu02 += v * y2; m30 += v * x2 * x; m03 += v * y3; mean_r2 += v * (x2 + y2);
            if ((unsigned)(r - 11) < 6u && (unsigned)(c - 11) < 6u) center_m += v;
            if (r < 14) top_m += v;
            if (c < 14) left_m += v;
            if (c + 1 < W) tv += fabsf(canon[r][c + 1] - v);
            if (r + 1 < H) tv += fabsf(canon[r + 1][c] - v);
        }
    }
    if (cm00 < 1e-4f) cm00 = 1e-4f;
    float c_sx = sqrtf((c_mu20 / cm00) > 1e-4f ? (c_mu20 / cm00) : 1e-4f);
    float c_sy = sqrtf((c_mu02 / cm00) > 1e-4f ? (c_mu02 / cm00) : 1e-4f);

    out_inv[0]  = logf((std_x + 0.02f) / (std_y + 0.02f));
    out_inv[1]  = clampf((m30 / cm00) / (c_sx * c_sx * c_sx + 1e-3f), -3.0f, 3.0f);
    out_inv[2]  = clampf((m03 / cm00) / (c_sy * c_sy * c_sy + 1e-3f), -3.0f, 3.0f);
    out_inv[3]  = mean_r2 / cm00;
    out_inv[4]  = center_m / 36.0f;
    out_inv[5]  = logf(clampf((tv * tv) / (4.0f * M_PI * cm00 + 1e-2f), 1.0f, 1e6f)) / 5.0f;
    out_inv[6]  = (top_m / cm00) - 0.5f;
    out_inv[7]  = (left_m / cm00) - 0.5f;
    out_inv[8]  = logf(1.0f + loop_sum) * 0.25f;
    out_inv[9]  = (loop_top_sum - loop_bot_sum) / (loop_sum + 1.0f);
    out_inv[10] = include_homology ? hole_peak : bot_shear;
    out_inv[11] = include_homology ? (logf(1.0f + hole_mass) * 0.25f) : (raw_shear - eff_raw_shear);
    out_inv[12] = include_homology ? ((hole_top - hole_bot) / (hole_mass + 0.25f)) : bot_shear;
    out_inv[13] = include_homology ? hole_sep_y : 0.0f;
    out_inv[14] = include_homology ? (clampf((float)hole_peaks_cnt, 0.0f, 3.0f) * 0.5f) : 0.0f;
    out_inv[15] = logf(r_stroke + 0.5f) - 0.7f;

    return TG_OK;
}

typedef struct {
    const float *raw_imgs;
    int start_i, end_i;
    float deskew_strength;
    int canon_mode, include_homology, aug_active;
    const float *aug_params;
    float *out_fields, *out_inv;
    int32_t *out_status;
} TgBatchArg;

static void *tg_batch_worker(void *arg) {
    TgBatchArg *a = (TgBatchArg *)arg;
    for (int i = a->start_i; i < a->end_i; ++i) {
        const float *ap = (a->aug_active && a->aug_params != NULL) ? (a->aug_params + (size_t)i * 40) : NULL;
        int rc = tg_extract_single(
            a->raw_imgs + (size_t)i * NPIX, a->deskew_strength, a->canon_mode,
            a->include_homology, a->aug_active, ap,
            a->out_fields + (size_t)i * (TG_N_CH * NPIX),
            a->out_inv + (size_t)i * TG_N_INV
        );
        if (a->out_status != NULL) a->out_status[i] = rc;
    }
    return NULL;
}

void tg_extract_batch(
    const float *raw_imgs, int N, int num_threads,
    float deskew_strength, int canon_mode, int include_homology,
    int aug_active, const float *aug_params,
    float *out_fields, float *out_inv, int32_t *out_status
) {
#if TG_HAS_PTHREADS
    if (num_threads <= 1 || N < 64) {
        TgBatchArg a = {raw_imgs, 0, N, deskew_strength, canon_mode, include_homology, aug_active, aug_params, out_fields, out_inv, out_status};
        tg_batch_worker(&a);
        return;
    }
    int nt = num_threads > 8 ? 8 : num_threads;
    pthread_t tids[8];
    TgBatchArg args[8];
    int chunk = (N + nt - 1) / nt, actual_t = 0;
    for (int t = 0; t < nt; ++t) {
        int s = t * chunk, e = s + chunk;
        if (s >= N) break;
        if (e > N) e = N;
        args[t] = (TgBatchArg){raw_imgs, s, e, deskew_strength, canon_mode, include_homology, aug_active, aug_params, out_fields, out_inv, out_status};
        pthread_create(&tids[t], NULL, tg_batch_worker, &args[t]);
        actual_t++;
    }
    for (int t = 0; t < actual_t; ++t) pthread_join(tids[t], NULL);
#else
    (void)num_threads;
    TgBatchArg a = {raw_imgs, 0, N, deskew_strength, canon_mode, include_homology, aug_active, aug_params, out_fields, out_inv, out_status};
    tg_batch_worker(&a);
#endif
}

/* =========================================================================
 * 2. Native Fail-Closed C99 Binary Unpackers (TGI4R002 & TGN4G032/TGN4G064)
 * ========================================================================= */

/*
 * Unpack an TGI4R002 (INT4 per-row + FP16) or TGN4G032 / TGN4G064 (NormalFloat4 + FP16)
 * binary blob directly in C99 into `out_arena`.
 *   entry_kinds[e] : 0 = 4-bit quantized weight matrix [rows, cols], 1 = FP16 vector [rows * cols]
 *   entry_rows[e]  : rows (used by per-row INT4; for NF4 n_w = rows * cols)
 *   entry_cols[e]  : cols
 * Returns total floats written (> 0) on exact verified unpack, or TG_ERR_BAD_WEIGHT_BLOB (-1) on any fault.
 */
int tg_unpack_weight_blob_c99(
    const uint8_t *blob,
    int blob_len,
    int n_entries,
    const int32_t *entry_kinds,
    const int32_t *entry_rows,
    const int32_t *entry_cols,
    float *out_arena
) {
    if (blob == NULL || out_arena == NULL || blob_len < 16 || n_entries <= 0) {
        return TG_ERR_BAD_WEIGHT_BLOB;
    }
    int is_int4 = (memcmp(blob, "TGI4R002", 8) == 0);
    int is_nf32 = (memcmp(blob, "TGN4G032", 8) == 0);
    int is_nf64 = (memcmp(blob, "TGN4G064", 8) == 0);
    if (!is_int4 && !is_nf32 && !is_nf64) {
        return TG_ERR_BAD_WEIGHT_BLOB;
    }
    uint32_t hdr_params = read_u32_le(blob + 8);
    uint32_t hdr_bytes  = read_u32_le(blob + 12);
    if (hdr_bytes != (uint32_t)blob_len) {
        return TG_ERR_BAD_WEIGHT_BLOB;
    }

    int group_size = is_nf64 ? 64 : 32;
    int pos = 16;
    int out_pos = 0;

    for (int e = 0; e < n_entries; ++e) {
        int kind = entry_kinds[e];
        int rows = entry_rows[e];
        int cols = entry_cols[e];
        int n_el = rows * cols;
        if (rows <= 0 || cols <= 0 || n_el <= 0) return TG_ERR_BAD_WEIGHT_BLOB;

        if (kind == 1) {
            if (pos + n_el * 2 > blob_len) return TG_ERR_BAD_WEIGHT_BLOB;
            for (int i = 0; i < n_el; ++i) {
                float v = fp16_to_fp32(read_u16_le(blob + pos + i * 2));
                if (!isfinite(v)) return TG_ERR_BAD_WEIGHT_BLOB;
                out_arena[out_pos++] = v;
            }
            pos += n_el * 2;
        } else if (is_int4) {
            int n_bytes = (n_el + 1) / 2;
            if (pos + rows * 2 + n_bytes > blob_len) return TG_ERR_BAD_WEIGHT_BLOB;
            const uint8_t *sc_ptr = blob + pos;
            const uint8_t *pk_ptr = blob + pos + rows * 2;
            for (int r = 0; r < rows; ++r) {
                float sc = fp16_to_fp32(read_u16_le(sc_ptr + r * 2));
                if (!isfinite(sc)) return TG_ERR_BAD_WEIGHT_BLOB;
                for (int c = 0; c < cols; ++c) {
                    int idx = r * cols + c;
                    uint8_t byte = pk_ptr[idx >> 1];
                    int nib = (idx & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
                    out_arena[out_pos++] = (float)(nib - 8) * sc;
                }
            }
            pos += rows * 2 + n_bytes;
        } else {
            int n_groups = (n_el + group_size - 1) / group_size;
            int n_bytes = (n_el + 1) / 2;
            if (pos + n_groups * 2 + n_bytes > blob_len) return TG_ERR_BAD_WEIGHT_BLOB;
            const uint8_t *sc_ptr = blob + pos;
            const uint8_t *pk_ptr = blob + pos + n_groups * 2;
            for (int i = 0; i < n_el; ++i) {
                int g = i / group_size;
                float sc = fp16_to_fp32(read_u16_le(sc_ptr + g * 2));
                if (!isfinite(sc)) return TG_ERR_BAD_WEIGHT_BLOB;
                if (sc < 1e-7f) sc = 1e-7f;
                uint8_t byte = pk_ptr[i >> 1];
                int nib = (i & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
                out_arena[out_pos++] = kNF4Levels[nib] * sc;
            }
            pos += n_groups * 2 + n_bytes;
        }
    }

    if (pos != blob_len || (uint32_t)out_pos != hdr_params) {
        return TG_ERR_BAD_WEIGHT_BLOB;
    }
    return out_pos;
}

/* =========================================================================
 * 3. Fast Pure-C99 Neural Primitives (Apple AMX / ARM64 NEON / Portable C99)
 * ========================================================================= */

static TG_NOINLINE void tg_im2col_fast(
    const float * TG_RESTRICT in, float * TG_RESTRICT col,
    int Cin, int Sin, int K, int stride, int pad
) {
    int Sout = (Sin + 2 * pad - K) / stride + 1;
    int HW_out = Sout * Sout, SS_in = Sin * Sin;
    float * TG_RESTRICT dst = col;
    if (stride == 1 && pad == 0) {
        for (int ic = 0; ic < Cin; ++ic) {
            const float *ip = in + ic * SS_in;
            for (int kr = 0; kr < K; ++kr)
                for (int kc = 0; kc < K; ++kc, dst += HW_out)
                    for (int r = 0; r < Sout; ++r)
                        memcpy(dst + r * Sout, ip + (r + kr) * Sin + kc, sizeof(float) * (size_t)Sout);
        }
        return;
    }
    if (stride == 1) {
        for (int ic = 0; ic < Cin; ++ic) {
            const float *ip = in + ic * SS_in;
            for (int kr = 0; kr < K; ++kr) {
                for (int kc = 0; kc < K; ++kc, dst += HW_out) {
                    int cl = pad - kc; if (cl < 0) cl = 0;
                    int cr = Sout - (kc - pad); if (cr > Sout) cr = Sout;
                    int clen = cr - cl, ic0 = cl + kc - pad;
                    for (int r = 0; r < Sout; ++r) {
                        float *rd = dst + r * Sout;
                        int rr = r + kr - pad;
                        if ((unsigned)rr >= (unsigned)Sin) memset(rd, 0, sizeof(float) * (size_t)Sout);
                        else {
                            if (cl > 0) memset(rd, 0, sizeof(float) * (size_t)cl);
                            if (clen > 0) memcpy(rd + cl, ip + rr * Sin + ic0, sizeof(float) * (size_t)clen);
                            if (cr < Sout) memset(rd + cr, 0, sizeof(float) * (size_t)(Sout - cr));
                        }
                    }
                }
            }
        }
        return;
    }
    for (int ic = 0; ic < Cin; ++ic) {
        const float *ip = in + ic * SS_in;
        for (int kr = 0; kr < K; ++kr)
            for (int kc = 0; kc < K; ++kc, dst += HW_out)
                for (int r = 0; r < Sout; ++r) {
                    float *rd = dst + r * Sout;
                    int rr = r * stride + kr - pad;
                    if ((unsigned)rr >= (unsigned)Sin) memset(rd, 0, sizeof(float) * (size_t)Sout);
                    else {
                        const float *rp = ip + rr * Sin;
                        for (int c = 0; c < Sout; ++c) {
                            int cc = c * stride + kc - pad;
                            rd[c] = ((unsigned)cc < (unsigned)Sin) ? rp[cc] : 0.0f;
                        }
                    }
                }
    }
}

static TG_NOINLINE void tg_conv3x3_valid_neon(
    const float * TG_RESTRICT in, const float * TG_RESTRICT w, float * TG_RESTRICT out,
    int Cin, int Cout, int Sin
) {
    int Sout = Sin - 2, SS_in = Sin * Sin, SS_out = Sout * Sout;
    memset(out, 0, sizeof(float) * (size_t)(Cout * SS_out));
#if TG_HAS_NEON
    for (int oc = 0; oc + 4 <= Cout; oc += 4) {
        float * TG_RESTRICT op0 = out + (oc + 0) * SS_out, * TG_RESTRICT op1 = out + (oc + 1) * SS_out;
        float * TG_RESTRICT op2 = out + (oc + 2) * SS_out, * TG_RESTRICT op3 = out + (oc + 3) * SS_out;
        for (int ic = 0; ic < Cin; ++ic) {
            const float * TG_RESTRICT ip = in + ic * SS_in;
            const float *k0 = w + ((oc + 0) * Cin + ic) * 9, *k1 = w + ((oc + 1) * Cin + ic) * 9;
            const float *k2 = w + ((oc + 2) * Cin + ic) * 9, *k3 = w + ((oc + 3) * Cin + ic) * 9;
            for (int r = 0; r < Sout; ++r) {
                const float * TG_RESTRICT r0 = ip + r * Sin, * TG_RESTRICT r1 = r0 + Sin, * TG_RESTRICT r2 = r1 + Sin;
                float * TG_RESTRICT o0 = op0 + r * Sout, * TG_RESTRICT o1 = op1 + r * Sout;
                float * TG_RESTRICT o2 = op2 + r * Sout, * TG_RESTRICT o3 = op3 + r * Sout;
                int c = 0;
                for (; c + 4 <= Sout; c += 4) {
                    float32x4_t x0 = vld1q_f32(r0 + c), x1 = vld1q_f32(r0 + c + 1), x2 = vld1q_f32(r0 + c + 2);
                    float32x4_t x3 = vld1q_f32(r1 + c), x4 = vld1q_f32(r1 + c + 1), x5 = vld1q_f32(r1 + c + 2);
                    float32x4_t x6 = vld1q_f32(r2 + c), x7 = vld1q_f32(r2 + c + 1), x8 = vld1q_f32(r2 + c + 2);
                    #define TG_ACC9(optr, kp) do { \
                        float32x4_t acc = vld1q_f32((optr) + c); \
                        acc = vfmaq_n_f32(acc, x0, (kp)[0]); acc = vfmaq_n_f32(acc, x1, (kp)[1]); acc = vfmaq_n_f32(acc, x2, (kp)[2]); \
                        acc = vfmaq_n_f32(acc, x3, (kp)[3]); acc = vfmaq_n_f32(acc, x4, (kp)[4]); acc = vfmaq_n_f32(acc, x5, (kp)[5]); \
                        acc = vfmaq_n_f32(acc, x6, (kp)[6]); acc = vfmaq_n_f32(acc, x7, (kp)[7]); acc = vfmaq_n_f32(acc, x8, (kp)[8]); \
                        vst1q_f32((optr) + c, acc); \
                    } while (0)
                    TG_ACC9(o0, k0); TG_ACC9(o1, k1); TG_ACC9(o2, k2); TG_ACC9(o3, k3);
                    #undef TG_ACC9
                }
                for (; c < Sout; ++c) {
                    float x0=r0[c], x1=r0[c+1], x2=r0[c+2], x3=r1[c], x4=r1[c+1], x5=r1[c+2], x6=r2[c], x7=r2[c+1], x8=r2[c+2];
                    o0[c] += k0[0]*x0+k0[1]*x1+k0[2]*x2+k0[3]*x3+k0[4]*x4+k0[5]*x5+k0[6]*x6+k0[7]*x7+k0[8]*x8;
                    o1[c] += k1[0]*x0+k1[1]*x1+k1[2]*x2+k1[3]*x3+k1[4]*x4+k1[5]*x5+k1[6]*x6+k1[7]*x7+k1[8]*x8;
                    o2[c] += k2[0]*x0+k2[1]*x1+k2[2]*x2+k2[3]*x3+k2[4]*x4+k2[5]*x5+k2[6]*x6+k2[7]*x7+k2[8]*x8;
                    o3[c] += k3[0]*x0+k3[1]*x1+k3[2]*x2+k3[3]*x3+k3[4]*x4+k3[5]*x5+k3[6]*x6+k3[7]*x7+k3[8]*x8;
                }
            }
        }
    }
#else
    for (int oc = 0; oc < Cout; ++oc) {
        float * TG_RESTRICT op = out + oc * SS_out;
        for (int ic = 0; ic < Cin; ++ic) {
            const float *ip = in + ic * SS_in, *k = w + (oc * Cin + ic) * 9;
            for (int r = 0; r < Sout; ++r) {
                const float *r0 = ip + r * Sin, *r1 = r0 + Sin, *r2 = r1 + Sin;
                for (int c = 0; c < Sout; ++c)
                    op[r * Sout + c] += k[0]*r0[c]+k[1]*r0[c+1]+k[2]*r0[c+2]+k[3]*r1[c]+k[4]*r1[c+1]+k[5]*r1[c+2]+k[6]*r2[c]+k[7]*r2[c+1]+k[8]*r2[c+2];
            }
        }
    }
#endif
}

/* L1-hot single-channel 30x30 pad (3.6 KB vs 72 KB -> zero stack probe!) + pinned register weights */
static TG_NOINLINE void tg_conv3x3_s2p1_neon(
    const float * TG_RESTRICT in, const float * TG_RESTRICT w, float * TG_RESTRICT out,
    int Cin, int Cout, int Sin
) {
    int P = Sin + 2, Sout = Sin / 2, SS_in = Sin * Sin, SS_out = Sout * Sout;
    memset(out, 0, sizeof(float) * (size_t)(Cout * SS_out));
    float pad1[30 * 30];
    memset(pad1, 0, sizeof(float) * (size_t)(P * P));
#if TG_HAS_NEON
    for (int ic = 0; ic < Cin; ++ic) {
        const float *ip = in + ic * SS_in;
        for (int r = 0; r < Sin; ++r) {
            memcpy(pad1 + (r + 1) * P + 1, ip + r * Sin, sizeof(float) * (size_t)Sin);
        }
        for (int oc = 0; oc + 4 <= Cout; oc += 4) {
            float * TG_RESTRICT op0 = out + (oc + 0) * SS_out, * TG_RESTRICT op1 = out + (oc + 1) * SS_out;
            float * TG_RESTRICT op2 = out + (oc + 2) * SS_out, * TG_RESTRICT op3 = out + (oc + 3) * SS_out;
            const float *k0 = w + ((oc + 0) * Cin + ic) * 9, *k1 = w + ((oc + 1) * Cin + ic) * 9;
            const float *k2 = w + ((oc + 2) * Cin + ic) * 9, *k3 = w + ((oc + 3) * Cin + ic) * 9;
            for (int r = 0; r < Sout; ++r) {
                const float *r0 = pad1 + (2 * r) * P, *r1 = r0 + P, *r2 = r1 + P;
                float * TG_RESTRICT o0 = op0 + r * Sout, * TG_RESTRICT o1 = op1 + r * Sout;
                float * TG_RESTRICT o2 = op2 + r * Sout, * TG_RESTRICT o3 = op3 + r * Sout;
                int c = 0;
                for (; c + 4 <= Sout; c += 4) {
                    int pc = 2 * c;
                    float32x4x2_t a0 = vld2q_f32(r0 + pc), a1 = vld2q_f32(r1 + pc), a2 = vld2q_f32(r2 + pc);
                    float32x4_t b0 = vsetq_lane_f32(r0[pc + 8], vextq_f32(a0.val[0], a0.val[0], 1), 3);
                    float32x4_t b1 = vsetq_lane_f32(r1[pc + 8], vextq_f32(a1.val[0], a1.val[0], 1), 3);
                    float32x4_t b2 = vsetq_lane_f32(r2[pc + 8], vextq_f32(a2.val[0], a2.val[0], 1), 3);
                    #define ACC_S2(optr, kp) do { \
                        float32x4_t acc = vld1q_f32((optr) + c); \
                        acc = vfmaq_n_f32(acc, a0.val[0], (kp)[0]); acc = vfmaq_n_f32(acc, a0.val[1], (kp)[1]); acc = vfmaq_n_f32(acc, b0, (kp)[2]); \
                        acc = vfmaq_n_f32(acc, a1.val[0], (kp)[3]); acc = vfmaq_n_f32(acc, a1.val[1], (kp)[4]); acc = vfmaq_n_f32(acc, b1, (kp)[5]); \
                        acc = vfmaq_n_f32(acc, a2.val[0], (kp)[6]); acc = vfmaq_n_f32(acc, a2.val[1], (kp)[7]); acc = vfmaq_n_f32(acc, b2, (kp)[8]); \
                        vst1q_f32((optr) + c, acc); \
                    } while (0)
                    ACC_S2(o0, k0); ACC_S2(o1, k1); ACC_S2(o2, k2); ACC_S2(o3, k3);
                    #undef ACC_S2
                }
                for (; c < Sout; ++c) {
                    int pc = 2 * c;
                    float x0=r0[pc], x1=r0[pc+1], x2=r0[pc+2], x3=r1[pc], x4=r1[pc+1], x5=r1[pc+2], x6=r2[pc], x7=r2[pc+1], x8=r2[pc+2];
                    o0[c] += k0[0]*x0+k0[1]*x1+k0[2]*x2+k0[3]*x3+k0[4]*x4+k0[5]*x5+k0[6]*x6+k0[7]*x7+k0[8]*x8;
                    o1[c] += k1[0]*x0+k1[1]*x1+k1[2]*x2+k1[3]*x3+k1[4]*x4+k1[5]*x5+k1[6]*x6+k1[7]*x7+k1[8]*x8;
                    o2[c] += k2[0]*x0+k2[1]*x1+k2[2]*x2+k2[3]*x3+k2[4]*x4+k2[5]*x5+k2[6]*x6+k2[7]*x7+k2[8]*x8;
                    o3[c] += k3[0]*x0+k3[1]*x1+k3[2]*x2+k3[3]*x3+k3[4]*x4+k3[5]*x5+k3[6]*x6+k3[7]*x7+k3[8]*x8;
                }
            }
        }
    }
#else
    for (int ic = 0; ic < Cin; ++ic) {
        const float *ip = in + ic * SS_in;
        for (int r = 0; r < Sin; ++r) memcpy(pad1 + (r + 1) * P + 1, ip + r * Sin, sizeof(float) * (size_t)Sin);
        for (int oc = 0; oc < Cout; ++oc) {
            float * TG_RESTRICT op = out + oc * SS_out;
            const float *k = w + (oc * Cin + ic) * 9;
            for (int r = 0; r < Sout; ++r) {
                const float *r0 = pad1 + (2 * r) * P, *r1 = r0 + P, *r2 = r1 + P;
                for (int c = 0; c < Sout; ++c) {
                    int pc = 2 * c;
                    op[r * Sout + c] += k[0]*r0[pc]+k[1]*r0[pc+1]+k[2]*r0[pc+2]+k[3]*r1[pc]+k[4]*r1[pc+1]+k[5]*r1[pc+2]+k[6]*r2[pc]+k[7]*r2[pc+1]+k[8]*r2[pc+2];
                }
            }
        }
    }
#endif
}

/* L1-hot single-channel pad=1 stride=1 K=3 NEON conv (for Pure c0 & S2 k=3 c0: eliminates cblas_sgemm!) */
static TG_NOINLINE void tg_conv3x3_s1p1_neon(
    const float * TG_RESTRICT in, const float * TG_RESTRICT w, float * TG_RESTRICT out,
    int Cin, int Cout, int Sin
) {
    int P = Sin + 2, SS_in = Sin * Sin;
    float pad1[30 * 30];
    memset(pad1, 0, sizeof(float) * (size_t)(P * P));
    memset(out, 0, sizeof(float) * (size_t)(Cout * SS_in));
#if TG_HAS_NEON
    for (int ic = 0; ic < Cin; ++ic) {
        const float *ip = in + ic * SS_in;
        for (int r = 0; r < Sin; ++r) memcpy(pad1 + (r + 1) * P + 1, ip + r * Sin, sizeof(float) * (size_t)Sin);
        for (int oc = 0; oc + 4 <= Cout; oc += 4) {
            float * TG_RESTRICT op0 = out + (oc + 0) * SS_in, * TG_RESTRICT op1 = out + (oc + 1) * SS_in;
            float * TG_RESTRICT op2 = out + (oc + 2) * SS_in, * TG_RESTRICT op3 = out + (oc + 3) * SS_in;
            const float *k0 = w + ((oc + 0) * Cin + ic) * 9, *k1 = w + ((oc + 1) * Cin + ic) * 9;
            const float *k2 = w + ((oc + 2) * Cin + ic) * 9, *k3 = w + ((oc + 3) * Cin + ic) * 9;
            for (int r = 0; r < Sin; ++r) {
                const float *r0 = pad1 + r * P, *r1 = r0 + P, *r2 = r1 + P;
                float * TG_RESTRICT o0 = op0 + r * Sin, * TG_RESTRICT o1 = op1 + r * Sin;
                float * TG_RESTRICT o2 = op2 + r * Sin, * TG_RESTRICT o3 = op3 + r * Sin;
                for (int c = 0; c + 4 <= Sin; c += 4) {
                    float32x4_t x0=vld1q_f32(r0+c), x1=vld1q_f32(r0+c+1), x2=vld1q_f32(r0+c+2);
                    float32x4_t x3=vld1q_f32(r1+c), x4=vld1q_f32(r1+c+1), x5=vld1q_f32(r1+c+2);
                    float32x4_t x6=vld1q_f32(r2+c), x7=vld1q_f32(r2+c+1), x8=vld1q_f32(r2+c+2);
                    #define ACC_P1(optr, kp) do { \
                        float32x4_t acc = vld1q_f32((optr) + c); \
                        acc = vfmaq_n_f32(acc, x0, (kp)[0]); acc = vfmaq_n_f32(acc, x1, (kp)[1]); acc = vfmaq_n_f32(acc, x2, (kp)[2]); \
                        acc = vfmaq_n_f32(acc, x3, (kp)[3]); acc = vfmaq_n_f32(acc, x4, (kp)[4]); acc = vfmaq_n_f32(acc, x5, (kp)[5]); \
                        acc = vfmaq_n_f32(acc, x6, (kp)[6]); acc = vfmaq_n_f32(acc, x7, (kp)[7]); acc = vfmaq_n_f32(acc, x8, (kp)[8]); \
                        vst1q_f32((optr) + c, acc); \
                    } while (0)
                    ACC_P1(o0, k0); ACC_P1(o1, k1); ACC_P1(o2, k2); ACC_P1(o3, k3);
                    #undef ACC_P1
                }
            }
        }
    }
#else
    for (int ic = 0; ic < Cin; ++ic) {
        const float *ip = in + ic * SS_in;
        for (int r = 0; r < Sin; ++r) memcpy(pad1 + (r + 1) * P + 1, ip + r * Sin, sizeof(float) * (size_t)Sin);
        for (int oc = 0; oc < Cout; ++oc) {
            float * TG_RESTRICT op = out + oc * SS_in;
            const float *k = w + (oc * Cin + ic) * 9;
            for (int r = 0; r < Sin; ++r) {
                const float *r0 = pad1 + r * P, *r1 = r0 + P, *r2 = r1 + P;
                for (int c = 0; c < Sin; ++c) {
                    op[r * Sin + c] += k[0]*r0[c]+k[1]*r0[c+1]+k[2]*r0[c+2]+k[3]*r1[c]+k[4]*r1[c+1]+k[5]*r1[c+2]+k[6]*r2[c]+k[7]*r2[c+1]+k[8]*r2[c+2];
                }
            }
        }
    }
#endif
}

static TG_NOINLINE void tg_conv2d_nchw(
    const float * TG_RESTRICT in,
    const float * TG_RESTRICT w,
    float * TG_RESTRICT out,
    float * TG_RESTRICT col_scratch, /* >= Cin * K * K * Sout * Sout floats */
    int Cin, int Cout, int Sin, int K, int stride, int pad
) {
    if (K == 3 && stride == 1 && pad == 1 && Sin == 28 && (Cout & 3) == 0) {
        tg_conv3x3_s1p1_neon(in, w, out, Cin, Cout, Sin);
        return;
    }
    if (K == 3 && stride == 1 && pad == 0 && (Cout & 3) == 0) {
        tg_conv3x3_valid_neon(in, w, out, Cin, Cout, Sin);
        return;
    }
    if (K == 3 && stride == 2 && pad == 1 && (Cout & 3) == 0) {
        tg_conv3x3_s2p1_neon(in, w, out, Cin, Cout, Sin);
        return;
    }
    int Sout = (Sin + 2 * pad - K) / stride + 1;
    int HW_out = Sout * Sout;
    int Kdim = Cin * K * K;
    tg_im2col_fast(in, col_scratch, Cin, Sin, K, stride, pad);
#if TG_HAS_ACCELERATE
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                Cout, HW_out, Kdim, 1.0f, w, Kdim, col_scratch, HW_out, 0.0f, out, HW_out);
#elif TG_HAS_NEON
    for (int oc = 0; oc < Cout; ++oc) {
        const float * TG_RESTRICT wk = w + oc * Kdim;
        float * TG_RESTRICT op = out + oc * HW_out;
        memset(op, 0, sizeof(float) * (size_t)HW_out);
        for (int k = 0; k < Kdim; ++k) {
            float wv = wk[k];
            const float * TG_RESTRICT cp = col_scratch + k * HW_out;
            int p = 0;
            for (; p + 3 < HW_out; p += 4) vst1q_f32(op + p, vfmaq_n_f32(vld1q_f32(op + p), vld1q_f32(cp + p), wv));
            for (; p < HW_out; ++p) op[p] += cp[p] * wv;
        }
    }
#else
    for (int oc = 0; oc < Cout; ++oc) {
        const float * TG_RESTRICT wk = w + oc * Kdim;
        float * TG_RESTRICT op = out + oc * HW_out;
        memset(op, 0, sizeof(float) * (size_t)HW_out);
        for (int k = 0; k < Kdim; ++k) {
            float wv = wk[k];
            const float * TG_RESTRICT cp = col_scratch + k * HW_out;
            for (int p = 0; p < HW_out; ++p) op[p] += cp[p] * wv;
        }
    }
#endif
}

static TG_NOINLINE void tg_groupnorm_silu(
    float * TG_RESTRICT x, int C, int HW, int G,
    const float * TG_RESTRICT gw, const float * TG_RESTRICT gb
) {
    int cpg = C / G, gsize = cpg * HW;
    for (int g = 0; g < G; ++g) {
        float *gp = x + g * gsize;
        float mean = 0.0f, var = 0.0f;
#if TG_HAS_NEON
        float32x4_t vsum = vdupq_n_f32(0.0f);
        int i = 0;
        for (; i + 3 < gsize; i += 4) vsum = vaddq_f32(vsum, vld1q_f32(gp + i));
        mean = vaddvq_f32(vsum);
        for (; i < gsize; ++i) mean += gp[i];
        mean /= (float)gsize;
        float32x4_t vmean = vdupq_n_f32(mean), vvar = vdupq_n_f32(0.0f);
        for (i = 0; i + 3 < gsize; i += 4) { float32x4_t d = vsubq_f32(vld1q_f32(gp + i), vmean); vvar = vfmaq_f32(vvar, d, d); }
        var = vaddvq_f32(vvar);
        for (; i < gsize; ++i) { float d = gp[i] - mean; var += d * d; }
#else
        for (int i = 0; i < gsize; ++i) mean += gp[i];
        mean /= (float)gsize;
        for (int i = 0; i < gsize; ++i) { float d = gp[i] - mean; var += d * d; }
#endif
        float inv_std = 1.0f / sqrtf(var / (float)gsize + 1e-5f);
        for (int lc = 0; lc < cpg; ++lc) {
            int c = g * cpg + lc;
            float sc = gw[c] * inv_std, bi = gb[c] - mean * sc;
            float *cp = x + c * HW;
#if TG_HAS_NEON
            float32x4_t vbi = vdupq_n_f32(bi);
            int j = 0;
            for (; j + 3 < HW; j += 4) vst1q_f32(cp + j, tg_vsiluq_f32(vfmaq_n_f32(vbi, vld1q_f32(cp + j), sc)));
            for (; j < HW; ++j) cp[j] = siluf(cp[j] * sc + bi);
#else
            for (int j = 0; j < HW; ++j) cp[j] = siluf(cp[j] * sc + bi);
#endif
        }
    }
}

static void tg_pool2x2(const float * TG_RESTRICT in, float * TG_RESTRICT out, int C, int Sin, int mixed) {
    int Sout = Sin / 2;
    for (int c = 0; c < C; ++c) {
        const float *ic = in + c * Sin * Sin;
        float *oc = out + c * Sout * Sout;
        for (int r = 0; r < Sout; ++r) {
            const float *r0 = ic + (2 * r) * Sin, *r1 = r0 + Sin;
            for (int col = 0; col < Sout; ++col) {
                int c2 = 2 * col;
                float v00 = r0[c2], v01 = r0[c2 + 1], v10 = r1[c2], v11 = r1[c2 + 1];
                float a = v00 > v01 ? v00 : v01, b = v10 > v11 ? v10 : v11;
                float mx = a > b ? a : b;
                oc[r * Sout + col] = mixed ? (0.5f * (mx + 0.25f * (v00 + v01 + v10 + v11))) : mx;
            }
        }
    }
}

static void tg_append_coords(float *dst, int S) {
    float denom = (float)(S - 1);
    for (int r = 0; r < S; ++r) {
        float gy = -1.0f + 2.0f * (float)r / denom;
        for (int c = 0; c < S; ++c) {
            dst[r * S + c] = -1.0f + 2.0f * (float)c / denom;
            dst[S * S + r * S + c] = gy;
        }
    }
}

static void tg_dw_cap_ln_silu(
    const float * TG_RESTRICT in, int Cin, int Kcap,
    const float * TG_RESTRICT cap_w, const float * TG_RESTRICT cap_b,
    const float * TG_RESTRICT ln_w, const float * TG_RESTRICT ln_b,
    float * TG_RESTRICT out_cap
) {
    int Cout = 2 * Cin, KK = Kcap * Kcap;
    float cap[128];
    float mean = 0.0f;
    for (int oc = 0; oc < Cout; ++oc) {
        const float *ip = in + (oc / 2) * KK;
        const float *kp = cap_w + oc * KK;
        float acc = cap_b[oc];
        for (int i = 0; i < KK; ++i) acc += kp[i] * ip[i];
        cap[oc] = acc;
        mean += acc;
    }
    mean /= (float)Cout;
    float var = 0.0f;
    for (int i = 0; i < Cout; ++i) { float d = cap[i] - mean; var += d * d; }
    float inv_std = 1.0f / sqrtf(var / (float)Cout + 1e-5f);
    for (int i = 0; i < Cout; ++i) {
        out_cap[i] = siluf((cap[i] - mean) * inv_std * ln_w[i] + ln_b[i]);
    }
}

static void tg_linear(const float * TG_RESTRICT x, int Din, int Dout, const float * TG_RESTRICT w, const float * TG_RESTRICT b, float * TG_RESTRICT out) {
    for (int j = 0; j < Dout; ++j) {
        const float *wj = w + j * Din;
        float acc = b ? b[j] : 0.0f;
#if TG_HAS_NEON
        float32x4_t s = vdupq_n_f32(0.0f);
        int i = 0;
        for (; i + 3 < Din; i += 4) s = vfmaq_f32(s, vld1q_f32(wj + i), vld1q_f32(x + i));
        acc += vaddvq_f32(s);
        for (; i < Din; ++i) acc += wj[i] * x[i];
#else
        for (int i = 0; i < Din; ++i) acc += wj[i] * x[i];
#endif
        out[j] = acc;
    }
}

/* =========================================================================
 * 4. Pure-C99 Forward Kernels for Pure, S1, S2, and Gated Multi-View Cascade
 * ========================================================================= */

/*
 * Tardigrade-Pure C99 forward pass (0 B geometry frontend):
 *   mode_flags == 0 : legacy 6,646 B TardigradePureMicro (MaxPool1, no Coord13, 92-dim FC)
 *   mode_flags == 1 : v2.0 6,986 B Tardigrade-Pure (peak-norm, MixedPool1, Coord13, 116-dim FC)
 */
void tg_forward_pure_single_c99(
    const float *raw_img,
    int mode_flags,
    const float *arena,
    float *col_scratch, /* >= 162 * 121 = 19,602 floats (e.g. shared scratch) */
    float *out_logits
) {
    float x_norm[NPIX];
    if (mode_flags & 1) {
        float mx = 1e-4f;
        for (int i = 0; i < NPIX; ++i) if (raw_img[i] > mx) mx = raw_img[i];
        float inv_mx = 1.0f / mx;
        for (int i = 0; i < NPIX; ++i) x_norm[i] = raw_img[i] * inv_mx;
    } else {
        memcpy(x_norm, raw_img, sizeof(x_norm));
    }

    int c2_in = (mode_flags & 1) ? 18 : 16;
    int fc_in = (mode_flags & 1) ? 116 : 92;

    const float *p = arena;
    const float *w0 = p; p += 12 * 1 * 9;
    const float *gn0_w = p; p += 12; const float *gn0_b = p; p += 12;
    const float *w1 = p; p += 16 * 12 * 9;
    const float *gn1_w = p; p += 16; const float *gn1_b = p; p += 16;
    const float *w2 = p; p += 20 * c2_in * 9;
    const float *gn2_w = p; p += 20; const float *gn2_b = p; p += 20;
    const float *w3 = p; p += 24 * 20 * 9;
    const float *gn3_w = p; p += 24; const float *gn3_b = p; p += 24;
    const float *cap_w = p; p += 48 * 16; const float *cap_b = p; p += 48;
    const float *ln_w = p; p += 48; const float *ln_b = p; p += 48;
    const float *fc_w = p; p += 10 * fc_in; const float *fc_b = p;

    float h0[12 * 784], h1[16 * 676], in2[18 * 169], h2[20 * 121], h3[24 * 81], p3[24 * 16];
    tg_conv2d_nchw(x_norm, w0, h0, col_scratch, 1, 12, 28, 3, 1, 1);
    tg_groupnorm_silu(h0, 12, 784, 4, gn0_w, gn0_b);
    tg_conv2d_nchw(h0, w1, h1, col_scratch, 12, 16, 28, 3, 1, 0);
    tg_groupnorm_silu(h1, 16, 676, 4, gn1_w, gn1_b);
    tg_pool2x2(h1, in2, 16, 26, (mode_flags & 1) ? 1 : 0);
    if (mode_flags & 1) tg_append_coords(in2 + 16 * 169, 13);
    tg_conv2d_nchw(in2, w2, h2, col_scratch, c2_in, 20, 13, 3, 1, 0);
    tg_groupnorm_silu(h2, 20, 121, 4, gn2_w, gn2_b);
    tg_conv2d_nchw(h2, w3, h3, col_scratch, 20, 24, 11, 3, 1, 0);
    tg_groupnorm_silu(h3, 24, 81, 4, gn3_w, gn3_b);
    tg_pool2x2(h3, p3, 24, 9, 1);

    float feat[116];
    tg_dw_cap_ln_silu(p3, 24, 4, cap_w, cap_b, ln_w, ln_b, feat);
    for (int c = 0; c < 20; ++c) {
        const float *hc = h2 + c * 121;
        float mx = hc[0];
        for (int i = 1; i < 121; ++i) if (hc[i] > mx) mx = hc[i];
        feat[48 + c] = mx;
    }
    for (int c = 0; c < 24; ++c) {
        const float *hc = h3 + c * 81;
        float mx = hc[0], sm = hc[0];
        for (int i = 1; i < 81; ++i) { if (hc[i] > mx) mx = hc[i]; sm += hc[i]; }
        feat[68 + c] = mx;
        if (mode_flags & 1) feat[92 + c] = sm * (1.0f / 81.0f);
    }
    tg_linear(feat, fc_in, 10, fc_w, fc_b, out_logits);
}

void tg_infer_pure_batch_c99(const float *raw_imgs, int N, int mode_flags, const float *arena, float *out_logits) {
    float *scratch = (float *)malloc(sizeof(float) * 162 * 676);
    for (int i = 0; i < N; ++i) {
        tg_forward_pure_single_c99(raw_imgs + (size_t)i * NPIX, mode_flags, arena, scratch, out_logits + (size_t)i * 10);
    }
    free(scratch);
}

/*
 * Tardigrade-S1 C99 forward pass from 20-ch fields + 16 invariants:
 *   ch_mode == 19 : 19 fast channels (0..15, 17..19) -> 13,074 params (7,368 B INT4)
 *   ch_mode == 18 : 18 fast channels (0..2, 4..15, 17..19) -> 12,930 params (7,360 B NF4_G64)
 */
void tg_forward_s1_from_fields_c99(
    const float *fields20,
    const float *inv16,
    int ch_mode,
    const float *arena,
    float *col_scratch, /* >= 171 * 196 = 33,516 floats */
    float *out_logits
) {
    float f_in[19 * NPIX];
    if (ch_mode == 18) {
        memcpy(f_in, fields20, sizeof(float) * 3 * NPIX);
        memcpy(f_in + 3 * NPIX, fields20 + 4 * NPIX, sizeof(float) * 12 * NPIX);
        memcpy(f_in + 15 * NPIX, fields20 + 17 * NPIX, sizeof(float) * 3 * NPIX);
    } else {
        memcpy(f_in, fields20, sizeof(float) * 16 * NPIX);
        memcpy(f_in + 16 * NPIX, fields20 + 17 * NPIX, sizeof(float) * 3 * NPIX);
    }
    float inv12[12];
    for (int i = 0; i < 11; ++i) inv12[i] = inv16[i];
    inv12[11] = inv16[15];

    const float *p = arena;
    const float *w0 = p; p += 16 * ch_mode * 9;
    const float *gn0_w = p; p += 16; const float *gn0_b = p; p += 16;
    const float *w1 = p; p += 20 * 16 * 9;
    const float *gn1_w = p; p += 20; const float *gn1_b = p; p += 20;
    const float *w2 = p; p += 24 * 22 * 9;
    const float *gn2_w = p; p += 24; const float *gn2_b = p; p += 24;
    const float *film_w = p; p += 48 * 12; const float *film_b = p; p += 48;
    const float *cap_w = p; p += 48 * 16; const float *cap_b = p; p += 48;
    const float *ln_w = p; p += 48; const float *ln_b = p; p += 48;
    const float *fc_w = p; p += 10 * 104; const float *fc_b = p;

    float h0[16 * 196], h1[20 * 144], in2[22 * 36], h2[24 * 16];
    tg_conv2d_nchw(f_in, w0, h0, col_scratch, ch_mode, 16, 28, 3, 2, 1);
    tg_groupnorm_silu(h0, 16, 196, 4, gn0_w, gn0_b);
    tg_conv2d_nchw(h0, w1, h1, col_scratch, 16, 20, 14, 3, 1, 0);
    tg_groupnorm_silu(h1, 20, 144, 4, gn1_w, gn1_b);
    tg_pool2x2(h1, in2, 20, 12, 1);
    tg_append_coords(in2 + 20 * 36, 6);
    tg_conv2d_nchw(in2, w2, h2, col_scratch, 22, 24, 6, 3, 1, 0);
    tg_groupnorm_silu(h2, 24, 16, 4, gn2_w, gn2_b);

    float gb[48];
    tg_linear(inv12, 12, 48, film_w, film_b, gb);
    for (int c = 0; c < 24; ++c) {
        float sc = 1.0f + 0.5f * tanhf(gb[c]), bi = 0.5f * gb[24 + c];
        float *hc = h2 + c * 16;
        for (int i = 0; i < 16; ++i) hc[i] = hc[i] * sc + bi;
    }

    float feat[104];
    tg_dw_cap_ln_silu(h2, 24, 4, cap_w, cap_b, ln_w, ln_b, feat);
    for (int c = 0; c < 20; ++c) {
        const float *hc = in2 + c * 36;
        float mx = hc[0];
        for (int i = 1; i < 36; ++i) if (hc[i] > mx) mx = hc[i];
        feat[48 + c] = mx;
    }
    for (int c = 0; c < 24; ++c) {
        const float *hc = h2 + c * 16;
        float mx = hc[0];
        for (int i = 1; i < 16; ++i) if (hc[i] > mx) mx = hc[i];
        feat[68 + c] = mx;
    }
    for (int i = 0; i < 12; ++i) feat[92 + i] = inv12[i];
    tg_linear(feat, 104, 10, fc_w, fc_b, out_logits);
}

int tg_infer_s1_single_c99(
    const float *raw_img, int ch_mode, float deskew, int canon_mode,
    const float *arena, float *col_scratch, float *out_logits
) {
    float fields[TG_N_CH * NPIX], inv[TG_N_INV];
    int rc = tg_extract_single(raw_img, deskew, canon_mode, 0, 0, NULL, fields, inv);
    if (rc != TG_OK) {
        memset(out_logits, 0, sizeof(float) * 10);
        return rc;
    }
    tg_forward_s1_from_fields_c99(fields, inv, ch_mode, arena, col_scratch, out_logits);
    return TG_OK;
}

void tg_infer_s1_batch_c99(
    const float *raw_imgs, int N, int ch_mode, float deskew, int canon_mode,
    const float *arena, float *out_logits, int32_t *out_status
) {
    float *scratch = (float *)malloc(sizeof(float) * 198 * 196);
    for (int i = 0; i < N; ++i) {
        int rc = tg_infer_s1_single_c99(raw_imgs + (size_t)i * NPIX, ch_mode, deskew, canon_mode, arena, scratch, out_logits + (size_t)i * 10);
        if (out_status != NULL) out_status[i] = rc;
    }
    free(scratch);
}

/*
 * Tardigrade-S2 Zero-Pool NF4_G32 Arbiter C99 forward pass:
 *   tier_mode == 0 : 16KB 4-conv Zero-Pool (28->26->24->pool12+coord->10->FiLM->pool5->cap5x5)
 *   tier_mode == 1 : 29KB 5-conv Zero-Pool (28->26->24->22->pool11+coord->9->FiLM->pool4->cap4x4)
 */
void tg_forward_s2_from_fields_c99(
    const float *fields20,
    const float *inv16,
    int tier_mode,
    int stem_k,
    const float *arena,
    float *col_scratch, /* >= 500 * 784 floats */
    float *act_scratch, /* >= 40 * 784 * 2 floats */
    float *out_logits
) {
    int pad0 = stem_k / 2;
    const float *p = arena;
    float *bufA = act_scratch;
    float *bufB = act_scratch + 44 * 784;

    if (tier_mode == 0) {
        int c0 = 16, c1 = (stem_k == 3) ? 24 : 20, c2 = (stem_k == 3) ? 28 : 24, c3 = (stem_k == 3) ? 32 : 28;
        const float *w0 = p; p += c0 * 20 * stem_k * stem_k;
        const float *gn0_w = p; p += c0; const float *gn0_b = p; p += c0;
        const float *w1 = p; p += c1 * c0 * 9;
        const float *gn1_w = p; p += c1; const float *gn1_b = p; p += c1;
        const float *w2 = p; p += c2 * c1 * 9;
        const float *gn2_w = p; p += c2; const float *gn2_b = p; p += c2;
        const float *w3 = p; p += c3 * (c2 + 2) * 9;
        const float *gn3_w = p; p += c3; const float *gn3_b = p; p += c3;
        const float *f0_w = p; p += c3 * 16; const float *f0_b = p; p += c3;
        const float *f1_w = p; p += (2 * c3) * c3; const float *f1_b = p; p += 2 * c3;
        const float *cap_w = p; p += (2 * c3) * 25; const float *cap_b = p; p += 2 * c3;
        const float *ln_w = p; p += 2 * c3; const float *ln_b = p; p += 2 * c3;
        int fc_in = 2 * c3 + c2 + c3 + 16;
        const float *fc_w = p; p += 10 * fc_in; const float *fc_b = p;

        tg_conv2d_nchw(fields20, w0, bufA, col_scratch, 20, c0, 28, stem_k, 1, pad0);
        tg_groupnorm_silu(bufA, c0, 784, 4, gn0_w, gn0_b);
        tg_conv2d_nchw(bufA, w1, bufB, col_scratch, c0, c1, 28, 3, 1, 0);
        tg_groupnorm_silu(bufB, c1, 676, 4, gn1_w, gn1_b);
        tg_conv2d_nchw(bufB, w2, bufA, col_scratch, c1, c2, 26, 3, 1, 0);
        tg_groupnorm_silu(bufA, c2, 576, 4, gn2_w, gn2_b);

        float gmax_prev[32];
        for (int c = 0; c < c2; ++c) {
            const float *hc = bufA + c * 576;
            float mx = hc[0];
            for (int i = 1; i < 576; ++i) if (hc[i] > mx) mx = hc[i];
            gmax_prev[c] = mx;
        }

        tg_pool2x2(bufA, bufB, c2, 24, 1);
        tg_append_coords(bufB + c2 * 144, 12);
        tg_conv2d_nchw(bufB, w3, bufA, col_scratch, c2 + 2, c3, 12, 3, 1, 0);
        tg_groupnorm_silu(bufA, c3, 100, 4, gn3_w, gn3_b);

        float fh[40], gb[80];
        tg_linear(inv16, 16, c3, f0_w, f0_b, fh);
        for (int i = 0; i < c3; ++i) fh[i] = siluf(fh[i]);
        tg_linear(fh, c3, 2 * c3, f1_w, f1_b, gb);
        for (int c = 0; c < c3; ++c) {
            float sc = 1.0f + 0.5f * tanhf(gb[c]), bi = 0.5f * gb[c3 + c];
            float *hc = bufA + c * 100;
            for (int i = 0; i < 100; ++i) hc[i] = hc[i] * sc + bi;
        }

        tg_pool2x2(bufA, bufB, c3, 10, 1);
        float feat[160];
        tg_dw_cap_ln_silu(bufB, c3, 5, cap_w, cap_b, ln_w, ln_b, feat);
        for (int c = 0; c < c2; ++c) feat[2 * c3 + c] = gmax_prev[c];
        for (int c = 0; c < c3; ++c) {
            const float *hc = bufA + c * 100;
            float mx = hc[0];
            for (int i = 1; i < 100; ++i) if (hc[i] > mx) mx = hc[i];
            feat[2 * c3 + c2 + c] = mx;
        }
        for (int i = 0; i < 16; ++i) feat[2 * c3 + c2 + c3 + i] = inv16[i];
        tg_linear(feat, fc_in, 10, fc_w, fc_b, out_logits);
    } else {
        int c0 = (stem_k == 3) ? 20 : 16, c1 = (stem_k == 3) ? 28 : 24, c2 = (stem_k == 3) ? 32 : 28;
        int c3 = 36, c4 = 40;
        const float *w0 = p; p += c0 * 20 * stem_k * stem_k;
        const float *gn0_w = p; p += c0; const float *gn0_b = p; p += c0;
        const float *w1 = p; p += c1 * c0 * 9;
        const float *gn1_w = p; p += c1; const float *gn1_b = p; p += c1;
        const float *w2 = p; p += c2 * c1 * 9;
        const float *gn2_w = p; p += c2; const float *gn2_b = p; p += c2;
        const float *w3 = p; p += c3 * c2 * 9;
        const float *gn3_w = p; p += c3; const float *gn3_b = p; p += c3;
        const float *w4 = p; p += c4 * (c3 + 2) * 9;
        const float *gn4_w = p; p += c4; const float *gn4_b = p; p += c4;
        const float *f0_w = p; p += c4 * 16; const float *f0_b = p; p += c4;
        const float *f1_w = p; p += (2 * c4) * c4; const float *f1_b = p; p += 2 * c4;
        const float *cap_w = p; p += (2 * c4) * 16; const float *cap_b = p; p += 2 * c4;
        const float *ln_w = p; p += 2 * c4; const float *ln_b = p; p += 2 * c4;
        int fc_in = 2 * c4 + c3 + c4 + 16;
        const float *fc_w = p; p += 10 * fc_in; const float *fc_b = p;

        tg_conv2d_nchw(fields20, w0, bufA, col_scratch, 20, c0, 28, stem_k, 1, pad0);
        tg_groupnorm_silu(bufA, c0, 784, 4, gn0_w, gn0_b);
        tg_conv2d_nchw(bufA, w1, bufB, col_scratch, c0, c1, 28, 3, 1, 0);
        tg_groupnorm_silu(bufB, c1, 676, 4, gn1_w, gn1_b);
        tg_conv2d_nchw(bufB, w2, bufA, col_scratch, c1, c2, 26, 3, 1, 0);
        tg_groupnorm_silu(bufA, c2, 576, 4, gn2_w, gn2_b);
        tg_conv2d_nchw(bufA, w3, bufB, col_scratch, c2, c3, 24, 3, 1, 0);
        tg_groupnorm_silu(bufB, c3, 484, 4, gn3_w, gn3_b);

        float gmax_prev[40];
        for (int c = 0; c < c3; ++c) {
            const float *hc = bufB + c * 484;
            float mx = hc[0];
            for (int i = 1; i < 484; ++i) if (hc[i] > mx) mx = hc[i];
            gmax_prev[c] = mx;
        }

        tg_pool2x2(bufB, bufA, c3, 22, 1);
        tg_append_coords(bufA + c3 * 121, 11);
        tg_conv2d_nchw(bufA, w4, bufB, col_scratch, c3 + 2, c4, 11, 3, 1, 0);
        tg_groupnorm_silu(bufB, c4, 81, 4, gn4_w, gn4_b);

        float fh[44], gb[88];
        tg_linear(inv16, 16, c4, f0_w, f0_b, fh);
        for (int i = 0; i < c4; ++i) fh[i] = siluf(fh[i]);
        tg_linear(fh, c4, 2 * c4, f1_w, f1_b, gb);
        for (int c = 0; c < c4; ++c) {
            float sc = 1.0f + 0.5f * tanhf(gb[c]), bi = 0.5f * gb[c4 + c];
            float *hc = bufB + c * 81;
            for (int i = 0; i < 81; ++i) hc[i] = hc[i] * sc + bi;
        }

        tg_pool2x2(bufB, bufA, c4, 9, 1);
        float feat[180];
        tg_dw_cap_ln_silu(bufA, c4, 4, cap_w, cap_b, ln_w, ln_b, feat);
        for (int c = 0; c < c3; ++c) feat[2 * c4 + c] = gmax_prev[c];
        for (int c = 0; c < c4; ++c) {
            const float *hc = bufB + c * 81;
            float mx = hc[0];
            for (int i = 1; i < 81; ++i) if (hc[i] > mx) mx = hc[i];
            feat[2 * c4 + c3 + c] = mx;
        }
        for (int i = 0; i < 16; ++i) feat[2 * c4 + c3 + c4 + i] = inv16[i];
        tg_linear(feat, fc_in, 10, fc_w, fc_b, out_logits);
    }
}

static void tg_log_softmax10(const float lg[10], float lp[10]) {
    float mx = lg[0];
    for (int i = 1; i < 10; ++i) if (lg[i] > mx) mx = lg[i];
    float s = 0.0f;
    for (int i = 0; i < 10; ++i) s += expf(lg[i] - mx);
    float lse = mx + logf(s);
    for (int i = 0; i < 10; ++i) lp[i] = lg[i] - lse;
}

static void tg_softmax10(const float lg[10], float p[10]) {
    float mx = lg[0];
    for (int i = 1; i < 10; ++i) if (lg[i] > mx) mx = lg[i];
    float s = 0.0f;
    for (int i = 0; i < 10; ++i) { p[i] = expf(lg[i] - mx); s += p[i]; }
    float inv = 1.0f / s;
    for (int i = 0; i < 10; ++i) p[i] *= inv;
}

typedef struct {
    int tier_mode;
    int stem_k;
    float deskew;
    int canon_mode;
    const float *arena;
} TgS2ViewDesc;

/*
 * 100% Pure-C99 End-to-End Gated Cascade (Single Glyph):
 *   gate_mode == 0 : probability margin (p_top1 - p_top2 < margin_tau) + probability blend
 *   gate_mode == 1 : logit margin (z_top1 - z_top2 < margin_tau) + log-odds (log_softmax) blend
 */
int tg_infer_cascade_single_c99(
    const float *raw_img,
    int s1_ch_mode, float s1_deskew, int s1_canon_mode, const float *s1_arena,
    int gate_mode, float margin_tau, float w2_weight,
    int n_s2_views, const TgS2ViewDesc *s2_views,
    float *col_scratch, float *act_scratch,
    int32_t *out_pred, int32_t *out_routed
) {
    float l1[10];
    int rc = tg_infer_s1_single_c99(raw_img, s1_ch_mode, s1_deskew, s1_canon_mode, s1_arena, col_scratch, l1);
    if (rc != TG_OK) {
        *out_pred = -1;
        *out_routed = 0;
        return rc;
    }

    int top1_i = 0;
    float z1 = -1e30f, z2 = -1e30f;
    for (int i = 0; i < 10; ++i) {
        if (l1[i] > z1) { z2 = z1; z1 = l1[i]; top1_i = i; }
        else if (l1[i] > z2) { z2 = l1[i]; }
    }

    float p1[10];
    float margin_val = z1 - z2;
    if (gate_mode == 0) {
        tg_softmax10(l1, p1);
        float p_t1 = -1.0f, p_t2 = -1.0f;
        for (int i = 0; i < 10; ++i) {
            if (p1[i] > p_t1) { p_t2 = p_t1; p_t1 = p1[i]; }
            else if (p1[i] > p_t2) { p_t2 = p1[i]; }
        }
        margin_val = p_t1 - p_t2;
    }

    if (margin_val >= margin_tau || n_s2_views <= 0) {
        *out_pred = top1_i;
        *out_routed = 0;
        return TG_OK;
    }

    float f20[TG_N_CH * NPIX], inv16[TG_N_INV];
    float prev_dsk = -999.0f;
    int prev_cm = -999;
    float s2_acc[10] = {0};

    for (int v = 0; v < n_s2_views; ++v) {
        const TgS2ViewDesc *vw = &s2_views[v];
        if (vw->canon_mode != prev_cm || fabsf(vw->deskew - prev_dsk) > 1e-5f) {
            tg_extract_single(raw_img, vw->deskew, vw->canon_mode, 1, 0, NULL, f20, inv16);
            prev_cm = vw->canon_mode;
            prev_dsk = vw->deskew;
        }
        float lg2[10], tmp10[10];
        tg_forward_s2_from_fields_c99(f20, inv16, vw->tier_mode, vw->stem_k, vw->arena, col_scratch, act_scratch, lg2);
        if (gate_mode == 0) tg_softmax10(lg2, tmp10);
        else tg_log_softmax10(lg2, tmp10);
        for (int i = 0; i < 10; ++i) s2_acc[i] += tmp10[i];
    }

    float s1_vec[10];
    if (gate_mode == 0) memcpy(s1_vec, p1, sizeof(p1));
    else tg_log_softmax10(l1, s1_vec);

    float inv_nv = 1.0f / (float)n_s2_views;
    int best_c = 0;
    float best_sc = -1e30f;
    for (int i = 0; i < 10; ++i) {
        float sc = (1.0f - w2_weight) * s1_vec[i] + w2_weight * (s2_acc[i] * inv_nv);
        if (sc > best_sc) { best_sc = sc; best_c = i; }
    }
    *out_pred = best_c;
    *out_routed = 1;
    return TG_OK;
}

void tg_infer_cascade_batch_c99(
    const float *raw_imgs, int N,
    int s1_ch_mode, float s1_deskew, int s1_canon_mode, const float *s1_arena,
    int gate_mode, float margin_tau, float w2_weight,
    int n_s2_views, const TgS2ViewDesc *s2_views,
    int32_t *out_preds, int32_t *out_routed, int32_t *out_status
) {
    float *col_scratch = (float *)malloc(sizeof(float) * 500 * 784);
    float *act_scratch = (float *)malloc(sizeof(float) * 88 * 784);
    for (int i = 0; i < N; ++i) {
        int32_t pr = -1, rt = 0;
        int rc = tg_infer_cascade_single_c99(
            raw_imgs + (size_t)i * NPIX,
            s1_ch_mode, s1_deskew, s1_canon_mode, s1_arena,
            gate_mode, margin_tau, w2_weight, n_s2_views, s2_views,
            col_scratch, act_scratch, &pr, &rt
        );
        out_preds[i] = pr;
        out_routed[i] = rt;
        if (out_status != NULL) out_status[i] = rc;
    }
    free(col_scratch);
    free(act_scratch);
}

/* =========================================================================
 * 5. Batch S2 Helper & Cross-Platform Single-Core B=1 Latency Benchmarker
 * ========================================================================= */

int tg_infer_s2_single_c99(
    const float *raw_img, int tier_mode, int stem_k, float deskew, int canon_mode,
    const float *arena, float *col_scratch, float *act_scratch, float *out_logits
) {
    float f20[TG_N_CH * NPIX], inv16[TG_N_INV];
    int rc = tg_extract_single(raw_img, deskew, canon_mode, 1, 0, NULL, f20, inv16);
    if (rc != TG_OK) {
        memset(out_logits, 0, sizeof(float) * 10);
        return rc;
    }
    tg_forward_s2_from_fields_c99(f20, inv16, tier_mode, stem_k, arena, col_scratch, act_scratch, out_logits);
    return TG_OK;
}

void tg_infer_s2_batch_c99(
    const float *raw_imgs, int N, int tier_mode, int stem_k, float deskew, int canon_mode,
    const float *arena, float *out_logits, int32_t *out_status
) {
    float *col_scratch = (float *)malloc(sizeof(float) * 500 * 784);
    float *act_scratch = (float *)malloc(sizeof(float) * 88 * 784);
    for (int i = 0; i < N; ++i) {
        int rc = tg_infer_s2_single_c99(
            raw_imgs + (size_t)i * NPIX, tier_mode, stem_k, deskew, canon_mode,
            arena, col_scratch, act_scratch, out_logits + (size_t)i * 10
        );
        if (out_status != NULL) out_status[i] = rc;
    }
    free(col_scratch);
    free(act_scratch);
}

static inline double tg_now_us(void) {
#if defined(CLOCK_UPTIME_RAW)
    struct timespec ts;
    clock_gettime(CLOCK_UPTIME_RAW, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
#elif defined(CLOCK_MONOTONIC)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
#else
    return ((double)clock() * 1e6) / (double)CLOCKS_PER_SEC;
#endif
}

static inline void tg_pin_interactive_qos(void) {
#if defined(__APPLE__) && TG_HAS_PTHREADS && !defined(TG_FORCE_SCALAR)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

void tg_bench_pure_b1_c99(
    const float *raw_imgs, int N, int warmup, int mode_flags, const float *arena,
    double *out_us, float *out_logits
) {
    tg_pin_interactive_qos();
    float *col_scratch = (float *)malloc(sizeof(float) * 162 * 676);
    float lg[10];
    for (int i = 0; i < warmup && i < N; ++i) {
        tg_forward_pure_single_c99(raw_imgs + (size_t)i * NPIX, mode_flags, arena, col_scratch, lg);
    }
    for (int i = 0; i < N; ++i) {
        double t0 = tg_now_us();
        tg_forward_pure_single_c99(raw_imgs + (size_t)i * NPIX, mode_flags, arena, col_scratch, out_logits + (size_t)i * 10);
        out_us[i] = tg_now_us() - t0;
    }
    free(col_scratch);
}

void tg_bench_s1_b1_c99(
    const float *raw_imgs, int N, int warmup, int ch_mode, float deskew, int canon_mode, const float *arena,
    double *out_us, float *out_logits
) {
    tg_pin_interactive_qos();
    float *col_scratch = (float *)malloc(sizeof(float) * 198 * 196);
    float lg[10];
    for (int i = 0; i < warmup && i < N; ++i) {
        tg_infer_s1_single_c99(raw_imgs + (size_t)i * NPIX, ch_mode, deskew, canon_mode, arena, col_scratch, lg);
    }
    for (int i = 0; i < N; ++i) {
        double t0 = tg_now_us();
        tg_infer_s1_single_c99(raw_imgs + (size_t)i * NPIX, ch_mode, deskew, canon_mode, arena, col_scratch, out_logits + (size_t)i * 10);
        out_us[i] = tg_now_us() - t0;
    }
    free(col_scratch);
}

void tg_bench_s2_b1_c99(
    const float *raw_imgs, int N, int warmup, int tier_mode, int stem_k, float deskew, int canon_mode, const float *arena,
    double *out_us, float *out_logits
) {
    tg_pin_interactive_qos();
    float *col_scratch = (float *)malloc(sizeof(float) * 500 * 784);
    float *act_scratch = (float *)malloc(sizeof(float) * 88 * 784);
    float lg[10];
    for (int i = 0; i < warmup && i < N; ++i) {
        tg_infer_s2_single_c99(raw_imgs + (size_t)i * NPIX, tier_mode, stem_k, deskew, canon_mode, arena, col_scratch, act_scratch, lg);
    }
    for (int i = 0; i < N; ++i) {
        double t0 = tg_now_us();
        tg_infer_s2_single_c99(raw_imgs + (size_t)i * NPIX, tier_mode, stem_k, deskew, canon_mode, arena, col_scratch, act_scratch, out_logits + (size_t)i * 10);
        out_us[i] = tg_now_us() - t0;
    }
    free(col_scratch);
    free(act_scratch);
}

void tg_bench_cascade_b1_c99(
    const float *raw_imgs, int N, int warmup,
    int s1_ch_mode, float s1_deskew, int s1_canon_mode, const float *s1_arena,
    int gate_mode, float margin_tau, float w2_weight,
    int n_s2_views, const TgS2ViewDesc *s2_views,
    double *out_us, int32_t *out_preds, int32_t *out_routed
) {
    tg_pin_interactive_qos();
    float *col_scratch = (float *)malloc(sizeof(float) * 500 * 784);
    float *act_scratch = (float *)malloc(sizeof(float) * 88 * 784);
    int32_t pr, rt;
    for (int i = 0; i < warmup && i < N; ++i) {
        tg_infer_cascade_single_c99(raw_imgs + (size_t)i * NPIX, s1_ch_mode, s1_deskew, s1_canon_mode, s1_arena, gate_mode, margin_tau, w2_weight, n_s2_views, s2_views, col_scratch, act_scratch, &pr, &rt);
    }
    for (int i = 0; i < N; ++i) {
        double t0 = tg_now_us();
        tg_infer_cascade_single_c99(raw_imgs + (size_t)i * NPIX, s1_ch_mode, s1_deskew, s1_canon_mode, s1_arena, gate_mode, margin_tau, w2_weight, n_s2_views, s2_views, col_scratch, act_scratch, &out_preds[i], &out_routed[i]);
        out_us[i] = tg_now_us() - t0;
    }
    free(col_scratch);
    free(act_scratch);
}

/* =========================================================================
 * 5. v3.0 Pure15K Raw-Pixel Orthogonal Organ (0 B Geometry Frontend, 13.1 KB NF4)
 * ========================================================================= */

static void tg_add_bias_relu(float *x, int C, int HW, const float *b) {
    for (int c = 0; c < C; ++c) {
        float *xc = x + (size_t)c * HW;
        float bc = b[c];
        for (int i = 0; i < HW; ++i) {
            float v = xc[i] + bc;
            xc[i] = v > 0.0f ? v : 0.0f;
        }
    }
}

void tg_forward_pure15k_single_c99(
    const float *raw_img,
    const float *arena,
    float *col_scratch, /* >= 32 * 9 * 121 = 34,848 floats */
    float *out_logits
) {
    float xn[NPIX];
    const float inv_std = 1.0f / 0.3081f;
    for (int i = 0; i < NPIX; ++i) xn[i] = (raw_img[i] - 0.1307f) * inv_std;

    const float *p = arena;
    const float *w0 = p; p += 16 * 1 * 9;   const float *b0 = p; p += 16;
    const float *w1 = p; p += 24 * 16 * 9;  const float *b1 = p; p += 24;
    const float *w2 = p; p += 32 * 24 * 9;  const float *b2 = p; p += 32;
    const float *w3 = p; p += 40 * 32 * 9;  const float *b3 = p; p += 40;
    const float *fc_w = p; p += 10 * 80;    const float *fc_b = p;

    float h0[16 * 784], h1[24 * 676], p1[24 * 169], h2[32 * 121], h3[40 * 81];
    tg_conv2d_nchw(xn, w0, h0, col_scratch, 1, 16, 28, 3, 1, 1);
    tg_add_bias_relu(h0, 16, 784, b0);
    tg_conv2d_nchw(h0, w1, h1, col_scratch, 16, 24, 28, 3, 1, 0);
    tg_add_bias_relu(h1, 24, 676, b1);
    tg_pool2x2(h1, p1, 24, 26, 0); /* MaxPool 2x2 -> 13x13 */
    tg_conv2d_nchw(p1, w2, h2, col_scratch, 24, 32, 13, 3, 1, 0);
    tg_add_bias_relu(h2, 32, 121, b2);
    tg_conv2d_nchw(h2, w3, h3, col_scratch, 32, 40, 11, 3, 1, 0);
    tg_add_bias_relu(h3, 40, 81, b3);

    float feat[80];
    for (int c = 0; c < 40; ++c) {
        const float *hc = h3 + c * 81;
        float s = 0.0f, mx = hc[0];
        for (int i = 0; i < 81; ++i) {
            s += hc[i];
            if (hc[i] > mx) mx = hc[i];
        }
        feat[c] = s * (1.0f / 81.0f);
        feat[40 + c] = mx;
    }
    tg_linear(feat, 80, 10, fc_w, fc_b, out_logits);
}

void tg_infer_pure15k_batch_c99(const float *raw_imgs, int N, const float *arena, float *out_logits) {
    float *col_scratch = (float *)malloc(sizeof(float) * 65536);
    for (int i = 0; i < N; ++i) {
        tg_forward_pure15k_single_c99(raw_imgs + (size_t)i * NPIX, arena, col_scratch, out_logits + (size_t)i * 10);
    }
    free(col_scratch);
}

void tg_bench_pure15k_b1_c99(const float *raw_imgs, int N, int warmup, const float *arena, double *out_us, float *out_logits) {
    tg_pin_interactive_qos();
    float *col_scratch = (float *)malloc(sizeof(float) * 65536);
    float lg[10];
    for (int i = 0; i < warmup && i < N; ++i) {
        tg_forward_pure15k_single_c99(raw_imgs + (size_t)i * NPIX, arena, col_scratch, lg);
    }
    for (int i = 0; i < N; ++i) {
        double t0 = tg_now_us();
        tg_forward_pure15k_single_c99(raw_imgs + (size_t)i * NPIX, arena, col_scratch, out_logits + (size_t)i * 10);
        out_us[i] = tg_now_us() - t0;
    }
    free(col_scratch);
}
