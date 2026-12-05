/* Generic C99 kernels. Included into the model translation unit so constant
 * dimensions at the call sites specialize the loops. No compiler extensions except the
 * guarded fused multiply-add builtin of K_FMAF. */
#include <stdint.h>
#ifdef M_FREESTANDING
#include "rt.h" /* no libc, no libm: the GGUFC set */
#else
#include <math.h>
#include <string.h>
#endif

/* a * b + c rounded once, where the target has a fused multiply-add. The SIMD kernels
 * fuse these accumulations with vfmaq; the generic kernels fuse them in the same places
 * to stay bit identical with them, whatever the compiler's default contraction (clang
 * fuses a * b + c within one expression, gcc in ISO C mode does not). On hardware FMA
 * the builtin is one instruction, no libm call; without it, two roundings. */
#if defined(__FP_FAST_FMAF) && (defined(__GNUC__) || defined(__clang__))
#define K_FMAF(a, b, c) __builtin_fmaf((a), (b), (c))
#else
#define K_FMAF(a, b, c) ((a) * (b) + (c))
#endif

/* ---- fp16 <-> fp32, IEEE binary16, round to nearest even ---- */

static inline float k_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t bits;
    float f;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else { /* subnormal: renormalize */
            exp = 127 - 15 + 1;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                exp--;
            }
            man &= 0x3ffu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 0x1f) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t k_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t absx = x & 0x7fffffffu;
    if (absx >= 0x7f800000u) { /* inf or nan */
        return (uint16_t)(sign | 0x7c00u | (absx > 0x7f800000u ? 0x200u : 0));
    }
    if (absx >= 0x477ff000u) { /* rounds to >= 65520: overflow */
        return (uint16_t)(sign | 0x7c00u);
    }
    if (absx < 0x38800000u) { /* below fp16 normal range: subnormal or zero */
        if (absx < 0x33000000u) return (uint16_t)sign;
        uint32_t e = absx >> 23;
        uint32_t m = (absx & 0x7fffffu) | 0x800000u;
        uint32_t shift = 126 - e; /* value = m * 2^(e-150); in units of 2^-24 that is m >> (126 - e) */
        uint32_t r = m >> shift;
        uint32_t rem = m & ((1u << shift) - 1);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (r & 1u))) r++;
        return (uint16_t)(sign | r);
    }
    uint32_t r = (absx >> 13) - ((127 - 15) << 10);
    uint32_t rem = absx & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) r++;
    return (uint16_t)(sign | r);
}

/* ---- elementwise ---- */

/* y = x * (1 / sqrt(mean(x^2) + eps)) * w. Sum in double, as ggml does. */
static inline void k_rmsnorm_generic(float *y, const float *x, const float *w, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += (double)(x[i] * x[i]);
    const float mean = (float)(sum / n);
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int i = 0; i < n; i++) y[i] = (x[i] * scale) * w[i];
}

/* In place RMS norm of each of `heads` rows of d, with one weight of d (Qwen3 q_norm,
 * k_norm): ggml's rms_norm on the [d, heads] view. */
static inline void k_headnorm_generic(float *x, const float *w, int heads, int d, float eps) {
    for (int h = 0; h < heads; h++) k_rmsnorm_generic(x + h * d, x + h * d, w, d, eps);
}

/* ---- speech decoder (Vocos) ---- */

/* y = (x - mean) / sqrt(var + eps) * w + b over n values (ggml_norm, then ggml_mul and
 * ggml_add); mean and variance summed in double. In place safe. */
static inline void k_layernorm_generic(float *y, const float *x, const float *w, const float *b, int n, float eps) {
    double s = 0.0, q = 0.0;
    for (int i = 0; i < n; i++) s += x[i];
    const float mean = (float)(s / n);
    for (int i = 0; i < n; i++) {
        const float d = x[i] - mean;
        q += (double)d * d;
    }
    const float scale = 1.0f / sqrtf((float)(q / n) + eps);
    for (int i = 0; i < n; i++) {
        const float t = (x[i] - mean) * scale;
        const float u = t * w[i];
        y[i] = u + b[i];
    }
}

/* In place GELU, tanh form (PyTorch gelu approximate="tanh"):
 * 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))), tanh(u) = 1 - 2 / (1 + e^(2u))
 * (the libm free runtime has expf only). */
static inline void k_gelu_tanh_generic(float *x, int n) {
    for (int i = 0; i < n; i++) {
        const float v = x[i];
        const float u = 0.79788456080286535588f * (v + 0.044715f * v * v * v);
        const float t = 1.0f - 2.0f / (1.0f + expf(2.0f * u));
        x[i] = 0.5f * v * (1.0f + t);
    }
}

/* In place GELU with erf (ggml_gelu_erf): 0.5 x (1 + erf(x / sqrt 2)). */
static inline void k_gelu_erf_generic(float *x, int n) {
    for (int i = 0; i < n; i++) {
        const float xi = x[i];
        const float e = erff(xi * 0.70710678118654752440f);
        x[i] = 0.5f * xi * (1.0f + e);
    }
}

/* Depthwise convolution over time of n channels, k taps w[c * k + j] (fp16), centred on
 * row xc: tap j reads row xc + (j - k/2) * n, only for lo <= j < hi (other rows are the
 * zero padding). As ggml_conv_1d_dw: input values rounded to fp16, the exact products
 * summed in double, then + b[c]. */
static inline void k_dwconv_f16_generic(float *y, const float *xc, int lo, int hi, const uint16_t *w, const float *b, int k, int n) {
    for (int c = 0; c < n; c++) {
        double s = 0.0;
        for (int j = lo; j < hi; j++) {
            const float xv = k_f16_to_f32(k_f32_to_f16(xc[(long)(j - k / 2) * n + c]));
            s += (double)(xv * k_f16_to_f32(w[c * k + j]));
        }
        const float r = (float)s;
        y[c] = r + b[c];
    }
}

static inline void k_add_generic(float *y, const float *x, int n) {
    for (int i = 0; i < n; i++) y[i] += x[i];
}

/* g = silu(g) * u */
static inline void k_swiglu_generic(float *g, const float *u, int n) {
    for (int i = 0; i < n; i++) {
        const float s = g[i] / (1.0f + expf(-g[i]));
        g[i] = s * u[i];
    }
}

/* in place softmax over n values, sum in double as ggml does */
static inline void k_softmax_generic(float *x, int n) {
    float max = x[0];
    for (int i = 1; i < n; i++) max = x[i] > max ? x[i] : max;
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        const float e = expf(x[i] - max);
        x[i] = e;
        sum += (double)e;
    }
    const float inv = (float)(1.0 / sum);
    for (int i = 0; i < n; i++) x[i] *= inv;
}

static inline float k_dot_f32_generic(const float *a, const float *b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

/* out[b * ostride + r] = sum_c w[r][c] * x[b][c]; ostride >= rows (a core computing a
 * range of rows writes into the full output) */
static inline void k_matmul_f32_generic(float *out, const float *w, const float *x, int nb, int rows, int cols, int ostride) {
    for (int r = 0; r < rows; r++) {
        const float *wr = w + (long)r * cols;
        for (int b = 0; b < nb; b++) {
            out[(long)b * ostride + r] = k_dot_f32_generic(wr, x + (long)b * cols, cols);
        }
    }
}

/* As k_matmul_f32_generic with fp16 weights (widened exactly to f32). */
static inline void k_matmul_f16_generic(float *out, const uint16_t *w, const float *x, int nb, int rows, int cols, int ostride) {
    for (int r = 0; r < rows; r++) {
        const uint16_t *wr = w + (long)r * cols;
        for (int b = 0; b < nb; b++) {
            const float *xb = x + (long)b * cols;
            float s = 0.0f;
            for (int c = 0; c < cols; c++) s += k_f16_to_f32(wr[c]) * xb[c];
            out[(long)b * ostride + r] = s;
        }
    }
}

/* ---- Q8_0 ---- */

/* Quantize n floats (n multiple of 32) to Q8_0 blocks. Rounds half to even
 * (nearbyintf in the default rounding mode), as ggml's NEON and AVX2 quantizers do;
 * ggml's scalar reference uses roundf (half away from zero). */
static inline void k_quantize_q8_0_generic(int8_t *q, uint16_t *d, const float *x, int n) {
    for (int blk = 0; blk < n / 32; blk++) {
        const float *xb = x + blk * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            const float a = fabsf(xb[i]);
            amax = a > amax ? a : amax;
        }
        const float dd = amax / 127.0f;
        const float id = dd != 0.0f ? 1.0f / dd : 0.0f;
        d[blk] = k_f32_to_f16(dd);
        for (int i = 0; i < 32; i++) q[blk * 32 + i] = (int8_t)nearbyintf(xb[i] * id);
    }
}

/* dot of one Q8_0 weight row with one Q8_0 activation row, as ggml_vec_dot_q8_0_q8_0 */
static inline float k_dot_q8_0_generic(const int8_t *wq, const uint16_t *wd, const int8_t *xq, const uint16_t *xd, int cols) {
    float s = 0.0f;
    for (int blk = 0; blk < cols / 32; blk++) {
        int32_t si = 0;
        for (int i = 0; i < 32; i++) si += (int32_t)wq[blk * 32 + i] * (int32_t)xq[blk * 32 + i];
        s += (float)si * (k_f16_to_f32(wd[blk]) * k_f16_to_f32(xd[blk]));
    }
    return s;
}

static inline void k_matmul_q8_0_generic(float *out, const int8_t *wq, const uint16_t *wd, const int8_t *xq,
                                         const uint16_t *xd, int nb, int rows, int cols, int ostride) {
    for (int r = 0; r < rows; r++) {
        const int8_t *q = wq + (long)r * cols;
        const uint16_t *d = wd + (long)r * (cols / 32);
        for (int b = 0; b < nb; b++) {
            out[(long)b * ostride + r] = k_dot_q8_0_generic(q, d, xq + (long)b * cols, xd + (long)b * (cols / 32), cols);
        }
    }
}

/* row of a Q8_0 matrix to f32 */
static inline void k_dequant_row_q8_0_generic(float *y, const int8_t *q, const uint16_t *d, int cols) {
    for (int blk = 0; blk < cols / 32; blk++) {
        const float dd = k_f16_to_f32(d[blk]);
        for (int i = 0; i < 32; i++) y[blk * 32 + i] = (float)q[blk * 32 + i] * dd;
    }
}

/* ---- K-quants and Q5_0: GGUF blocks as stored (exact mode), rows contiguous ----
 * Q5_0 (32 per block, 22 bytes): d f16, qh u32 (bit j: high bit of element j), qs[16]
 *   (element j low nibble of qs[j], element j + 16 high nibble); value - 16.
 * Q4_K (256, 144 bytes): d f16, dmin f16, scales[12] (8 x 6 bit scale and min), qs[128].
 * Q6_K (256, 210 bytes): ql[128], qh[64], scales[16] int8, d f16; value - 32.
 * Activations for Q4_K and Q6_K: Q8_K (256 per block: qs int8, d f32, bsums int16 per 16,
 * kept in the u16 arena). Q5_0 takes Q8_0 activations. Integer sums are exact; the
 * float combination per block is ggml's NEON one (Q4_K: sumf -= dmin * mins, sumf +=
 * d * sum; Q6_K: sumf += d_w * d_x * sum), and the NEON kernels use the same, so they
 * give bit identical results to these. */
#define K_QK 256
#define K_Q5_0_BYTES 22
#define K_Q4_K_BYTES 144
#define K_Q6_K_BYTES 210

static inline uint16_t k_rd16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

/* ggml's nearest_int: round to nearest, ties to even, |x| <= 2^22 */
static inline int k_nearest_int(float f) {
    float v = f + 12582912.f;
    int32_t i;
    memcpy(&i, &v, 4);
    return (i & 0x007fffff) - 0x00400000;
}

/* Quantize n floats (multiple of 256) to Q8_K, as ggml's quantize_row_q8_K_ref. */
static inline void k_quantize_q8_K_generic(int8_t *q, float *d, uint16_t *bsums, const float *x, int n) {
    for (int blk = 0; blk < n / K_QK; blk++) {
        const float *xb = x + blk * K_QK;
        int8_t *qb = q + blk * K_QK;
        float max = 0.0f, amax = 0.0f;
        for (int j = 0; j < K_QK; j++) {
            const float ax = fabsf(xb[j]);
            if (ax > amax) {
                amax = ax;
                max = xb[j];
            }
        }
        if (amax == 0.0f) {
            d[blk] = 0.0f;
            for (int j = 0; j < K_QK; j++) qb[j] = 0;
            for (int j = 0; j < K_QK / 16; j++) bsums[blk * 16 + j] = 0;
            continue;
        }
        const float iscale = -127.f / max;
        for (int j = 0; j < K_QK; j++) {
            const int v = k_nearest_int(iscale * xb[j]);
            qb[j] = (int8_t)(v < 127 ? v : 127);
        }
        for (int j = 0; j < K_QK / 16; j++) {
            int sum = 0;
            for (int i = 0; i < 16; i++) sum += qb[j * 16 + i];
            bsums[blk * 16 + j] = (uint16_t)(int16_t)sum;
        }
        d[blk] = 1 / iscale;
    }
}

/* the 8 six bit scales and mins of a Q4_K block */
static inline void k_q4_K_scales(const uint8_t *s12, uint8_t *sc, uint8_t *mn) {
    for (int j = 0; j < 8; j++) {
        if (j < 4) {
            sc[j] = s12[j] & 63;
            mn[j] = s12[j + 4] & 63;
        } else {
            sc[j] = (uint8_t)((s12[j + 4] & 0xF) | ((s12[j - 4] >> 6) << 4));
            mn[j] = (uint8_t)((s12[j + 4] >> 4) | ((s12[j] >> 6) << 4));
        }
    }
}

static inline float k_dot_q5_0_generic(const uint8_t *w, const int8_t *xq, const uint16_t *xd, int cols) {
    float sumf = 0.0f;
    for (int ib = 0; ib < cols / 32; ib++) {
        const uint8_t *b = w + ib * K_Q5_0_BYTES;
        uint32_t qh;
        memcpy(&qh, b + 2, 4);
        int sumi0 = 0, sumi1 = 0;
        for (int j = 0; j < 16; j++) {
            const int x0 = ((b[6 + j] & 0x0F) | (int)(((qh >> j) & 1u) << 4)) - 16;
            const int x1 = ((b[6 + j] >> 4) | (int)(((qh >> (j + 16)) & 1u) << 4)) - 16;
            sumi0 += x0 * xq[ib * 32 + j];
            sumi1 += x1 * xq[ib * 32 + j + 16];
        }
        sumf = K_FMAF(k_f16_to_f32(k_rd16(b)) * k_f16_to_f32(xd[ib]), (float)(sumi0 + sumi1), sumf);
    }
    return sumf;
}

static inline float k_dot_q4_K_generic(const uint8_t *w, const int8_t *xq, const float *xd, const uint16_t *xs, int cols) {
    float sumf = 0.0f;
    for (int i = 0; i < cols / K_QK; i++) {
        const uint8_t *b = w + i * K_Q4_K_BYTES, *q4 = b + 16;
        const int8_t *q8 = xq + i * K_QK;
        uint8_t sc[8], mn[8];
        k_q4_K_scales(b + 4, sc, mn);
        int32_t summ = 0, sumi = 0;
        for (int j = 0; j < 16; j++) summ += (int16_t)xs[i * 16 + j] * mn[j / 2];
        for (int j = 0; j < 4; j++) {
            int32_t lo = 0, hi = 0;
            for (int l = 0; l < 32; l++) lo += (q4[j * 32 + l] & 0xF) * q8[j * 64 + l];
            for (int l = 0; l < 32; l++) hi += (q4[j * 32 + l] >> 4) * q8[j * 64 + 32 + l];
            sumi += lo * sc[2 * j] + hi * sc[2 * j + 1];
        }
        const float d = xd[i] * k_f16_to_f32(k_rd16(b)), dmin = xd[i] * k_f16_to_f32(k_rd16(b + 2));
        sumf = K_FMAF(-dmin, (float)summ, sumf);
        sumf = K_FMAF(d, (float)sumi, sumf);
    }
    return sumf;
}

static inline float k_dot_q6_K_generic(const uint8_t *w, const int8_t *xq, const float *xd, int cols) {
    float sumf = 0.0f;
    for (int i = 0; i < cols / K_QK; i++) {
        const uint8_t *b = w + i * K_Q6_K_BYTES;
        const int8_t *sc = (const int8_t *)(const void *)(b + 192);
        const int8_t *q8 = xq + i * K_QK;
        int32_t isum = 0;
        for (int n = 0; n < 2; n++) {
            const uint8_t *ql = b + n * 64, *qh = b + 128 + n * 32;
            const int8_t *y = q8 + n * 128;
            const int8_t *s = sc + n * 8;
            for (int k = 0; k < 4; k++) { /* sub-blocks of 32: k = 0..3, each two scales of 16 */
                for (int half = 0; half < 2; half++) {
                    int32_t dot = 0;
                    for (int l = half * 16; l < half * 16 + 16; l++) {
                        const int lo = (k & 1) ? ql[l + 32] : ql[l];
                        const int v = (((k < 2) ? (lo & 0xF) : (lo >> 4)) | (((qh[l] >> (2 * k)) & 3) << 4)) - 32;
                        dot += v * y[k * 32 + l];
                    }
                    isum += dot * s[2 * k + half];
                }
            }
        }
        sumf = K_FMAF(k_f16_to_f32(k_rd16(b + 208)) * xd[i], (float)isum, sumf);
    }
    return sumf;
}

/* out[b * ostride + r] = row r of w . activation row b */
static inline void k_matmul_q5_0_generic(float *out, const uint8_t *w, const int8_t *xq, const uint16_t *xd, int nb, int rows,
                                         int cols, int ostride) {
    const long rb = (long)(cols / 32) * K_Q5_0_BYTES;
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < nb; b++) {
            out[(long)b * ostride + r] = k_dot_q5_0_generic(w + r * rb, xq + (long)b * cols, xd + (long)b * (cols / 32), cols);
        }
    }
}

static inline void k_matmul_q4_K_generic(float *out, const uint8_t *w, const int8_t *xq, const float *xd, const uint16_t *xs,
                                         int nb, int rows, int cols, int ostride) {
    const long rb = (long)(cols / K_QK) * K_Q4_K_BYTES;
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < nb; b++) {
            out[(long)b * ostride + r] = k_dot_q4_K_generic(w + r * rb, xq + (long)b * cols, xd + (long)b * (cols / K_QK),
                                                            xs + (long)b * (cols / 16), cols);
        }
    }
}

static inline void k_matmul_q6_K_generic(float *out, const uint8_t *w, const int8_t *xq, const float *xd, int nb, int rows,
                                         int cols, int ostride) {
    const long rb = (long)(cols / K_QK) * K_Q6_K_BYTES;
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < nb; b++) {
            out[(long)b * ostride + r] = k_dot_q6_K_generic(w + r * rb, xq + (long)b * cols, xd + (long)b * (cols / K_QK), cols);
        }
    }
}

/* rows to f32 (embedding lookup), as ggml's dequantize_row_* */
static inline void k_dequant_row_q5_0(float *y, const uint8_t *w, int cols) {
    for (int ib = 0; ib < cols / 32; ib++) {
        const uint8_t *b = w + ib * K_Q5_0_BYTES;
        const float d = k_f16_to_f32(k_rd16(b));
        uint32_t qh;
        memcpy(&qh, b + 2, 4);
        for (int j = 0; j < 16; j++) {
            y[ib * 32 + j] = (float)(((b[6 + j] & 0x0F) | (int)(((qh >> j) & 1u) << 4)) - 16) * d;
            y[ib * 32 + j + 16] = (float)(((b[6 + j] >> 4) | (int)(((qh >> (j + 16)) & 1u) << 4)) - 16) * d;
        }
    }
}

static inline void k_dequant_row_q4_K(float *y, const uint8_t *w, int cols) {
    for (int i = 0; i < cols / K_QK; i++) {
        const uint8_t *b = w + i * K_Q4_K_BYTES, *q = b + 16;
        const float d = k_f16_to_f32(k_rd16(b)), dmin = k_f16_to_f32(k_rd16(b + 2));
        uint8_t sc[8], mn[8];
        k_q4_K_scales(b + 4, sc, mn);
        for (int j = 0; j < 4; j++) {
            const float d1 = d * sc[2 * j], m1 = dmin * mn[2 * j], d2 = d * sc[2 * j + 1], m2 = dmin * mn[2 * j + 1];
            for (int l = 0; l < 32; l++) *y++ = d1 * (float)(q[j * 32 + l] & 0xF) - m1;
            for (int l = 0; l < 32; l++) *y++ = d2 * (float)(q[j * 32 + l] >> 4) - m2;
        }
    }
}

static inline void k_dequant_row_q6_K(float *y, const uint8_t *w, int cols) {
    for (int i = 0; i < cols / K_QK; i++) {
        const uint8_t *b = w + i * K_Q6_K_BYTES;
        const float d = k_f16_to_f32(k_rd16(b + 208));
        for (int n = 0; n < 2; n++) {
            const uint8_t *ql = b + n * 64, *qh = b + 128 + n * 32;
            const int8_t *sc = (const int8_t *)(const void *)(b + 192 + n * 8);
            float *yy = y + n * 128;
            for (int l = 0; l < 32; l++) {
                const int is = l / 16;
                yy[l + 0] = d * sc[is + 0] * (float)(((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                yy[l + 32] = d * sc[is + 2] * (float)(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                yy[l + 64] = d * sc[is + 4] * (float)(((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                yy[l + 96] = d * sc[is + 6] * (float)(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
            }
        }
        y += K_QK;
    }
}

/* Causal attention for one query vector, all heads, grouped query attention.
 * q: [n_head][hd], kc/vc: position j at kc + j * kv_stride, kv head g at + g * hd.
 * out: [n_head][hd]. att: scratch of n_pos floats. scale applied as dot * scale. */
/* Heads [h0, h1) only; head h keeps its scores at att + h * att_stride (0: one shared
 * row, single core; the row length otherwise, so cores sharing the heads do not share
 * scratch). */
static inline void k_attn_generic(float *out, const float *q, const float *kc, const float *vc, float *att0, int n_pos,
                                  int n_head, int n_kv_head, int hd, int kv_stride, float scale, int att_stride, int h0,
                                  int h1) {
    const int gqa = n_head / n_kv_head;
    for (int h = h0; h < h1; h++) {
        const int g = h / gqa;
        const float *qh = q + h * hd;
        float *att = att0 + (long)h * att_stride;
        for (int j = 0; j < n_pos; j++) att[j] = k_dot_f32_generic(qh, kc + (long)j * kv_stride + g * hd, hd) * scale;
        k_softmax_generic(att, n_pos);
        float *oh = out + h * hd;
        for (int d = 0; d < hd; d++) oh[d] = 0.0f;
        for (int j = 0; j < n_pos; j++) {
            const float a = att[j];
            const float *vj = vc + (long)j * kv_stride + g * hd;
            for (int d = 0; d < hd; d++) oh[d] += a * vj[d];
        }
    }
}

/* ---- added for the generator ---- */

/* y = row tok of an F32 table [rows][cols] */
static inline void k_embed_f32(float *y, const float *table, int32_t tok, int cols) {
    memcpy(y, table + (long)tok * cols, (size_t)cols * sizeof(float));
}

/* y = row tok of a Q8_0 table, dequantized */
static inline void k_embed_q8_0(float *y, const int8_t *q, const uint16_t *d, int32_t tok, int cols) {
    k_dequant_row_q8_0_generic(y, q + (long)tok * cols, d + (long)tok * (cols / 32), cols);
}

static inline void k_embed_q5_0(float *y, const uint8_t *w, int32_t tok, int cols) {
    k_dequant_row_q5_0(y, w + (long)tok * (cols / 32) * K_Q5_0_BYTES, cols);
}

static inline void k_embed_q4_K(float *y, const uint8_t *w, int32_t tok, int cols) {
    k_dequant_row_q4_K(y, w + (long)tok * (cols / K_QK) * K_Q4_K_BYTES, cols);
}

static inline void k_embed_q6_K(float *y, const uint8_t *w, int32_t tok, int cols) {
    k_dequant_row_q6_K(y, w + (long)tok * (cols / K_QK) * K_Q6_K_BYTES, cols);
}

static inline void k_copy_f32(float *dst, const float *src, int n) {
    memcpy(dst, src, (size_t)n * sizeof(float));
}

/* RoPE in place on n_heads heads of hd, angles from a table row: cs[i], sn[i] for pair i.
 * NORM pairs (2i, 2i+1) (GGML_ROPE_TYPE_NORM), NEOX pairs (i, i + hd/2). */
static inline void k_rope_norm_generic(float *x, const float *cs, const float *sn, int n_heads, int hd) {
    for (int h = 0; h < n_heads; h++) {
        float *v = x + h * hd;
        for (int i = 0; i < hd / 2; i++) {
            const float x0 = v[2 * i];
            const float x1 = v[2 * i + 1];
            v[2 * i] = x0 * cs[i] - x1 * sn[i];
            v[2 * i + 1] = x0 * sn[i] + x1 * cs[i];
        }
    }
}

/* ---- hybrid models (qwen35): gated attention and gated DeltaNet ---- */

/* NEOX RoPE over the first rot dims of each head (pairs i, i + rot/2), the rest kept:
 * ggml_rope with n_dims < head size. */
static inline void k_rope_neox_part_generic(float *x, const float *cs, const float *sn, int n_heads, int hd, int rot) {
    const int half = rot / 2;
    for (int h = 0; h < n_heads; h++) {
        float *v = x + h * hd;
        for (int i = 0; i < half; i++) {
            const float x0 = v[i];
            const float x1 = v[i + half];
            v[i] = x0 * cs[i] - x1 * sn[i];
            v[i + half] = x0 * sn[i] + x1 * cs[i];
        }
    }
}

/* Interleaved M-RoPE (llama.cpp GGML_ROPE_TYPE_IMROPE, NEOX pairs (i, i + rot/2) over
 * the first rot dims): pair i takes the angle of position p[1] (y) when i % 3 == 1 and
 * i < 3 * s1, p[2] (x) when i % 3 == 2 and i < 3 * s2, p[0] (t) when i % 3 == 0 and
 * i < 3 * s0, else position 0. cs, sn: the tables [M_CTX][rot / 2]. */
static inline void k_rope_imrope_generic(float *x, const float *cs, const float *sn, const int32_t *p, int n_heads, int hd, int rot, int s0, int s1, int s2) {
    const int half = rot / 2;
    for (int i = 0; i < half; i++) {
        const int m = i % 3;
        const int32_t q = (m == 1 && i < 3 * s1) ? p[1] : (m == 2 && i < 3 * s2) ? p[2] : (m == 0 && i < 3 * s0) ? p[0] : 0;
        const float c = cs[(long)q * half + i], s = sn[(long)q * half + i];
        for (int h = 0; h < n_heads; h++) {
            float *v = x + h * hd;
            const float x0 = v[i], x1 = v[i + half];
            v[i] = x0 * c - x1 * s;
            v[i + half] = x0 * s + x1 * c;
        }
    }
}

/* y = x[off .. off + n] */
static inline void k_slice_f32(float *y, const float *x, int off, int n) {
    for (int i = 0; i < n; i++) y[i] = x[off + i];
}

/* x holds heads rows of [a (d) | b (d)]: split into a and b (heads x d each) */
static inline void k_split_heads_f32(float *a, float *b, const float *x, int heads, int d) {
    for (int h = 0; h < heads; h++) {
        for (int i = 0; i < d; i++) {
            a[h * d + i] = x[h * 2 * d + i];
            b[h * d + i] = x[h * 2 * d + d + i];
        }
    }
}

/* x *= sigmoid(g), ggml_sigmoid then ggml_mul */
static inline void k_sigmoid_mul_generic(float *x, const float *g, int n) {
    for (int i = 0; i < n; i++) x[i] = x[i] * (1.0f / (1.0f + expf(-g[i])));
}

/* Causal depthwise convolution of one token, then SiLU (ggml_ssm_conv + ggml_silu):
 * channel c sums w[c][j] * window[j] over the taps, window = the taps - 1 carried
 * inputs (oldest first) and the token; the carried inputs then shift by one. state is
 * [taps - 1][ch]; w is [ch][taps]. Channels [c0, c1) only (multicore: each core
 * owns a range of channels, which are independent). */
static inline void k_ssm_conv_silu_generic(float *y, const float *x, const float *w, float *state, int taps, int ch, int c0,
                                           int c1) {
    for (int c = c0; c < c1; c++) {
        float sumf = 0.0f;
        for (int j = 0; j < taps - 1; j++) sumf += state[j * ch + c] * w[c * taps + j];
        sumf += x[c] * w[c * taps + taps - 1];
        y[c] = sumf / (1.0f + expf(-sumf));
    }
    for (int j = 0; j < taps - 2; j++)
        for (int c = c0; c < c1; c++) state[j * ch + c] = state[(j + 1) * ch + c];
    for (int c = c0; c < c1; c++) state[(taps - 2) * ch + c] = x[c];
}

/* ggml_vec_dot_f32 / ggml_vec_mad_f32 in plain loops */
static inline float k_dot_f32(const float *a, const float *b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

/* l2 norm as llama.cpp's build_gdn_l2_norm: rms_norm(x, eps / n) * (1 / sqrt(n)) */
static inline void k_l2norm_gdn(float *y, const float *x, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += (double)(x[i] * x[i]);
    const float mean = (float)(sum / n);
    const float scale = 1.0f / sqrtf(mean + eps / (float)n);
    const float post = 1.0f / sqrtf((float)n);
    for (int i = 0; i < n; i++) y[i] = (x[i] * scale) * post;
}

/* One token of a gated DeltaNet layer (llama.cpp qwen35 build_layer_attn_linear and
 * ggml's gated_delta_net, scalar gate): qkv = [q (hk heads of s) | k (hk x s) |
 * v (hv x s)] after the convolution; q and k are l2 normalized; per v head h:
 * g = softplus(alpha + dt) * a, b = sigmoid(beta), S *= exp(g),
 * delta_j = (v_j - S_j . k) b, S_j += k delta_j, o_j = (S_j . q) / sqrt(s), where row j
 * of the head's state holds column j of the delta rule matrix. Then
 * y = rms_norm(o of each head) * norm * silu(z). state is [hv][s][s]. V heads [h0, h1)
 * only (multicore: heads are independent). */
static inline void k_delta_net_generic(float *y, const float *qkv, const float *z, const float *beta, const float *alpha,
                                       const float *a, const float *dt, const float *norm, float *state,
                                       int hk, int hv, int s, float eps, int h0, int h1) {
    float qn[512], kn[512], delta[512];
    const float scale = 1.0f / sqrtf((float)s);
    (void)hv;
    for (int h = h0; h < h1; h++) {
        const int hq = h % hk;
        k_l2norm_gdn(qn, qkv + hq * s, s, eps);
        k_l2norm_gdn(kn, qkv + hk * s + hq * s, s, eps);
        const float *v = qkv + 2 * hk * s + h * s;
        const float sp_in = alpha[h] + dt[h];
        const float sp = sp_in > 20.0f ? sp_in : log1pf(expf(sp_in));
        const float g = sp * a[h];
        const float b = 1.0f / (1.0f + expf(-beta[h]));
        float *S = state + (long)h * s * s;
        const float eg = expf(g);
        for (int i = 0; i < s * s; i++) S[i] *= eg;
        for (int j = 0; j < s; j++) delta[j] = (v[j] - k_dot_f32(S + j * s, kn, s)) * b;
        for (int j = 0; j < s; j++)
            for (int i = 0; i < s; i++) S[j * s + i] += kn[i] * delta[j];
        float *o = y + h * s;
        for (int j = 0; j < s; j++) o[j] = k_dot_f32(S + j * s, qn, s) * scale;
        /* gated RMS norm of the head */
        double sum = 0.0;
        for (int j = 0; j < s; j++) sum += (double)(o[j] * o[j]);
        const float mean = (float)(sum / s);
        const float rs = 1.0f / sqrtf(mean + eps);
        for (int j = 0; j < s; j++) {
            const float zz = z[h * s + j];
            o[j] = ((o[j] * rs) * norm[j]) * (zz / (1.0f + expf(-zz)));
        }
    }
}

static inline void k_rope_neox_generic(float *x, const float *cs, const float *sn, int n_heads, int hd) {
    const int half = hd / 2;
    for (int h = 0; h < n_heads; h++) {
        float *v = x + h * hd;
        for (int i = 0; i < half; i++) {
            const float x0 = v[i];
            const float x1 = v[i + half];
            v[i] = x0 * cs[i] - x1 * sn[i];
            v[i + half] = x0 * sn[i] + x1 * cs[i];
        }
    }
}
