/* Generic C99 kernels. Included into the model translation unit so constant
 * dimensions at the call sites specialize the loops. No compiler extensions. */
#include <math.h>
#include <stdint.h>
#include <string.h>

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

/* out[b][r] = sum_c w[r][c] * x[b][c] */
static inline void k_matmul_f32_generic(float *out, const float *w, const float *x, int nb, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const float *wr = w + (long)r * cols;
        for (int b = 0; b < nb; b++) {
            out[(long)b * rows + r] = k_dot_f32_generic(wr, x + (long)b * cols, cols);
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
                                         const uint16_t *xd, int nb, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const int8_t *q = wq + (long)r * cols;
        const uint16_t *d = wd + (long)r * (cols / 32);
        for (int b = 0; b < nb; b++) {
            out[(long)b * rows + r] = k_dot_q8_0_generic(q, d, xq + (long)b * cols, xd + (long)b * (cols / 32), cols);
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

/* Causal attention for one query vector, all heads, grouped query attention.
 * q: [n_head][hd], kc/vc: position j at kc + j * kv_stride, kv head g at + g * hd.
 * out: [n_head][hd]. att: scratch of n_pos floats. scale applied as dot * scale. */
static inline void k_attn_generic(float *out, const float *q, const float *kc, const float *vc, float *att, int n_pos,
                                  int n_head, int n_kv_head, int hd, int kv_stride, float scale) {
    const int gqa = n_head / n_kv_head;
    for (int h = 0; h < n_head; h++) {
        const int g = h / gqa;
        const float *qh = q + h * hd;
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
