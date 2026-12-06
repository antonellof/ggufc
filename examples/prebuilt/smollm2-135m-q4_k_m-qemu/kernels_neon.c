/* aarch64 NEON + dotprod kernels. Included into the model translation unit after
 * kernels_generic.c, whose helpers (fp16 conversion) it reuses for scalar tails.
 * Requires __ARM_NEON and __ARM_FEATURE_DOTPROD. */
#if !defined(__ARM_NEON) || !defined(__ARM_FEATURE_DOTPROD)
#error "kernels_neon.c needs NEON and dotprod (build with -mcpu=native or -march=armv8.2-a+dotprod)"
#endif
#include <arm_neon.h>
#include <float.h>

#define K_Q8_MAX_BLOCKS 256 /* cols <= 8192 for the Q8_0 matmul */

static inline void k_add_neon(float *y, const float *x, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vaddq_f32(vld1q_f32(y + i), vld1q_f32(x + i)));
    for (; i < n; i++) y[i] += x[i];
}

static inline float k_dot_f32_neon(const float *a, const float *b, int n) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= n; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

/* out[b][r] = sum_c w[r][c] * x[b][c]; four weight rows share each x load. */
/* As k_matmul_f32_neon with fp16 weights, widened exactly to f32 (vcvt_f32_f16). */
static inline float32x4_t k_ld_f16x4(const uint16_t *p) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
}

static inline void k_matmul_f16_neon(float *out, const uint16_t *w, const float *x, int nb, int rows, int cols, int ostride) {
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const uint16_t *w0 = w + (long)r * cols, *w1 = w0 + cols, *w2 = w1 + cols, *w3 = w2 + cols;
        for (int b = 0; b < nb; b++) {
            const float *xb = x + (long)b * cols;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
            int c = 0;
            for (; c + 4 <= cols; c += 4) {
                const float32x4_t xv = vld1q_f32(xb + c);
                a0 = vfmaq_f32(a0, k_ld_f16x4(w0 + c), xv);
                a1 = vfmaq_f32(a1, k_ld_f16x4(w1 + c), xv);
                a2 = vfmaq_f32(a2, k_ld_f16x4(w2 + c), xv);
                a3 = vfmaq_f32(a3, k_ld_f16x4(w3 + c), xv);
            }
            float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
            for (; c < cols; c++) {
                s0 += k_f16_to_f32(w0[c]) * xb[c];
                s1 += k_f16_to_f32(w1[c]) * xb[c];
                s2 += k_f16_to_f32(w2[c]) * xb[c];
                s3 += k_f16_to_f32(w3[c]) * xb[c];
            }
            float *o = out + (long)b * ostride + r;
            o[0] = s0;
            o[1] = s1;
            o[2] = s2;
            o[3] = s3;
        }
    }
    for (; r < rows; r++) {
        const uint16_t *wr = w + (long)r * cols;
        for (int b = 0; b < nb; b++) {
            const float *xb = x + (long)b * cols;
            float32x4_t a = vdupq_n_f32(0.0f);
            int c = 0;
            for (; c + 4 <= cols; c += 4) a = vfmaq_f32(a, k_ld_f16x4(wr + c), vld1q_f32(xb + c));
            float s = vaddvq_f32(a);
            for (; c < cols; c++) s += k_f16_to_f32(wr[c]) * xb[c];
            out[(long)b * ostride + r] = s;
        }
    }
}

static inline void k_matmul_f32_neon(float *out, const float *w, const float *x, int nb, int rows, int cols, int ostride) {
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const float *w0 = w + (long)r * cols, *w1 = w0 + cols, *w2 = w1 + cols, *w3 = w2 + cols;
        for (int b = 0; b < nb; b++) {
            const float *xb = x + (long)b * cols;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
            float32x4_t c0 = a0, c1 = a0, c2 = a0, c3 = a0;
            int c = 0;
            for (; c + 8 <= cols; c += 8) {
                const float32x4_t xv = vld1q_f32(xb + c);
                const float32x4_t xu = vld1q_f32(xb + c + 4);
                a0 = vfmaq_f32(a0, vld1q_f32(w0 + c), xv);
                a1 = vfmaq_f32(a1, vld1q_f32(w1 + c), xv);
                a2 = vfmaq_f32(a2, vld1q_f32(w2 + c), xv);
                a3 = vfmaq_f32(a3, vld1q_f32(w3 + c), xv);
                c0 = vfmaq_f32(c0, vld1q_f32(w0 + c + 4), xu);
                c1 = vfmaq_f32(c1, vld1q_f32(w1 + c + 4), xu);
                c2 = vfmaq_f32(c2, vld1q_f32(w2 + c + 4), xu);
                c3 = vfmaq_f32(c3, vld1q_f32(w3 + c + 4), xu);
            }
            float s0 = vaddvq_f32(vaddq_f32(a0, c0)), s1 = vaddvq_f32(vaddq_f32(a1, c1));
            float s2 = vaddvq_f32(vaddq_f32(a2, c2)), s3 = vaddvq_f32(vaddq_f32(a3, c3));
            for (; c < cols; c++) {
                s0 += w0[c] * xb[c];
                s1 += w1[c] * xb[c];
                s2 += w2[c] * xb[c];
                s3 += w3[c] * xb[c];
            }
            float *o = out + (long)b * ostride + r;
            o[0] = s0;
            o[1] = s1;
            o[2] = s2;
            o[3] = s3;
        }
    }
    for (; r < rows; r++) {
        for (int b = 0; b < nb; b++) {
            out[(long)b * ostride + r] = k_dot_f32_neon(w + (long)r * cols, x + (long)b * cols, cols);
        }
    }
}

/* Q8_0 activation quantization, as ggml's NEON quantize_row_q8_0 (round to nearest even). */
static inline void k_quantize_q8_0_neon(int8_t *q, uint16_t *d, const float *x, int n) {
    for (int blk = 0; blk < n / 32; blk++) {
        const float *xb = x + blk * 32;
        float32x4_t v[8];
        float32x4_t am = vdupq_n_f32(0.0f);
        for (int j = 0; j < 8; j++) {
            v[j] = vld1q_f32(xb + 4 * j);
            am = vmaxq_f32(am, vabsq_f32(v[j]));
        }
        const float amax = vmaxvq_f32(am);
        const float dd = amax / 127.0f;
        const float id = dd != 0.0f ? 1.0f / dd : 0.0f;
        d[blk] = k_f32_to_f16(dd);
        for (int j = 0; j < 8; j += 2) {
            const int32x4_t i0 = vcvtnq_s32_f32(vmulq_n_f32(v[j], id));
            const int32x4_t i1 = vcvtnq_s32_f32(vmulq_n_f32(v[j + 1], id));
            const int16x8_t h = vcombine_s16(vmovn_s32(i0), vmovn_s32(i1));
            vst1_s8(q + blk * 32 + 4 * j, vmovn_s16(h));
        }
    }
}

/* Software prefetch of weight rows that are read once per token: the hardware prefetcher
 * follows a few streams per core, and the matrix kernels read four rows at once. A hint
 * only; it changes no result. */
#define K_PREFETCH(p) __builtin_prefetch((const void *)(p), 0, 0)

static inline int32x4_t k_q8_blockdot(const int8_t *w, const int8_t *x) {
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w), vld1q_s8(x)), vld1q_s8(w + 16), vld1q_s8(x + 16));
}

/* Four block dots of one row reduced to [s0, s1, s2, s3]. */
static inline int32x4_t k_q8_dot4(const int8_t *w, const int8_t *x) {
    const int32x4_t a = k_q8_blockdot(w, x);
    const int32x4_t b = k_q8_blockdot(w + 32, x + 32);
    const int32x4_t c = k_q8_blockdot(w + 64, x + 64);
    const int32x4_t e = k_q8_blockdot(w + 96, x + 96);
    return vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, e));
}

static inline float32x4_t k_f16x4(const uint16_t *p) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
}

/* One activation row (decode): the same arithmetic as k_matmul_q8_0_neon with nb = 1, in
 * the same order, as a loop simple enough for the compiler to keep in registers, with the
 * four weight rows prefetched. */
static inline void k_matmul_q8_0_neon1(float *out, const int8_t *wq, const uint16_t *wd, const int8_t *xb,
                                       const uint16_t *xdb, int rows, int cols) {
    const int nblk = cols / 32;
    const int nblk4 = nblk & ~3;
    float xdf[K_Q8_MAX_BLOCKS];
    for (int k = 0; k < nblk; k++) xdf[k] = k_f16_to_f32(xdb[k]);
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const int8_t *q0 = wq + (long)r * cols, *q1 = q0 + cols, *q2 = q1 + cols, *q3 = q2 + cols;
        const uint16_t *d0 = wd + (long)r * nblk, *d1 = d0 + nblk, *d2 = d1 + nblk, *d3 = d2 + nblk;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
        for (int k = 0; k < nblk4; k += 4) {
            K_PREFETCH(q0 + k * 32 + 1024);
            K_PREFETCH(q1 + k * 32 + 1024);
            K_PREFETCH(q2 + k * 32 + 1024);
            K_PREFETCH(q3 + k * 32 + 1024);
            const float32x4_t dx = vld1q_f32(xdf + k);
            const int8_t *xk = xb + k * 32;
            a0 = vfmaq_f32(a0, vcvtq_f32_s32(k_q8_dot4(q0 + k * 32, xk)), vmulq_f32(k_f16x4(d0 + k), dx));
            a1 = vfmaq_f32(a1, vcvtq_f32_s32(k_q8_dot4(q1 + k * 32, xk)), vmulq_f32(k_f16x4(d1 + k), dx));
            a2 = vfmaq_f32(a2, vcvtq_f32_s32(k_q8_dot4(q2 + k * 32, xk)), vmulq_f32(k_f16x4(d2 + k), dx));
            a3 = vfmaq_f32(a3, vcvtq_f32_s32(k_q8_dot4(q3 + k * 32, xk)), vmulq_f32(k_f16x4(d3 + k), dx));
        }
        float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
        for (int k = nblk4; k < nblk; k++) {
            const int8_t *xk = xb + k * 32;
            s0 += (float)vaddvq_s32(k_q8_blockdot(q0 + k * 32, xk)) * (k_f16_to_f32(d0[k]) * xdf[k]);
            s1 += (float)vaddvq_s32(k_q8_blockdot(q1 + k * 32, xk)) * (k_f16_to_f32(d1[k]) * xdf[k]);
            s2 += (float)vaddvq_s32(k_q8_blockdot(q2 + k * 32, xk)) * (k_f16_to_f32(d2[k]) * xdf[k]);
            s3 += (float)vaddvq_s32(k_q8_blockdot(q3 + k * 32, xk)) * (k_f16_to_f32(d3[k]) * xdf[k]);
        }
        out[r] = s0;
        out[r + 1] = s1;
        out[r + 2] = s2;
        out[r + 3] = s3;
    }
    for (; r < rows; r++) {
        const int8_t *q0 = wq + (long)r * cols;
        const uint16_t *d0 = wd + (long)r * nblk;
        float s = 0.0f;
        for (int k = 0; k < nblk; k++) {
            s += (float)vaddvq_s32(k_q8_blockdot(q0 + k * 32, xb + k * 32)) * (k_f16_to_f32(d0[k]) * k_f16_to_f32(xdb[k]));
        }
        out[r] = s;
    }
}

/* out[b][r] = sum over blocks of dot(wq[r], xq[b]) * wd[r] * xd[b], four rows at a time. */
static inline void k_matmul_q8_0_neon(float *out, const int8_t *wq, const uint16_t *wd, const int8_t *xq,
                                      const uint16_t *xd, int nb, int rows, int cols, int ostride) {
    const int nblk = cols / 32;
    const int nblk4 = nblk & ~3;
    float xdf[K_Q8_MAX_BLOCKS];
    int r = 0;
    if (nb == 1) {
        k_matmul_q8_0_neon1(out, wq, wd, xq, xd, rows, cols);
        return;
    }
    for (; r + 4 <= rows; r += 4) {
        const int8_t *q0 = wq + (long)r * cols, *q1 = q0 + cols, *q2 = q1 + cols, *q3 = q2 + cols;
        const uint16_t *d0 = wd + (long)r * nblk, *d1 = d0 + nblk, *d2 = d1 + nblk, *d3 = d2 + nblk;
        for (int b = 0; b < nb; b++) {
            const int8_t *xb = xq + (long)b * cols;
            const uint16_t *xdb = xd + (long)b * nblk;
            for (int k = 0; k < nblk; k++) xdf[k] = k_f16_to_f32(xdb[k]);
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
            for (int k = 0; k < nblk4; k += 4) {
                const float32x4_t dx = vld1q_f32(xdf + k);
                const int8_t *xk = xb + k * 32;
                a0 = vfmaq_f32(a0, vcvtq_f32_s32(k_q8_dot4(q0 + k * 32, xk)), vmulq_f32(k_f16x4(d0 + k), dx));
                a1 = vfmaq_f32(a1, vcvtq_f32_s32(k_q8_dot4(q1 + k * 32, xk)), vmulq_f32(k_f16x4(d1 + k), dx));
                a2 = vfmaq_f32(a2, vcvtq_f32_s32(k_q8_dot4(q2 + k * 32, xk)), vmulq_f32(k_f16x4(d2 + k), dx));
                a3 = vfmaq_f32(a3, vcvtq_f32_s32(k_q8_dot4(q3 + k * 32, xk)), vmulq_f32(k_f16x4(d3 + k), dx));
            }
            float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
            for (int k = nblk4; k < nblk; k++) {
                const int8_t *xk = xb + k * 32;
                s0 += (float)vaddvq_s32(k_q8_blockdot(q0 + k * 32, xk)) * (k_f16_to_f32(d0[k]) * xdf[k]);
                s1 += (float)vaddvq_s32(k_q8_blockdot(q1 + k * 32, xk)) * (k_f16_to_f32(d1[k]) * xdf[k]);
                s2 += (float)vaddvq_s32(k_q8_blockdot(q2 + k * 32, xk)) * (k_f16_to_f32(d2[k]) * xdf[k]);
                s3 += (float)vaddvq_s32(k_q8_blockdot(q3 + k * 32, xk)) * (k_f16_to_f32(d3[k]) * xdf[k]);
            }
            float *o = out + (long)b * ostride + r;
            o[0] = s0;
            o[1] = s1;
            o[2] = s2;
            o[3] = s3;
        }
    }
    for (; r < rows; r++) {
        const int8_t *q0 = wq + (long)r * cols;
        const uint16_t *d0 = wd + (long)r * nblk;
        for (int b = 0; b < nb; b++) {
            const int8_t *xb = xq + (long)b * cols;
            const uint16_t *xdb = xd + (long)b * nblk;
            float s = 0.0f;
            for (int k = 0; k < nblk; k++) {
                s += (float)vaddvq_s32(k_q8_blockdot(q0 + k * 32, xb + k * 32)) *
                     (k_f16_to_f32(d0[k]) * k_f16_to_f32(xdb[k]));
            }
            out[(long)b * ostride + r] = s;
        }
    }
}

/* expf on 4 lanes: x = n*ln2 + r, |r| <= ln2/2, exp(r) by a degree 7 Taylor
 * polynomial (truncation < 6e-9 relative), times 2^n built in the exponent bits.
 * Inputs are clamped to [-87.3, 88.7]; results below 2^-126 flush toward 0. */
static inline float32x4_t k_expf4(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3f)), vdupq_n_f32(88.7f));
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));      /* ln2 hi */
    r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));                 /* ln2 lo */
    float32x4_t p = vdupq_n_f32(1.0f / 5040.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    const int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

static inline float k_expf1(float x) { return vgetq_lane_f32(k_expf4(vdupq_n_f32(x)), 0); }

/* in place softmax, sum in double as the generic kernel and ggml do */
static inline void k_softmax_neon(float *x, int n) {
    float32x4_t mv = vdupq_n_f32(-FLT_MAX);
    int i = 0;
    for (; i + 4 <= n; i += 4) mv = vmaxq_f32(mv, vld1q_f32(x + i));
    float max = vmaxvq_f32(mv);
    for (; i < n; i++) max = x[i] > max ? x[i] : max;
    const float32x4_t m4 = vdupq_n_f32(max);
    float64x2_t s2 = vdupq_n_f64(0.0);
    double sum = 0.0;
    for (i = 0; i + 4 <= n; i += 4) {
        const float32x4_t e = k_expf4(vsubq_f32(vld1q_f32(x + i), m4));
        vst1q_f32(x + i, e);
        s2 = vaddq_f64(s2, vaddq_f64(vcvt_f64_f32(vget_low_f32(e)), vcvt_high_f64_f32(e)));
    }
    for (; i < n; i++) {
        x[i] = k_expf1(x[i] - max);
        sum += (double)x[i];
    }
    sum += vaddvq_f64(s2);
    const float inv = (float)(1.0 / sum);
    for (i = 0; i + 4 <= n; i += 4) vst1q_f32(x + i, vmulq_n_f32(vld1q_f32(x + i), inv));
    for (; i < n; i++) x[i] *= inv;
}

/* g = silu(g) * u */
static inline void k_swiglu_neon(float *g, const float *u, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x = vld1q_f32(g + i);
        const float32x4_t s = vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), k_expf4(vnegq_f32(x))));
        vst1q_f32(g + i, vmulq_f32(s, vld1q_f32(u + i)));
    }
    for (; i < n; i++) g[i] = g[i] / (1.0f + k_expf1(-g[i])) * u[i];
}

/* Attention, same contract as k_attn_generic. hd must be 64 (checked at compile
 * time by the caller); other head sizes use k_attn_neon. */
static inline void k_attn64_neon(float *out, const float *q, const float *kc, const float *vc, float *att0, int n_pos,
                                 int n_head, int n_kv_head, int kv_stride, float scale, int att_stride, int h0, int h1) {
    const int gqa = n_head / n_kv_head;
    for (int h = h0; h < h1; h++) {
        const int g = h / gqa;
        float *att = att0 + (long)h * att_stride;
        const float *qh = q + h * 64;
        float32x4_t qv[16];
        for (int d = 0; d < 16; d++) qv[d] = vld1q_f32(qh + 4 * d);
        const float *kj = kc + g * 64;
        for (int j = 0; j < n_pos; j++, kj += kv_stride) {
            float32x4_t a0 = vmulq_f32(qv[0], vld1q_f32(kj));
            float32x4_t a1 = vmulq_f32(qv[1], vld1q_f32(kj + 4));
            float32x4_t a2 = vmulq_f32(qv[2], vld1q_f32(kj + 8));
            float32x4_t a3 = vmulq_f32(qv[3], vld1q_f32(kj + 12));
            for (int d = 4; d < 16; d += 4) {
                a0 = vfmaq_f32(a0, qv[d], vld1q_f32(kj + 4 * d));
                a1 = vfmaq_f32(a1, qv[d + 1], vld1q_f32(kj + 4 * d + 4));
                a2 = vfmaq_f32(a2, qv[d + 2], vld1q_f32(kj + 4 * d + 8));
                a3 = vfmaq_f32(a3, qv[d + 3], vld1q_f32(kj + 4 * d + 12));
            }
            att[j] = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) * scale;
        }
        k_softmax_neon(att, n_pos);
        float32x4_t o[16];
        for (int d = 0; d < 16; d++) o[d] = vdupq_n_f32(0.0f);
        const float *vj = vc + g * 64;
        for (int j = 0; j < n_pos; j++, vj += kv_stride) {
            const float a = att[j];
            for (int d = 0; d < 16; d++) o[d] = vfmaq_n_f32(o[d], vld1q_f32(vj + 4 * d), a);
        }
        float *oh = out + h * 64;
        for (int d = 0; d < 16; d++) vst1q_f32(oh + 4 * d, o[d]);
    }
}

/* Attention for any head size, same contract as k_attn_generic: dot products and the
 * weighted sum of values four lanes at a time. */
static inline void k_attn_neon(float *out, const float *q, const float *kc, const float *vc, float *att0, int n_pos,
                               int n_head, int n_kv_head, int hd, int kv_stride, float scale, int att_stride, int h0, int h1) {
    const int gqa = n_head / n_kv_head;
    for (int h = h0; h < h1; h++) {
        const int g = h / gqa;
        const float *qh = q + h * hd;
        float *att = att0 + (long)h * att_stride;
        const float *kj = kc + g * hd;
        for (int j = 0; j < n_pos; j++, kj += kv_stride) att[j] = k_dot_f32_neon(qh, kj, hd) * scale;
        k_softmax_neon(att, n_pos);
        float *oh = out + h * hd;
        int d = 0;
        for (; d + 16 <= hd; d += 16) {
            float32x4_t o0 = vdupq_n_f32(0.0f), o1 = o0, o2 = o0, o3 = o0;
            const float *vj = vc + g * hd + d;
            for (int j = 0; j < n_pos; j++, vj += kv_stride) {
                const float a = att[j];
                o0 = vfmaq_n_f32(o0, vld1q_f32(vj), a);
                o1 = vfmaq_n_f32(o1, vld1q_f32(vj + 4), a);
                o2 = vfmaq_n_f32(o2, vld1q_f32(vj + 8), a);
                o3 = vfmaq_n_f32(o3, vld1q_f32(vj + 12), a);
            }
            vst1q_f32(oh + d, o0);
            vst1q_f32(oh + d + 4, o1);
            vst1q_f32(oh + d + 8, o2);
            vst1q_f32(oh + d + 12, o3);
        }
        for (; d + 4 <= hd; d += 4) {
            float32x4_t o0 = vdupq_n_f32(0.0f);
            const float *vj = vc + g * hd + d;
            for (int j = 0; j < n_pos; j++, vj += kv_stride) o0 = vfmaq_n_f32(o0, vld1q_f32(vj), att[j]);
            vst1q_f32(oh + d, o0);
        }
        for (; d < hd; d++) {
            float o = 0.0f;
            const float *vj = vc + g * hd + d;
            for (int j = 0; j < n_pos; j++, vj += kv_stride) o += att[j] * vj[0];
            oh[d] = o;
        }
    }
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
#define K_HAVE_I8MM 1
/* broadcast one fp16 scale to 4 float lanes */
static inline float32x4_t k_f16_bcast(const uint16_t *p) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_dup_u16(p)));
}

static inline int8x16_t k_zip_lo(int8x16_t a, int8x16_t b) {
    return vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
}
static inline int8x16_t k_zip_hi(int8x16_t a, int8x16_t b) {
    return vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
}

/* Q8_0 matmul for nb >= 4 activation rows with i8mm (smmla): tiles of 4 weight rows
 * x 4 activation rows. Each smmla multiplies a 2x8 slice of two weight rows by an
 * 8x2 slice of two activation rows. The activation rows are taken K_I8_G groups of 4
 * at a time: zipped once into smmla order with their scale pairs, then every weight
 * tile (zipped once per chunk, its scales converted once) runs over them. Float
 * accumulation is block sequential per output, as in the generic kernel. Rows and
 * activation rows outside full tiles go through the dotprod kernel. */
#define K_I8_G 2
static inline void k_i8_zip4(int8_t *z, const int8_t *r0, int cols) {
    const int8_t *r1 = r0 + cols, *r2 = r1 + cols, *r3 = r2 + cols;
    for (int o = 0; o < cols; o += 16, z += 64) {
        const int8x16_t a = vld1q_s8(r0 + o), b = vld1q_s8(r1 + o), c = vld1q_s8(r2 + o), e = vld1q_s8(r3 + o);
        vst1q_s8(z, k_zip_lo(a, b));
        vst1q_s8(z + 16, k_zip_hi(a, b));
        vst1q_s8(z + 32, k_zip_lo(c, e));
        vst1q_s8(z + 48, k_zip_hi(c, e));
    }
}

static inline void k_matmul_q8_0_i8mm(float *out, const int8_t *wq, const uint16_t *wd, const int8_t *xq,
                                      const uint16_t *xd, int nb, int rows, int cols, int ostride) {
    const int nblk = cols / 32;
    const int b4 = nb & ~3;
    const int r4 = rows & ~3;
    int8_t xz[K_I8_G][4 * 32 * K_Q8_MAX_BLOCKS], wz[4 * 32 * K_Q8_MAX_BLOCKS];
    float32x4_t dxp[K_I8_G][2][K_Q8_MAX_BLOCKS], dw[2][K_Q8_MAX_BLOCKS];
    for (int bc = 0; bc < b4; bc += 4 * K_I8_G) {
        const int ng = (b4 - bc) / 4 < K_I8_G ? (b4 - bc) / 4 : K_I8_G;
        for (int g = 0; g < ng; g++) {
            const int bq = bc + 4 * g;
            k_i8_zip4(xz[g], xq + (long)bq * cols, cols);
            for (int k = 0; k < nblk; k++) {
                const float a = k_f16_to_f32(xd[(long)bq * nblk + k]);
                const float b = k_f16_to_f32(xd[(long)(bq + 1) * nblk + k]);
                const float c = k_f16_to_f32(xd[(long)(bq + 2) * nblk + k]);
                const float e = k_f16_to_f32(xd[(long)(bq + 3) * nblk + k]);
                const float p01[4] = {a, b, a, b}, p23[4] = {c, e, c, e};
                dxp[g][0][k] = vld1q_f32(p01);
                dxp[g][1][k] = vld1q_f32(p23);
            }
        }
        for (int r = 0; r < r4; r += 4) {
            const uint16_t *d0 = wd + (long)r * nblk, *d1 = d0 + nblk, *d2 = d1 + nblk, *d3 = d2 + nblk;
            k_i8_zip4(wz, wq + (long)r * cols, cols);
            for (int k = 0; k < nblk; k++) {
                dw[0][k] = vcombine_f32(vget_low_f32(k_f16_bcast(d0 + k)), vget_low_f32(k_f16_bcast(d1 + k)));
                dw[1][k] = vcombine_f32(vget_low_f32(k_f16_bcast(d2 + k)), vget_low_f32(k_f16_bcast(d3 + k)));
            }
            for (int g = 0; g < ng; g++) {
                const int8_t *xg = xz[g], *wg = wz;
                float32x4_t f00 = vdupq_n_f32(0.0f), f01 = f00, f10 = f00, f11 = f00;
                for (int k = 0; k < nblk; k++) {
                    int32x4_t i00 = vdupq_n_s32(0), i01 = i00, i10 = i00, i11 = i00;
                    for (int h = 0; h < 2; h++, xg += 64, wg += 64) {
                        const int8x16_t a01l = vld1q_s8(wg), a01h = vld1q_s8(wg + 16);
                        const int8x16_t a23l = vld1q_s8(wg + 32), a23h = vld1q_s8(wg + 48);
                        const int8x16_t b01l = vld1q_s8(xg), b01h = vld1q_s8(xg + 16);
                        const int8x16_t b23l = vld1q_s8(xg + 32), b23h = vld1q_s8(xg + 48);
                        i00 = vmmlaq_s32(vmmlaq_s32(i00, a01l, b01l), a01h, b01h);
                        i01 = vmmlaq_s32(vmmlaq_s32(i01, a01l, b23l), a01h, b23h);
                        i10 = vmmlaq_s32(vmmlaq_s32(i10, a23l, b01l), a23h, b01h);
                        i11 = vmmlaq_s32(vmmlaq_s32(i11, a23l, b23l), a23h, b23h);
                    }
                    f00 = vfmaq_f32(f00, vcvtq_f32_s32(i00), vmulq_f32(dw[0][k], dxp[g][0][k]));
                    f01 = vfmaq_f32(f01, vcvtq_f32_s32(i01), vmulq_f32(dw[0][k], dxp[g][1][k]));
                    f10 = vfmaq_f32(f10, vcvtq_f32_s32(i10), vmulq_f32(dw[1][k], dxp[g][0][k]));
                    f11 = vfmaq_f32(f11, vcvtq_f32_s32(i11), vmulq_f32(dw[1][k], dxp[g][1][k]));
                }
                /* f00 = [r0b0, r0b1, r1b0, r1b1], f01: b2 b3, f10: rows r2 r3 */
                float *o0 = out + (long)(bc + 4 * g) * ostride + r, *o1 = o0 + ostride, *o2 = o1 + ostride, *o3 = o2 + ostride;
                o0[0] = vgetq_lane_f32(f00, 0);
                o1[0] = vgetq_lane_f32(f00, 1);
                o0[1] = vgetq_lane_f32(f00, 2);
                o1[1] = vgetq_lane_f32(f00, 3);
                o2[0] = vgetq_lane_f32(f01, 0);
                o3[0] = vgetq_lane_f32(f01, 1);
                o2[1] = vgetq_lane_f32(f01, 2);
                o3[1] = vgetq_lane_f32(f01, 3);
                o0[2] = vgetq_lane_f32(f10, 0);
                o1[2] = vgetq_lane_f32(f10, 1);
                o0[3] = vgetq_lane_f32(f10, 2);
                o1[3] = vgetq_lane_f32(f10, 3);
                o2[2] = vgetq_lane_f32(f11, 0);
                o3[2] = vgetq_lane_f32(f11, 1);
                o2[3] = vgetq_lane_f32(f11, 2);
                o3[3] = vgetq_lane_f32(f11, 3);
            }
        }
        if (r4 < rows) { /* leftover weight rows for these activation rows */
            for (int b = bc; b < bc + 4 * ng; b++) {
                for (int r = r4; r < rows; r++) {
                    k_matmul_q8_0_neon(out + (long)b * ostride + r, wq + (long)r * cols, wd + (long)r * nblk,
                                       xq + (long)b * cols, xd + (long)b * nblk, 1, 1, cols, ostride);
                }
            }
        }
    }
    if (b4 < nb) {
        k_matmul_q8_0_neon(out + (long)b4 * ostride, wq, wd, xq + (long)b4 * cols, xd + (long)b4 * nblk, nb - b4, rows,
                           cols, ostride);
    }
}
#endif

/* dispatch: i8mm tiles for prefill chunks, dotprod for decode */
static inline void k_matmul_q8_0_auto(float *out, const int8_t *wq, const uint16_t *wd, const int8_t *xq,
                                      const uint16_t *xd, int nb, int rows, int cols, int ostride) {
#if defined(K_HAVE_I8MM)
    if (nb >= 4) {
        k_matmul_q8_0_i8mm(out, wq, wd, xq, xd, nb, rows, cols, ostride);
        return;
    }
#endif
    k_matmul_q8_0_neon(out, wq, wd, xq, xd, nb, rows, cols, ostride);
}

/* ---- Q5_0, Q4_K, Q6_K (GGUF blocks as stored, see kernels_generic.c) ----
 * Integer sums with dotprod, exact; each block is combined into the float sum with the
 * same expression and order as the generic kernel, so results are bit identical. */

/* 32 Q5_0 weights of one block as int8 (value - 16): lo = elements 0..15, hi = 16..31 */
static inline void k_q5_0_unpack(const uint8_t *b, int8x16_t *lo, int8x16_t *hi) {
    static const uint8_t bit[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    static const uint8_t i0[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    static const uint8_t i1[16] = {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
    uint32_t qh;
    memcpy(&qh, b + 2, 4);
    const uint8x16_t hb = vreinterpretq_u8_u32(vdupq_n_u32(qh));
    const uint8x16_t m = vld1q_u8(bit), x10 = vdupq_n_u8(0x10);
    const uint8x16_t qs = vld1q_u8(b + 6);
    /* value - 16 = low nibble - (high bit clear ? 16 : 0) */
    const uint8x16_t n0 = vbicq_u8(x10, vtstq_u8(vqtbl1q_u8(hb, vld1q_u8(i0)), m));
    const uint8x16_t n1 = vbicq_u8(x10, vtstq_u8(vqtbl1q_u8(hb, vld1q_u8(i1)), m));
    *lo = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(qs, vdupq_n_u8(0x0F)), n0));
    *hi = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(qs, 4), n1));
}

/* Four rows at a time: per block one int32 dot per row, combined per row (one lane per
 * row) as sumf = fma(d_w * d_x, sum, sumf), as the generic kernel's
 * K_FMAF does. */
static inline float k_f16s(uint16_t h) { return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0); }

static inline void k_matmul_q5_0_neon(float *out, const uint8_t *w, const int8_t *xq, const uint16_t *xd, int nb, int rows,
                                      int cols, int ostride) {
    const int nblk = cols / 32;
    const long rb = (long)nblk * K_Q5_0_BYTES;
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const uint8_t *w0 = w + r * rb;
        for (int b0 = 0; b0 < nb; b0 += 4) { /* up to four activation rows share each unpacked block */
            const int bt = nb - b0 < 4 ? nb - b0 : 4;
            float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (int ib = 0; ib < nblk; ib++) {
                int8x16_t lo[4], hi[4];
                uint16x4_t dw = vdup_n_u16(0);
                for (int j = 0; j < 4; j++) {
                    const uint8_t *bj = w0 + j * rb + ib * K_Q5_0_BYTES;
                    k_q5_0_unpack(bj, &lo[j], &hi[j]);
                    dw = vset_lane_u16(k_rd16(bj), dw, 0);
                    dw = vext_u16(dw, dw, 1); /* rotate: after four steps lane j holds row j */
                }
                const float32x4_t dwf = vcvt_f32_f16(vreinterpret_f16_u16(dw));
                for (int t = 0; t < bt; t++) {
                    const int8_t *x = xq + (long)(b0 + t) * cols + ib * 32;
                    const int8x16_t x0 = vld1q_s8(x), x1 = vld1q_s8(x + 16);
                    int32x4_t p[4];
                    for (int j = 0; j < 4; j++) p[j] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo[j], x0), hi[j], x1);
                    const int32x4_t isum = vpaddq_s32(vpaddq_s32(p[0], p[1]), vpaddq_s32(p[2], p[3]));
                    const float32x4_t dd = vmulq_n_f32(dwf, k_f16s(xd[(long)(b0 + t) * nblk + ib]));
                    acc[t] = vfmaq_f32(acc[t], dd, vcvtq_f32_s32(isum));
                }
            }
            for (int t = 0; t < bt; t++) vst1q_f32(out + (long)(b0 + t) * ostride + r, acc[t]);
        }
    }
    for (; r < rows; r++) {
        const uint8_t *wr = w + r * rb;
        for (int b = 0; b < nb; b++) {
            const int8_t *x = xq + (long)b * cols;
            const uint16_t *d = xd + (long)b * nblk;
            float sumf = 0.0f;
            for (int ib = 0; ib < nblk; ib++) {
                int8x16_t lo, hi;
                k_q5_0_unpack(wr + ib * K_Q5_0_BYTES, &lo, &hi);
                const int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(x + ib * 32)), hi, vld1q_s8(x + ib * 32 + 16));
                sumf = K_FMAF(k_f16s(k_rd16(wr + ib * K_Q5_0_BYTES)) * k_f16s(d[ib]), (float)vaddvq_s32(p), sumf);
            }
            out[(long)b * ostride + r] = sumf;
        }
    }
}

/* The 8 six-bit scales and mins of a Q4_K block as k_q4_K_scales computes them, with
 * 32-bit word operations instead of 16 byte-wise ones (the same values). */
static inline void k_q4_K_scales_w(const uint8_t *s12, uint32_t sc[2], uint32_t mn[2]) {
    uint32_t u[3];
    memcpy(u, s12, 12);
    sc[0] = u[0] & 0x3f3f3f3fu;
    mn[0] = u[1] & 0x3f3f3f3fu;
    sc[1] = (u[2] & 0x0f0f0f0fu) | (((u[0] >> 6) & 0x03030303u) << 4);
    mn[1] = ((u[2] >> 4) & 0x0f0f0f0fu) | (((u[1] >> 6) & 0x03030303u) << 4);
}

/* Q4_K, four weight rows by up to four activation rows. Per 256 block and row: the mins
 * term and the scaled sum are exact integers; the float combination per lane is
 * sumf = fms(dmin, summ, sumf) then fma(d, sumi, sumf), as the generic kernel's two
 * K_FMAF steps. The integer sums are kept in vector lanes (each sub-block's dot product
 * times its scale, accumulated per row) and reduced once per block for the four rows
 * together; each activation sub-block is loaded once for the four rows. Integer
 * arithmetic is exact, so the order of these steps does not change any result. */
static inline void k_matmul_q4_K_neon(float *out, const uint8_t *w, const int8_t *xq, const float *xd, const uint16_t *xs,
                                      int nb, int rows, int cols, int ostride) {
    const int nblk = cols / K_QK;
    const long rb = (long)nblk * K_Q4_K_BYTES;
    const uint8x16_t m4 = vdupq_n_u8(0xF);
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        for (int b0 = 0; b0 < nb; b0 += 4) {
            const int bt = nb - b0 < 4 ? nb - b0 : 4;
            float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (int i = 0; i < nblk; i++) {
                const uint8_t *bw[4];
                uint32_t scw[4][2], mnw[4][2];
                uint16_t dv[4], mv[4];
                for (int j = 0; j < 4; j++) {
                    bw[j] = w + (long)(r + j) * rb + i * K_Q4_K_BYTES;
                    K_PREFETCH(bw[j] + 4 * K_Q4_K_BYTES);
                    K_PREFETCH(bw[j] + 4 * K_Q4_K_BYTES + 64);
                    K_PREFETCH(bw[j] + 4 * K_Q4_K_BYTES + 128);
                    k_q4_K_scales_w(bw[j] + 4, scw[j], mnw[j]);
                    dv[j] = k_rd16(bw[j]);
                    mv[j] = k_rd16(bw[j] + 2);
                }
                const float32x4_t dwf = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dv)));
                const float32x4_t mwf = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(mv)));
                for (int t = 0; t < bt; t++) {
                    const long bb = b0 + t;
                    const int8_t *q8 = xq + bb * cols + i * K_QK;
                    const int16x8_t bs = vpaddq_s16(vld1q_s16((const int16_t *)(const void *)(xs + bb * (cols / 16) + i * 16)),
                                                    vld1q_s16((const int16_t *)(const void *)(xs + bb * (cols / 16) + i * 16 + 8)));
                    int32x4_t vm[4], vi[4];
                    for (int j = 0; j < 4; j++) {
                        const int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(vld1_u32(mnw[j]))));
                        vm[j] = vaddq_s32(vmull_s16(vget_low_s16(bs), vget_low_s16(mins)), vmull_s16(vget_high_s16(bs), vget_high_s16(mins)));
                        vi[j] = vdupq_n_s32(0);
                    }
                    for (int k = 0; k < 4; k++) {
                        const int8x16_t y0 = vld1q_s8(q8 + k * 64), y1 = vld1q_s8(q8 + k * 64 + 16);
                        const int8x16_t y2 = vld1q_s8(q8 + k * 64 + 32), y3 = vld1q_s8(q8 + k * 64 + 48);
                        for (int j = 0; j < 4; j++) {
                            const uint8_t *q4 = bw[j] + 16 + k * 32;
                            const uint8x16_t a0 = vld1q_u8(q4), a1 = vld1q_u8(q4 + 16);
                            const int32x4_t lo = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(a0, m4)), y0),
                                                           vreinterpretq_s8_u8(vandq_u8(a1, m4)), y1);
                            const int32x4_t hi = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(a0, 4)), y2),
                                                           vreinterpretq_s8_u8(vshrq_n_u8(a1, 4)), y3);
                            const uint8_t *scb = (const uint8_t *)scw[j];
                            vi[j] = vmlaq_n_s32(vi[j], lo, scb[2 * k]);
                            vi[j] = vmlaq_n_s32(vi[j], hi, scb[2 * k + 1]);
                        }
                    }
                    /* [row 0, row 1, row 2, row 3] */
                    const int32x4_t summ = vpaddq_s32(vpaddq_s32(vm[0], vm[1]), vpaddq_s32(vm[2], vm[3]));
                    const int32x4_t sumi = vpaddq_s32(vpaddq_s32(vi[0], vi[1]), vpaddq_s32(vi[2], vi[3]));
                    const float dx = xd[bb * nblk + i];
                    const float32x4_t d = vmulq_n_f32(dwf, dx), dmin = vmulq_n_f32(mwf, dx);
                    acc[t] = vfmsq_f32(acc[t], dmin, vcvtq_f32_s32(summ));
                    acc[t] = vfmaq_f32(acc[t], d, vcvtq_f32_s32(sumi));
                }
            }
            for (int t = 0; t < bt; t++) vst1q_f32(out + (long)(b0 + t) * ostride + r, acc[t]);
        }
    }
    for (; r < rows; r++) {
        for (int b = 0; b < nb; b++) {
            out[(long)b * ostride + r] = k_dot_q4_K_generic(w + r * rb, xq + (long)b * cols, xd + (long)b * nblk, xs + (long)b * (cols / 16), cols);
        }
    }
}

/* The 6-bit values of four 16-byte groups of a Q6_K half block, minus 32. */
static inline void k_q6_K_unpack(const uint8_t *ql, const uint8_t *qh, int half, int8x16_t v[4]) {
    const uint8x16_t m6 = vdupq_n_u8(0x3F), m30 = vdupq_n_u8(0x30);
    const int8x16_t k32 = vdupq_n_s8(32);
    const uint8x16_t l0 = vld1q_u8(ql + half * 16), l1 = vld1q_u8(ql + 32 + half * 16);
    const uint8x16_t h = vld1q_u8(qh + half * 16);
    /* low nibble | (2 high bits << 4): shift-insert the high bits above the nibble and clear
     * bits 6-7, or insert the nibble below the high bits already at bits 4-5 */
    v[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vsliq_n_u8(l0, h, 4), m6)), k32);
    v[1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vsliq_n_u8(l1, vshrq_n_u8(h, 2), 4), m6)), k32);
    v[2] = vsubq_s8(vreinterpretq_s8_u8(vsriq_n_u8(vandq_u8(h, m30), l0, 4)), k32);
    v[3] = vsubq_s8(vreinterpretq_s8_u8(vsriq_n_u8(vandq_u8(vshrq_n_u8(h, 2), m30), l1, 4)), k32);
}

/* Q6_K, four weight rows by up to four activation rows; per lane
 * sumf = fma(d_w * d_x, isum, sumf) as the generic kernel. The integer sum isum of a row
 * and block is exact: sub-block dot products times their int8 scales are accumulated in
 * vector lanes, the scales loaded as vectors, each activation group loaded once for the
 * four rows, and the lanes reduced once per block for the four rows together. */
static inline void k_matmul_q6_K_neon(float *out, const uint8_t *w, const int8_t *xq, const float *xd, int nb, int rows,
                                      int cols, int ostride) {
    const int nblk = cols / K_QK;
    const long rb = (long)nblk * K_Q6_K_BYTES;
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        for (int b0 = 0; b0 < nb; b0 += 4) {
            const int bt = nb - b0 < 4 ? nb - b0 : 4;
            float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (int i = 0; i < nblk; i++) {
                const uint8_t *bw[4];
                uint16_t dv[4];
                int32x4_t scl[4][2][2]; /* row, n, half: scales {s[half], s[2+half], s[4+half], s[6+half]} */
                for (int j = 0; j < 4; j++) {
                    bw[j] = w + (long)(r + j) * rb + i * K_Q6_K_BYTES;
                    K_PREFETCH(bw[j] + 4 * K_Q6_K_BYTES);
                    K_PREFETCH(bw[j] + 4 * K_Q6_K_BYTES + 64);
                    K_PREFETCH(bw[j] + 4 * K_Q6_K_BYTES + 128);
                    K_PREFETCH(bw[j] + 4 * K_Q6_K_BYTES + 192);
                    dv[j] = k_rd16(bw[j] + 208);
                    const int8x8x2_t e = vld2_s8((const int8_t *)(const void *)(bw[j] + 192)); /* even, odd */
                    const int16x8_t ev = vmovl_s8(e.val[0]), od = vmovl_s8(e.val[1]);
                    scl[j][0][0] = vmovl_s16(vget_low_s16(ev));
                    scl[j][1][0] = vmovl_s16(vget_high_s16(ev));
                    scl[j][0][1] = vmovl_s16(vget_low_s16(od));
                    scl[j][1][1] = vmovl_s16(vget_high_s16(od));
                }
                const float32x4_t dwf = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dv)));
                for (int t = 0; t < bt; t++) {
                    const long bb = b0 + t;
                    const int8_t *q8 = xq + bb * cols + i * K_QK;
                    int32x4_t iv[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
                    for (int n = 0; n < 2; n++) {
                        const int8_t *y = q8 + n * 128;
                        for (int half = 0; half < 2; half++) {
                            const int8x16_t y0 = vld1q_s8(y + half * 16), y1 = vld1q_s8(y + 32 + half * 16);
                            const int8x16_t y2 = vld1q_s8(y + 64 + half * 16), y3 = vld1q_s8(y + 96 + half * 16);
                            for (int j = 0; j < 4; j++) {
                                int8x16_t v[4];
                                k_q6_K_unpack(bw[j] + n * 64, bw[j] + 128 + n * 32, half, v);
                                const int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), v[0], y0);
                                const int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), v[1], y1);
                                const int32x4_t p2 = vdotq_s32(vdupq_n_s32(0), v[2], y2);
                                const int32x4_t p3 = vdotq_s32(vdupq_n_s32(0), v[3], y3);
                                iv[j] = vmlaq_s32(iv[j], vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), scl[j][n][half]);
                            }
                        }
                    }
                    const int32x4_t isum = vpaddq_s32(vpaddq_s32(iv[0], iv[1]), vpaddq_s32(iv[2], iv[3]));
                    acc[t] = vfmaq_f32(acc[t], vmulq_n_f32(dwf, xd[bb * nblk + i]), vcvtq_f32_s32(isum));
                }
            }
            for (int t = 0; t < bt; t++) vst1q_f32(out + (long)(b0 + t) * ostride + r, acc[t]);
        }
    }
    for (; r < rows; r++) {
        for (int b = 0; b < nb; b++) {
            out[(long)b * ostride + r] = k_dot_q6_K_generic(w + r * rb, xq + (long)b * cols, xd + (long)b * nblk, cols);
        }
    }
}

/* ---- gated DeltaNet (see k_delta_net_generic) ----
 * One pass per state row j of a head: S_j *= exp(g), delta_j = (v_j - S_j . k) b,
 * S_j += k delta_j, o_j = (S_j . q) / sqrt(s); the rows of a head are independent, so
 * this is the generic kernel's arithmetic per element with vector dot products. */
static inline float k_dn_scale_dot(float *S, float eg, const float *k, int s) {
    const float32x4_t e = vdupq_n_f32(eg);
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0;
    int i = 0;
    for (; i + 8 <= s; i += 8) {
        const float32x4_t s0 = vmulq_f32(vld1q_f32(S + i), e), s1 = vmulq_f32(vld1q_f32(S + i + 4), e);
        vst1q_f32(S + i, s0);
        vst1q_f32(S + i + 4, s1);
        a0 = vfmaq_f32(a0, s0, vld1q_f32(k + i));
        a1 = vfmaq_f32(a1, s1, vld1q_f32(k + i + 4));
    }
    for (; i + 4 <= s; i += 4) {
        const float32x4_t s0 = vmulq_f32(vld1q_f32(S + i), e);
        vst1q_f32(S + i, s0);
        a0 = vfmaq_f32(a0, s0, vld1q_f32(k + i));
    }
    float d = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < s; i++) {
        S[i] *= eg;
        d += S[i] * k[i];
    }
    return d;
}

static inline float k_dn_update_dot(float *S, float delta, const float *k, const float *q, int s) {
    const float32x4_t dv = vdupq_n_f32(delta);
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0;
    int i = 0;
    for (; i + 8 <= s; i += 8) {
        const float32x4_t s0 = vfmaq_f32(vld1q_f32(S + i), vld1q_f32(k + i), dv);
        const float32x4_t s1 = vfmaq_f32(vld1q_f32(S + i + 4), vld1q_f32(k + i + 4), dv);
        vst1q_f32(S + i, s0);
        vst1q_f32(S + i + 4, s1);
        a0 = vfmaq_f32(a0, s0, vld1q_f32(q + i));
        a1 = vfmaq_f32(a1, s1, vld1q_f32(q + i + 4));
    }
    for (; i + 4 <= s; i += 4) {
        const float32x4_t s0 = vfmaq_f32(vld1q_f32(S + i), vld1q_f32(k + i), dv);
        vst1q_f32(S + i, s0);
        a0 = vfmaq_f32(a0, s0, vld1q_f32(q + i));
    }
    float o = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < s; i++) {
        S[i] += k[i] * delta;
        o += S[i] * q[i];
    }
    return o;
}

static inline void k_delta_net_neon(float *y, const float *qkv, const float *z, const float *beta, const float *alpha,
                                    const float *a, const float *dt, const float *norm, float *state, int hk, int hv, int s,
                                    float eps, int h0, int h1) {
    float qn[512], kn[512];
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
        const float eg = expf(g);
        float *S = state + (long)h * s * s;
        float *o = y + h * s;
        for (int j = 0; j < s; j++) {
            float *Sj = S + (long)j * s;
            const float delta = (v[j] - k_dn_scale_dot(Sj, eg, kn, s)) * b;
            o[j] = k_dn_update_dot(Sj, delta, kn, qn, s) * scale;
        }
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
