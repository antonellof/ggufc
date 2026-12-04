/* SmolLM2-135M-Instruct, hand written spike.
 *
 * Llama decoder: token embedding, M_N_LAYER x (RMSNorm, GQA attention with RoPE,
 * residual, RMSNorm, SwiGLU MLP, residual), final RMSNorm, tied output head.
 *
 * No heap, no file I/O, no recursion, no function pointers. Every dimension is a
 * compile time constant from weights_layout.h. Weights are the const symbol
 * m_weights, linked from weights.S with .incbin.
 *
 * Build flags:
 *   M_WTYPE_F32 / M_WTYPE_Q8_0  from weights_layout.h
 *   SPIKE_NEON                  use kernels_neon.c (aarch64 NEON + dotprod)
 *   LOGITS_DUMP                 compute the output head for every position and
 *                               call m_logits_hook()
 */
#include "model.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "kernels_generic.c"
#if defined(SPIKE_NEON)
#include "kernels_neon.c"
#define K_RMSNORM k_rmsnorm_generic
#define K_ADD k_add_neon
#define K_SWIGLU k_swiglu_neon
#if M_HEAD_DIM == 64
#define K_ATTN(o, q, k, v, att, n, stride, scale) k_attn64_neon(o, q, k, v, att, n, M_N_HEAD, M_N_KV_HEAD, stride, scale)
#else
#define K_ATTN(o, q, k, v, att, n, stride, scale) \
    k_attn_generic(o, q, k, v, att, n, M_N_HEAD, M_N_KV_HEAD, M_HEAD_DIM, stride, scale)
#endif
#define K_MATMUL_F32 k_matmul_f32_neon
#define K_DOT_F32 k_dot_f32_neon
#define K_QUANTIZE_Q8_0 k_quantize_q8_0_neon
#define K_MATMUL_Q8_0 k_matmul_q8_0_auto
#else
#define K_RMSNORM k_rmsnorm_generic
#define K_ADD k_add_generic
#define K_SWIGLU k_swiglu_generic
#define K_ATTN(o, q, k, v, att, n, stride, scale) \
    k_attn_generic(o, q, k, v, att, n, M_N_HEAD, M_N_KV_HEAD, M_HEAD_DIM, stride, scale)
#define K_MATMUL_F32 k_matmul_f32_generic
#define K_DOT_F32 k_dot_f32_generic
#define K_QUANTIZE_Q8_0 k_quantize_q8_0_generic
#define K_MATMUL_Q8_0 k_matmul_q8_0_generic
#endif

#if !defined(M_WTYPE_F32) && !defined(M_WTYPE_Q8_0)
#error "weights_layout.h must define M_WTYPE_F32 or M_WTYPE_Q8_0"
#endif
#if M_DIM % M_QBLK != 0 || M_FF % M_QBLK != 0
#error "dimensions must be multiples of the Q8_0 block"
#endif

extern const unsigned char m_weights[];

/* SPIKE_PROF: section timers for profiling builds only (not part of the library
 * contract; uses clock_gettime). m_prof_ns[i] accumulates nanoseconds. */
#ifdef SPIKE_PROF
#include <time.h>
enum { P_MATMUL, P_ATTN, P_NORM_ROPE, P_SWIGLU_ADD, P_QUANT, P_HEAD, P_N };
unsigned long long m_prof_ns[P_N];
static unsigned long long prof_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (unsigned long long)t.tv_sec * 1000000000ull + (unsigned long long)t.tv_nsec;
}
#define PROF_BEGIN() unsigned long long prof_t_ = prof_now()
#define PROF_MARK(k)                       \
    do {                                   \
        unsigned long long n_ = prof_now(); \
        m_prof_ns[k] += n_ - prof_t_;      \
        prof_t_ = n_;                      \
    } while (0)
#else
#define PROF_BEGIN() ((void)0)
#define PROF_MARK(k) ((void)0)
#endif

#define WF(off) ((const float *)(const void *)(m_weights + (off)))
#define WQ(off) ((const int8_t *)(const void *)(m_weights + (off)))
#define WD(off) ((const uint16_t *)(const void *)(m_weights + (off)))

void m_init(m_ctx *c) {
    c->pos = 0; /* entries at or after pos are never read, so no memset */
}

/* RoPE angles for nb positions starting at p0, computed exactly as ggml's rope
 * cache: float recurrence theta *= theta_scale. */
static void rope_angles(m_ctx *c, int p0, int nb) {
    const float theta_scale = powf(M_ROPE_BASE, -2.0f / (float)M_ROPE_DIM);
    for (int b = 0; b < nb; b++) {
        float theta = (float)(p0 + b);
        for (int i = 0; i < M_HEAD_DIM / 2; i++) {
            c->rope_cos[b][i] = cosf(theta);
            c->rope_sin[b][i] = sinf(theta);
            theta *= theta_scale;
        }
    }
}

/* Linear layer on nb rows of activations: out[nb][rows] = x[nb][cols] * W^T.
 * For Q8_0 the activations are first quantized to Q8_0, as ggml does. */
#if defined(M_WTYPE_F32)
#define LINEAR(c, out, name, l, x, nb, rows, cols) \
    K_MATMUL_F32((out), WF(name[l]), (x), (nb), (rows), (cols))
#define LINEAR_PRE(c, x, nb, cols) ((void)0)
#else
#define LINEAR(c, out, name, l, x, nb, rows, cols) \
    K_MATMUL_Q8_0((out), WQ(name##_Q[l]), WD(name##_D[l]), &(c)->xq[0][0], &(c)->xd[0][0], (nb), (rows), (cols))
#define LINEAR_PRE(c, x, nb, cols)                                                      \
    do {                                                                                \
        for (int b_ = 0; b_ < (nb); b_++)                                               \
            K_QUANTIZE_Q8_0(&(c)->xq[0][0] + b_ * (cols), &(c)->xd[0][0] + b_ * ((cols) / M_QBLK), \
                            (x) + b_ * (cols), (cols));                                 \
    } while (0)
#endif

static void embed(m_ctx *c, const int32_t *tok, int nb) {
    for (int b = 0; b < nb; b++) {
#if defined(M_WTYPE_F32)
        memcpy(c->x[b], WF(W_TOKEN_EMBD) + (long)tok[b] * M_DIM, sizeof(c->x[b]));
#else
        k_dequant_row_q8_0_generic(c->x[b], WQ(W_TOKEN_EMBD_Q) + (long)tok[b] * M_DIM,
                                   WD(W_TOKEN_EMBD_D) + (long)tok[b] * (M_DIM / M_QBLK), M_DIM);
#endif
    }
}

static void rope(const m_ctx *c, float *v, int n_heads, int b) {
    const float *cs = c->rope_cos[b];
    const float *sn = c->rope_sin[b];
    for (int h = 0; h < n_heads; h++) {
        float *x = v + h * M_HEAD_DIM;
        for (int i = 0; i < M_HEAD_DIM / 2; i++) {
            const float x0 = x[2 * i];
            const float x1 = x[2 * i + 1];
            x[2 * i] = x0 * cs[i] - x1 * sn[i];
            x[2 * i + 1] = x0 * sn[i] + x1 * cs[i];
        }
    }
}

/* Causal attention for one query token at position pos, all heads, layer l. */
static void attend(m_ctx *c, int l, const float *q, float *out, int pos) {
    K_ATTN(out, q, &c->k_cache[l][0][0], &c->v_cache[l][0][0], c->att, pos + 1, M_KV_DIM, 1.0f / sqrtf((float)M_HEAD_DIM));
}

static void head(m_ctx *c, const float *x, float *logits) {
    float *xn = c->xb[0];
    K_RMSNORM(xn, x, WF(W_OUTPUT_NORM), M_DIM, M_NORM_EPS);
#if defined(M_WTYPE_F32)
    K_MATMUL_F32(logits, WF(W_TOKEN_EMBD), xn, 1, M_VOCAB, M_DIM);
#else
    LINEAR_PRE(c, xn, 1, M_DIM);
    K_MATMUL_Q8_0(logits, WQ(W_TOKEN_EMBD_Q), WD(W_TOKEN_EMBD_D), &c->xq[0][0], &c->xd[0][0], 1, M_VOCAB, M_DIM);
#endif
}

/* Evaluate nb <= M_UBATCH tokens at positions c->pos .. c->pos + nb - 1. */
static void eval_chunk(m_ctx *c, const int32_t *tok, int nb) {
    const int p0 = c->pos;
    rope_angles(c, p0, nb);
    embed(c, tok, nb);
    PROF_BEGIN();
    for (int l = 0; l < M_N_LAYER; l++) {
        /* attention */
        for (int b = 0; b < nb; b++) K_RMSNORM(c->xb[b], c->x[b], WF(W_ATTN_NORM[l]), M_DIM, M_NORM_EPS);
        PROF_MARK(P_NORM_ROPE);
        LINEAR_PRE(c, &c->xb[0][0], nb, M_DIM);
        PROF_MARK(P_QUANT);
        LINEAR(c, &c->q[0][0], W_ATTN_Q, l, &c->xb[0][0], nb, M_DIM, M_DIM);
        LINEAR(c, &c->k[0][0], W_ATTN_K, l, &c->xb[0][0], nb, M_KV_DIM, M_DIM);
        LINEAR(c, &c->v[0][0], W_ATTN_V, l, &c->xb[0][0], nb, M_KV_DIM, M_DIM);
        PROF_MARK(P_MATMUL);
        for (int b = 0; b < nb; b++) {
            rope(c, c->q[b], M_N_HEAD, b);
            rope(c, c->k[b], M_N_KV_HEAD, b);
            memcpy(c->k_cache[l][p0 + b], c->k[b], sizeof(c->k[b]));
            memcpy(c->v_cache[l][p0 + b], c->v[b], sizeof(c->v[b]));
        }
        PROF_MARK(P_NORM_ROPE);
        for (int b = 0; b < nb; b++) attend(c, l, c->q[b], c->xb[b], p0 + b);
        PROF_MARK(P_ATTN);
        LINEAR_PRE(c, &c->xb[0][0], nb, M_DIM);
        PROF_MARK(P_QUANT);
        LINEAR(c, &c->q[0][0], W_ATTN_OUTPUT, l, &c->xb[0][0], nb, M_DIM, M_DIM);
        PROF_MARK(P_MATMUL);
        for (int b = 0; b < nb; b++) K_ADD(c->x[b], c->q[b], M_DIM);

        /* SwiGLU MLP */
        for (int b = 0; b < nb; b++) K_RMSNORM(c->xb[b], c->x[b], WF(W_FFN_NORM[l]), M_DIM, M_NORM_EPS);
        PROF_MARK(P_NORM_ROPE);
        LINEAR_PRE(c, &c->xb[0][0], nb, M_DIM);
        PROF_MARK(P_QUANT);
        LINEAR(c, &c->hb[0][0], W_FFN_GATE, l, &c->xb[0][0], nb, M_FF, M_DIM);
        LINEAR(c, &c->hb2[0][0], W_FFN_UP, l, &c->xb[0][0], nb, M_FF, M_DIM);
        PROF_MARK(P_MATMUL);
        for (int b = 0; b < nb; b++) K_SWIGLU(c->hb[b], c->hb2[b], M_FF);
        PROF_MARK(P_SWIGLU_ADD);
        LINEAR_PRE(c, &c->hb[0][0], nb, M_FF);
        PROF_MARK(P_QUANT);
        LINEAR(c, &c->q[0][0], W_FFN_DOWN, l, &c->hb[0][0], nb, M_DIM, M_FF);
        PROF_MARK(P_MATMUL);
        for (int b = 0; b < nb; b++) K_ADD(c->x[b], c->q[b], M_DIM);
        PROF_MARK(P_SWIGLU_ADD);
    }
    c->pos = p0 + nb;
}

int m_eval(m_ctx *c, const int32_t *tok, int n, float *logits) {
    if (n <= 0 || !tok) return M_ERR_ARG;
    if (c->pos + n > M_CTX) return M_ERR_CTX_FULL;
    for (int i = 0; i < n; i++) {
        if (tok[i] < 0 || tok[i] >= M_VOCAB) return M_ERR_ARG;
    }
    for (int done = 0; done < n;) {
        const int nb = n - done < M_UBATCH ? n - done : M_UBATCH;
        eval_chunk(c, tok + done, nb);
#ifdef LOGITS_DUMP
        for (int b = 0; b < nb; b++) {
            head(c, c->x[b], c->logits); /* head() writes xb[0] and xq only, x is intact */
            m_logits_hook(c->pos - nb + b, c->logits);
        }
#endif
        done += nb;
        if (done == n && logits) {
            PROF_BEGIN();
            head(c, c->x[nb - 1], logits);
            PROF_MARK(P_HEAD);
        }
    }
    return 0;
}

/* Sampling: greedy when temperature <= 0, otherwise top-k, temperature, top-p. */
int32_t m_sample(const float *logits, const m_sample_cfg *cfg, uint32_t *rng) {
    if (!cfg || cfg->temperature <= 0.0f) {
        int32_t best = 0;
        for (int32_t i = 1; i < M_VOCAB; i++) best = logits[i] > logits[best] ? i : best;
        return best;
    }
    int k = cfg->top_k < 1 ? 1 : (cfg->top_k > M_SAMPLE_MAX_K ? M_SAMPLE_MAX_K : cfg->top_k);
    int32_t idx[M_SAMPLE_MAX_K];
    float val[M_SAMPLE_MAX_K];
    int n = 0;
    for (int32_t i = 0; i < M_VOCAB; i++) { /* keep the k largest, sorted descending */
        if (n == k && logits[i] <= val[n - 1]) continue;
        int j = n < k ? n++ : n - 1;
        while (j > 0 && val[j - 1] < logits[i]) {
            val[j] = val[j - 1];
            idx[j] = idx[j - 1];
            j--;
        }
        val[j] = logits[i];
        idx[j] = i;
    }
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        val[i] = expf((val[i] - val[0]) / cfg->temperature);
        sum += val[i];
    }
    float cum = 0.0f;
    int keep = n;
    for (int i = 0; i < n; i++) {
        cum += val[i] / sum;
        if (cum >= cfg->top_p) {
            keep = i + 1;
            break;
        }
    }
    float tot = 0.0f;
    for (int i = 0; i < keep; i++) tot += val[i];
    /* xorshift32 */
    uint32_t s = *rng ? *rng : 0x9e3779b9u;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    *rng = s;
    float u = (float)(s >> 8) / 16777216.0f * tot;
    for (int i = 0; i < keep; i++) {
        u -= val[i];
        if (u <= 0.0f) return idx[i];
    }
    return idx[keep - 1];
}

/* The tokenizer and chat template are not part of the spike. */
int m_tokenize(const char *text, int32_t *out, int max) {
    (void)text;
    (void)out;
    (void)max;
    return M_ERR_UNSUPPORTED;
}

int m_detokenize(int32_t tok, char *out, int max) {
    (void)tok;
    (void)out;
    (void)max;
    return M_ERR_UNSUPPORTED;
}

int m_chat_prefix(int role, int32_t *out, int max) {
    (void)role;
    (void)out;
    (void)max;
    return M_ERR_UNSUPPORTED;
}
