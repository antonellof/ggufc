/* SmolLM2-135M-Instruct, hand written spike. Public API. */
#ifndef MODEL_H
#define MODEL_H

#include <stdint.h>

#include "weights_layout.h"

#define M_KV_DIM (M_N_KV_HEAD * M_HEAD_DIM)
#define M_GQA (M_N_HEAD / M_N_KV_HEAD)
#ifndef M_UBATCH
#define M_UBATCH 32 /* tokens per prefill chunk: weights are read once per chunk */
#endif
#define M_QBLK 32  /* Q8_0 block size */

/* Every buffer of the model. Statically sized; the caller owns one instance
 * (normally a static variable). No other memory is used. */
struct m_ctx {
    int32_t pos;                                    /* tokens in the KV cache */
    float k_cache[M_N_LAYER][M_CTX][M_KV_DIM];
    float v_cache[M_N_LAYER][M_CTX][M_KV_DIM];
    /* per chunk activations */
    float rope_cos[M_UBATCH][M_HEAD_DIM / 2];
    float rope_sin[M_UBATCH][M_HEAD_DIM / 2];
    float x[M_UBATCH][M_DIM];                       /* residual stream */
    float xb[M_UBATCH][M_DIM];                      /* normed input / attention output */
    float q[M_UBATCH][M_DIM];
    float k[M_UBATCH][M_KV_DIM];
    float v[M_UBATCH][M_KV_DIM];
    float att[M_CTX];                               /* scores of one head */
    float hb[M_UBATCH][M_FF];                       /* gate, then swiglu output */
    float hb2[M_UBATCH][M_FF];                      /* up */
    float logits[M_VOCAB];                          /* used when every position is wanted */
#if defined(M_WTYPE_Q8_0)
    int8_t xq[M_UBATCH][M_FF];                      /* activations quantized to Q8_0 */
    uint16_t xd[M_UBATCH][M_FF / M_QBLK];           /* their fp16 scales */
#endif
};
typedef struct m_ctx m_ctx;

typedef struct m_sample_cfg {
    float temperature; /* <= 0: greedy */
    int top_k;         /* 1..M_SAMPLE_MAX_K, used when temperature > 0 */
    float top_p;       /* (0, 1], applied after top_k */
} m_sample_cfg;
#define M_SAMPLE_MAX_K 64

#define M_RAM_BYTES ((unsigned long)sizeof(m_ctx))

#define M_ERR_CTX_FULL (-1)
#define M_ERR_ARG (-2)
#define M_ERR_UNSUPPORTED (-3)

void m_init(m_ctx *c); /* empties the KV cache (pos = 0); stale entries are never read */
int m_tokenize(const char *text, int32_t *out, int max);
int m_detokenize(int32_t tok, char *out, int max);
int m_eval(m_ctx *c, const int32_t *tok, int n, float *logits); /* logits: M_VOCAB floats, last token */
int32_t m_sample(const float *logits, const m_sample_cfg *cfg, uint32_t *rng);
int m_chat_prefix(int role, int32_t *out, int max);

#ifdef LOGITS_DUMP
/* Defined by the application. Called once per evaluated position. */
void m_logits_hook(int32_t pos, const float *logits);
#endif

#endif
