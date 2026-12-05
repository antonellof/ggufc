/* Vision tower state (Qwen3.5 / Qwen3-VL's), statically sized by the S_* constants that
 * ggufc writes into model.h. Fixed part of every generated model.h with a vision tower. */
struct m_see {
    float pix[S_NP * S_PL];   /* patches in the processor's order, [patch][channel][y][x] */
    float h[S_NP * S_D];      /* residual stream */
    float x[S_NP * S_D];      /* normalized rows, attention output, feed forward output */
    float qkv[S_NP * 3 * S_D]; /* [patch][q | k | v] */
    float s[S_CORES * S_NP];  /* attention scores of one query, per core */
    float f[S_NP * S_FF];     /* feed forward rows; output projection; merger rows */
    float m[S_NT * S_D4];     /* post_ln rows, merge^2 patches per image token */
    float out[S_NT * S_OUT];  /* image rows for callers without their own buffer (m_decide_frame) */
#ifdef S_Q8
    int8_t xq[S_XQ];          /* linear inputs quantized to Q8_0 */
    uint16_t xd[S_XQ / 32];   /* their fp16 scales */
#endif
};
typedef struct m_see m_see;

int m_see_encode(m_see *s, const uint8_t *rgb, float *embd);
#ifdef M_SEE_PIX_HOOK
void m_see_pix_hook(const float *pix); /* defined by a test: S_NP x S_PL floats */
#endif
