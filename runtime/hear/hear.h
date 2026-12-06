/* Audio encoder state (Qwen3-ASR's), statically sized by the H_* constants that ggufc
 * writes into model.h. Fixed part of every generated model.h with an audio encoder.
 * H_CORES (= M_CORES) cores each have their own scratch rows. */
struct m_hear {
    float mel[H_MEL * H_MAX_FRAMES]; /* log mel spectrogram, [bin][frame] */
    float fr[H_CORES][H_NFFT];       /* one windowed frame, per core */
    float pw[H_CORES][H_NBIN];       /* its power spectrum */
    float mx[H_CORES];               /* largest log mel value of each core's frames */
    float x0[H_MEL * H_CHUNK];       /* one chunk of the spectrogram, [bin][frame] */
    float c1[H_F1 * H_T1 * H_CH];    /* convolution outputs, [bin][time][channel] */
    float c2[H_F2 * H_T2 * H_CH];
    float c3[H_F3 * H_T3 * H_CH];
    float col[H_CORES][H_COL];       /* im2col rows of one output row, per core */
    float feat[H_T3 * H_FEAT];       /* the tokens of a chunk, before conv_out */
    float h[H_WROWS * H_D];          /* residual stream of a window */
    float x[H_WROWS * H_D];          /* normalized rows, then attention output */
    float q[H_WROWS * H_D];
    float k[H_WROWS * H_D];
    float v[H_WROWS * H_D];
    float s[H_CORES][H_WROWS];       /* attention scores of one query, per core */
    float f[H_WROWS * H_FF];         /* feed forward rows */
    int8_t xq[H_WROWS * H_FF];       /* Q8_0 input rows of a matmul */
    uint16_t xd[H_WROWS * H_FF / 32];
};
typedef struct m_hear m_hear;

int m_hear_encode(m_hear *h, const float *pcm, int n, float *embd);
/* the same on every core of c (its workers wait in m_worker); bit identical */
int m_hear_encode_on(m_ctx *c, m_hear *h, const float *pcm, int n, float *embd);
