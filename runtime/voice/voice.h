/* Speech decoder state (Soprano's Vocos), statically sized by the V_* constants that
 * ggufc writes into model.h. Fixed part of every generated model.h with a voice. */
struct m_voice {
    int32_t nf;      /* frames pushed */
    int32_t np;      /* upsampled rows waiting in pend */
    int32_t skip;    /* samples still to drop at the start (n_fft / 2, as llama.cpp) */
    int32_t nhead;   /* rows the head has turned into audio */
    int32_t emitted; /* samples written */
    int32_t base[V_NBLK + 1]; /* per stage (blocks, then the head): first row held */
    int32_t cnt[V_NBLK + 1];  /* rows held */
    int32_t done[V_NBLK + 1]; /* rows a block has output */
    float prev[V_IN];         /* the last frame */
    float pend[V_CHUNK][V_IN];
    float buf[V_NBLK + 1][V_ROWS][V_D];
    float t1[V_ROWS][V_D];
    float t2[V_ROWS * V_SCR];
    float spec[2 * V_NFFT]; /* complex input of the inverse FFT */
    float fft[2 * V_NFFT];
    float ov[V_NFFT]; /* overlap-add of the windowed frames */
    float ws[V_NFFT]; /* sum of the squared windows */
};
typedef struct m_voice m_voice;

void m_voice_init(m_voice *v);
int m_voice_push(m_voice *v, const float *frame, float *pcm, int max);
int m_voice_end(m_voice *v, float *pcm, int max);
