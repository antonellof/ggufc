/* Text to speech driver of a TTS model with a speech decoder: the model's context and
 * decoder state live here as statics; the program uses only say.h, so it can also hold
 * another model (whose model.h it includes instead). */
#include "model.h"
#include "say.h"

static m_ctx say_ctx;
static m_voice say_voice;
static int32_t say_tok[M_CTX];
static float say_logits[M_VOCAB], say_h[M_DIM];
static int say_n, say_gen, say_state; /* prompt length, generated ids, 0 idle 1 speaking */

int say_begin(const char *text) {
    say_state = 0;
    say_gen = 0;
    say_tok[0] = M_TOK_EOS; /* [STOP] */
    say_tok[1] = M_TOK_TTS_TEXT;
    const int nt = m_tokenize(text, say_tok + 2, M_CTX - 4);
    if (nt < 0) return M_ERR_ARG;
    say_n = nt + 3;
    say_tok[say_n - 1] = M_TOK_TTS_START;
    m_init(&say_ctx);
    m_voice_init(&say_voice);
    if (m_eval(&say_ctx, say_tok, say_n, say_logits) != 0) return M_ERR_ARG;
    say_state = 1;
    return 0;
}

int say_step(float *pcm, int max, int *done) {
    static const m_sample_cfg greedy = {0.0f, 1, 1.0f};
    uint32_t rng = 1;
    int k;
    *done = 1;
    if (max < SAY_MAX_PCM) return M_ERR_ARG;
    if (say_state != 1) return 0;
    const int32_t tok = m_sample(say_logits, &greedy, &rng);
    say_tok[say_n + say_gen++] = tok;
    if (tok != M_TOK_EOS && say_n + say_gen < M_CTX) {
        /* the hidden state that predicted a speech token is one decoder frame */
        if (m_hidden(&say_ctx, say_h) != M_DIM) return M_ERR_ARG;
        k = m_voice_push(&say_voice, say_h, pcm, max);
        if (k < 0 || m_eval(&say_ctx, &tok, 1, say_logits) != 0) return M_ERR_ARG;
        *done = 0;
        return k;
    }
    say_state = 0;
    k = m_voice_end(&say_voice, pcm, max);
    return k == M_ERR_ARG ? 0 : k; /* fewer than 2 frames: silence */
}

int say_ids(const int32_t **ids) {
    *ids = say_tok + say_n;
    return say_gen;
}
