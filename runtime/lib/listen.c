/* Speech to text driver of a speech recognizer with an audio encoder: the model's
 * context, encoder state and audio embeddings live here as statics; the program uses
 * only listen.h, so it can also hold other models (whose model.h it includes instead).
 * Same prompt and greedy decoding as the demo's -a: an empty system turn, a user turn
 * holding only the audio, then the assistant turn ("language <name><asr_text>text"). */
#include "model.h"
#include "listen.h"

static m_ctx listen_ctx;
static m_hear listen_hear;
static float listen_embd[(long)M_HEAR_MAX_ROWS * M_DIM], listen_logits[M_VOCAB];
static int32_t listen_tok[M_CTX];
static int listen_gen;

static int listen_prefix(int role, int32_t *p, int *np) {
    const int k = m_chat_prefix(role, p + *np, 32 - *np);
    if (k < 0) return k;
    *np += k;
    return 0;
}

int listen_text(const float *pcm, int n, char *text, int max) {
    static const m_sample_cfg greedy = {0.0f, 1, 1.0f};
    static const char tag[] = "<asr_text>";
    int32_t p[32];
    uint32_t rng = 1;
    int np = 0, len = 0, start = -1;
    listen_gen = 0;
    if (!pcm || !text || max < 1) return M_ERR_ARG;
    text[0] = 0;
    const int rows = m_hear_encode_on(&listen_ctx, &listen_hear, pcm, n, listen_embd);
    if (rows < 0) return rows;
    if (listen_prefix(M_ROLE_SYSTEM, p, &np) || listen_prefix(M_ROLE_END, p, &np) || listen_prefix(M_ROLE_USER, p, &np) || np + 1 > 32) return M_ERR_ARG;
    p[np++] = M_TOK_AUDIO_START;
    m_init(&listen_ctx);
    if (m_eval(&listen_ctx, p, np, 0) != 0 || m_eval_embd(&listen_ctx, listen_embd, rows, 0) != 0) return M_ERR_ARG;
    np = 0;
    p[np++] = M_TOK_AUDIO_END;
    if (listen_prefix(M_ROLE_END, p, &np) || listen_prefix(M_ROLE_ASSISTANT, p, &np) || m_eval(&listen_ctx, p, np, listen_logits) != 0) return M_ERR_ARG;
    for (;;) {
        int32_t tok = m_sample(listen_logits, &greedy, &rng);
        listen_tok[listen_gen++] = tok;
        if (tok == M_TOK_EOT || tok == M_TOK_EOS) break;
        const int k = m_detokenize(tok, text + len, max - 1 - len);
        if (k < 0) return M_ERR_ARG;
        len += k;
        text[len] = 0;
        if (start < 0) { /* the transcript starts after the tag */
            for (int i = 0; i + (int)sizeof tag - 1 <= len; i++) {
                int j = 0;
                while (tag[j] && text[i + j] == tag[j]) j++;
                if (!tag[j]) {
                    start = i + j;
                    break;
                }
            }
        }
        if (listen_ctx.pos >= M_CTX || listen_gen >= M_CTX || m_eval(&listen_ctx, &tok, 1, listen_logits) != 0) break;
    }
    if (start > 0) { /* move the transcript to the front */
        int i = 0;
        for (; start + i < len; i++) text[i] = text[start + i];
        text[i] = 0;
        len = i;
    }
    return len;
}

void listen_worker(int core) {
#if M_CORES > 1
    m_worker(&listen_ctx, core);
#else
    (void)core;
#endif
}

int listen_ids(const int32_t **ids) {
    *ids = listen_tok;
    return listen_gen;
}
