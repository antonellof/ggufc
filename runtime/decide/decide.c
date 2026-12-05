/* Decision heads (Vision-Jev's noul head) over the backbone and vision tower. Fixed part
 * of every generated model.c built with --decide: ggufc defines D_W (head width), D_EPS,
 * D_TEMP (calibration temperature), the weight offsets (D_W_*), d_system (the system
 * prompt) and M_DEC_TEXT.
 *
 * One frame, many questions: m_decide_frame evaluates the image and the task line
 * once and keeps the state after it; m_decide_noul restarts from that state for every
 * question. The system turn before the image is the same for every frame: evaluated
 * after m_init only, then restored. A state is the position, the rope position and
 * the DeltaNet states: KV entries at or past the position are never read, and those
 * before it are not overwritten, so the KV cache needs no copy.
 *
 * The prompt is Vision-Jev's (vision_jev/train/sft.py, conversation and question_text,
 * rendered by the Qwen3.5 chat template with enable_thinking false):
 *   <|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n
 *   <|vision_start|>{image rows}<|vision_end|>
 *   Task: noul\n\n[Visible state: {state}\n\n]Question: {question}\n\n
 *   Return exactly {"noul":true} or {"noul":false}.<|im_end|>\n
 *   <|im_start|>assistant\n<think>\n\n</think>\n\n
 * The question text (state and question) is tokenized as one string; the task line
 * apart (it ends in a newline run, which the pre-tokenizer never joins to the
 * following letters; the ids gate checks it). */

#if !defined(M_SSM_LAYERS) || !defined(M_MROPE) || !defined(M_SEE)
#error "decision heads need the qwen35 backbone and the vision tower"
#endif

static void d_copy(float *dst, const float *src, long n) {
    for (long i = 0; i < n; i++) dst[i] = src[i];
}

/* Appends the role piece to ids at *n; 0 or M_ERR_ARG when it does not fit. */
static int d_piece(int role, int32_t *ids, int *n) {
    const int k = m_chat_prefix(role, ids + *n, M_CTX - *n);
    if (k < 0) return M_ERR_ARG;
    *n += k;
    return 0;
}

/* Appends text to the question buffer at *len (NUL terminated); 0 or M_ERR_ARG. */
static int d_text(m_ctx *c, int *len, const char *s, int n) {
    if (n < 0 || *len + n >= M_DEC_TEXT) return M_ERR_ARG;
    for (int i = 0; i < n; i++) c->dtext[*len + i] = s[i];
    *len += n;
    c->dtext[*len] = 0;
    return 0;
}

static int d_strlen(const char *s) {
    int n = 0;
    while (s[n] && n < M_DEC_TEXT) n++;
    return n;
}

static int d_space(char ch) {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\v' || ch == '\f';
}

#if M_CORES > 1
static void d_see_job(m_ctx *c, int core) {
    s_run(c->dsee, c->drgb, c->dsee->out, core, M_CORES, &c->sync);
}

/* The vision tower on every core (the workers wait in m_worker). */
static void d_see(m_ctx *c, m_see *s, const uint8_t *rgb) {
    c->dsee = s;
    c->drgb = rgb;
    c->sync.kind = M_JOB_SEE;
    k_publish(&c->sync);
    d_see_job(c, 0);
}
#else
#define d_see(c, s, rgb) s_run(s, rgb, (s)->out, 0, 1, 0)
#endif

static const char d_task[] = "Task: noul\n\n";

/* Snapshots of the recurrent state: what the KV cache does not hold. */
static void d_save(float *conv, float *state, const m_ctx *c) {
    d_copy(conv, &c->ssm_conv[0][0][0], (long)(sizeof c->dconv / sizeof(float)));
    d_copy(state, &c->ssm_state[0][0][0][0], (long)(sizeof c->dstate / sizeof(float)));
}

static void d_load(m_ctx *c, const float *conv, const float *state) {
    d_copy(&c->ssm_conv[0][0][0], conv, (long)(sizeof c->dconv / sizeof(float)));
    d_copy(&c->ssm_state[0][0][0][0], state, (long)(sizeof c->dstate / sizeof(float)));
}

int m_decide_frame(m_ctx *c, m_see *s, const uint8_t *rgb) {
    int n = 0, k, e;
    if (!c || !s || !rgb) return M_ERR_ARG;
    c->dvalid = 0;
    /* system turn and <|vision_start|>: the same tokens at the same positions every
     * frame, so evaluated once after m_init and restored after that (their KV entries
     * are never overwritten: later tokens go after them) */
    if (!c->dsys) {
        m_init(c);
        if (d_piece(M_ROLE_SYSTEM, c->dids, &n) != 0) return M_ERR_ARG;
        k = m_tokenize(d_system, c->dids + n, M_CTX - n);
        if (k < 0) return M_ERR_ARG;
        n += k;
        if (d_piece(M_ROLE_END, c->dids, &n) != 0 || d_piece(M_ROLE_USER, c->dids, &n) != 0 || n + 1 > M_CTX) return M_ERR_ARG;
        c->dids[n++] = M_TOK_VISION_START;
        if (n + M_SEE_TOKENS + 1 > M_CTX) return M_ERR_CTX_FULL;
#ifdef M_DECIDE_IDS_HOOK
        m_decide_ids_hook(c->dids, n); /* tests: the ids before the image */
#endif
        if ((e = m_eval(c, c->dids, n, 0)) != 0) return e;
        d_save(&c->dsconv[0][0][0], &c->dsstate[0][0][0][0], c);
        c->dspos = c->pos;
        c->dsrpos = c->rpos;
        c->dsys = 1;
    } else {
        d_load(c, &c->dsconv[0][0][0], &c->dsstate[0][0][0][0]);
        c->pos = c->dspos;
        c->rpos = c->dsrpos;
    }
    d_see(c, s, rgb);
    if ((e = m_eval_image(c, s->out, M_SEE_NX, M_SEE_NY, 0)) != 0) return e;
    /* <|vision_end|> and the task line every noul question starts with */
    c->dids[0] = M_TOK_VISION_END;
    k = m_tokenize(d_task, c->dids + 1, M_CTX - c->pos - 1);
    if (k < 0) return M_ERR_CTX_FULL;
#ifdef M_DECIDE_IDS_HOOK
    m_decide_ids_hook(c->dids, 1 + k); /* tests: the ids after the image */
#endif
    if ((e = m_eval(c, c->dids, 1 + k, 0)) != 0) return e;
    d_save(&c->dconv[0][0][0], &c->dstate[0][0][0][0], c);
    c->dpos = c->pos;
    c->drpos = c->rpos;
    c->dvalid = 1;
    return 0;
}

/* The noul head on the hidden state of the last token: the logit (double sums). */
static double d_noul_logit(m_ctx *c) {
    const float *fc1 = WF(D_W_FC1), *b1 = WF(D_W_FC1_B), *fc2 = WF(D_W_FC2);
    double y = (double)WF(D_W_FC2_B)[0];
    m_hidden(c, c->dq);
    k_layernorm_generic(c->dq, c->dq, WF(D_W_LN), WF(D_W_LN_B), M_DIM, D_EPS);
    for (int j = 0; j < D_W; j++) {
        double t = (double)b1[j];
        const float *w = fc1 + (long)j * M_DIM;
        for (int i = 0; i < M_DIM; i++) t += (double)w[i] * (double)c->dq[i];
        c->dh[j] = (float)t;
    }
    k_gelu_erf_generic(c->dh, D_W);
    for (int j = 0; j < D_W; j++) y += (double)fc2[j] * (double)c->dh[j];
    return y;
}

int m_decide_noul(m_ctx *c, const char *state, const char *question, float *p) {
    static const char vis[] = "Visible state: ", que[] = "Question: ",
                      fmt[] = "\n\nReturn exactly {\"noul\":true} or {\"noul\":false}.";
    int len = 0, n, k, e, a = 0, b;
    if (!c || !question || !p || !c->dvalid) return M_ERR_ARG;
    c->dtext[0] = 0;
    if (state) { /* Python str.strip(), ASCII whitespace */
        b = d_strlen(state);
        while (a < b && d_space(state[a])) a++;
        while (b > a && d_space(state[b - 1])) b--;
        if (b > a && (d_text(c, &len, vis, (int)sizeof vis - 1) != 0 || d_text(c, &len, state + a, b - a) != 0 || d_text(c, &len, "\n\n", 2) != 0)) return M_ERR_ARG;
    }
    if (d_text(c, &len, que, (int)sizeof que - 1) != 0 || d_text(c, &len, question, d_strlen(question)) != 0 || d_text(c, &len, fmt, (int)sizeof fmt - 1) != 0) return M_ERR_ARG;
    /* back to the frame */
    d_load(c, &c->dconv[0][0][0], &c->dstate[0][0][0][0]);
    c->pos = c->dpos;
    c->rpos = c->drpos;
    k = m_tokenize(c->dtext, c->dids, M_CTX - c->pos);
    if (k < 0) return M_ERR_CTX_FULL;
    n = k;
    if (d_piece(M_ROLE_END, c->dids, &n) != 0 || d_piece(M_ROLE_ASSISTANT, c->dids, &n) != 0) return M_ERR_CTX_FULL;
#ifdef M_DECIDE_IDS_HOOK
    m_decide_ids_hook(c->dids, n); /* tests: the question's ids */
#endif
    if ((e = m_eval(c, c->dids, n, 0)) != 0) return e;
    *p = (float)(1.0 / (1.0 + (double)expf((float)(-d_noul_logit(c) / D_TEMP))));
    return 0;
}
