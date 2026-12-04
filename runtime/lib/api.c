/* Fixed part of every generated model.c: the public API around the generated
 * eval_chunk(), head_row() and hidden_row(). Appended by the ggufc C emitter. */

void m_init(m_ctx *c) {
    c->pos = 0; /* entries at or after pos are never read, so no memset */
}

#if M_CORES > 1
/* Multicore: core 0 writes a job into c->sync and releases it; every core runs the
 * same generated function on its own rows, with barriers between dependent kernels.
 * Each job has at least one barrier, so the workers have read the job before core 0
 * can publish the next one. */
#define M_JOB_CHUNK 1u
#define M_JOB_HEAD 2u

static void run_job(m_ctx *c, int core) {
    if (c->sync.kind == M_JOB_CHUNK) {
        eval_chunk(c, c->sync.tok, c->sync.embd, c->sync.nb, c->sync.p0, core);
    } else {
        head_row(c, c->sync.row, c->sync.logits, core);
    }
}

void m_worker(m_ctx *c, int core) {
    uint32_t seen = 0;
    k_mark_ready(&c->sync);
    for (;;) {
        seen = k_wait_job(&c->sync, seen);
        run_job(c, core);
    }
}

static void chunk(m_ctx *c, const int32_t *tok, const float *embd, int nb) {
    c->sync.kind = M_JOB_CHUNK;
    c->sync.tok = tok;
    c->sync.embd = embd;
    c->sync.nb = nb;
    c->sync.p0 = c->pos;
    k_publish(&c->sync);
    run_job(c, 0);
}

static void head(m_ctx *c, int r, float *logits) {
    c->sync.kind = M_JOB_HEAD;
    c->sync.row = r;
    c->sync.logits = logits;
    k_publish(&c->sync);
    run_job(c, 0);
}
#else
#define chunk(c, tok, embd, nb) eval_chunk(c, tok, embd, nb)
#define head(c, r, logits) head_row(c, r, logits)
#endif

/* m_eval and m_eval_embd: tok ids, or embd rows when embd is set */
static int eval_any(m_ctx *c, const int32_t *tok, const float *embd, int n, float *logits) {
    for (int done = 0; done < n;) {
        const int nb = n - done < M_UBATCH ? n - done : M_UBATCH;
        chunk(c, embd ? 0 : tok + done, embd ? embd + (long)done * M_DIM : 0, nb);
#ifdef LOGITS_DUMP
        for (int b = 0; b < nb; b++) {
            head(c, b, c->logits); /* the head never writes the residual stream */
            m_logits_hook(c->pos - nb + b, c->logits);
            hidden_row(c, b, c->hidden);
            m_hidden_hook(c->pos - nb + b, c->hidden);
        }
#endif
        done += nb;
        c->hrow = nb - 1;
        if (done == n && logits) head(c, nb - 1, logits);
    }
    return 0;
}

int m_eval(m_ctx *c, const int32_t *tok, int n, float *logits) {
    if (n <= 0 || !tok) return M_ERR_ARG;
    if (c->pos + n > M_CTX) return M_ERR_CTX_FULL;
    for (int i = 0; i < n; i++) {
        if (tok[i] < 0 || tok[i] >= M_VOCAB) return M_ERR_ARG;
    }
    return eval_any(c, tok, 0, n, logits);
}

int m_eval_embd(m_ctx *c, const float *embd, int n, float *logits) {
    if (n <= 0 || !embd) return M_ERR_ARG;
    if (c->pos + n > M_CTX) return M_ERR_CTX_FULL;
    return eval_any(c, 0, embd, n, logits);
}

int m_hidden(m_ctx *c, float *out) {
    if (!out || c->pos == 0) return M_ERR_ARG;
    hidden_row(c, c->hrow, out);
    return M_DIM;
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
