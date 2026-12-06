/* Audio encoder (Qwen3-ASR's): 16 kHz PCM -> audio embeddings for m_eval_embd. Fixed
 * part of every generated model.c with an audio encoder: ggufc defines the H_* sizes,
 * the weight offsets (H_W_*), the table offsets (H_HANN, H_COS, H_SIN, H_MELFB) and
 * the kernels (H_MATMUL_F16, H_MATMUL_Q8, H_QUANT, H_DOT).
 *
 * The whole input becomes a log mel spectrogram first (its normalization needs the
 * maximum over all frames), then each window of H_WIN frames is encoded on its own:
 * chunks of H_CHUNK frames through three convolutions into H_T3 tokens each, the
 * transformer over the window's tokens, and the projector, as llama.cpp's graph.
 *
 * Multicore (m_hear_encode_on): every core runs h_run with its index; mel frames,
 * convolution output rows, rows of row wise steps, matmul output columns (multiples of
 * 4) and attention (head, query) pairs are split over the cores, with a barrier between
 * dependent steps. Each value is computed by the same code in the same order on any
 * core count, so the result does not depend on it. */

/* [*a, *b): the share of core of n items, in multiples of align (the last core takes
 * the rest). */
static void h_split(int n, int align, int core, int nc, int *a, int *b) {
    const int per = ((n + nc - 1) / nc + align - 1) / align * align;
    *a = core * per < n ? core * per : n;
    *b = *a + per < n ? *a + per : n;
}

static void h_bar(void *sy) {
#if M_CORES > 1
    if (sy) k_barrier((m_sync *)sy);
#else
    (void)sy;
#endif
}

/* Sample i of the input with n_fft / 2 reflected samples on each side (llama.cpp's
 * padding: zero where the reflection falls outside a very short input). */
static float h_at(const float *x, int n, int i) {
    const int j = i - H_NFFT / 2;
    if (j < 0) return -j < n ? x[-j] : 0.0f;
    if (j >= n) {
        const int s = 2 * n - 2 - j;
        return s >= 0 ? x[s] : 0.0f;
    }
    return x[j];
}

/* Log mel spectrogram of frames 0 .. nf - 1, normalized: clamped to max - 8 over
 * those frames, then (x + 4) / 4. The DFT is direct (tables of n_fft entries). */
static void h_mel(m_hear *h, const float *x, int n, int nf, int core, int nc, void *sy) {
    const float *hann = WF(H_HANN), *cs = WF(H_COS), *sn = WF(H_SIN), *fb = WF(H_MELFB);
    float *fr = h->fr[core], *pw = h->pw[core];
    float mx = -1e30f;
    int t0, t1, m0, m1;
    h_split(nf, 1, core, nc, &t0, &t1);
    for (int t = t0; t < t1; t++) {
        for (int j = 0; j < H_NFFT; j++) fr[j] = hann[j] * h_at(x, n, t * H_HOP + j);
        for (int k = 0; k < H_NBIN; k++) {
            float re = 0.0f, im = 0.0f;
            int idx = 0;
            for (int j = 0; j < H_NFFT; j++) {
                re += fr[j] * cs[idx];
                im += fr[j] * sn[idx];
                idx += k;
                if (idx >= H_NFFT) idx -= H_NFFT;
            }
            pw[k] = re * re + im * im;
        }
        for (int m = 0; m < H_MEL; m++) {
            double s = 0.0;
            const float *f = fb + m * H_NBIN;
            for (int k = 0; k < H_NBIN; k++) s += (double)(pw[k] * f[k]);
            const float v = log10f(s > 1e-10 ? (float)s : 1e-10f);
            h->mel[m * H_MAX_FRAMES + t] = v;
            if (v > mx) mx = v;
        }
    }
    h->mx[core] = mx;
    h_bar(sy);
    mx = -1e30f; /* the maximum over all frames: the same on every core */
    for (int i = 0; i < nc; i++) mx = h->mx[i] > mx ? h->mx[i] : mx;
    const double lo = (double)mx - 8.0;
    h_split(H_MEL, 1, core, nc, &m0, &m1);
    for (int m = m0; m < m1; m++) {
        float *r = h->mel + m * H_MAX_FRAMES;
        for (int t = 0; t < nf; t++) r[t] = (float)((((double)r[t] > lo ? (double)r[t] : lo) + 4.0) / 4.0);
    }
    h_bar(sy);
}

/* y[r][o0 .. o1) += b[o0 .. o1) for n rows of width w (b has one row, or n rows when
 * per_row) */
static void h_bias(float *y, const float *b, int n, int w, int o0, int o1, int per_row) {
    for (int r = 0; r < n; r++) {
        float *yr = y + (long)r * w;
        const float *br = b + (per_row ? (long)r * w : 0);
        for (int i = o0; i < o1; i++) yr[i] = yr[i] + br[i];
    }
}

/* 3x3 convolution, stride 2, padding 1, + bias, GELU-erf. in [ih][iw][cin], out
 * [oh][ow][H_CH]; weights [H_CH][cin][3][3] (fp16). One output row at a time (rows
 * split over the cores): its im2col rows (ordered as the weights), then one matmul. */
static void h_conv(m_hear *h, float *out, const float *in, int ihn, int iwn, int cin, const uint16_t *w, const float *b, int core, int nc, void *sy) {
    const int ohn = (ihn - 1) / 2 + 1, own = (iwn - 1) / 2 + 1, kk = cin * 9;
    int r0, r1;
    h_split(ohn, 1, core, nc, &r0, &r1);
    for (int oh = r0; oh < r1; oh++) {
        for (int ow = 0; ow < own; ow++) {
            float *col = h->col[core] + (long)ow * kk;
            for (int c = 0; c < cin; c++) {
                for (int ky = 0; ky < 3; ky++) {
                    const int iy = 2 * oh - 1 + ky;
                    for (int kx = 0; kx < 3; kx++) {
                        const int ix = 2 * ow - 1 + kx;
                        const int in_range = iy >= 0 && iy < ihn && ix >= 0 && ix < iwn;
                        col[c * 9 + ky * 3 + kx] = in_range ? in[((long)iy * iwn + ix) * cin + c] : 0.0f;
                    }
                }
            }
        }
        float *o = out + (long)oh * own * H_CH;
        H_MATMUL_F16(o, w, h->col[core], own, H_CH, kk, H_CH);
        h_bias(o, b, own, H_CH, 0, H_CH, 0);
        k_gelu_erf_generic(o, own * H_CH);
    }
    h_bar(sy);
}

/* n rows of x (width cols) quantized to Q8_0 into xq / xd (as ggml does for a Q8_0
 * matmul), rows split over the cores; then a barrier. */
static void h_quant(m_hear *h, const float *x, int n, int cols, int core, int nc, void *sy) {
    int r0, r1;
    h_split(n, 1, core, nc, &r0, &r1);
    for (int r = r0; r < r1; r++) H_QUANT(h->xq + (long)r * cols, h->xd + (long)r * (cols / 32), x + (long)r * cols, cols);
    h_bar(sy);
}

/* y[r] = W x[r] + b for n rows of the quantized input (h_quant): this core's output
 * columns [*o0, *o1); with res, res[r] += y[r] on them. No barrier. */
static void h_linear(m_hear *h, float *y, int n, int cols, int rows, unsigned long wq, unsigned long wd, unsigned long b, float *res, int core, int nc, int *o0, int *o1) {
    h_split(rows, 4, core, nc, o0, o1);
    if (*o1 > *o0) H_MATMUL_Q8(y + *o0, WQ(wq) + (long)*o0 * cols, WD(wd) + (long)*o0 * (cols / 32), h->xq, h->xd, n, *o1 - *o0, cols, rows);
    h_bias(y, WF(b), n, rows, *o0, *o1, 0);
    if (res) {
        for (int r = 0; r < n; r++) {
            float *hr = res + (long)r * rows;
            const float *yr = y + (long)r * rows;
            for (int i = *o0; i < *o1; i++) hr[i] = hr[i] + yr[i];
        }
    }
}

/* GELU-erf of columns [o0, o1) of n rows of width w */
static void h_gelu(float *y, int n, int w, int o0, int o1) {
    if (o1 > o0) {
        for (int r = 0; r < n; r++) k_gelu_erf_generic(y + (long)r * w + o0, o1 - o0);
    }
}

/* Self attention of n rows over each other, per head: softmax(q k^T / sqrt(hd)) v
 * into h->x (the sum of exponentials in double, as ggml's soft_max); this core's
 * share of the (head, query) pairs. */
static void h_attn(m_hear *h, int n, int core, int nc) {
    const float scale = 1.0f / sqrtf((float)H_HD);
    float *sc = h->s[core];
    int p0, p1;
    h_split(H_NH * n, 1, core, nc, &p0, &p1);
    for (int p = p0; p < p1; p++) {
        const int hh = p / n, i = p % n;
        const float *qi = h->q + (long)i * H_D + hh * H_HD;
        float mx = -1e30f;
        for (int j = 0; j < n; j++) {
            sc[j] = H_DOT(qi, h->k + (long)j * H_D + hh * H_HD, H_HD) * scale;
            if (sc[j] > mx) mx = sc[j];
        }
        double sum = 0.0;
        for (int j = 0; j < n; j++) {
            sc[j] = expf(sc[j] - mx);
            sum += (double)sc[j];
        }
        const float inv = (float)(1.0 / sum);
        float *o = h->x + (long)i * H_D + hh * H_HD;
        for (int d = 0; d < H_HD; d++) o[d] = 0.0f;
        for (int j = 0; j < n; j++) {
            const float pj = sc[j] * inv;
            const float *vj = h->v + (long)j * H_D + hh * H_HD;
            for (int d = 0; d < H_HD; d++) o[d] += pj * vj[d];
        }
    }
}

/* Layer norm of this core's rows of x (width H_D) into y; then a barrier. */
static void h_ln(float *y, const float *x, unsigned long w, unsigned long b, int n, int core, int nc, void *sy) {
    int r0, r1;
    h_split(n, 1, core, nc, &r0, &r1);
    for (int i = r0; i < r1; i++) k_layernorm_generic(y + (long)i * H_D, x + (long)i * H_D, WF(w), WF(b), H_D, H_EPS);
    h_bar(sy);
}

/* Encoder rows of a window of n frames (llama.cpp's qwen3a_tokens_for_frames). */
static int h_rows(int n) {
    const int r = n % H_CHUNK;
    return (n / H_CHUNK) * H_T3 + (r ? (((r + 1) / 2 + 1) / 2 + 1) / 2 : 0);
}

/* Window of wn frames starting at frame off -> nr embeddings rows of H_OUT at out. */
static void h_window(m_hear *h, int off, int wn, int nr, float *out, int core, int nc, void *sy) {
    int rows = 0, a, b, o0, o1;
    for (int c = 0; c * H_CHUNK < wn; c++) {
        h_split(H_MEL, 1, core, nc, &a, &b);
        for (int m = a; m < b; m++) {
            for (int t = 0; t < H_CHUNK; t++) {
                const int f = c * H_CHUNK + t;
                h->x0[m * H_CHUNK + t] = f < wn ? h->mel[m * H_MAX_FRAMES + off + f] : 0.0f;
            }
        }
        h_bar(sy);
        h_conv(h, h->c1, h->x0, H_MEL, H_CHUNK, 1, (const uint16_t *)(const void *)WB(H_W_C1), WF(H_W_C1_B), core, nc, sy);
        h_conv(h, h->c2, h->c1, H_F1, H_T1, H_CH, (const uint16_t *)(const void *)WB(H_W_C2), WF(H_W_C2_B), core, nc, sy);
        h_conv(h, h->c3, h->c2, H_F2, H_T2, H_CH, (const uint16_t *)(const void *)WB(H_W_C3), WF(H_W_C3_B), core, nc, sy);
        h_split(H_T3, 1, core, nc, &a, &b);
        for (int t = a; t < b; t++) {
            for (int ch = 0; ch < H_CH; ch++) {
                for (int f = 0; f < H_F3; f++) h->feat[(long)t * H_FEAT + ch * H_F3 + f] = h->c3[((long)f * H_T3 + t) * H_CH + ch];
            }
        }
        h_bar(sy);
        h_split(H_D, 4, core, nc, &o0, &o1);
        float *hr = h->h + (long)rows * H_D;
        if (o1 > o0) H_MATMUL_F16(hr + o0, (const uint16_t *)(const void *)WB(H_W_CONV_OUT) + (long)o0 * H_FEAT, h->feat, H_T3, o1 - o0, H_FEAT, H_D);
        h_bias(hr, WF(H_W_POS), H_T3, H_D, o0, o1, 1); /* position t of the chunk */
        h_bar(sy);
        rows += H_T3;
    }
    const int n = nr; /* the outputs of the padding are dropped */
    for (int l = 0; l < H_NL; l++) {
        h_ln(h->x, h->h, H_W_LN1[l], H_W_LN1_B[l], n, core, nc, sy);
        h_quant(h, h->x, n, H_D, core, nc, sy); /* q, k and v share the quantized input */
        h_linear(h, h->q, n, H_D, H_D, H_W_Q_Q[l], H_W_Q_D[l], H_W_Q_B[l], 0, core, nc, &o0, &o1);
        h_linear(h, h->k, n, H_D, H_D, H_W_K_Q[l], H_W_K_D[l], H_W_K_B[l], 0, core, nc, &o0, &o1);
        h_linear(h, h->v, n, H_D, H_D, H_W_V_Q[l], H_W_V_D[l], H_W_V_B[l], 0, core, nc, &o0, &o1);
        h_bar(sy);
        h_attn(h, n, core, nc);
        h_bar(sy);
        h_quant(h, h->x, n, H_D, core, nc, sy);
        h_linear(h, h->q, n, H_D, H_D, H_W_O_Q[l], H_W_O_D[l], H_W_O_B[l], h->h, core, nc, &o0, &o1);
        h_bar(sy);
        h_ln(h->x, h->h, H_W_LN2[l], H_W_LN2_B[l], n, core, nc, sy);
        h_quant(h, h->x, n, H_D, core, nc, sy);
        h_linear(h, h->f, n, H_D, H_FF, H_W_UP_Q[l], H_W_UP_D[l], H_W_UP_B[l], 0, core, nc, &o0, &o1);
        h_gelu(h->f, n, H_FF, o0, o1);
        h_bar(sy);
        h_quant(h, h->f, n, H_FF, core, nc, sy);
        h_linear(h, h->q, n, H_FF, H_D, H_W_DOWN_Q[l], H_W_DOWN_D[l], H_W_DOWN_B[l], h->h, core, nc, &o0, &o1);
        h_bar(sy);
    }
    h_ln(h->x, h->h, H_W_POST_LN, H_W_POST_LN_B, n, core, nc, sy);
    h_quant(h, h->x, n, H_D, core, nc, sy);
    h_linear(h, h->q, n, H_D, H_D, H_W_MM1_Q, H_W_MM1_D, H_W_MM1_B, 0, core, nc, &o0, &o1);
    h_gelu(h->q, n, H_D, o0, o1);
    h_bar(sy);
    h_quant(h, h->q, n, H_D, core, nc, sy);
    h_linear(h, out, n, H_D, H_OUT, H_W_MM2_Q, H_W_MM2_D, H_W_MM2_B, 0, core, nc, &o0, &o1);
    h_bar(sy);
}

/* The encoder on core of nc (sy: the barrier, or NULL on one core); the rows. The
 * input is checked by the callers. */
static int h_run(m_hear *h, const float *pcm, int n, float *embd, int core, int nc, void *sy) {
    const int nf = n / H_HOP > 1 ? n / H_HOP : 1;
    h_mel(h, pcm, n, nf, core, nc, sy);
    int rows = 0;
    for (int off = 0; off < nf; off += H_WIN) {
        const int wn = nf - off < H_WIN ? nf - off : H_WIN;
        const int nr = h_rows(wn);
        h_window(h, off, wn, nr, embd + (long)rows * H_OUT, core, nc, sy);
        rows += nr;
    }
    return rows;
}

int m_hear_encode(m_hear *h, const float *pcm, int n, float *embd) {
    if (!h || !pcm || !embd || n <= 0 || n > H_MAX_SAMPLES) return M_ERR_ARG;
    return h_run(h, pcm, n, embd, 0, 1, 0);
}

#if M_CORES > 1
static void h_job(m_ctx *c, int core) {
    const int rows = h_run(c->hjob, c->hpcm, c->hn, c->hembd, core, M_CORES, &c->sync);
    if (core == 0) c->hrows = rows;
}

int m_hear_encode_on(m_ctx *c, m_hear *h, const float *pcm, int n, float *embd) {
    if (!c || !h || !pcm || !embd || n <= 0 || n > H_MAX_SAMPLES) return M_ERR_ARG;
    c->hjob = h;
    c->hpcm = pcm;
    c->hn = n;
    c->hembd = embd;
    c->sync.kind = M_JOB_HEAR;
    k_publish(&c->sync);
    h_job(c, 0);
    return c->hrows;
}
#else
int m_hear_encode_on(m_ctx *c, m_hear *h, const float *pcm, int n, float *embd) {
    (void)c;
    return m_hear_encode(h, pcm, n, embd);
}
#endif
