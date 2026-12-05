/* Vision tower (Qwen3.5 / Qwen3-VL's): one RGB8 frame of S_W x S_H pixels -> S_NT image
 * embeddings of S_OUT for m_eval_image. Fixed part of every generated model.c with a
 * vision tower: ggufc defines the S_* sizes, the weight offsets (S_W_*), the tables
 * (S_PATCH: the two temporal patch weights folded, S_POS: the learned position grid
 * resized to this frame in patch order, S_COS / S_SIN: rotary angles per patch) and
 * the kernels (S_MATMUL, S_ATTN; with Q8_0 linears S_Q8, S_MATMUL_Q8, S_QUANT, their
 * inputs quantized to Q8_0 as ggml does). The graph is the Hugging Face model's: tanh
 * GELU in the blocks, erf GELU in the merger.
 *
 * Multicore (S_CORES > 1, only through m_decide_frame): every core runs s_run with its
 * index; matmuls split by output columns (multiples of 4), row wise steps and
 * attention by patch; a barrier separates dependent steps. Each output value
 * is computed by the same code in the same order on any core count, so the result does
 * not depend on it. */

/* [*a, *b): the share of core of n items, in multiples of align (the last core takes
 * the rest). */
static void s_split(int n, int align, int core, int nc, int *a, int *b) {
    const int per = ((n + nc - 1) / nc + align - 1) / align * align;
    *a = core * per < n ? core * per : n;
    *b = *a + per < n ? *a + per : n;
}

static void s_bar(void *sy) {
#if M_CORES > 1
    if (sy) k_barrier((m_sync *)sy);
#else
    (void)sy;
#endif
}

#ifdef S_Q8
#define S_WD(x) (x)
#else
#define S_WD(x) 0UL
#endif

/* Patches in the processor's order: merge x merge neighbours contiguous, each patch
 * [channel][y][x], pixels x / 127.5 - 1 (rescale 1/255, mean 0.5, std 0.5). */
static void s_pixels(m_see *s, const uint8_t *rgb, int j0, int j1) {
    for (int j = j0; j < j1; j++) {
        const int t = j / (S_MERGE * S_MERGE), w = j % (S_MERGE * S_MERGE);
        const int r = (t / S_NX) * S_MERGE + w / S_MERGE, c = (t % S_NX) * S_MERGE + w % S_MERGE;
        float *p = s->pix + (long)j * S_PL;
        for (int ch = 0; ch < 3; ch++) {
            for (int ky = 0; ky < S_P; ky++) {
                const uint8_t *row = rgb + ((long)(r * S_P + ky) * S_W + c * S_P) * 3 + ch;
                for (int kx = 0; kx < S_P; kx++) p[(ch * S_P + ky) * S_P + kx] = (float)((double)row[kx * 3] / 127.5 - 1.0);
            }
        }
    }
}

/* Layer norm of rows [r0, r1) of x (width S_D) into y. */
static void s_ln(float *y, const float *x, unsigned long w, unsigned long b, int r0, int r1) {
    for (int i = r0; i < r1; i++) k_layernorm_generic(y + (long)i * S_D, x + (long)i * S_D, WF(w), WF(b), S_D, S_EPS);
}

/* y = W x + b for n input rows of cols, rows outputs; this core computes the outputs
 * [o0, o1) of every row and, with res, adds them to res. With Q8_0 weights the inputs
 * are first quantized (rows split over the cores) behind a barrier. */
static void s_linear(m_see *s, float *y, const float *x, int n, int cols, int rows, unsigned long w, unsigned long wd,
                     unsigned long bias, float *res, int core, int nc, void *sy, int *po0, int *po1) {
    int o0, o1;
#ifdef S_Q8
    int r0, r1;
    s_split(n, 1, core, nc, &r0, &r1);
    if (r1 > r0) S_QUANT(s->xq + (long)r0 * cols, s->xd + (long)r0 * (cols / 32), x + (long)r0 * cols, (r1 - r0) * cols);
    s_bar(sy);
    s_split(rows, 4, core, nc, &o0, &o1);
    if (o1 > o0) S_MATMUL_Q8(y + o0, WQ(w) + (long)o0 * cols, WD(wd) + (long)o0 * (cols / 32), s->xq, s->xd, n, o1 - o0, cols, rows);
#else
    (void)wd;
    (void)s;
    (void)sy;
    s_split(rows, 4, core, nc, &o0, &o1);
    if (o1 > o0) S_MATMUL(y + o0, WF(w) + (long)o0 * cols, x, n, o1 - o0, cols, rows);
#endif
    const float *b = WF(bias);
    for (int r = 0; r < n; r++) {
        float *yr = y + (long)r * rows;
        for (int i = o0; i < o1; i++) yr[i] = yr[i] + b[i];
        if (res) {
            float *hr = res + (long)r * rows;
            for (int i = o0; i < o1; i++) hr[i] = hr[i] + yr[i];
        }
    }
    *po0 = o0;
    *po1 = o1;
}

/* Rotary embedding of q and k of every head of patches [j0, j1): pairs (e, e + S_HD / 2). */
static void s_rope(m_see *s, int j0, int j1) {
    const float *cs = WF(S_COS), *sn = WF(S_SIN);
    const int half = S_HD / 2;
    for (int i = j0; i < j1; i++) {
        const float *c = cs + (long)i * half, *sv = sn + (long)i * half;
        for (int part = 0; part < 2; part++) {
            for (int hh = 0; hh < S_NH; hh++) {
                float *v = s->qkv + (long)i * 3 * S_D + part * S_D + hh * S_HD;
                for (int e = 0; e < half; e++) {
                    const float x0 = v[e], x1 = v[e + half];
                    v[e] = x0 * c[e] - x1 * sv[e];
                    v[e + half] = x0 * sv[e] + x1 * c[e];
                }
            }
        }
    }
}

/* Self attention of every patch over every patch, queries [i0, i1), all heads, into
 * s->x: the backbone's attention kernel (S_ATTN) with keys and values strided in qkv. */
static void s_attn(m_see *s, float *sc, int i0, int i1) {
    for (int i = i0; i < i1; i++) S_ATTN(s->x + (long)i * S_D, s->qkv + (long)i * 3 * S_D, s->qkv + S_D, s->qkv + 2 * S_D, sc);
}

/* The encoder on core of nc (sy: the barrier, or NULL on one core). */
static void s_run(m_see *s, const uint8_t *rgb, float *embd, int core, int nc, void *sy) {
    int j0, j1, o0, o1;
    s_split(S_NP, 1, core, nc, &j0, &j1);
    s_pixels(s, rgb, j0, j1);
#ifdef M_SEE_PIX_HOOK
    s_bar(sy);
    if (core == 0) m_see_pix_hook(s->pix); /* tests: the preprocessed patches */
#endif
    s_bar(sy);
    s_split(S_D, 4, core, nc, &o0, &o1);
    if (o1 > o0) S_MATMUL(s->h + o0, WF(S_PATCH) + (long)o0 * S_PL, s->pix, S_NP, o1 - o0, S_PL, S_D);
    {
        const float *b = WF(S_W_PATCH_B), *pos = WF(S_POS);
        for (int r = 0; r < S_NP; r++) {
            float *hr = s->h + (long)r * S_D;
            const float *pr = pos + (long)r * S_D;
            for (int i = o0; i < o1; i++) hr[i] = hr[i] + b[i];
            for (int i = o0; i < o1; i++) hr[i] = hr[i] + pr[i];
        }
    }
    s_bar(sy);
    for (int l = 0; l < S_NL; l++) {
        s_ln(s->x, s->h, S_W_LN1[l], S_W_LN1_B[l], j0, j1);
        s_bar(sy);
        s_linear(s, s->qkv, s->x, S_NP, S_D, 3 * S_D, S_W_QKV[l], S_WD(S_W_QKV_D[l]), S_W_QKV_B[l], 0, core, nc, sy, &o0, &o1);
        s_bar(sy);
        s_rope(s, j0, j1);
        s_bar(sy);
        s_attn(s, s->s + (long)core * S_NP, j0, j1);
        s_bar(sy);
        s_linear(s, s->f, s->x, S_NP, S_D, S_D, S_W_O[l], S_WD(S_W_O_D[l]), S_W_O_B[l], s->h, core, nc, sy, &o0, &o1);
        s_bar(sy);
        s_ln(s->x, s->h, S_W_LN2[l], S_W_LN2_B[l], j0, j1);
        s_bar(sy);
        s_linear(s, s->f, s->x, S_NP, S_D, S_FF, S_W_UP[l], S_WD(S_W_UP_D[l]), S_W_UP_B[l], 0, core, nc, sy, &o0, &o1);
        for (int r = 0; r < S_NP; r++) k_gelu_tanh_generic(s->f + (long)r * S_FF + o0, o1 - o0);
        s_bar(sy);
        s_linear(s, s->x, s->f, S_NP, S_FF, S_D, S_W_DOWN[l], S_WD(S_W_DOWN_D[l]), S_W_DOWN_B[l], s->h, core, nc, sy, &o0, &o1);
        s_bar(sy);
    }
    s_ln(s->m, s->h, S_W_POST_LN, S_W_POST_LN_B, j0, j1);
    s_bar(sy);
    s_linear(s, s->f, s->m, S_NT, S_D4, S_D4, S_W_MM0, S_WD(S_W_MM0_D), S_W_MM0_B, 0, core, nc, sy, &o0, &o1);
    for (int r = 0; r < S_NT; r++) k_gelu_erf_generic(s->f + (long)r * S_D4 + o0, o1 - o0);
    s_bar(sy);
    s_linear(s, embd, s->f, S_NT, S_D4, S_OUT, S_W_MM2, S_WD(S_W_MM2_D), S_W_MM2_B, 0, core, nc, sy, &o0, &o1);
    s_bar(sy);
}

int m_see_encode(m_see *s, const uint8_t *rgb, float *embd) {
    if (!s || !rgb || !embd) return M_ERR_ARG;
    s_run(s, rgb, embd, 0, 1, 0);
    return S_NT;
}
