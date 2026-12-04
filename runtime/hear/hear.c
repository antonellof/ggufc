/* Audio encoder (Qwen3-ASR's): 16 kHz PCM -> audio embeddings for m_eval_embd. Fixed
 * part of every generated model.c with an audio encoder: ggufc defines the H_* sizes,
 * the weight offsets (H_W_*), the table offsets (H_HANN, H_COS, H_SIN, H_MELFB) and
 * the kernels (H_MATMUL_F16, H_MATMUL_Q8, H_QUANT, H_DOT).
 *
 * The whole input becomes a log mel spectrogram first (its normalization needs the
 * maximum over all frames), then each window of H_WIN frames is encoded on its own:
 * chunks of H_CHUNK frames through three convolutions into H_T3 tokens each, the
 * transformer over the window's tokens, and the projector, as llama.cpp's graph. */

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
static void h_mel(m_hear *h, const float *x, int n, int nf) {
    const float *hann = WF(H_HANN), *cs = WF(H_COS), *sn = WF(H_SIN), *fb = WF(H_MELFB);
    float mx = -1e30f;
    for (int t = 0; t < nf; t++) {
        for (int j = 0; j < H_NFFT; j++) h->fr[j] = hann[j] * h_at(x, n, t * H_HOP + j);
        for (int k = 0; k < H_NBIN; k++) {
            float re = 0.0f, im = 0.0f;
            int idx = 0;
            for (int j = 0; j < H_NFFT; j++) {
                re += h->fr[j] * cs[idx];
                im += h->fr[j] * sn[idx];
                idx += k;
                if (idx >= H_NFFT) idx -= H_NFFT;
            }
            h->pw[k] = re * re + im * im;
        }
        for (int m = 0; m < H_MEL; m++) {
            double s = 0.0;
            const float *f = fb + m * H_NBIN;
            for (int k = 0; k < H_NBIN; k++) s += (double)(h->pw[k] * f[k]);
            const float v = log10f(s > 1e-10 ? (float)s : 1e-10f);
            h->mel[m * H_MAX_FRAMES + t] = v;
            if (v > mx) mx = v;
        }
    }
    const double lo = (double)mx - 8.0;
    for (int m = 0; m < H_MEL; m++) {
        float *r = h->mel + m * H_MAX_FRAMES;
        for (int t = 0; t < nf; t++) r[t] = (float)((((double)r[t] > lo ? (double)r[t] : lo) + 4.0) / 4.0);
    }
}

static void h_bias(float *y, const float *b, int rows, int n) {
    for (int r = 0; r < rows; r++) {
        float *yr = y + (long)r * n;
        for (int i = 0; i < n; i++) yr[i] = yr[i] + b[i];
    }
}

/* 3x3 convolution, stride 2, padding 1, + bias, GELU-erf. in [ih][iw][cin], out
 * [oh][ow][H_CH]; weights [H_CH][cin][3][3] (fp16). One output row at a time: its
 * im2col rows (ordered as the weights), then one matmul. */
static void h_conv(m_hear *h, float *out, const float *in, int ihn, int iwn, int cin, const uint16_t *w, const float *b) {
    const int ohn = (ihn - 1) / 2 + 1, own = (iwn - 1) / 2 + 1, kk = cin * 9;
    for (int oh = 0; oh < ohn; oh++) {
        for (int ow = 0; ow < own; ow++) {
            float *col = h->col + (long)ow * kk;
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
        H_MATMUL_F16(o, w, h->col, own, H_CH, kk, H_CH);
        h_bias(o, b, own, H_CH);
        k_gelu_erf_generic(o, own * H_CH);
    }
}

/* y[r] = W x[r] + b for n rows: x quantized to Q8_0 (as ggml does for a Q8_0 matmul). */
static void h_linear(m_hear *h, float *y, const float *x, int n, int cols, int rows, unsigned long wq, unsigned long wd, unsigned long b) {
    for (int r = 0; r < n; r++) H_QUANT(h->xq + (long)r * cols, h->xd + (long)r * (cols / 32), x + (long)r * cols, cols);
    H_MATMUL_Q8(y, WQ(wq), WD(wd), h->xq, h->xd, n, rows, cols, rows);
    h_bias(y, WF(b), n, rows);
}

/* Self attention of n rows over each other, per head: softmax(q k^T / sqrt(hd)) v
 * into h->x (the sum of exponentials in double, as ggml's soft_max). */
static void h_attn(m_hear *h, int n) {
    const float scale = 1.0f / sqrtf((float)H_HD);
    for (int hh = 0; hh < H_NH; hh++) {
        for (int i = 0; i < n; i++) {
            const float *qi = h->q + (long)i * H_D + hh * H_HD;
            float mx = -1e30f;
            for (int j = 0; j < n; j++) {
                h->s[j] = H_DOT(qi, h->k + (long)j * H_D + hh * H_HD, H_HD) * scale;
                if (h->s[j] > mx) mx = h->s[j];
            }
            double sum = 0.0;
            for (int j = 0; j < n; j++) {
                h->s[j] = expf(h->s[j] - mx);
                sum += (double)h->s[j];
            }
            const float inv = (float)(1.0 / sum);
            float *o = h->x + (long)i * H_D + hh * H_HD;
            for (int d = 0; d < H_HD; d++) o[d] = 0.0f;
            for (int j = 0; j < n; j++) {
                const float p = h->s[j] * inv;
                const float *vj = h->v + (long)j * H_D + hh * H_HD;
                for (int d = 0; d < H_HD; d++) o[d] += p * vj[d];
            }
        }
    }
}

/* Encoder rows of a window of n frames (llama.cpp's qwen3a_tokens_for_frames). */
static int h_rows(int n) {
    const int r = n % H_CHUNK;
    return (n / H_CHUNK) * H_T3 + (r ? (((r + 1) / 2 + 1) / 2 + 1) / 2 : 0);
}

/* Window of wn frames starting at frame off -> nr embeddings rows of H_OUT at out. */
static void h_window(m_hear *h, int off, int wn, int nr, float *out) {
    int rows = 0;
    for (int c = 0; c * H_CHUNK < wn; c++) {
        for (int m = 0; m < H_MEL; m++) {
            for (int t = 0; t < H_CHUNK; t++) {
                const int f = c * H_CHUNK + t;
                h->x0[m * H_CHUNK + t] = f < wn ? h->mel[m * H_MAX_FRAMES + off + f] : 0.0f;
            }
        }
        h_conv(h, h->c1, h->x0, H_MEL, H_CHUNK, 1, (const uint16_t *)(const void *)WB(H_W_C1), WF(H_W_C1_B));
        h_conv(h, h->c2, h->c1, H_F1, H_T1, H_CH, (const uint16_t *)(const void *)WB(H_W_C2), WF(H_W_C2_B));
        h_conv(h, h->c3, h->c2, H_F2, H_T2, H_CH, (const uint16_t *)(const void *)WB(H_W_C3), WF(H_W_C3_B));
        for (int t = 0; t < H_T3; t++) {
            for (int ch = 0; ch < H_CH; ch++) {
                for (int f = 0; f < H_F3; f++) h->feat[(long)t * H_FEAT + ch * H_F3 + f] = h->c3[((long)f * H_T3 + t) * H_CH + ch];
            }
        }
        H_MATMUL_F16(h->h + (long)rows * H_D, (const uint16_t *)(const void *)WB(H_W_CONV_OUT), h->feat, H_T3, H_D, H_FEAT, H_D);
        h_bias(h->h + (long)rows * H_D, WF(H_W_POS), 1, H_T3 * H_D); /* position t of the chunk */
        rows += H_T3;
    }
    const int n = nr; /* the outputs of the padding are dropped */
    for (int l = 0; l < H_NL; l++) {
        for (int i = 0; i < n; i++) k_layernorm_generic(h->x + (long)i * H_D, h->h + (long)i * H_D, WF(H_W_LN1[l]), WF(H_W_LN1_B[l]), H_D, H_EPS);
        h_linear(h, h->q, h->x, n, H_D, H_D, H_W_Q_Q[l], H_W_Q_D[l], H_W_Q_B[l]);
        h_linear(h, h->k, h->x, n, H_D, H_D, H_W_K_Q[l], H_W_K_D[l], H_W_K_B[l]);
        h_linear(h, h->v, h->x, n, H_D, H_D, H_W_V_Q[l], H_W_V_D[l], H_W_V_B[l]);
        h_attn(h, n);
        h_linear(h, h->q, h->x, n, H_D, H_D, H_W_O_Q[l], H_W_O_D[l], H_W_O_B[l]);
        for (long i = 0; i < (long)n * H_D; i++) h->h[i] = h->h[i] + h->q[i];
        for (int i = 0; i < n; i++) k_layernorm_generic(h->x + (long)i * H_D, h->h + (long)i * H_D, WF(H_W_LN2[l]), WF(H_W_LN2_B[l]), H_D, H_EPS);
        h_linear(h, h->f, h->x, n, H_D, H_FF, H_W_UP_Q[l], H_W_UP_D[l], H_W_UP_B[l]);
        k_gelu_erf_generic(h->f, n * H_FF);
        h_linear(h, h->q, h->f, n, H_FF, H_D, H_W_DOWN_Q[l], H_W_DOWN_D[l], H_W_DOWN_B[l]);
        for (long i = 0; i < (long)n * H_D; i++) h->h[i] = h->h[i] + h->q[i];
    }
    for (int i = 0; i < n; i++) k_layernorm_generic(h->x + (long)i * H_D, h->h + (long)i * H_D, WF(H_W_POST_LN), WF(H_W_POST_LN_B), H_D, H_EPS);
    h_linear(h, h->q, h->x, n, H_D, H_D, H_W_MM1_Q, H_W_MM1_D, H_W_MM1_B);
    k_gelu_erf_generic(h->q, n * H_D);
    h_linear(h, out, h->q, n, H_D, H_OUT, H_W_MM2_Q, H_W_MM2_D, H_W_MM2_B);
}

int m_hear_encode(m_hear *h, const float *pcm, int n, float *embd) {
    if (!h || !pcm || !embd || n <= 0 || n > H_MAX_SAMPLES) return M_ERR_ARG;
    const int nf = n / H_HOP > 1 ? n / H_HOP : 1;
    h_mel(h, pcm, n, nf);
    int rows = 0;
    for (int off = 0; off < nf; off += H_WIN) {
        const int wn = nf - off < H_WIN ? nf - off : H_WIN;
        const int nr = h_rows(wn);
        h_window(h, off, wn, nr, embd + (long)rows * H_OUT);
        rows += nr;
    }
    return rows;
}
