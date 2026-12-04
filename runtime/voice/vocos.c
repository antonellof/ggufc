/* Speech decoder (Soprano's Vocos), streaming. Fixed part of every generated model.c
 * with a voice: ggufc defines the V_* sizes, the weight offsets (V_W_*), the table
 * offsets (V_HANN, V_COS, V_SIN) and the matmul kernel V_MATMUL.
 *
 * Frames are upsampled V_UP times (bilinear, align corners: row 4f is frame f, rows in
 * between mix frames f and f + 1), projected and normalized (stage 0), go through
 * V_NBLK ConvNeXt blocks, and the head turns each row into one STFT frame, inverted
 * and overlap-added into hop samples. Rows move in chunks: a block outputs a row once
 * the V_H rows after it are known (or the utterance ended), and keeps the V_H rows
 * before its next output, so every row sees the same values as in one batch. */

static void v_add(float *y, const float *b, int n) {
    for (int i = 0; i < n; i++) y[i] = y[i] + b[i];
}

/* Stage 0: pending rows -> input projection + norm, appended to block 0. */
static void v_stage0(m_voice *v) {
    float *dst = v->buf[0][v->cnt[0]];
    if (v->np == 0) return;
    V_MATMUL(dst, WF(V_W_INPUT), &v->pend[0][0], v->np, V_D, V_IN, V_D);
    for (int i = 0; i < v->np; i++) {
        v_add(dst + i * V_D, WF(V_W_INPUT_B), V_D);
        k_layernorm_generic(dst + i * V_D, dst + i * V_D, WF(V_W_NORM), WF(V_W_NORM_B), V_D, V_EPS);
    }
    v->cnt[0] += v->np;
    v->np = 0;
}

/* Writes sample s unless it is still in the dropped start or past the end. */
static void v_emit(m_voice *v, float s, float *pcm, int *n, int total) {
    if (v->skip > 0) {
        v->skip--;
        return;
    }
    if (total >= 0 && v->emitted >= total) return;
    pcm[(*n)++] = s;
    v->emitted++;
}

/* Inverse FFT of V_NFFT complex values (interleaved) into v->fft, as llama.cpp's
 * fft_impl<inverse> for a power of two: bit reversed first stage, then radix-2
 * stages, each scaled by 0.5. */
static void v_ifft(m_voice *v, const float *in) { /* in: v->spec, out: v->fft */
    const float *cs = WF(V_COS), *sn = WF(V_SIN);
    float *out = v->fft;
    const int half = V_NFFT / 2;
    for (int j = 0, r = 0; j < half; j++) {
        const float *a = in + 2 * r, *b = in + 2 * (r + half);
        out[4 * j + 0] = 0.5f * (a[0] + b[0]);
        out[4 * j + 1] = 0.5f * (a[1] + b[1]);
        out[4 * j + 2] = 0.5f * (a[0] - b[0]);
        out[4 * j + 3] = 0.5f * (a[1] - b[1]);
        int h = half / 2;
        for (; r & h; h >>= 1) r ^= h;
        r |= h;
    }
    for (int len = 4; len <= V_NFFT; len *= 2) {
        const int hl = len / 2, step = V_NFFT / len;
        for (int i = 0; i < V_NFFT; i += len) {
            float *e = out + 2 * i, *o = e + 2 * hl;
            for (int k = 0; k < hl; k++) {
                const float re = cs[k * step], im = sn[k * step];
                const float re_e = e[2 * k], im_e = e[2 * k + 1], re_o = o[2 * k], im_o = o[2 * k + 1];
                e[2 * k + 0] = 0.5f * (re_e + re * re_o - im * im_o);
                e[2 * k + 1] = 0.5f * (im_e + re * im_o + im * re_o);
                o[2 * k + 0] = 0.5f * (re_e - re * re_o + im * im_o);
                o[2 * k + 1] = 0.5f * (im_e - re * im_o - im * re_o);
            }
        }
    }
}

/* One head row (V_NOUT values: log magnitudes, then phases) -> V_HOP samples. */
static void v_frame(m_voice *v, const float *y, float *pcm, int *n) {
    float *spec = v->spec;
    const float *hann = WF(V_HANN);
    const int nb = V_NFFT / 2 + 1;
    for (int j = 0; j < nb; j++) {
        float m = expf(y[j]);
        m = m < 0.0f ? 0.0f : (m > 100.0f ? 100.0f : m);
        spec[2 * j + 0] = m * cosf(y[nb + j]);
        spec[2 * j + 1] = m * sinf(y[nb + j]);
    }
    for (int j = 1; j < nb - 1; j++) {
        spec[2 * (V_NFFT - j) + 0] = spec[2 * j + 0];
        spec[2 * (V_NFFT - j) + 1] = -spec[2 * j + 1];
    }
    v_ifft(v, spec);
    for (int j = 0; j < V_NFFT; j++) {
        v->ws[j] += hann[j] * hann[j];
        v->ov[j] += v->fft[2 * j] * hann[j];
    }
    for (int i = 0; i < V_HOP; i++) v_emit(v, v->ws[i] > 1e-8f ? v->ov[i] / v->ws[i] : v->ov[i], pcm, n, -1);
    for (int j = 0; j < V_NFFT - V_HOP; j++) {
        v->ov[j] = v->ov[j + V_HOP];
        v->ws[j] = v->ws[j + V_HOP];
    }
    for (int j = V_NFFT - V_HOP; j < V_NFFT; j++) v->ov[j] = v->ws[j] = 0.0f;
}

/* Runs every block on what it can output, then the head; fin: the utterance ended. */
static int v_cascade(m_voice *v, int fin, float *pcm) {
    int n = 0;
    v_stage0(v);
    for (int l = 0; l < V_NBLK; l++) {
        const int total = v->base[l] + v->cnt[l];
        const int lim = fin ? total : total - V_H;
        const int nb = lim - v->done[l];
        if (nb <= 0) continue;
        for (int i = 0; i < nb; i++) {
            const int t = v->done[l] + i;
            const int lo = t - V_H < 0 ? V_H - t : 0;
            const int hi = t + V_H >= total ? V_K - (t + V_H - total + 1) : V_K;
            k_dwconv_f16_generic(v->t1[i], v->buf[l][t - v->base[l]], lo, hi, (const uint16_t *)(const void *)WB(V_W_DW[l]), WF(V_W_DW_B[l]), V_K, V_D);
            k_layernorm_generic(v->t1[i], v->t1[i], WF(V_W_BNORM[l]), WF(V_W_BNORM_B[l]), V_D, V_EPS);
        }
        V_MATMUL(v->t2, WF(V_W_PW1[l]), &v->t1[0][0], nb, V_FF, V_D, V_FF);
        for (int i = 0; i < nb; i++) {
            v_add(v->t2 + i * V_FF, WF(V_W_PW1_B[l]), V_FF);
            k_gelu_erf_generic(v->t2 + i * V_FF, V_FF);
        }
        V_MATMUL(&v->t1[0][0], WF(V_W_PW2[l]), v->t2, nb, V_D, V_FF, V_D);
        for (int i = 0; i < nb; i++) {
            const float *x = v->buf[l][v->done[l] + i - v->base[l]];
            const float *g = WF(V_W_GAMMA[l]);
            float *y = v->buf[l + 1][v->cnt[l + 1] + i];
            v_add(v->t1[i], WF(V_W_PW2_B[l]), V_D);
            for (int c = 0; c < V_D; c++) {
                const float u = v->t1[i][c] * g[c];
                y[c] = x[c] + u;
            }
        }
        v->cnt[l + 1] += nb;
        v->done[l] = lim;
        {   /* keep the V_H rows before the next output */
            const int keep = lim - V_H > v->base[l] ? lim - V_H : v->base[l];
            const int drop = keep - v->base[l];
            for (int r = 0; r < v->cnt[l] - drop; r++)
                for (int c = 0; c < V_D; c++) v->buf[l][r][c] = v->buf[l][r + drop][c];
            v->cnt[l] -= drop;
            v->base[l] = keep;
        }
    }
    {   /* the head */
        const int nb = v->cnt[V_NBLK];
        for (int i = 0; i < nb; i++) k_layernorm_generic(v->t1[i], v->buf[V_NBLK][i], WF(V_W_OUT_NORM), WF(V_W_OUT_NORM_B), V_D, V_EPS);
        if (nb > 0) V_MATMUL(v->t2, WF(V_W_OUT), &v->t1[0][0], nb, V_NOUT, V_D, V_NOUT);
        for (int i = 0; i < nb; i++) {
            v_add(v->t2 + i * V_NOUT, WF(V_W_OUT_B), V_NOUT);
            v_frame(v, v->t2 + i * V_NOUT, pcm, &n);
        }
        v->base[V_NBLK] += nb;
        v->nhead += nb;
        v->cnt[V_NBLK] = 0;
    }
    return n;
}

void m_voice_init(m_voice *v) {
    v->nf = v->np = v->nhead = v->emitted = 0;
    v->skip = V_NFFT / 2;
    for (int l = 0; l <= V_NBLK; l++) v->base[l] = v->cnt[l] = v->done[l] = 0;
    for (int j = 0; j < V_NFFT; j++) v->ov[j] = v->ws[j] = 0.0f;
}

int m_voice_push(m_voice *v, const float *frame, float *pcm, int max) {
    if (!v || !frame || !pcm || max < M_VOICE_MAX_PUSH) return M_ERR_ARG;
    if (v->nf > 0) { /* rows between the previous frame and this one */
        for (int i = 1; i < V_UP; i++) {
            const float dx = (float)i / (float)V_UP, w0 = 1.0f - dx;
            float *r = v->pend[v->np++];
            for (int c = 0; c < V_IN; c++) {
                const float a = v->prev[c] * w0;
                const float b = frame[c] * dx;
                r[c] = a + b;
            }
        }
    }
    for (int c = 0; c < V_IN; c++) v->pend[v->np][c] = v->prev[c] = frame[c];
    v->np++;
    v->nf++;
    return v->np > V_CHUNK - V_UP ? v_cascade(v, 0, pcm) : 0;
}

int m_voice_end(m_voice *v, float *pcm, int max) {
    if (!v || !pcm || max < M_VOICE_MAX_END || v->nf < 2) return M_ERR_ARG;
    int n = v_cascade(v, 1, pcm);
    /* the tail of the overlap-add, up to (rows - 1) * hop samples in all */
    const int total = (v->nhead - 1) * V_HOP;
    for (int i = 0; i < V_NFFT - V_HOP; i++) v_emit(v, v->ws[i] > 1e-8f ? v->ov[i] / v->ws[i] : v->ov[i], pcm, &n, total);
    return n;
}
