/* NEON kernels against the generic C kernels on random inputs, odd sizes included.
 * Tolerance: |neon - generic| <= 1e-5 * sum_i |w_i * x_i| (relative to the magnitude
 * of the dot product terms, so cancellation does not inflate the error). */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "generic.c"
#include "neon.c"

#define TOL 1e-5

static unsigned int rng_state = 12345u;
static float frand(void) { /* uniform in [-1, 1) */
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return (float)(rng_state >> 8) / 8388608.0f - 1.0f;
}

static float W[2048 * 1600], X[9 * 1600], O1[9 * 2048], O2[9 * 2048], O3[9 * 2048];
static int8_t WQ[2048 * 1600], XQ[9 * 1600], XQ2[9 * 1600];
static uint16_t WD[2048 * 50], XD[9 * 50], XD2[9 * 50];
static int failures;

static void check(const char *what, int nb, int rows, int cols, double err, double mag) {
    if (err > TOL * (mag > 1e-30 ? mag : 1.0)) {
        printf("FAIL %s nb=%d rows=%d cols=%d err=%g mag=%g\n", what, nb, rows, cols, err, mag);
        failures++;
    }
}

static void test_f32(int nb, int rows, int cols) {
    for (int i = 0; i < rows * cols; i++) W[i] = frand();
    for (int i = 0; i < nb * cols; i++) X[i] = frand();
    k_matmul_f32_generic(O1, W, X, nb, rows, cols, rows);
    k_matmul_f32_neon(O2, W, X, nb, rows, cols, rows);
    for (int b = 0; b < nb; b++) {
        for (int r = 0; r < rows; r++) {
            double mag = 0;
            for (int c = 0; c < cols; c++) mag += fabs((double)W[r * cols + c] * X[b * cols + c]);
            check("matmul_f32", nb, rows, cols, fabs((double)O1[b * rows + r] - O2[b * rows + r]), mag);
        }
    }
    double mag = 0;
    for (int c = 0; c < cols; c++) mag += fabs((double)W[c] * X[c]);
    check("dot_f32", 1, 1, cols, fabs((double)k_dot_f32_generic(W, X, cols) - k_dot_f32_neon(W, X, cols)), mag);
}

static uint16_t WH[2048 * 1600];

static void test_f16w(int nb, int rows, int cols) {
    for (int i = 0; i < rows * cols; i++) WH[i] = k_f32_to_f16(frand());
    for (int i = 0; i < nb * cols; i++) X[i] = frand();
    k_matmul_f16_generic(O1, WH, X, nb, rows, cols, rows);
    k_matmul_f16_neon(O2, WH, X, nb, rows, cols, rows);
    for (int b = 0; b < nb; b++) {
        for (int r = 0; r < rows; r++) {
            double mag = 0, ref = 0;
            for (int c = 0; c < cols; c++) {
                const double t = (double)k_f16_to_f32(WH[r * cols + c]) * X[b * cols + c];
                mag += fabs(t);
                ref += t;
            }
            check("matmul_f16", nb, rows, cols, fabs((double)O1[b * rows + r] - O2[b * rows + r]), mag);
            check("matmul_f16 vs double", nb, rows, cols, fabs(ref - O2[b * rows + r]), mag);
        }
    }
}

static void test_q8(int nb, int rows, int cols) {
    const int nblk = cols / 32;
    for (int i = 0; i < rows * cols; i++) WQ[i] = (int8_t)((int)(frand() * 127.0f));
    for (int i = 0; i < rows * nblk; i++) WD[i] = k_f32_to_f16(0.001f + 0.01f * fabsf(frand()));
    for (int i = 0; i < nb * cols; i++) X[i] = 3.0f * frand();
    for (int b = 0; b < nb; b++) {
        k_quantize_q8_0_generic(XQ + b * cols, XD + b * nblk, X + b * cols, cols);
        k_quantize_q8_0_neon(XQ2 + b * cols, XD2 + b * nblk, X + b * cols, cols);
    }
    int qdiff = 0;
    for (int i = 0; i < nb * cols; i++) qdiff += XQ[i] != XQ2[i];
    for (int i = 0; i < nb * nblk; i++) qdiff += XD[i] != XD2[i];
    if (qdiff) {
        printf("FAIL quantize_q8_0 nb=%d cols=%d: %d values differ\n", nb, cols, qdiff);
        failures++;
    }
    k_matmul_q8_0_generic(O1, WQ, WD, XQ, XD, nb, rows, cols, rows);
    for (int pass = 0; pass < 2; pass++) {
    if (pass == 0) k_matmul_q8_0_neon(O2, WQ, WD, XQ, XD, nb, rows, cols, rows);
    else k_matmul_q8_0_auto(O2, WQ, WD, XQ, XD, nb, rows, cols, rows);
    for (int b = 0; b < nb; b++) {
        for (int r = 0; r < rows; r++) {
            double mag = 0;
            for (int k = 0; k < nblk; k++) {
                double s = 0;
                for (int i = 0; i < 32; i++) s += fabs((double)WQ[r * cols + k * 32 + i] * XQ[b * cols + k * 32 + i]);
                mag += s * k_f16_to_f32(WD[r * nblk + k]) * k_f16_to_f32(XD[b * nblk + k]);
            }
            check(pass ? "matmul_q8_0_auto" : "matmul_q8_0", nb, rows, cols, fabs((double)O1[b * rows + r] - O2[b * rows + r]), mag);
        }
    }
    }
}

/* Row ranges, as the cores of a multicore build compute them, give bit identical
 * outputs to one call over all rows when every cut is a multiple of 4 rows (the row
 * block of the SIMD kernels: a leftover row is summed in another order, so cuts
 * elsewhere change the last bits; the core planner only cuts at multiples of 4). */
static void test_split(int nb, int rows, int cols) {
    const int nblk = cols / 32;
    const int c4 = rows >= 8 ? 4 : 0;
    const int cut[2][4] = {{0, (rows / 3) & ~3, (2 * rows / 3) & ~3, rows}, {0, c4, (rows / 2 + 1) & ~3, rows}};
    for (int v = 0; v < 2; v++) {
        k_matmul_q8_0_auto(O2, WQ, WD, XQ, XD, nb, rows, cols, rows);
        memset(O3, 0, sizeof O3);
        for (int k = 0; k < 3; k++) {
            const int r0 = cut[v][k], r1 = cut[v][k + 1];
            if (r1 > r0) k_matmul_q8_0_auto(O3 + r0, WQ + (long)r0 * cols, WD + (long)r0 * nblk, XQ, XD, nb, r1 - r0, cols, rows);
        }
        if (memcmp(O2, O3, sizeof(float) * (size_t)(nb * rows))) {
            printf("FAIL split q8_0 nb=%d rows=%d cols=%d cuts %d\n", nb, rows, cols, v);
            failures++;
        }
        k_matmul_f32_neon(O2, W, X, nb, rows, cols, rows);
        memset(O3, 0, sizeof O3);
        for (int k = 0; k < 3; k++) {
            const int r0 = cut[v][k], r1 = cut[v][k + 1];
            if (r1 > r0) k_matmul_f32_neon(O3 + r0, W + (long)r0 * cols, X, nb, r1 - r0, cols, rows);
        }
        if (memcmp(O2, O3, sizeof(float) * (size_t)(nb * rows))) {
            printf("FAIL split f32 nb=%d rows=%d cols=%d cuts %d\n", nb, rows, cols, v);
            failures++;
        }
    }
}

/* ---- Q5_0, Q4_K, Q6_K: random GGUF blocks (any bit pattern is a valid block given
 * finite fp16 scales), checked against a double reference over the dequantized rows,
 * and NEON against generic bit for bit. ---- */
static uint8_t WB[577 * 4864 / 256 * 210 + 64];
static float WF32[4864], XK[9 * 4864], XKD[9 * 19];
static int8_t XKQ[9 * 4864];
static uint16_t XKS[9 * 4864 / 16], XQD[9 * 4864 / 32];
static unsigned rnd_state = 12345u;
static unsigned rnd(void) { rnd_state = rnd_state * 1103515245u + 12345u; return rnd_state >> 8; }

static void put_f16(uint8_t *p, float f) {
    const uint16_t h = k_f32_to_f16(f);
    memcpy(p, &h, 2);
}

static void rand_blocks(int ty, int rows, int cols) {
    const int bb = ty == 0 ? K_Q5_0_BYTES : ty == 1 ? K_Q4_K_BYTES : K_Q6_K_BYTES;
    const int nblk = ty == 0 ? cols / 32 : cols / K_QK;
    for (int r = 0; r < rows; r++) {
        for (int i = 0; i < nblk; i++) {
            uint8_t *b = WB + ((long)r * nblk + i) * bb;
            for (int k = 0; k < bb; k++) b[k] = (uint8_t)rnd();
            if (ty == 0) put_f16(b, 0.001f + 0.01f * fabsf(frand()));
            if (ty == 1) { put_f16(b, 0.001f + 0.002f * fabsf(frand())); put_f16(b + 2, 0.001f + 0.002f * fabsf(frand())); }
            if (ty == 2) put_f16(b + 208, 0.0005f + 0.001f * fabsf(frand()));
        }
    }
}

static void test_kq(int ty, int nb, int rows, int cols) {
    static const char *name[3] = {"q5_0", "q4_K", "q6_K"};
    const int bb = ty == 0 ? K_Q5_0_BYTES : ty == 1 ? K_Q4_K_BYTES : K_Q6_K_BYTES;
    const long rb = (long)(ty == 0 ? cols / 32 : cols / K_QK) * bb;
    rand_blocks(ty, rows, cols);
    for (int i = 0; i < nb * cols; i++) XK[i] = 2.0f * frand();
    if (ty == 0) {
        for (int b = 0; b < nb; b++) k_quantize_q8_0_generic(XKQ + b * cols, XQD + b * (cols / 32), XK + b * cols, cols);
        k_matmul_q5_0_generic(O1, WB, XKQ, XQD, nb, rows, cols, rows);
        k_matmul_q5_0_neon(O2, WB, XKQ, XQD, nb, rows, cols, rows);
    } else {
        for (int b = 0; b < nb; b++) k_quantize_q8_K_generic(XKQ + b * cols, XKD + b * (cols / K_QK), XKS + b * (cols / 16), XK + b * cols, cols);
        if (ty == 1) {
            k_matmul_q4_K_generic(O1, WB, XKQ, XKD, XKS, nb, rows, cols, rows);
            k_matmul_q4_K_neon(O2, WB, XKQ, XKD, XKS, nb, rows, cols, rows);
        } else {
            k_matmul_q6_K_generic(O1, WB, XKQ, XKD, nb, rows, cols, rows);
            k_matmul_q6_K_neon(O2, WB, XKQ, XKD, nb, rows, cols, rows);
        }
    }
    if (memcmp(O1, O2, sizeof(float) * (size_t)(nb * rows))) {
        printf("FAIL %s neon != generic nb=%d rows=%d cols=%d\n", name[ty], nb, rows, cols);
        failures++;
    }
    for (int r = 0; r < rows; r += (rows > 16 ? 7 : 1)) {
        if (ty == 0) k_dequant_row_q5_0(WF32, WB + r * rb, cols);
        else if (ty == 1) k_dequant_row_q4_K(WF32, WB + r * rb, cols);
        else k_dequant_row_q6_K(WF32, WB + r * rb, cols);
        for (int b = 0; b < nb; b++) {
            double ref = 0, mag = 0;
            for (int c = 0; c < cols; c++) {
                const double xv = ty == 0 ? (double)XKQ[b * cols + c] * k_f16_to_f32(XQD[b * (cols / 32) + c / 32])
                                          : (double)XKQ[b * cols + c] * XKD[b * (cols / K_QK) + c / K_QK];
                ref += (double)WF32[c] * xv;
                mag += fabs((double)WF32[c] * xv);
            }
            check(name[ty], nb, rows, cols, fabs(ref - O1[(long)b * rows + r]), mag);
        }
    }
}

/* Q8_K: d * q reproduces x within half a step, bsums are the sums of 16 */
static void test_q8_K(int n) {
    for (int i = 0; i < n; i++) XK[i] = 5.0f * frand();
    if (n >= K_QK) XK[3] = 0.0f;
    k_quantize_q8_K_generic(XKQ, XKD, XKS, XK, n);
    int bad = 0;
    for (int blk = 0; blk < n / K_QK; blk++) {
        for (int j = 0; j < K_QK; j++) {
            const int i = blk * K_QK + j;
            if (fabs((double)XK[i] - (double)XKD[blk] * XKQ[i]) > 0.5000001 * fabs((double)XKD[blk]) + 1e-12) bad++;
        }
        for (int j = 0; j < 16; j++) {
            int sum = 0;
            for (int i = 0; i < 16; i++) sum += XKQ[blk * K_QK + j * 16 + i];
            bad += (int16_t)XKS[blk * 16 + j] != sum;
        }
    }
    for (int i = 0; i < K_QK; i++) XK[i] = 0.0f; /* an all zero block */
    k_quantize_q8_K_generic(XKQ, XKD, XKS, XK, K_QK);
    bad += XKD[0] != 0.0f || XKQ[17] != 0 || XKS[5] != 0;
    if (bad) {
        printf("FAIL quantize_q8_K n=%d: %d bad values\n", n, bad);
        failures++;
    }
}

static void test_f16(void) {
    int bad = 0;
    for (unsigned int h = 0; h < 65536u; h++) { /* every half converts like the hardware */
        __fp16 hw;
        uint16_t hb = (uint16_t)h;
        memcpy(&hw, &hb, 2);
        const float a = k_f16_to_f32(hb), b = (float)hw;
        if (!(a == b || (a != a && b != b))) bad++;
    }
    for (int i = 0; i < 2000000; i++) { /* random floats over a wide range round like the hardware */
        const float f = frand() * powf(2.0f, (float)((int)(frand() * 40.0f)));
        const __fp16 hw = (__fp16)f;
        uint16_t hb;
        memcpy(&hb, &hw, 2);
        if (k_f32_to_f16(f) != hb) bad++;
    }
    if (bad) {
        printf("FAIL fp16 conversion: %d mismatches\n", bad);
        failures++;
    }
}

static float KC[600 * 768], VC[600 * 768], Q[2304], A1[600], A2[9 * 600], OA[2304], OB[2304], S1[2000], S2[2000];

static void test_expf_softmax_swiglu(void) {
    double worst = 0;
    for (int i = 0; i < 2000000; i++) { /* expf over the range softmax and silu use */
        const float x = -87.0f + 175.0f * (frand() * 0.5f + 0.5f);
        const double ref = exp((double)x), got = k_expf1(x);
        const double rel = fabs(got - ref) / ref;
        worst = rel > worst ? rel : worst;
    }
    if (worst > 4e-7) { /* about 3 ulp */
        printf("FAIL expf max rel err %g\n", worst);
        failures++;
    }
    printf("expf max rel err %.3g\n", worst);
    static const int ns[] = {1, 2, 3, 4, 5, 7, 17, 64, 255, 1999};
    for (unsigned t = 0; t < sizeof(ns) / sizeof(ns[0]); t++) {
        const int n = ns[t];
        for (int i = 0; i < n; i++) S1[i] = S2[i] = 8.0f * frand();
        k_softmax_generic(S1, n);
        k_softmax_neon(S2, n);
        for (int i = 0; i < n; i++) check("softmax", 1, 1, n, fabs((double)S1[i] - S2[i]), S1[i]);
        for (int i = 0; i < n; i++) {
            S1[i] = S2[i] = 10.0f * frand();
            X[i] = frand();
        }
        k_swiglu_generic(S1, X, n);
        k_swiglu_neon(S2, X, n);
        for (int i = 0; i < n; i++) check("swiglu", 1, 1, n, fabs((double)S1[i] - S2[i]), fabs(S1[i]) + 1e-30);
    }
}

static void test_attn(int n_pos, int hd, int h0, int h1) {
    const int nh = 9, nkv = 3, stride = nkv * hd;
    for (int i = 0; i < n_pos * stride; i++) {
        KC[i] = frand();
        VC[i] = frand();
    }
    for (int i = 0; i < nh * hd; i++) Q[i] = 2.0f * frand();
    for (int i = 0; i < nh * hd; i++) OA[i] = OB[i] = 0.0f;
    k_attn_generic(OA, Q, KC, VC, A1, n_pos, nh, nkv, hd, stride, 0.125f, 0, h0, h1);
    if (hd == 64) k_attn64_neon(OB, Q, KC, VC, A2, n_pos, nh, nkv, stride, 0.125f, n_pos, h0, h1);
    else k_attn_neon(OB, Q, KC, VC, A2, n_pos, nh, nkv, hd, stride, 0.125f, n_pos, h0, h1);
    for (int h = 0; h < nh; h++) {
        for (int d = 0; d < hd; d++) { /* magnitude: sum_j p_j |v_jd|, p recomputed for head h */
            double mag = 0;
            const int g = h / (nh / nkv);
            for (int j = 0; j < n_pos; j++) mag += fabs(VC[j * stride + g * hd + d]) / n_pos;
            check("attn", hd, nh, n_pos, fabs((double)OA[h * hd + d] - OB[h * hd + d]), mag);
        }
    }
}

/* DeltaNet: NEON against generic over several tokens (the state carries), odd sizes
 * and a head range. Tolerance relative to the magnitude of the output terms. */
static float DQKV[3 * 6 * 70], DZ[6 * 70], DB[6], DA[6], DAA[6], DDT[6], DN[70], DY1[6 * 70], DY2[6 * 70];
static float DS1[6 * 70 * 70], DS2[6 * 70 * 70];
static void test_delta_net(int hk, int hv, int s, int h0, int h1) {
    for (int i = 0; i < hv * s * s; i++) DS1[i] = DS2[i] = 0.1f * frand();
    for (int i = 0; i < s; i++) DN[i] = 1.0f + 0.1f * frand();
    for (int h = 0; h < hv; h++) {
        DA[h] = -0.5f - 0.5f * frand() * frand();
        DDT[h] = 0.3f * frand();
    }
    for (int t = 0; t < 5; t++) {
        for (int i = 0; i < (2 * hk + hv) * s; i++) DQKV[i] = frand();
        for (int i = 0; i < hv * s; i++) DZ[i] = 2.0f * frand();
        for (int h = 0; h < hv; h++) {
            DB[h] = 2.0f * frand();
            DAA[h] = 2.0f * frand();
            DY1[h * s] = DY2[h * s] = 0.0f;
        }
        k_delta_net_generic(DY1, DQKV, DZ, DB, DAA, DA, DDT, DN, DS1, hk, hv, s, 1e-6f, h0, h1);
        k_delta_net_neon(DY2, DQKV, DZ, DB, DAA, DA, DDT, DN, DS2, hk, hv, s, 1e-6f, h0, h1);
        for (int i = h0 * s; i < h1 * s; i++) check("delta_net y", hv, s, t, fabs((double)DY1[i] - DY2[i]), 1.0);
        for (int i = h0 * s * s; i < h1 * s * s; i++) check("delta_net S", hv, s, t, fabs((double)DS1[i] - DS2[i]), 1.0);
        for (int i = 0; i < h0 * s * s; i++) check("delta_net S untouched", hv, s, t, fabs((double)DS1[i] - DS2[i]), 1e-30);
    }
}

int main(void) {
    static const int f32_rows[] = {1, 3, 4, 5, 7, 9, 64, 576};
    static const int f32_cols[] = {1, 3, 5, 8, 15, 16, 17, 63, 64, 65, 576, 1539};
    static const int q8_rows[] = {1, 3, 4, 5, 7, 9, 192, 577};
    static const int q8_cols[] = {32, 64, 96, 128, 160, 224, 576, 1536};
    static const int nbs[] = {1, 2, 3, 4, 5, 8, 9};
    int cases = 0;
    test_f16();
    test_expf_softmax_swiglu();
    static const int dn_s[] = {1, 3, 4, 7, 8, 13, 16, 64, 70};
    for (unsigned i = 0; i < sizeof(dn_s) / sizeof(dn_s[0]); i++, cases += 2) {
        test_delta_net(2, 6, dn_s[i], 0, 6);
        test_delta_net(3, 6, dn_s[i], 2, 5);
    }
    static const int npos[] = {1, 2, 3, 5, 17, 64, 100, 257, 600};
    static const int hds[] = {64, 256, 4, 12, 7, 68};
    for (unsigned i = 0; i < sizeof(npos) / sizeof(npos[0]); i++)
        for (unsigned j = 0; j < sizeof(hds) / sizeof(hds[0]); j++, cases += 2) {
            test_attn(npos[i], hds[j], 0, 9);
            test_attn(npos[i], hds[j], 2, 7);
        }
    for (unsigned a = 0; a < sizeof(nbs) / sizeof(nbs[0]); a++)
        for (unsigned r = 0; r < sizeof(f32_rows) / sizeof(f32_rows[0]); r++)
            for (unsigned c = 0; c < sizeof(f32_cols) / sizeof(f32_cols[0]); c++, cases++)
            {
                test_f32(nbs[a], f32_rows[r], f32_cols[c]);
                test_f16w(nbs[a], f32_rows[r], f32_cols[c]);
            }
    for (unsigned a = 0; a < sizeof(nbs) / sizeof(nbs[0]); a++)
        for (unsigned r = 0; r < sizeof(q8_rows) / sizeof(q8_rows[0]); r++)
            for (unsigned c = 0; c < sizeof(q8_cols) / sizeof(q8_cols[0]); c++, cases++) {
                test_q8(nbs[a], q8_rows[r], q8_cols[c]);
                test_split(nbs[a], q8_rows[r], q8_cols[c]);
            }
    static const int kq_rows[] = {1, 3, 4, 5, 9, 64, 577};
    static const int q5_cols[] = {32, 64, 96, 576, 896, 4864};
    static const int k_cols[] = {256, 512, 1536, 4864};
    for (unsigned c = 0; c < sizeof(k_cols) / sizeof(k_cols[0]); c++) test_q8_K(k_cols[c]);
    for (unsigned a = 0; a < sizeof(nbs) / sizeof(nbs[0]); a += 2)
        for (unsigned r = 0; r < sizeof(kq_rows) / sizeof(kq_rows[0]); r++) {
            for (unsigned c = 0; c < sizeof(q5_cols) / sizeof(q5_cols[0]); c++, cases++) test_kq(0, nbs[a], kq_rows[r], q5_cols[c]);
            for (unsigned c = 0; c < sizeof(k_cols) / sizeof(k_cols[0]); c++, cases += 2) {
                test_kq(1, nbs[a], kq_rows[r], k_cols[c]);
                test_kq(2, nbs[a], kq_rows[r], k_cols[c]);
            }
        }
    printf("%s: %d shape cases, fp16 exhaustive + 2M random, %d failures\n", failures ? "FAIL" : "PASS", cases,
           failures);
    return failures ? 1 : 0;
}
