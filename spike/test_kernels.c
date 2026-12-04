/* NEON kernels against the generic C kernels on random inputs, odd sizes included.
 * Tolerance: |neon - generic| <= 1e-5 * sum_i |w_i * x_i| (relative to the magnitude
 * of the dot product terms, so cancellation does not inflate the error). */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "kernels_generic.c"
#include "kernels_neon.c"

#define TOL 1e-5

static unsigned int rng_state = 12345u;
static float frand(void) { /* uniform in [-1, 1) */
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return (float)(rng_state >> 8) / 8388608.0f - 1.0f;
}

static float W[2048 * 1600], X[9 * 1600], O1[9 * 2048], O2[9 * 2048];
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
    k_matmul_f32_generic(O1, W, X, nb, rows, cols);
    k_matmul_f32_neon(O2, W, X, nb, rows, cols);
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
    k_matmul_q8_0_generic(O1, WQ, WD, XQ, XD, nb, rows, cols);
    for (int pass = 0; pass < 2; pass++) {
    if (pass == 0) k_matmul_q8_0_neon(O2, WQ, WD, XQ, XD, nb, rows, cols);
    else k_matmul_q8_0_auto(O2, WQ, WD, XQ, XD, nb, rows, cols);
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

static float KC[600 * 192], VC[600 * 192], Q[576], A1[600], A2[600], OA[576], OB[576], S1[2000], S2[2000];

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

static void test_attn(int n_pos) {
    const int nh = 9, nkv = 3, hd = 64, stride = nkv * hd;
    for (int i = 0; i < n_pos * stride; i++) {
        KC[i] = frand();
        VC[i] = frand();
    }
    for (int i = 0; i < nh * hd; i++) Q[i] = 2.0f * frand();
    k_attn_generic(OA, Q, KC, VC, A1, n_pos, nh, nkv, hd, stride, 0.125f);
    k_attn64_neon(OB, Q, KC, VC, A2, n_pos, nh, nkv, stride, 0.125f);
    for (int h = 0; h < nh; h++) {
        for (int d = 0; d < hd; d++) { /* magnitude: sum_j p_j |v_jd|, p recomputed for head h */
            double mag = 0;
            const int g = h / (nh / nkv);
            for (int j = 0; j < n_pos; j++) mag += fabs(VC[j * stride + g * hd + d]) / n_pos;
            check("attn64", 1, nh, n_pos, fabs((double)OA[h * hd + d] - OB[h * hd + d]), mag);
        }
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
    static const int npos[] = {1, 2, 3, 5, 17, 64, 100, 257, 600};
    for (unsigned i = 0; i < sizeof(npos) / sizeof(npos[0]); i++, cases++) test_attn(npos[i]);
    for (unsigned a = 0; a < sizeof(nbs) / sizeof(nbs[0]); a++)
        for (unsigned r = 0; r < sizeof(f32_rows) / sizeof(f32_rows[0]); r++)
            for (unsigned c = 0; c < sizeof(f32_cols) / sizeof(f32_cols[0]); c++, cases++)
                test_f32(nbs[a], f32_rows[r], f32_cols[c]);
    for (unsigned a = 0; a < sizeof(nbs) / sizeof(nbs[0]); a++)
        for (unsigned r = 0; r < sizeof(q8_rows) / sizeof(q8_rows[0]); r++)
            for (unsigned c = 0; c < sizeof(q8_cols) / sizeof(q8_cols[0]); c++, cases++)
                test_q8(nbs[a], q8_rows[r], q8_cols[c]);
    printf("%s: %d shape cases, fp16 exhaustive + 2M random, %d failures\n", failures ? "FAIL" : "PASS", cases,
           failures);
    return failures ? 1 : 0;
}
