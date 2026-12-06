/* Decode (one activation row) throughput of GGUFC's NEON matmul kernels against ggml's own
 * vec_dot kernels (llama.cpp without repacking), on the same random weights, one thread.
 * Reports GB/s of weight bytes read. Shapes are Llama-3.2-1B's.
 *   cc -O3 -mcpu=native kbench.c <ggml libs> -o kbench && ./kbench */
#define _POSIX_C_SOURCE 200112L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#include "../../runtime/kernels/generic.c"
#include "../../runtime/kernels/neon.c"
#include "ggml.h"
#include "ggml-cpu.h"

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static unsigned rs = 1;
static unsigned rnd(void) { rs = rs * 1664525u + 1013904223u; return rs >> 8; }
static float frand(void) { return (float)(rnd() & 0xFFFF) / 32768.0f - 1.0f; }

#define REPS_BYTES (4.0e9)

static void bench(const char *name, enum ggml_type ty, int rows, int cols) {
    const struct ggml_type_traits *tt = ggml_get_type_traits(ty);
    const struct ggml_type_traits_cpu *tc = ggml_get_type_traits_cpu(ty);
    const size_t rowb = ggml_row_size(ty, cols);
    const size_t wbytes = rowb * rows;
    float *wf = malloc(sizeof(float) * cols * 64), *x = malloc(sizeof(float) * cols), *out = malloc(sizeof(float) * rows);
    unsigned char *w = malloc(wbytes);
    for (int i = 0; i < cols * 64; i++) wf[i] = frand() * 0.05f;
    for (int i = 0; i < cols; i++) x[i] = frand();
    for (int r = 0; r < rows; r++) { /* 64 distinct random rows, repeated */
        if (r < 64) tt->from_float_ref ? tt->from_float_ref(wf + (size_t)r * cols, w + rowb * r, cols) : (void)0;
        else memcpy(w + rowb * r, w + rowb * (r % 64), rowb);
    }
    /* ggml: activation in its vec_dot type */
    const enum ggml_type vt = tc->vec_dot_type;
    unsigned char *xq = malloc(ggml_row_size(vt, cols));
    tc->from_float(x, xq, cols);
    int reps = (int)(REPS_BYTES / wbytes); if (reps < 3) reps = 3;
    double t0 = now();
    for (int k = 0; k < reps; k++)
        for (int r = 0; r < rows; r++) tc->vec_dot(cols, out + r, 0, w + rowb * r, 0, xq, 0, 1);
    double tg = (now() - t0) / reps;
    /* GGUFC */
    double tf;
    if (ty == GGML_TYPE_Q8_0) {
        int nblk = cols / 32;
        int8_t *wq = malloc((size_t)rows * cols), *aq = malloc(cols);
        uint16_t *wd = malloc(sizeof(uint16_t) * rows * nblk), *ad = malloc(sizeof(uint16_t) * nblk);
        for (int r = 0; r < rows; r++)
            for (int b = 0; b < nblk; b++) {
                const unsigned char *blk = w + rowb * r + 34 * b;
                memcpy(wd + (size_t)r * nblk + b, blk, 2);
                memcpy(wq + (size_t)r * cols + b * 32, blk + 2, 32);
            }
        k_quantize_q8_0_neon(aq, ad, x, cols);
        t0 = now();
        for (int k = 0; k < reps; k++) k_matmul_q8_0_neon(out, wq, wd, aq, ad, 1, rows, cols, rows);
        tf = (now() - t0) / reps;
    } else {
        int8_t *aq = malloc(cols);
        float *ad = malloc(sizeof(float) * (cols / 256));
        uint16_t *as = malloc(sizeof(uint16_t) * (cols / 16));
        k_quantize_q8_K_generic(aq, ad, as, x, cols);
        t0 = now();
        for (int k = 0; k < reps; k++) {
            if (ty == GGML_TYPE_Q4_K) k_matmul_q4_K_neon(out, w, aq, ad, as, 1, rows, cols, rows);
            else k_matmul_q6_K_neon(out, w, aq, ad, 1, rows, cols, rows);
        }
        tf = (now() - t0) / reps;
    }
    printf("%-6s %6d x %5d  %7.1f MB  ggml %6.1f GB/s  ggufc %6.1f GB/s  ratio %.2f\n", name, rows, cols, wbytes / 1e6,
           wbytes / tg / 1e9, wbytes / tf / 1e9, tg / tf);
}

int main(void) {
    ggml_cpu_init();
    bench("q8_0", GGML_TYPE_Q8_0, 2048, 2048);
    bench("q8_0", GGML_TYPE_Q8_0, 8192, 2048);
    bench("q8_0", GGML_TYPE_Q8_0, 2048, 8192);
    bench("q8_0", GGML_TYPE_Q8_0, 128256, 2048);
    bench("q4_K", GGML_TYPE_Q4_K, 2048, 2048);
    bench("q4_K", GGML_TYPE_Q4_K, 8192, 2048);
    bench("q4_K", GGML_TYPE_Q4_K, 2048, 8192);
    bench("q6_K", GGML_TYPE_Q6_K, 2048, 8192);
    bench("q6_K", GGML_TYPE_Q6_K, 512, 2048);
    bench("q6_K", GGML_TYPE_Q6_K, 128256, 2048);
    return 0;
}
