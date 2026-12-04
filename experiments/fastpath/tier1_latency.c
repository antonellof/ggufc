/* Latency of the LLM forward (spike, Q8_0) per test input: m_init + m_eval of the
 * input's token ids, which computes the final hidden state and the output head.
 * Reads one line of space separated token ids per input on stdin. One warm-up pass
 * over all inputs (pages faulted in), then one timed pass. Prints JSON. */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "model.h"

#define MAX_INPUTS 8192
#define MAX_TOK 128

static m_ctx ctx;
static float logits[M_VOCAB];
static int32_t ids[MAX_INPUTS][MAX_TOK];
static int nids[MAX_INPUTS];
static double us[MAX_INPUTS];

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e6 + (double)t.tv_nsec / 1e3;
}

static int cmp(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(void) {
    static char line[1 << 14];
    int n = 0;
    long tok_total = 0;
    while (n < MAX_INPUTS && fgets(line, sizeof(line), stdin)) {
        char *p = line, *end;
        int k = 0;
        for (long v = strtol(p, &end, 10); end != p && k < MAX_TOK; v = strtol(p, &end, 10)) {
            ids[n][k++] = (int32_t)v;
            p = end;
        }
        nids[n] = k;
        tok_total += k;
        n++;
    }
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < n; i++) {
            const double t0 = now_us();
            m_init(&ctx);
            if (m_eval(&ctx, ids[i], nids[i], logits) != 0) return 1;
            us[i] = now_us() - t0;
        }
    }
    double sum = 0;
    for (int i = 0; i < n; i++) sum += us[i];
    qsort(us, (size_t)n, sizeof(double), cmp);
    printf("{\"inputs\": %d, \"mean_tokens\": %.3f, \"mean_us\": %.1f, \"median_us\": %.1f, \"p95_us\": %.1f}\n", n,
           (double)tok_total / n, sum / n, us[n / 2], us[(int)(n * 0.95)]);
    return 0;
}
