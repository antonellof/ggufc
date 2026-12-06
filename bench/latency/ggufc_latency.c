/* Per-token decode latency of a generated model, linked against its model.o and weights.o.
 *
 *   ggufc_latency <ids-file> <n_prompt> <n_gen>
 *
 * Evaluates the first n_prompt ids as one m_eval call, then n_gen greedy tokens one m_eval
 * call each. Prints one JSON object: prefill time and the wall time of every decode call
 * (CLOCK_MONOTONIC, nanoseconds), plus the generated ids. Multicore builds start
 * M_CORES - 1 worker threads first, as the demo driver does.
 */
#define _POSIX_C_SOURCE 200112L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <pthread.h>

#include "model.h"

static m_ctx ctx;
static int32_t ids[M_CTX];
static float logits[M_VOCAB];
static long long dt[M_CTX];
static int32_t out[M_CTX];

#if M_CORES > 1
static void *worker(void *arg) {
    m_worker(&ctx, (int)(long)arg);
    return NULL;
}
#endif

static long long now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static int32_t argmax(const float *x) {
    int32_t best = 0;
    for (int32_t i = 1; i < M_VOCAB; i++)
        if (x[i] > x[best]) best = i;
    return best;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: ggufc_latency <ids-file> <n_prompt> <n_gen>\n");
        return 2;
    }
    FILE *f = fopen(argv[1], "r");
    int n = 0;
    if (!f) return 1;
    while (n < M_CTX && fscanf(f, "%d", &ids[n]) == 1) n++;
    fclose(f);
    int n_prompt = atoi(argv[2]), n_gen = atoi(argv[3]);
    if (n_prompt > n || n_prompt + n_gen > M_CTX) return 2;
#if M_CORES > 1
    for (long i = 1; i < M_CORES; i++) {
        pthread_t t;
        if (pthread_create(&t, NULL, worker, (void *)i)) return 1;
    }
#endif
    m_init(&ctx);
    long long t0 = now_ns();
    if (m_eval(&ctx, ids, n_prompt, logits) < 0) return 1;
    long long prefill = now_ns() - t0;
    int32_t tok = argmax(logits);
    for (int i = 0; i < n_gen; i++) {
        out[i] = tok;
        long long a = now_ns();
        if (m_eval(&ctx, &tok, 1, logits) < 0) return 1;
        dt[i] = now_ns() - a;
        tok = argmax(logits);
    }
    printf("{\"engine\": \"ggufc\", \"n_prompt\": %d, \"prefill_ns\": %lld, \"decode_ns\": [", n_prompt, prefill);
    for (int i = 0; i < n_gen; i++) printf("%s%lld", i ? ", " : "", dt[i]);
    printf("], \"ids\": [");
    for (int i = 0; i < n_gen; i++) printf("%s%d", i ? ", " : "", out[i]);
    printf("]}\n");
    return 0;
}
