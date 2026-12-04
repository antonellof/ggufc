/* Demo and test driver for the spike. The only file that does I/O.
 *
 * Normal build:
 *   spike <ids-file> <n_prompt> <n_gen>
 *     Evaluates the first n_prompt ids as one m_eval call, then generates n_gen
 *     tokens greedily. Prints the generated ids, then one JSON line with timings.
 *
 * LOGITS_DUMP build:
 *   spike <ids-file> <n_prompt> <out.logits>
 *     Evaluates the first n_prompt ids as one m_eval call, then every remaining id
 *     one at a time (teacher forced). Writes float32 logits [n][M_VOCAB].
 */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "model.h"

static m_ctx ctx;
static int32_t ids[M_CTX];

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static int read_ids(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(1);
    }
    int n = 0;
    long v;
    while (n < M_CTX && fscanf(f, "%ld", &v) == 1) ids[n++] = (int32_t)v;
    fclose(f);
    return n;
}

#ifdef LOGITS_DUMP
static FILE *dump_file;

void m_logits_hook(int32_t pos, const float *l) {
    (void)pos;
    if (fwrite(l, sizeof(float), M_VOCAB, dump_file) != M_VOCAB) {
        fprintf(stderr, "write failed\n");
        exit(1);
    }
}
#endif

int main(int argc, char **argv) {
    const double t0 = now_ms();
    if (argc < 4) {
        fprintf(stderr, "usage: %s <ids-file> <n_prompt> <n_gen | out.logits>\n", argv[0]);
        return 1;
    }
    const int n_ids = read_ids(argv[1]);
    const int n_prompt = atoi(argv[2]);
    if (n_prompt <= 0 || n_prompt > n_ids) {
        fprintf(stderr, "bad n_prompt %d (file has %d ids)\n", n_prompt, n_ids);
        return 1;
    }
    m_init(&ctx);

#ifdef LOGITS_DUMP
    dump_file = fopen(argv[3], "wb");
    if (!dump_file) {
        fprintf(stderr, "cannot open %s\n", argv[3]);
        return 1;
    }
    int rc = m_eval(&ctx, ids, n_prompt, NULL);
    for (int i = n_prompt; rc == 0 && i < n_ids; i++) rc = m_eval(&ctx, &ids[i], 1, NULL);
    fclose(dump_file);
    if (rc != 0) {
        fprintf(stderr, "m_eval error %d\n", rc);
        return 1;
    }
    fprintf(stderr, "dumped %d positions in %.1f ms\n", n_ids, now_ms() - t0);
#else
    const int n_gen = atoi(argv[3]);
    if (n_gen < 1 || n_prompt + n_gen > M_CTX) {
        fprintf(stderr, "bad n_gen\n");
        return 1;
    }
    static float logits[M_VOCAB];
    const m_sample_cfg greedy = {0.0f, 1, 1.0f};
    uint32_t rng = 1;
    const double t1 = now_ms();
    if (m_eval(&ctx, ids, n_prompt, logits) != 0) return 1;
    int32_t tok = m_sample(logits, &greedy, &rng);
    const double t2 = now_ms();
    printf("%d", tok);
    for (int i = 1; i < n_gen; i++) {
        if (m_eval(&ctx, &tok, 1, logits) != 0) return 1;
        tok = m_sample(logits, &greedy, &rng);
        printf(" %d", tok);
    }
    const double t3 = now_ms();
    printf("\n");
#ifdef SPIKE_PROF
    {
        extern unsigned long long m_prof_ns[];
        static const char *names[] = {"matmul", "attention", "norm_rope_kvcopy", "swiglu_add", "quantize_act", "head"};
        double tot = 0;
        for (int i = 0; i < 6; i++) tot += (double)m_prof_ns[i];
        for (int i = 0; i < 6; i++)
            fprintf(stderr, "prof %-18s %9.3f ms %5.1f%%\n", names[i], m_prof_ns[i] / 1e6, 100.0 * m_prof_ns[i] / tot);
    }
#endif
    fprintf(stderr,
            "{\"n_prompt\": %d, \"n_gen\": %d, \"start_to_prefill_ms\": %.3f, \"prefill_ms\": %.3f, "
            "\"first_token_ms_since_main\": %.3f, \"decode_ms\": %.3f, \"prefill_tok_s\": %.3f, "
            "\"decode_tok_s\": %.3f, \"ram_bytes\": %lu}\n",
            n_prompt, n_gen, t1 - t0, t2 - t1, t2 - t0, t3 - t2, n_prompt / ((t2 - t1) / 1e3),
            n_gen > 1 ? (n_gen - 1) / ((t3 - t2) / 1e3) : 0.0, M_RAM_BYTES);
#endif
    return 0;
}
