/*
 * Decision heads of a generated project (built with --decide) on one frame: the frame
 * prefix once, then each question; prints one line per question, "<index> <p>", with
 * p the calibrated P(yes) at full precision (%.9g), and writes the prompt ids:
 * <prefix>.pre.ids (before the image, first frame only), <prefix>.post.ids (after the
 * image) and <prefix>.<index>.ids (each question), and
 * the head input of each question, <prefix>.<index>.q (m_hidden, M_DIM f32).
 *
 * build: cc -std=c99 -O2 -DM_DECIDE_IDS_HOOK -I<project> vjev_decide.c <project>/model.c
 *        <project>/weights.S -DWEIGHTS_BIN='"<project>/weights.bin"' -lm
 * usage: vjev_decide <frame.rgb> <ids-prefix> <state|-> <question>...
 *        (VJEV_FRAMES=n runs the frame n times, for profiles)
 */
#include "model.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static m_ctx ctx;
static m_see see;
static uint8_t rgb[M_SEE_W * M_SEE_H * 3];
static const char *ids_prefix;
static int which = -2; /* -2: before the image, -1: after it, then the questions */

void m_decide_ids_hook(const int32_t *ids, int n) {
    char path[4096];
    if (which == -2) snprintf(path, sizeof path, "%s.pre.ids", ids_prefix);
    else if (which == -1) snprintf(path, sizeof path, "%s.post.ids", ids_prefix);
    else snprintf(path, sizeof path, "%s.%d.ids", ids_prefix, which);
    if (which == -2) which = -1; /* the system turn comes once; the image part follows */
    FILE *f = fopen(path, "w");
    if (!f) exit(1);
    for (int i = 0; i < n; i++) fprintf(f, "%d\n", ids[i]);
    fclose(f);
}

#if M_CORES > 1
#include <pthread.h>
static void *worker(void *arg) {
    m_worker(&ctx, (int)(long)arg);
    return NULL;
}
#endif

static double ms(struct timespec a, struct timespec b) {
    return (b.tv_sec - a.tv_sec) * 1e3 + (b.tv_nsec - a.tv_nsec) / 1e6;
}

int main(int argc, char **argv) {
    if (argc < 5) return fprintf(stderr, "usage: vjev_decide <frame.rgb> <ids-prefix> <state|-> <question>...\n"), 1;
    FILE *f = fopen(argv[1], "rb");
    if (!f || fread(rgb, sizeof rgb, 1, f) != 1) return fprintf(stderr, "vjev_decide: cannot read frame\n"), 1;
    fclose(f);
    ids_prefix = argv[2];
#if M_CORES > 1
    for (long i = 1; i < M_CORES; i++) {
        pthread_t t;
        if (pthread_create(&t, NULL, worker, (void *)i)) return fprintf(stderr, "vjev_decide: no thread\n"), 1;
    }
#endif
    const char *state = argv[3][0] == '-' && !argv[3][1] ? 0 : argv[3];
    struct timespec t0, t1;
    const char *rep = getenv("VJEV_FRAMES"); /* benchmarks: run the frame this many times */
    int e = 0;
    for (int r = 0, n = rep ? atoi(rep) : 1; r < (n > 0 ? n : 1); r++) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        e = m_decide_frame(&ctx, &see, rgb);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        if (e != 0) return fprintf(stderr, "vjev_decide: m_decide_frame %d\n", e), 1;
        fprintf(stderr, "frame %.1f ms\n", ms(t0, t1));
    }
    for (int q = 4; q < argc; q++) {
        float p;
        which = q - 4;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        e = m_decide_noul(&ctx, state, argv[q], &p);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        if (e != 0) return fprintf(stderr, "vjev_decide: m_decide_noul %d\n", e), 1;
        printf("%d %.9g\n", which, (double)p);
        static float q[M_DIM];
        char path[4096];
        snprintf(path, sizeof path, "%s.%d.q", ids_prefix, which);
        if (m_hidden(&ctx, q) != M_DIM || !(f = fopen(path, "wb")) || fwrite(q, sizeof q, 1, f) != 1) return 1;
        fclose(f);
        fprintf(stderr, "question %d %.1f ms\n", which, ms(t0, t1));
    }
    return 0;
}
