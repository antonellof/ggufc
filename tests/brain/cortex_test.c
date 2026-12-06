/* The cortex (runtime/robot/cortex.h) on a list of spoken commands, one per line on
 * stdin: prints the action, the reply and the time. Built against a generated chat
 * model:  cc -I<dir> ... cortex_test.c <dir>/build/model.o <dir>/build/weights.o */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "model.h"
#include "../../runtime/robot/cortex.h"

static m_ctx ctx;

static void *worker(void *arg) {
    m_worker(&ctx, (int)(long)arg); /* never returns */
    return 0;
}

int main(int argc, char **argv) {
    char line[512], say[256];
    const char *scene = argc > 1 ? argv[1] : "";
    for (long i = 1; i < M_CORES; i++) { /* a multicore build needs its workers first */
        pthread_t t;
        pthread_create(&t, 0, worker, (void *)i);
    }
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\r\n")] = 0;
        if (!*line) continue;
        struct timespec a, b;
        clock_gettime(CLOCK_MONOTONIC, &a);
        const int act = cx_decide(&ctx, line, scene, say, (int)sizeof say, 0);
        clock_gettime(CLOCK_MONOTONIC, &b);
        printf("%-34s -> %-10s | %s   (%.0f ms)\n", line, act >= 0 ? cx_action_name[act] : "ERROR", say,
               (b.tv_sec - a.tv_sec) * 1e3 + (b.tv_nsec - a.tv_nsec) / 1e6);
    }
    return 0;
}
