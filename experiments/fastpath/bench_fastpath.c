/* Latency of m_fast over the test texts (one per line on stdin): 21 passes over all
 * inputs, prints the median pass as microseconds per input, and the coverage. */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "fastpath.h"

#define MAX_TEXTS 8192
#define PASSES 21

static char texts[MAX_TEXTS][512];

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e6 + (double)t.tv_nsec / 1e3;
}

int main(void) {
    int n = 0;
    while (n < MAX_TEXTS && fgets(texts[n], sizeof(texts[n]), stdin)) {
        texts[n][strcspn(texts[n], "\n")] = 0;
        n++;
    }
    double pass_us[PASSES];
    int covered = 0;
    volatile int sink = 0;
    for (int p = 0; p < PASSES; p++) {
        int c = 0;
        const double t0 = now_us();
        for (int i = 0; i < n; i++) {
            int label;
            c += m_fast(texts[i], &label);
            sink += label;
        }
        pass_us[p] = now_us() - t0;
        covered = c;
    }
    for (int i = 1; i < PASSES; i++) { /* insertion sort, PASSES is small */
        double v = pass_us[i];
        int j = i - 1;
        while (j >= 0 && pass_us[j] > v) {
            pass_us[j + 1] = pass_us[j];
            j--;
        }
        pass_us[j + 1] = v;
    }
    printf("{\"inputs\": %d, \"passes\": %d, \"median_us_per_input\": %.4f, \"min_us_per_input\": %.4f, "
           "\"max_us_per_input\": %.4f, \"coverage\": %.6f}\n",
           n, PASSES, pass_us[PASSES / 2] / n, pass_us[0] / n, pass_us[PASSES - 1] / n, (double)covered / n);
    return sink == 42 ? 0 : 0;
}
