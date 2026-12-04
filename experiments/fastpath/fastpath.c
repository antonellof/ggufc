/* Tier 0 fast path runtime. Mirrors common.py byte for byte:
 * words -> hashed word, bigram and char n-gram features -> int32 class scores ->
 * softmax in double -> confident or not.
 * No heap, no recursion, no function pointers, no I/O; every size is a constant. */
#include "fastpath.h"

#include <math.h>
#include <stdint.h>

#include "fastpath_model.h"

#define FP_MASK ((1u << FP_N_BUCKETS_LOG2) - 1u)

static uint32_t fnv_start(unsigned char kind) {
    return (0x811C9DC5u ^ kind) * 0x01000193u;
}

static uint32_t fnv_add(uint32_t h, const unsigned char *p, int n) {
    for (int i = 0; i < n; i++) h = (h ^ p[i]) * 0x01000193u;
    return h;
}

/* Add the weights of one bucket to the class scores (binary search over keys). */
static void add_bucket(int32_t *score, uint32_t bucket) {
    int lo = 0, hi = FP_N_KEYS - 1;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        const uint32_t k = fp_keys[mid];
        if (k == bucket) {
            for (uint32_t e = fp_off[mid]; e < fp_off[mid + 1]; e++) score[fp_cls[e]] += fp_w[e];
            return;
        }
        if (k < bucket) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
}

void m_fast_scores(const char *text, int *label, double *conf) {
    unsigned char w[FP_MAX_WORDS][FP_MAX_WORD];
    int wl[FP_MAX_WORDS];
    int nw = 0, cur = 0;
    int in_word = 0;
    for (const unsigned char *p = (const unsigned char *)text;; p++) {
        unsigned char c = *p;
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + 32);
        const int word_byte = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c >= 0x80;
        if (word_byte && nw < FP_MAX_WORDS) {
            if (cur < FP_MAX_WORD) w[nw][cur++] = c;
            in_word = 1;
        } else if (in_word) {
            wl[nw++] = cur;
            cur = 0;
            in_word = 0;
        }
        if (c == 0) break;
    }

    int32_t score[FP_N_CLASSES];
    for (int k = 0; k < FP_N_CLASSES; k++) score[k] = fp_bias[k];
    static const unsigned char space = ' ', lt = '<', gt = '>';
    for (int i = 0; i < nw; i++) {
        add_bucket(score, fnv_add(fnv_start('w'), w[i], wl[i]) & FP_MASK);
    }
    for (int i = 0; i + 1 < nw; i++) {
        uint32_t h = fnv_add(fnv_start('b'), w[i], wl[i]);
        h = fnv_add(h, &space, 1);
        add_bucket(score, fnv_add(h, w[i + 1], wl[i + 1]) & FP_MASK);
    }
    for (int i = 0; i < nw; i++) {
        unsigned char padded[FP_MAX_WORD + 2];
        const int n = wl[i] + 2;
        padded[0] = lt;
        for (int j = 0; j < wl[i]; j++) padded[j + 1] = w[i][j];
        padded[n - 1] = gt;
        for (int g = FP_CHAR_N_MIN; g <= FP_CHAR_N_MAX; g++) {
            for (int s = 0; s + g <= n; s++) add_bucket(score, fnv_add(fnv_start('c'), padded + s, g) & FP_MASK);
        }
    }

    int best = 0;
    for (int k = 1; k < FP_N_CLASSES; k++) best = score[k] > score[best] ? k : best;
    double sum = 0.0;
    for (int k = 0; k < FP_N_CLASSES; k++) sum += exp((double)(score[k] - score[best]) * FP_SCALE);
    *label = best;
    *conf = 1.0 / sum;
}

int m_fast(const char *text, int *label) {
    double conf;
    m_fast_scores(text, label, &conf);
    return conf >= FP_TAU;
}

const char *m_fast_label_name(int label) {
    return label >= 0 && label < FP_N_CLASSES ? fp_names[label] : 0;
}
