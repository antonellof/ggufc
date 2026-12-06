/* The blackboard under load: writer processes (one per area, as in a robot) and reader
 * processes share one mapping. Readers check that no slot value and no event is ever
 * seen half written, that events come in order, and that read + lost = written. One
 * reader is slow on purpose, so the lost count is exercised too. */
#define _DEFAULT_SOURCE
#define _DARWIN_C_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include "bb.h"

#define EVENTS 100000L
#define FRAMES 400L
#define TEXTS 50000L

static void fill_text(char *t, uint64_t k, uint32_t *n) {
    /* "k:" then a letter repeated, length depending on k */
    int m = snprintf(t, 32, "%llu:", (unsigned long long)k);
    const int len = 16 + (int)(k * 7919 % 900);
    for (int i = m; i < len; i++) t[i] = (char)('a' + k % 26);
    *n = (uint32_t)len;
}

static int text_ok(const char *t, int len) {
    unsigned long long k;
    int m;
    if (len < 16 || sscanf(t, "%llu:%n", &k, &m) != 1) return 0;
    if (len != 16 + (int)(k * 7919 % 900)) return 0;
    for (int i = m; i < len; i++)
        if (t[i] != (char)('a' + k % 26)) return 0;
    return 1;
}

static void writer(bb *b, int area) {
    static char t[BB_TEXT];
    static unsigned char f[BB_FRAME_BYTES];
    uint32_t n;
    for (long i = 1; i <= EVENTS; i++) {
        fill_text(t, (uint64_t)i, &n);
        if (n > BB_EVENT_TEXT) n = BB_EVENT_TEXT - (uint32_t)(i % 7); /* cut: fixed by the reader's check below */
        bb_emit(b, area, (uint32_t)(i % BB_EV_KINDS), t, n, (uint64_t)i);
        if (area == BB_BODY && i % (EVENTS / FRAMES) == 0) {
            const uint64_t k = (uint64_t)i;
            memset(f, (int)(k % 251), sizeof f);
            memcpy(f, &k, sizeof k);
            bb_put(b, BB_FRAME, f, sizeof f, k);
        }
        if (i % (EVENTS / TEXTS) == 0) {
            fill_text(t, (uint64_t)i, &n);
            bb_put(b, area == BB_BODY ? BB_POSE : BB_HEARD + area, t, n, (uint64_t)i); /* each area owns one text slot */
        }
    }
    exit(0);
}

/* event payload: the text of fill_text(id), possibly cut */
static int event_ok(const bb_event *e) {
    static char t[BB_TEXT];
    uint32_t n;
    fill_text(t, e->id, &n);
    if (e->len > n || e->len < 8 || e->kind != e->id % BB_EV_KINDS || e->t_us != e->id) return 0;
    return memcmp(t, e->text, e->len) == 0;
}

static void reader(bb *b, int slow) {
    static char t[BB_TEXT];
    static unsigned char f[BB_FRAME_BYTES];
    uint64_t cur[BB_AREAS] = {0}, lost[BB_AREAS] = {0}, got[BB_AREAS] = {0};
    long bad = 0, frames = 0, texts = 0;
    int done = 0;
    bb_event e;
    while (!done) {
        done = 1;
        for (int a = 0; a < BB_AREAS; a++) {
            uint64_t before = cur[a];
            int k = 0;
            while (k < 64 && bb_next(b, a, &cur[a], &e, &lost[a])) {
                if (!event_ok(&e)) bad++;
                if (e.id <= before) bad++; /* in order */
                before = e.id;
                got[a]++;
                k++;
            }
            if (cur[a] < (uint64_t)EVENTS) done = 0;
        }
        uint64_t nw;
        static long loop;
        const int len = loop++ % 32 ? 0 : bb_get(b, BB_FRAME, f, sizeof f, &nw, 0, 0);
        if (len > 0) {
            uint64_t k;
            memcpy(&k, f, sizeof k);
            for (int i = 8; i < len; i += 4099)
                if (f[i] != (unsigned char)(k % 251)) {
                    bad++;
                    break;
                }
            if (len != BB_FRAME_BYTES || f[len - 1] != (unsigned char)(k % 251)) bad++;
            frames++;
        }
        for (int s = BB_HEARD; s < BB_HEARD + BB_AREAS && s < BB_TEXT_SLOTS; s++) {
            const int l2 = bb_get(b, s == BB_HEARD + BB_BODY ? BB_POSE : s, t, sizeof t, 0, 0, 0);
            if (l2 > 0) {
                if (!text_ok(t, l2)) bad++;
                texts++;
            }
        }
        if (slow) usleep(2000);
    }
    long lost_all = 0;
    for (int a = 0; a < BB_AREAS; a++) {
        if (got[a] + lost[a] != (uint64_t)EVENTS) bad++;
        lost_all += (long)lost[a];
    }
    printf("reader%s: %ld frames, %ld texts read, %ld events lost, %ld bad\n", slow ? " (slow)" : "", frames, texts, lost_all, bad);
    if (slow && lost_all == 0) bad++; /* the slow reader must have fallen behind */
    exit(bad ? 1 : 0);
}

int main(void) {
    bb *b = mmap(0, sizeof(bb), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0);
    int fails = 0, st;
    if (b == MAP_FAILED) return 1;
    if (bb_check(b, sizeof(bb)) == 0) return 1; /* zeroed: not a blackboard yet */
    bb_init(b);
    if (bb_check(b, sizeof(bb)) != 0 || bb_check(b, sizeof(bb) - 1) == 0) return 1;
    printf("blackboard: %zu bytes\n", sizeof(bb));
    fflush(stdout);
    for (int r = 0; r < 3; r++)
        if (fork() == 0) reader(b, r == 2);
    for (int a = 0; a < BB_AREAS; a++)
        if (fork() == 0) writer(b, a);
    while (wait(&st) > 0) fails += !WIFEXITED(st) || WEXITSTATUS(st) != 0;
    printf(fails ? "FAIL\n" : "PASS: no torn values, events in order, read + lost = written\n");
    return fails != 0;
}
