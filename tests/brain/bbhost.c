/* The host side of the blackboard (runtime/platform/bb.h): a file that QEMU maps into
 * each VM as a memory node of its own (memory-backend-file, share=on) and that host
 * programs map too.
 *   bbhost init FILE BYTES       create FILE, zeroed, with a blackboard in it
 *   bbhost ping FILE AREA [N]    post N events as AREA (0 speech .. 4 body), 10 a
 *                                second, print the other areas' events and the counts,
 *                                as an image's bbping=AREA,N does
 * Exit status 0 when every area that posted was read in order with nothing lost. */
#define _DEFAULT_SOURCE
#define _DARWIN_C_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "../../runtime/platform/bb.h"

static const char *const name[BB_AREAS] = {"speech", "cortex", "vision", "motor", "body"};

static uint64_t now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u;
}

static bb *map(const char *path, size_t *bytes, int create) {
    const int fd = open(path, create ? O_RDWR | O_CREAT | O_TRUNC : O_RDWR, 0644);
    if (fd < 0 || (create && ftruncate(fd, (off_t)*bytes) != 0)) return 0;
    if (!create) *bytes = (size_t)lseek(fd, 0, SEEK_END);
    void *p = mmap(0, *bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    return p == MAP_FAILED ? 0 : (bb *)p;
}

int main(int argc, char **argv) {
    size_t bytes = 0;
    bb *b;
    if (argc >= 4 && !strcmp(argv[1], "init")) {
        bytes = (size_t)strtoull(argv[3], 0, 0);
        if (bytes < sizeof(bb) || !(b = map(argv[2], &bytes, 1))) {
            fprintf(stderr, "bbhost: cannot create %s (%zu bytes needed)\n", argv[2], sizeof(bb));
            return 1;
        }
        bb_init(b);
        printf("bb: %s, %zu bytes, blackboard %zu bytes\n", argv[2], bytes, sizeof(bb));
        return 0;
    }
    if (argc < 4 || strcmp(argv[1], "ping")) {
        fprintf(stderr, "usage: bbhost init FILE BYTES | bbhost ping FILE AREA [N]\n");
        return 2;
    }
    const int me = atoi(argv[3]), n = argc > 4 ? atoi(argv[4]) : 50;
    if (me < 0 || me >= BB_AREAS || !(b = map(argv[2], &bytes, 0)) || bb_check(b, bytes) != 0) {
        fprintf(stderr, "bbhost: no blackboard of this layout in %s\n", argv[2]);
        return 1;
    }
    uint64_t cur[BB_AREAS] = {0}, lost[BB_AREAS] = {0}, got[BB_AREAS] = {0}, bad = 0;
    const uint64_t t0 = now_us();
    uint64_t next = t0, end = 0;
    int k = 0;
    bb_event e;
    char t[64];
    printf("bb: ping as %s\n", name[me]);
    for (;;) {
        const uint64_t now = now_us();
        if (k < n && now >= next) {
            const int len = snprintf(t, sizeof t, "ping %d", k + 1);
            bb_emit(b, me, BB_EV_NOTE, t, (uint32_t)len, now - t0);
            k++;
            next += 100000;
            if (k == n) end = now + 5000000;
        }
        int done = k == n;
        for (int a = 0; a < BB_AREAS; a++) {
            if (a == me) continue;
            while (bb_next(b, a, &cur[a], &e, &lost[a])) {
                got[a]++;
                bad += e.id != cur[a];
                if (e.id == 1 || e.id % 10 == 0) printf("bb: %s #%llu: %.*s\n", name[a], (unsigned long long)e.id, (int)e.len, e.text);
            }
            done &= cur[a] >= (uint64_t)n || __atomic_load_n(&b->ring[a].head, __ATOMIC_ACQUIRE) == 0;
        }
        if (k == n && (done || now >= end)) break;
        usleep(1000);
    }
    int ok = !bad;
    printf("bb: done");
    for (int a = 0; a < BB_AREAS; a++) {
        if (a == me || (!got[a] && !lost[a])) continue;
        printf(", %s read %llu lost %llu", name[a], (unsigned long long)got[a], (unsigned long long)lost[a]);
        ok &= got[a] == (uint64_t)n && !lost[a];
    }
    printf("%s\n", bad ? ", OUT OF ORDER" : "");
    return ok ? 0 : 1;
}
