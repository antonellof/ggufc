/* The brain area (runtime/robot/brain_area.c) on the host, on a blackboard file, with
 * a generated chat model:
 *   cc -I<model dir> brain_host.c <model dir>/build/model.o <model dir>/build/weights.o -lm -lpthread
 *   brain_host FILE */
#define _DEFAULT_SOURCE
#define _DARWIN_C_SOURCE
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "model.h"
#include "../../runtime/platform/bb.h"

static long idle;
static uint64_t now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000u + (uint64_t)t.tv_nsec / 1000u;
}
#define BRAIN_PUTS(t) (fputs(t, stdout), fflush(stdout), idle = 0)
#define BRAIN_IDLE() (usleep(1000), ++idle > 600000) /* 10 minutes with nothing heard */
#define BRAIN_NOW_US() now_us()
#include "../../runtime/robot/brain_area.c"

static m_ctx ctx;

static void *worker(void *arg) {
    m_worker(&ctx, (int)(long)arg);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: brain_host FILE\n");
        return 2;
    }
    const int fd = open(argv[1], O_RDWR);
    const off_t n = fd < 0 ? 0 : lseek(fd, 0, SEEK_END);
    bb *b = n > 0 ? mmap(0, (size_t)n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
    if (b == MAP_FAILED || bb_check(b, (uint64_t)n) != 0) {
        fprintf(stderr, "brain_host: no blackboard in %s\n", argv[1]);
        return 1;
    }
    for (long i = 1; i < M_CORES; i++) {
        pthread_t t;
        pthread_create(&t, 0, worker, (void *)i);
    }
    brain_area(b, &ctx);
    return 0;
}
