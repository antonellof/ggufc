/* The legs area on the host (runtime/robot/legs_area.c), on a blackboard file:
 *   legs_host FILE
 * Built with rt.c's math (-DLEGS_RT) it computes exactly what the image does. */
#define _DEFAULT_SOURCE
#define _DARWIN_C_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#ifdef LEGS_RT /* rt.c's math, linked in place of libm's */
float sinf(float x);
float sqrtf(float x);
float acosf(float x);
float atan2f(float y, float x);
#else
#include <math.h>
#endif

#include "../../runtime/platform/bb.h"

static long idle;
#define LEGS_SAY(t) (printf("%s\n", t), fflush(stdout), idle = 0)
#define LEGS_IDLE() (usleep(50), ++idle > 200000) /* 10 s without a pose */
#include "../../runtime/robot/legs_area.c"

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: legs_host FILE\n");
        return 2;
    }
    const int fd = open(argv[1], O_RDWR);
    const off_t n = fd < 0 ? 0 : lseek(fd, 0, SEEK_END);
    bb *b = n > 0 ? mmap(0, (size_t)n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
    if (b == MAP_FAILED || bb_check(b, (uint64_t)n) != 0) {
        fprintf(stderr, "legs_host: no blackboard in %s\n", argv[1]);
        return 1;
    }
    legs_area(b);
    return 0;
}
