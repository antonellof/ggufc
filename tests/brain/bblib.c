/* bb.h as a shared library, for host programs in other languages (the MuJoCo body,
 * tests/brain/dog.py, through ctypes): the same code as the images and C programs.
 *   cc -O2 -shared -fPIC tests/brain/bblib.c -o libbb.so */
#define _DEFAULT_SOURCE
#define _DARWIN_C_SOURCE
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "../../runtime/platform/bb.h"

/* map FILE (a blackboard initialized by bbhost init); NULL if it is not one */
void *bbl_open(const char *path) {
    const int fd = open(path, O_RDWR);
    if (fd < 0) return 0;
    const off_t n = lseek(fd, 0, SEEK_END);
    void *p = mmap(0, (size_t)n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return 0;
    if (bb_check((bb *)p, (uint64_t)n) != 0) {
        munmap(p, (size_t)n);
        return 0;
    }
    return p;
}

unsigned long bbl_size(void) { return sizeof(bb); }
void bbl_put(void *b, int slot, const void *data, unsigned n, unsigned long long t_us) { bb_put((bb *)b, slot, data, n, t_us); }
int bbl_get(void *b, int slot, void *out, unsigned cap, unsigned long long *n) { return bb_get((bb *)b, slot, out, cap, n, 0, 0); }
unsigned long long bbl_count(void *b, int slot) { return __atomic_load_n(&((bb *)b)->hdr[slot].n, __ATOMIC_ACQUIRE); }
void bbl_emit(void *b, int area, unsigned kind, const char *text, unsigned n, unsigned long long t_us) { bb_emit((bb *)b, area, kind, text, n, t_us); }
int bbl_next(void *b, int area, unsigned long long *cursor, bb_event *out, unsigned long long *lost) {
    uint64_t c = *cursor, l = *lost;
    const int r = bb_next((bb *)b, area, &c, out, &l);
    *cursor = c;
    *lost = l;
    return r;
}
