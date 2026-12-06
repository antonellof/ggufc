/* The GGUFC freestanding set: the only C library functions a generated model
 * uses, implemented in rt.c. Used instead of <math.h> and <string.h> when
 * M_FREESTANDING is defined (no libc, no libm). */
#ifndef M_RT_H
#define M_RT_H

#include <stddef.h>

void *memcpy(void *restrict dst, const void *restrict src, size_t n);
void *memmove(void *dst, const void *src, size_t n);
void *memset(void *dst, int c, size_t n);
size_t strlen(const char *s);
float expf(float x);
float sqrtf(float x);
float fabsf(float x);
float nearbyintf(float x);
float sinf(float x);
float cosf(float x);
float erff(float x);
float log10f(float x);
float log1pf(float x);
float atan2f(float y, float x);
float acosf(float x);

#endif
