/* The GGUFC freestanding set (see rt.h). Portable C99; results do not depend on
 * the platform: sqrtf, fabsf and nearbyintf are exact (correctly rounded, round to
 * nearest even), expf is within 2 ulp. Assumes IEEE binary32 floats in the
 * default rounding mode, which every supported target has. */
#include <stdint.h>

#include "rt.h"

/* gcc turns byte loops into calls to memcpy/memset, which here would recurse */
#if defined(__GNUC__) && !defined(__clang__)
#define M_NO_LOOP_CALLS __attribute__((optimize("no-tree-loop-distribute-patterns")))
#else
#define M_NO_LOOP_CALLS
#endif

M_NO_LOOP_CALLS void *memcpy(void *restrict dst, const void *restrict src, size_t n) {
    unsigned char *d = dst;
    const unsigned char *s = src;
    while (n--) *d++ = *s++;
    return dst;
}

M_NO_LOOP_CALLS void *memmove(void *dst, const void *src, size_t n) {
    unsigned char *d = dst;
    const unsigned char *s = src;
    if (d < s) {
        while (n--) *d++ = *s++;
    } else {
        while (n--) d[n] = s[n];
    }
    return dst;
}

M_NO_LOOP_CALLS void *memset(void *dst, int c, size_t n) {
    unsigned char *d = dst;
    while (n--) *d++ = (unsigned char)c;
    return dst;
}

M_NO_LOOP_CALLS size_t strlen(const char *s) {
    size_t n = 0;
    while (s[n]) n++;
    return n;
}

#if defined(__APPLE__)
/* Apple clang lowers zeroing loops to bzero when not building with -ffreestanding */
void bzero(void *dst, size_t n);
M_NO_LOOP_CALLS void bzero(void *dst, size_t n) { memset(dst, 0, n); }
#endif

static uint32_t bits(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    return v.u;
}

static float from_bits(uint32_t u) {
    union { float f; uint32_t u; } v;
    v.u = u;
    return v.f;
}

float fabsf(float x) { return from_bits(bits(x) & 0x7fffffffu); }

float nearbyintf(float x) {
    const uint32_t u = bits(x);
    if ((u & 0x7fffffffu) >= 0x4b000000u) return x; /* |x| >= 2^23: integral, inf or nan */
    const float c = 8388608.0f;                     /* 2^23: the add rounds to an integer */
    const float a = from_bits(u & 0x7fffffffu);
    const float r = (a + c) - c;
    return from_bits(bits(r) | (u & 0x80000000u)); /* keep the sign, also of zero */
}

/* Correctly rounded square root by integer arithmetic. */
float sqrtf(float x) {
    uint32_t u = bits(x);
    if (u == 0 || u == 0x80000000u) return x;               /* +-0 */
    if (u & 0x80000000u) return from_bits(0x7fc00000u);     /* negative: nan */
    if (u >= 0x7f800000u) return x;                         /* inf, nan */
    int e = (int)(u >> 23);
    uint32_t m = u & 0x7fffffu;
    if (e == 0) { /* subnormal: normalize */
        e = 1;
        while (!(m & 0x800000u)) {
            m <<= 1;
            e--;
        }
    } else {
        m |= 0x800000u;
    }
    e -= 127; /* x = m * 2^(e - 23), m in [2^23, 2^24) */
    /* r = m << s in [2^48, 2^50) with e - 23 - s even, so sqrt(x) = sqrt(r) * 2^((e - 23 - s) / 2)
     * and q = isqrt(r) has exactly 25 bits */
    const int odd = e & 1;
    const uint64_t r = (uint64_t)m << (odd ? 26 : 25);
    uint64_t q = 0, rem = 0;
    for (int i = 48; i >= 0; i -= 2) {
        rem = (rem << 2) | ((r >> i) & 3u);
        const uint64_t t = (q << 2) | 1u;
        q <<= 1;
        if (rem >= t) {
            rem -= t;
            q |= 1u;
        }
    }
    /* keep 24 bits; the dropped bit and the remainder round to nearest (an exact
     * tie needs a 25 bit odd square root of a 24 bit float, which cannot happen) */
    uint32_t mant = (uint32_t)(q >> 1) + (uint32_t)(q & 1u);
    int ex = (e - odd) / 2; /* floor(e / 2) */
    if (mant == 0x1000000u) {
        mant >>= 1;
        ex += 1;
    }
    return from_bits((uint32_t)(ex + 127) << 23 | (mant & 0x7fffffu));
}

/* expf: x = n ln2 + r, |r| <= ln2/2, exp(r) by a degree 7 Taylor polynomial,
 * times 2^n. */
float expf(float x) {
    if (x != x) return x;
    if (x > 88.72284f) return from_bits(0x7f800000u);
    if (x < -103.97208f) return 0.0f;
    const float shift = 12582912.0f; /* 1.5 * 2^23: rounds to the nearest integer */
    const float n = (x * 1.44269504088896341f + shift) - shift;
    float r = x - n * 0.693359375f; /* ln2 hi, exact product */
    r = r - n * -2.12194440e-4f;    /* ln2 lo */
    float p = 1.0f / 5040.0f;
    p = p * r + 1.0f / 720.0f;
    p = p * r + 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    int k = (int)n;
    if (k < -126) { /* subnormal result: scale in two steps */
        p *= from_bits((uint32_t)(k + 126 + 127) << 23);
        return p * from_bits(1u << 23); /* 2^-126 */
    }
    if (k > 127) return p * 2.0f * from_bits((uint32_t)(k - 1 + 127) << 23);
    return p * from_bits((uint32_t)(k + 127) << 23);
}
