/* The GGUFC freestanding set (see rt.h). Portable C99; results do not depend on
 * the platform: sqrtf, fabsf and nearbyintf are exact (correctly rounded, round to
 * nearest even), expf is within 2 ulp, sinf, cosf and erff within 1 ulp (sinf and
 * cosf for |x| <= 2^16, beyond that their argument reduction loses accuracy; the
 * speech decoder's phases stay far below). Assumes IEEE binary32 floats in the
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

/* ---- sinf, cosf, erff: evaluated in double, then rounded once ---- */

/* x = k pi/2 + r, |r| <= pi/4 (for |x| <= 2^16: pi/2 in three parts, k below 2^17,
 * so k * part is exact for the first two). Returns k mod 4. */
static int m_pio2(float x, double *r) {
    const double k = (double)nearbyintf(x * 0.636619772f);
    const double p1 = 1.5707963267341256e+00, p2 = 6.0771005065061922e-11, p3 = 2.0222662487959506e-21;
    double t = (double)x - k * p1;
    t = t - k * p2;
    t = t - k * p3;
    /* the float estimate of k can be one off near the boundaries */
    if (t > 0.7853981633974483) {
        t = t - p1;
        t = t - p2;
        *r = t;
        return ((int)k + 1) & 3;
    }
    if (t < -0.7853981633974483) {
        t = t + p1;
        t = t + p2;
        *r = t;
        return ((int)k - 1) & 3;
    }
    *r = t;
    return (int)k & 3;
}

static double m_sin_d(double r) { /* |r| <= pi/4, Taylor to r^15 */
    const double z = r * r;
    double p = -7.6471637318198164e-13;
    p = p * z + 1.6059043836821613e-10;
    p = p * z + -2.5052108385441720e-08;
    p = p * z + 2.7557319223985888e-06;
    p = p * z + -1.9841269841269841e-04;
    p = p * z + 8.3333333333333332e-03;
    p = p * z + -1.6666666666666666e-01;
    const double q = p * z;
    const double u = r * q;
    return r + u;
}

static double m_cos_d(double r) { /* |r| <= pi/4, Taylor to r^16 */
    const double z = r * r;
    double p = 4.7794773323873853e-14;
    p = p * z + -1.1470745597729725e-11;
    p = p * z + 2.0876756987868100e-09;
    p = p * z + -2.7557319223985888e-07;
    p = p * z + 2.4801587301587302e-05;
    p = p * z + -1.3888888888888889e-03;
    p = p * z + 4.1666666666666664e-02;
    p = p * z + -0.5;
    const double q = p * z;
    return 1.0 + q;
}

float sinf(float x) {
    double r;
    if (x != x || x - x != 0.0f) return x - x; /* NaN for NaN and infinities */
    switch (m_pio2(x, &r)) {
    case 0: return (float)m_sin_d(r);
    case 1: return (float)m_cos_d(r);
    case 2: return (float)-m_sin_d(r);
    default: return (float)-m_cos_d(r);
    }
}

float cosf(float x) {
    double r;
    if (x != x || x - x != 0.0f) return x - x;
    switch (m_pio2(x, &r)) {
    case 0: return (float)m_cos_d(r);
    case 1: return (float)-m_sin_d(r);
    case 2: return (float)-m_cos_d(r);
    default: return (float)m_sin_d(r);
    }
}

/* i! as a double, exact for i <= 18. */
static double m_fact(int i) {
    double f = 1.0;
    for (int k = 2; k <= i; k++) f = f * k;
    return f;
}

/* exp in double for -40 < x <= 0: x = n ln2 + r, Taylor to r^13. */
static double m_exp_d(double x) {
    const double n = (double)(int)(x * 1.4426950408889634 - 0.5);
    double r = x - n * 6.9314718036912382e-01;
    r = r - n * 1.9082149292705877e-10;
    double p = 1.0 / 6227020800.0;
    for (int i = 12; i >= 1; i--) p = p * r + 1.0 / m_fact(i);
    p = p * r + 1.0;
    union {
        double d;
        uint64_t u;
    } s;
    s.u = (uint64_t)((int)n + 1023) << 52;
    return p * s.d;
}

/* log10: x = m 2^e with m in [sqrt(1/2), sqrt(2)), ln m = 2 atanh(t), t = (m - 1) / (m + 1),
 * by its series (|t| < 0.172: 30 terms reach double precision), then
 * (ln m + e ln 2) / ln 10 in double, rounded once. */
float log10f(float x) {
    if (x != x || x < 0.0f) return (x - x) / (x - x); /* NaN */
    if (x == 0.0f) return -1.0f / 0.0f;
    if (x > 3.4028234663852886e38f) return x;          /* +inf */
    union {
        float f;
        unsigned int u;
    } v = {x};
    int e = 0;
    if ((v.u >> 23) == 0) { /* subnormal: scale by 2^32 */
        v.f = x * 4294967296.0f;
        e = -32;
    }
    e += (int)(v.u >> 23) - 127;
    v.u = (v.u & 0x7fffffu) | 0x3f800000u; /* m in [1, 2) */
    double m = (double)v.f;
    if (m > 1.4142135623730951) {
        m *= 0.5;
        e++;
    }
    const double t = (m - 1.0) / (m + 1.0), t2 = t * t;
    double term = t, sum = 0.0;
    for (int k = 1; k < 60; k += 2) {
        sum += term / k;
        term *= t2;
    }
    return (float)((2.0 * sum + e * 0.6931471805599453) * 0.43429448190325176);
}

/* log1p: ln(1 + x) in double (1 + x is exact in double for a float x), then rounded
 * once: the atanh series of the mantissa as in log10f; for |x| < 2^-10 the Taylor
 * series of ln(1 + x), which avoids the cancellation of 1 + x - 1. */
float log1pf(float x) {
    if (x != x || x < -1.0f) return (x - x) / (x - x); /* NaN */
    if (x == -1.0f) return -1.0f / 0.0f;
    if (x > 3.4028234663852886e38f) return x;           /* +inf */
    const double d = (double)x;
    if (d > -0.0009765625 && d < 0.0009765625) {
        double term = d, sum = 0.0;
        for (int k = 1; k < 12; k++) {
            sum += (k & 1 ? term : -term) / k;
            term *= d;
        }
        return (float)sum;
    }
    union {
        double f;
        uint64_t u;
    } v = {1.0 + d};
    int e = (int)(v.u >> 52) - 1023;
    v.u = (v.u & 0xfffffffffffffull) | 0x3ff0000000000000ull; /* m in [1, 2) */
    double m = v.f;
    if (m > 1.4142135623730951) {
        m *= 0.5;
        e++;
    }
    const double t = (m - 1.0) / (m + 1.0), t2 = t * t;
    double term = t, sum = 0.0;
    for (int k = 1; k < 60; k += 2) {
        sum += term / k;
        term *= t2;
    }
    return (float)(2.0 * sum + e * 0.6931471805599453);
}

/* erf: Taylor series for |x| < 2; for 2 <= |x| < 4, 1 - erfc with erfc's continued
 * fraction exp(-x^2) / sqrt(pi) / (x + (1/2) / (x + 1 / (x + (3/2) / (x + ...))))
 * evaluated from the bottom; 1 beyond (erfc(4) is below half an ulp of 1). */
float erff(float x) {
    if (x != x) return x;
    const double a = (double)fabsf(x);
    double e;
    if (a < 2.0) {
        const double z = a * a;
        double term = a, sum = a;
        for (int n = 1; n < 40; n++) {
            term = term * -z / n;
            sum = sum + term / (2 * n + 1);
        }
        e = sum * 1.1283791670955126;
    } else if (a < 4.0) {
        double f = a;
        for (int k = 60; k >= 1; k--) f = a + (k * 0.5) / f;
        e = 1.0 - m_exp_d(-a * a) * 0.5641895835477563 / f;
    } else {
        e = 1.0;
    }
    return (float)(x < 0.0f ? -e : e);
}

/* atan in double for |t| <= tan(pi/12) = 0.2679: odd series to t^25, error below 1e-16. */
static double m_atan_small(double t) {
    const double z = t * t;
    double p = 0.0;
    for (int i = 25; i >= 3; i -= 2) p = (p + ((i & 2) ? -1.0 : 1.0) / i) * z;
    return t + t * p;
}

/* atan in double: 1/t for |t| > 1, then the pi/6 rotation for t > tan(pi/12). */
static double m_atan_d(double t) {
    const int neg = t < 0.0;
    double r = 0.0;
    if (neg) t = -t;
    int inv = t > 1.0;
    if (inv) t = 1.0 / t;
    if (t > 0.2679491924311227) {
        const double s3 = 1.7320508075688772;
        r = 0.5235987755982988 + m_atan_small((t * s3 - 1.0) / (t + s3));
    } else {
        r = m_atan_small(t);
    }
    if (inv) r = 1.5707963267948966 - r;
    return neg ? -r : r;
}

float atan2f(float y, float x) {
    const double pi = 3.141592653589793;
    if (x != x || y != y) return x + y;
    if (x == 0.0f && y == 0.0f) return 0.0f;
    if (x - x != 0.0f || y - y != 0.0f) { /* infinities: by angle of the signs */
        const double ax = x - x != 0.0f ? (x > 0 ? 1.0 : -1.0) : 0.0, ay = y - y != 0.0f ? (y > 0 ? 1.0 : -1.0) : 0.0;
        if (ax != 0.0 && ay != 0.0) return (float)(ay * (ax > 0 ? pi / 4 : 3 * pi / 4));
        if (ay != 0.0) return (float)(ay * pi / 2);
        return x > 0 ? (y < 0 ? -0.0f : 0.0f) : (float)(y < 0 ? -pi : pi);
    }
    if (x == 0.0f) return (float)(y > 0 ? pi / 2 : -pi / 2);
    const double a = m_atan_d((double)y / (double)x);
    if (x > 0.0f) return (float)a;
    return (float)(y < 0.0f ? a - pi : a + pi);
}

float acosf(float x) {
    if (x != x || x > 1.0f || x < -1.0f) return (x - x) / (x - x); /* NaN */
    double s = 1.0 - (double)x * (double)x;                       /* sqrt in double: */
    double r = s > 0.0 ? (double)sqrtf((float)s) : 0.0;           /* float start, */
    if (r > 0.0) r = 0.5 * (r + s / r);                           /* one Newton step */
    if (x == 0.0f) return 1.5707963f;
    const double a = m_atan_d(r / (double)x);
    return (float)(x > 0.0f ? a : a + 3.141592653589793);
}
