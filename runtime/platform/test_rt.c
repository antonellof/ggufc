/* rt.c against the host libm. sqrtf and nearbyintf must be bit exact: sqrtf on
 * every float in [1, 4) (all mantissas, both exponent parities) plus a sweep over
 * all exponents and subnormals; expf within 2 ulp over [-103, 88]; sinf and cosf
 * within 1 ulp over [-2^16, 2^16] (absolute 2^-24 near their zeros); erff within
 * 1 ulp (absolute 2^-24 near 0) over [-6, 6]; log10f within 1 ulp (absolute 2^-24
 * near 1) on a sweep over every exponent, subnormals included. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* M_PI is POSIX, not C99: strict -std=c99 on glibc does not define it */
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

float m_rt_sqrtf(float);
float m_rt_expf(float);
float m_rt_sinf(float);
float m_rt_atan2f(float, float);
float m_rt_acosf(float);
float m_rt_cosf(float);
float m_rt_erff(float);
float m_rt_log10f(float);
float m_rt_nearbyintf(float);
float m_rt_fabsf(float);
size_t m_rt_strlen(const char *);

static uint32_t b(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    long fails = 0, n = 0;
    for (uint32_t u = b(1.0f); u < b(4.0f); u++, n++) fails += b(m_rt_sqrtf(f(u))) != b(sqrtf(f(u)));
    for (uint32_t u = 0; u < 0x7f800000u; u += 4099, n++) fails += b(m_rt_sqrtf(f(u))) != b(sqrtf(f(u)));
    for (uint32_t u = 1; u < 0x800000u; u += 7, n++) fails += b(m_rt_sqrtf(f(u))) != b(sqrtf(f(u)));
    fails += !isnan(m_rt_sqrtf(-1.0f)) + (b(m_rt_sqrtf(-0.0f)) != b(-0.0f)) + !isinf(m_rt_sqrtf(INFINITY));
    printf("sqrtf: %ld values, %ld differ\n", n, fails);
    long nf = 0, nn = 0;
    for (uint32_t u = 0; u < 0x4c000000u; u += 97, nn++) {
        const float x = f(u);
        nf += b(m_rt_nearbyintf(x)) != b(nearbyintf(x)) || b(m_rt_nearbyintf(-x)) != b(nearbyintf(-x));
        nf += b(m_rt_fabsf(-x)) != b(fabsf(-x));
    }
    printf("nearbyintf, fabsf: %ld values, %ld differ\n", nn, nf);
    uint32_t worst = 0;
    for (float x = -103.0f; x < 88.7f; x += 0.000377f) {
        const float r = (float)exp((double)x), g = m_rt_expf(x);
        const uint32_t d = b(r) > b(g) ? b(r) - b(g) : b(g) - b(r);
        if (r > 1.2e-38f && d > worst) worst = d;
    }
    printf("expf: max %u ulp on normal results\n", worst);
    /* error in ulp of the result, or in units of 2^-24 when the result is below 1
     * in magnitude and the ulp would be tiny (zeros of sin, cos, erf) */
    double tw = 0, ew = 0;
    long nt = 0;
    for (float x = -65536.0f; x <= 65536.0f; x += 0.0137f + (fabsf(x) > 64.0f ? 3.7f : 0.0f), nt++) {
        const double fns[2][2] = {{sin((double)x), (double)m_rt_sinf(x)}, {cos((double)x), (double)m_rt_cosf(x)}};
        for (int k = 0; k < 2; k++) {
            const double r = fns[k][0], ulp = fabs(r) < 0.5 ? 5.9604644775390625e-8 : ldexp(1.0, ilogb((float)r) - 23);
            const double e = fabs(r - fns[k][1]) / ulp - 0.5; /* minus the rounding of the reference */
            if (e > tw) tw = e;
        }
    }
    for (float x = -6.0f; x <= 6.0f; x += 0.000173f) {
        const double r = erf((double)x), ulp = fabs(r) < 0.5 ? 5.9604644775390625e-8 : ldexp(1.0, ilogb((float)r) - 23);
        const double e = fabs(r - (double)m_rt_erff(x)) / ulp - 0.5;
        if (e > ew) ew = e;
    }
    double lw = 0;
    for (uint32_t u = 1; u < 0x7f800000u; u += 997) {
        const double r = log10((double)f(u)), ulp = fabs(r) < 0.5 ? 5.9604644775390625e-8 : ldexp(1.0, ilogb((float)r) - 23);
        const double e = fabs(r - (double)m_rt_log10f(f(u))) / ulp - 0.5;
        if (e > lw) lw = e;
    }
    printf("sinf, cosf: %ld values, max error %.2f ulp beyond rounding; erff: %.2f; log10f: %.2f\n", nt, tw, ew, lw);
    const int trig = tw <= 1.0 && ew <= 1.0 && lw <= 1.0 && m_rt_log10f(1.0f) == 0.0f && m_rt_log10f(1000.0f) == 3.0f &&
                     isinf(m_rt_log10f(0.0f)) && isnan(m_rt_log10f(-1.0f)) && m_rt_sinf(0.0f) == 0.0f && m_rt_cosf(0.0f) == 1.0f && m_rt_erff(0.0f) == 0.0f &&
                     m_rt_erff(10.0f) == 1.0f && m_rt_erff(-10.0f) == -1.0f && isnan(m_rt_sinf(NAN)) && isnan(m_rt_erff(NAN));
    const int sl = m_rt_strlen("") == 0 && m_rt_strlen("abc") == 3 && m_rt_strlen("\xc3\xa9\n") == 3;
    printf("strlen: %s\n", sl ? "ok" : "wrong");
    /* atan2f over angles and radii, acosf over [-1, 1]: within 1 ulp of the double result */
    double aw = 0.0;
    long na = 0;
    for (long i = 0; i <= 200000; i++) {
        const double ang = -3.14159 + 6.28318 * (double)i / 200000.0, rad = exp(-20.0 + 40.0 * (double)((i * 7919) % 200000) / 200000.0);
        const float y = (float)(rad * sin(ang)), x = (float)(rad * cos(ang));
        const double ref = atan2((double)y, (double)x), got = (double)m_rt_atan2f(y, x);
        const double u = fabs(ref - got) / (nextafterf(fabsf((float)ref), INFINITY) - fabsf((float)ref) + 1e-45);
        if (u > aw) aw = u;
        const float c = -1.0f + 2.0f * (float)i / 200000.0f;
        const double rc = acos((double)c), gc = (double)m_rt_acosf(c);
        const double uc = fabs(rc - gc) / (nextafterf((float)rc, INFINITY) - (float)rc);
        if (uc > aw) aw = uc;
        na += 2;
    }
    const int inv = aw <= 1.0 && m_rt_atan2f(0.0f, -1.0f) == (float)M_PI && m_rt_atan2f(1.0f, 0.0f) == (float)(M_PI / 2) &&
                    m_rt_acosf(1.0f) == 0.0f && isnan(m_rt_acosf(2.0f)) && isnan(m_rt_atan2f(NAN, 1.0f));
    printf("atan2f, acosf: %ld values, max error %.2f ulp\n", na, aw);
    fails += !inv;
    const int ok = trig && sl && fails == 0 && nf == 0 && worst <= 2 && m_rt_expf(-200.0f) == 0.0f && isinf(m_rt_expf(100.0f));
    printf(ok ? "PASS\n" : "FAIL\n");
    return !ok;
}
