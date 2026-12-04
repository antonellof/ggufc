/* rt.c against the host libm. sqrtf and nearbyintf must be bit exact: sqrtf on
 * every float in [1, 4) (all mantissas, both exponent parities) plus a sweep over
 * all exponents and subnormals; expf within 2 ulp over [-103, 88]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

float m_rt_sqrtf(float);
float m_rt_expf(float);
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
    const int sl = m_rt_strlen("") == 0 && m_rt_strlen("abc") == 3 && m_rt_strlen("\xc3\xa9\n") == 3;
    printf("strlen: %s\n", sl ? "ok" : "wrong");
    const int ok = sl && fails == 0 && nf == 0 && worst <= 2 && m_rt_expf(-200.0f) == 0.0f && isinf(m_rt_expf(100.0f));
    printf(ok ? "PASS\n" : "FAIL\n");
    return !ok;
}
