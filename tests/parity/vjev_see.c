/*
 * Vision tower of a generated project on one frame: raw RGB8 (M_SEE_W x M_SEE_H x 3)
 * in, the image embeddings (M_SEE_TOKENS x M_DIM f32) and the preprocessed patches out.
 *
 * build: cc -std=c99 -O2 -DM_SEE_PIX_HOOK -I<project> vjev_see.c <project>/model.c
 *        <project>/weights.S -DWEIGHTS_BIN='"<project>/weights.bin"' -lm
 * usage: vjev_see <frame.rgb> <out.embd> <out.pix>
 */
#include "model.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static m_see see;
static uint8_t rgb[M_SEE_W * M_SEE_H * 3];
static float embd[M_SEE_TOKENS * (long)M_DIM];
static FILE *pix_out;

void m_see_pix_hook(const float *pix) {
    if (fwrite(pix, sizeof(float) * S_PL, S_NP, pix_out) != S_NP) exit(1);
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: vjev_see <frame.rgb> <out.embd> <out.pix>\n");
        return 1;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f || fread(rgb, sizeof rgb, 1, f) != 1) return fprintf(stderr, "vjev_see: cannot read frame\n"), 1;
    fclose(f);
    pix_out = fopen(argv[3], "wb");
    if (!pix_out) return 1;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    const int n = m_see_encode(&see, rgb, embd);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    fclose(pix_out);
    if (n != M_SEE_TOKENS) return fprintf(stderr, "vjev_see: m_see_encode returned %d\n", n), 1;
    f = fopen(argv[2], "wb");
    if (!f || fwrite(embd, sizeof embd, 1, f) != 1) return 1;
    fclose(f);
    fprintf(stderr, "vjev_see: %d tokens in %.1f ms\n", n, (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6);
    return 0;
}
