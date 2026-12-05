/*
 * Decoder half of the image path against llama.cpp: replays a prompt that llama_vjev
 * tokenized (text ids, -1 for each image embedding) through a generated project, with
 * llama.cpp's own image embeddings for the image rows (m_eval_image), and writes the
 * final normalized hidden state of the last token (m_hidden). With a frame (a path
 * ending in .rgb: raw RGB8 of M_SEE_W x M_SEE_H) instead of an .embd file, the project's
 * own vision tower (m_see_encode) makes the image rows: the whole generated pipeline.
 *
 * build: cc -std=c99 -O2 -I<project> vjev_dec.c <project>/model.c <project>/weights.S
 *        -DWEIGHTS_BIN='"<project>/weights.bin"' -lm
 * usage: vjev_dec <prefix.ids> <prefix.embd | frame.rgb> <nx> <ny> <out.q>
 */
#include "model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static m_ctx ctx;
static int32_t ids[M_CTX];
static float embd[M_CTX * (long)M_DIM];
static float q[M_DIM];
#ifdef M_SEE
static m_see see;
static uint8_t rgb[M_SEE_W * M_SEE_H * 3];
#endif

static void die(const char *m) {
    fprintf(stderr, "vjev_dec: %s\n", m);
    exit(1);
}

int main(int argc, char **argv) {
    if (argc != 6) die("usage: vjev_dec <prefix.ids> <prefix.embd> <nx> <ny> <out.q>");
    const int nx = atoi(argv[3]), ny = atoi(argv[4]);
    FILE *f = fopen(argv[1], "r");
    if (!f) die("cannot open ids");
    int n = 0, n_img = 0;
    while (n < M_CTX && fscanf(f, "%d", &ids[n]) == 1) n_img += ids[n++] < 0;
    fclose(f);
    if (n_img != 0 && n_img != nx * ny) die("image rows do not match nx * ny");
    const size_t len = strlen(argv[2]);
    if (n_img && len > 4 && strcmp(argv[2] + len - 4, ".rgb") == 0) {
#ifdef M_SEE
        if (nx != M_SEE_NX || ny != M_SEE_NY) die("the grid is not the vision tower's");
        f = fopen(argv[2], "rb");
        if (!f || fread(rgb, sizeof rgb, 1, f) != 1) die("cannot read frame");
        fclose(f);
        if (m_see_encode(&see, rgb, embd) != M_SEE_TOKENS) die("m_see_encode failed");
#else
        die("the project has no vision tower");
#endif
    } else if (n_img) {
        f = fopen(argv[2], "rb");
        if (!f || fread(embd, sizeof(float) * M_DIM, (size_t)n_img, f) != (size_t)n_img) die("cannot read embd");
        fclose(f);
    }
    m_init(&ctx);
    for (int i = 0; i < n;) {
        int j = i;
        if (ids[i] < 0) {
            while (j < n && ids[j] < 0) j++;
            if (j - i != nx * ny) die("image run is not one whole grid");
            if (m_eval_image(&ctx, embd, nx, ny, 0) != 0) die("m_eval_image failed");
        } else {
            while (j < n && ids[j] >= 0) j++;
            if (m_eval(&ctx, ids + i, j - i, 0) != 0) die("m_eval failed");
        }
        i = j;
    }
    if (m_hidden(&ctx, q) != M_DIM) die("m_hidden failed");
    f = fopen(argv[5], "wb");
    if (!f || fwrite(q, sizeof q, 1, f) != 1) die("cannot write q");
    fclose(f);
    return 0;
}
