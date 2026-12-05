/*
 * Reference decision backbone pass from llama.cpp's libmtmd (pinned build): one image +
 * a rendered prompt -> the final normalized hidden state of the last token (Vision-Jev's
 * question vector).
 *
 * usage: llama_vjev <model.gguf> <mmproj.gguf> <prompt.txt> <image|-> <out-prefix> [threads]
 *
 * prompt.txt is the whole rendered prompt with the media marker (mtmd_default_marker())
 * where the image goes (mtmd adds <|vision_start|> / <|vision_end|> itself). Image "-":
 * text only. Writes
 *   <prefix>.embd  float32 [n][n_embd]  the image embeddings (projector output)
 *   <prefix>.ids   the prompt token ids, -1 for each image embedding, one per line
 *   <prefix>.q     float32 [n_embd]     hidden state of the last prompt token
 *   <prefix>.ms    encode and eval times in ms
 */
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void die(const char *msg) {
    fprintf(stderr, "llama_vjev: %s\n", msg);
    exit(1);
}

static FILE *open_out(const char *prefix, const char *ext) {
    char path[4096];
    snprintf(path, sizeof path, "%s%s", prefix, ext);
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write output");
    return f;
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    if (argc < 6) die("usage: llama_vjev <model> <mmproj> <prompt.txt> <image|-> <out-prefix> [threads]");
    const int threads = argc > 6 ? atoi(argv[6]) : 1;
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) die("model load failed");
    struct llama_context_params lp = llama_context_default_params();
    lp.n_ctx = 4096;
    lp.n_batch = 4096;
    lp.n_ubatch = 512;
    lp.n_threads = lp.n_threads_batch = threads;
    lp.embeddings = true;
    lp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    lp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    lp.type_k = lp.type_v = GGML_TYPE_F32; /* as llama_logits: no f16 rounding in the KV cache */
    struct llama_context *lctx = llama_init_from_model(model, lp);
    if (!lctx) die("context failed");

    struct mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = 0;
    cp.print_timings = 0;
    cp.n_threads = threads;
    cp.warmup = 0;
    cp.image_min_tokens = 64;   /* Vision-Jev: shortest_edge 65536 px */
    cp.image_max_tokens = 256;  /* Vision-Jev: visual budget 256 */
    mtmd_context *ctx = mtmd_init_from_file(argv[2], model, cp);
    if (!ctx) die("mmproj load failed");

    FILE *f = fopen(argv[3], "rb");
    if (!f) die("cannot open prompt");
    static char prompt[1 << 16];
    const size_t np = fread(prompt, 1, sizeof prompt - 1, f);
    prompt[np] = 0;
    fclose(f);

    const int has_img = strcmp(argv[4], "-") != 0;
    mtmd_bitmap *bmp = NULL;
    if (has_img) {
        bmp = mtmd_helper_bitmap_init_from_file(ctx, argv[4], false, mtmd_helper_init_opt_default()).bitmap;
        if (!bmp) die("cannot read image");
    }
    mtmd_input_text txt = {prompt, strlen(prompt), false, true};
    mtmd_input_chunks *chunks = mtmd_input_chunks_init();
    const mtmd_bitmap *bmps[1] = {bmp};
    if (mtmd_tokenize(ctx, chunks, &txt, bmps, has_img ? 1 : 0) != 0) die("mtmd_tokenize failed");

    const int n_embd = llama_model_n_embd_inp(model);
    FILE *fe = open_out(argv[5], ".embd"), *fi = open_out(argv[5], ".ids");
    double t0 = now_ms();
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk *c = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t nt = 0;
            const llama_token *t = mtmd_input_chunk_get_tokens_text(c, &nt);
            for (size_t j = 0; j < nt; j++) fprintf(fi, "%d\n", t[j]);
        } else {
            if (mtmd_encode_chunk(ctx, c) != 0) die("mtmd_encode_chunk failed");
            const size_t nt = mtmd_input_chunk_get_n_tokens(c);
            if (fwrite(mtmd_get_output_embd(ctx), sizeof(float) * n_embd, nt, fe) != nt) die("write failed");
            for (size_t j = 0; j < nt; j++) fprintf(fi, "-1\n");
        }
    }
    const double t_enc = now_ms() - t0;
    fclose(fe);
    fclose(fi);

    /* timed run: encode again inside the helper + the decoder pass */
    t0 = now_ms();
    llama_pos n_past = 0;
    if (mtmd_helper_eval_chunks(ctx, lctx, chunks, 0, 0, 512, true, &n_past) != 0) die("eval failed");
    const double t_all = now_ms() - t0;
    const float *q = llama_get_embeddings_ith(lctx, -1);
    if (!q) die("no embeddings");
    FILE *fq = open_out(argv[5], ".q");
    if (fwrite(q, sizeof(float), (size_t)llama_model_n_embd(model), fq) != (size_t)llama_model_n_embd(model)) die("write failed");
    fclose(fq);
    FILE *fm = open_out(argv[5], ".ms");
    fprintf(fm, "encode %.1f\nencode+eval %.1f\nn_past %d\nthreads %d\n", t_enc, t_all, (int)n_past, threads);
    fclose(fm);
    fprintf(stderr, "llama_vjev: n_past %d, encode %.1f ms, encode+eval %.1f ms\n", (int)n_past, t_enc, t_all);
    return 0;
}
