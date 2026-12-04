/*
 * Reference speech recognition from llama.cpp's libmtmd (pinned build).
 *
 * usage: llama_asr <model.gguf> <mmproj.gguf> <audio.f32> <out-prefix> [n_gen] [threads]
 *
 * audio.f32 holds float32 mono samples at 16 kHz. The prompt is Qwen3-ASR's:
 *   <|im_start|>system\n<|im_end|>\n<|im_start|>user\n<audio><|im_end|>\n<|im_start|>assistant\n
 * where <audio> is <|audio_start|>, the audio embeddings, <|audio_end|>. Writes
 *   <prefix>.embd  float32 [n][n_embd]  the audio embeddings of every audio chunk, in order
 *   <prefix>.ids   the prompt token ids (-1 for each audio embedding), then the greedy
 *                  generated ids up to and including the end of turn, one per line
 *   <prefix>.txt   the generated text
 */
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char *msg) {
    fprintf(stderr, "llama_asr: %s\n", msg);
    exit(1);
}

static FILE *open_out(const char *prefix, const char *ext) {
    char path[4096];
    snprintf(path, sizeof path, "%s%s", prefix, ext);
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write output");
    return f;
}

int main(int argc, char **argv) {
    if (argc < 5) die("usage: llama_asr <model> <mmproj> <audio.f32> <out-prefix> [n_gen] [threads]");
    const int n_gen = argc > 5 ? atoi(argv[5]) : 256;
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
    lp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    struct llama_context *lctx = llama_init_from_model(model, lp);
    if (!lctx) die("context failed");

    struct mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = 0;
    cp.print_timings = 0;
    cp.n_threads = threads;
    cp.warmup = 0;
    mtmd_context *ctx = mtmd_init_from_file(argv[2], model, cp);
    if (!ctx) die("mmproj load failed");

    FILE *f = fopen(argv[3], "rb");
    if (!f) die("cannot open audio");
    fseek(f, 0, SEEK_END);
    const long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    const size_t n = (size_t)bytes / sizeof(float);
    float *pcm = malloc(n * sizeof(float));
    if (!pcm || fread(pcm, sizeof(float), n, f) != n) die("cannot read audio");
    fclose(f);
    mtmd_bitmap *bmp = mtmd_bitmap_init_from_audio(n, pcm);

    char prompt[512];
    snprintf(prompt, sizeof prompt, "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", mtmd_default_marker());
    mtmd_input_text txt = {prompt, strlen(prompt), false, true};
    mtmd_input_chunks *chunks = mtmd_input_chunks_init();
    const mtmd_bitmap *bmps[1] = {bmp};
    if (mtmd_tokenize(ctx, chunks, &txt, bmps, 1) != 0) die("mtmd_tokenize failed");

    const int n_embd = llama_model_n_embd_inp(model);
    FILE *fe = open_out(argv[4], ".embd"), *fi = open_out(argv[4], ".ids"), *ft = open_out(argv[4], ".txt");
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
    fclose(fe);

    llama_pos n_past = 0;
    if (mtmd_helper_eval_chunks(ctx, lctx, chunks, 0, 0, 512, true, &n_past) != 0) die("eval failed");
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    struct llama_sampler *smp = llama_sampler_init_greedy();
    for (int i = 0; i < n_gen; i++) {
        llama_token t = llama_sampler_sample(smp, lctx, -1);
        fprintf(fi, "%d\n", t);
        if (llama_vocab_is_eog(vocab, t)) break;
        char piece[256];
        const int np = llama_token_to_piece(vocab, t, piece, sizeof piece, 0, true);
        if (np > 0) fwrite(piece, 1, (size_t)np, ft);
        struct llama_batch b = llama_batch_get_one(&t, 1);
        if (llama_decode(lctx, b) != 0) die("decode failed");
    }
    fclose(fi);
    fclose(ft);
    fprintf(stderr, "llama_asr: %zu samples, n_past %d\n", n, (int)n_past);
    return 0;
}
