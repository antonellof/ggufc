/*
 * Reference audio decoder output from llama.cpp's libmtmd (pinned build).
 *
 * usage: llama_vocos <model.gguf> <mmproj.gguf> <feats.f32> <out.pcm> [threads]
 *
 * feats.f32 holds float32 feature frames [n][n_embd] (the backbone's final normalized
 * hidden states). They go through one MTMD_GEN_PROCESS_TYPE_GEN_WAV call, as
 * llama.cpp's speech pipeline does for a whole utterance; out.pcm gets the float32
 * samples it returns.
 */
#include "llama.h"
#include "mtmd.h"

#include <stdio.h>
#include <stdlib.h>

static void die(const char *msg) {
    fprintf(stderr, "llama_vocos: %s\n", msg);
    exit(1);
}

int main(int argc, char **argv) {
    if (argc < 5) die("usage: llama_vocos <model> <mmproj> <feats.f32> <out.pcm> [threads]");
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) die("model load failed");
    struct mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = 0;
    cp.print_timings = 0;
    cp.n_threads = argc > 5 ? atoi(argv[5]) : 1;
    cp.warmup = 0;
    mtmd_context *ctx = mtmd_init_from_file(argv[2], model, cp);
    if (!ctx) die("mmproj load failed");

    FILE *f = fopen(argv[3], "rb");
    if (!f) die("cannot open features");
    fseek(f, 0, SEEK_END);
    const long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    float *feats = malloc((size_t)bytes);
    if (!feats || fread(feats, 1, (size_t)bytes, f) != (size_t)bytes) die("cannot read features");
    fclose(f);

    mtmd_gen_state *st = mtmd_gen_state_init(ctx, mtmd_gen_state_params_default());
    if (!st) die("no audio generation in this mmproj");
    struct mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
    inp.type = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
    inp.feats = feats;
    inp.n_feats = (size_t)bytes / sizeof(float);
    struct mtmd_gen_out out = {0};
    if (mtmd_gen_audio_process(ctx, st, &inp, &out) != 0) die("decode failed");

    f = fopen(argv[4], "wb");
    if (!f || fwrite(out.audio, sizeof(float), out.n_samples, f) != out.n_samples) die("cannot write pcm");
    fclose(f);
    fprintf(stderr, "%zu samples\n", out.n_samples);
    mtmd_gen_state_free(st);
    mtmd_free(ctx);
    llama_model_free(model);
    free(feats);
    return 0;
}
