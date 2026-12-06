/* Per-token decode latency of llama.cpp through its C API, on the same ids as ggufc_latency.
 *
 *   llama_latency <model.gguf> <ids-file> <n_prompt> <n_gen> <threads> [repack 0|1]
 *
 * Context 2048, F32 key/value cache, flash attention off (the settings of bench/run.sh).
 * Evaluates the prompt as one llama_decode call, then n_gen greedy tokens one call each,
 * timing each call (CLOCK_MONOTONIC, ns), including reading the logits. Prints one JSON object.
 */
#define _POSIX_C_SOURCE 200112L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "llama.h"

static long long now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static void quiet(enum ggml_log_level level, const char *text, void *user) {
    (void)level, (void)text, (void)user;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: llama_latency <model> <ids-file> <n_prompt> <n_gen> <threads> [repack]\n");
        return 2;
    }
    static llama_token ids[4096], out[4096];
    static long long dt[4096];
    FILE *f = fopen(argv[2], "r");
    int n = 0;
    if (!f) return 1;
    while (n < 4096 && fscanf(f, "%d", &ids[n]) == 1) n++;
    fclose(f);
    int n_prompt = atoi(argv[3]), n_gen = atoi(argv[4]), threads = atoi(argv[5]);
    int repack = argc > 6 ? atoi(argv[6]) : 1;
    if (n_prompt > n || n_prompt + n_gen > 2048) return 2;
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = repack != 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 2048;
    cp.n_ubatch = 512;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    struct llama_batch b = llama_batch_init(n_prompt, 0, 1);
    for (int i = 0; i < n_prompt; i++) {
        b.token[i] = ids[i];
        b.pos[i] = i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = i == n_prompt - 1;
    }
    b.n_tokens = n_prompt;
    long long t0 = now_ns();
    if (llama_decode(ctx, b)) return 1;
    const float *lg = llama_get_logits_ith(ctx, n_prompt - 1);
    long long prefill = now_ns() - t0;
    for (int i = 0; i < n_gen; i++) {
        llama_token tok = 0;
        for (int v = 1; v < n_vocab; v++)
            if (lg[v] > lg[tok]) tok = v;
        out[i] = tok;
        b.token[0] = tok;
        b.pos[0] = n_prompt + i;
        b.n_seq_id[0] = 1;
        b.seq_id[0][0] = 0;
        b.logits[0] = 1;
        b.n_tokens = 1;
        long long a = now_ns();
        if (llama_decode(ctx, b)) return 1;
        lg = llama_get_logits_ith(ctx, 0);
        dt[i] = now_ns() - a;
    }
    printf("{\"engine\": \"llama.cpp\", \"repack\": %d, \"n_prompt\": %d, \"prefill_ns\": %lld, \"decode_ns\": [", repack, n_prompt, prefill);
    for (int i = 0; i < n_gen; i++) printf("%s%lld", i ? ", " : "", dt[i]);
    printf("], \"ids\": [");
    for (int i = 0; i < n_gen; i++) printf("%s%d", i ? ", " : "", out[i]);
    printf("]}\n");
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
