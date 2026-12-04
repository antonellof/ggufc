/*
 * Reference logits from llama.cpp, linked statically against the pinned build.
 *
 * usage: llama_logits <model.gguf> <prompt-file> <n_gen> <out-prefix> [threads] [kv: f32|f16]
 *
 * The prompt file holds raw text. It is tokenized with llama_tokenize
 * (add_special = 1, parse_special = 1). The prompt is evaluated as one batch with
 * logits requested for every position, then n_gen tokens are generated greedily one
 * at a time. EOG tokens do not stop generation, so every run has the same length.
 *
 * If the environment variable LLAMA_FORCE_IDS names a file of token ids (one per
 * line, prompt included), the generated tokens are taken from it instead of argmax
 * (teacher forcing), so two engines can be compared on the same sequence.
 * LLAMA_FLASH_ATTN=1 turns flash attention on (another valid kernel configuration;
 * default off). LLAMA_HIDDEN=1 also writes <out-prefix>.hidden: float32, n x n_embd,
 * row i = the final normalized hidden state after feeding token i (embeddings on,
 * pooling none: the input of the output matmul).
 *
 * Writes:
 *   <out-prefix>.tok    int32 little endian, the n = n_prompt + n_gen input tokens
 *   <out-prefix>.logits float32, n x n_vocab, row i = logits after feeding token i
 *   <out-prefix>.meta   text: n_prompt n_gen n_vocab
 */
#include "llama.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char *msg) {
    fprintf(stderr, "llama_logits: %s\n", msg);
    exit(1);
}

static int argmax(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) {
        if (x[i] > x[best]) best = i;
    }
    return best;
}

int main(int argc, char **argv) {
    if (argc < 5) die("usage: llama_logits <model> <prompt-file> <n_gen> <out-prefix> [threads] [kv]");
    const char *model_path = argv[1];
    const char *prompt_path = argv[2];
    const int n_gen = atoi(argv[3]);
    const char *prefix = argv[4];
    const int threads = argc > 5 ? atoi(argv[5]) : 1;
    const char *kv = argc > 6 ? argv[6] : "f32";

    FILE *pf = fopen(prompt_path, "rb");
    if (!pf) die("cannot open prompt file");
    static char text[1 << 16];
    size_t tl = fread(text, 1, sizeof(text) - 1, pf);
    fclose(pf);
    text[tl] = 0;

    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) die("model load failed");
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    static llama_token toks[4096];
    int n_prompt = llama_tokenize(vocab, text, (int32_t)tl, toks, 4096, 1, 1);
    if (n_prompt <= 0) die("tokenize failed");
    const int n_total = n_prompt + n_gen;
    if (n_total > 4096) die("too many tokens");

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 2048;
    cp.n_ubatch = 2048;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    const char *fa = getenv("LLAMA_FLASH_ATTN");
    cp.flash_attn_type = fa && strcmp(fa, "1") == 0 ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = strcmp(kv, "f16") == 0 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    cp.type_v = cp.type_k;
    const char *hid = getenv("LLAMA_HIDDEN");
    const int want_hidden = hid && strcmp(hid, "1") == 0;
    if (want_hidden) {
        cp.embeddings = 1;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    }
    cp.offload_kqv = 0;
    cp.op_offload = 0;
    if ((uint32_t)n_total > cp.n_ctx) die("context too small");
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) die("context init failed");

    float *logits = malloc((size_t)n_total * (size_t)n_vocab * sizeof(float));
    if (!logits) die("oom");
    const int n_embd = llama_model_n_embd(model);
    float *hidden = want_hidden ? malloc((size_t)n_total * (size_t)n_embd * sizeof(float)) : NULL;
    if (want_hidden && !hidden) die("oom");

    struct llama_batch b = llama_batch_init(n_prompt, 0, 1);
    for (int i = 0; i < n_prompt; i++) {
        b.token[i] = toks[i];
        b.pos[i] = i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = 1;
    }
    b.n_tokens = n_prompt;
    if (llama_decode(ctx, b)) die("prefill decode failed");
    for (int i = 0; i < n_prompt; i++) {
        memcpy(logits + (size_t)i * n_vocab, llama_get_logits_ith(ctx, i), (size_t)n_vocab * sizeof(float));
        if (want_hidden) memcpy(hidden + (size_t)i * n_embd, llama_get_embeddings_ith(ctx, i), (size_t)n_embd * sizeof(float));
    }

    static llama_token forced[4096];
    int n_forced = 0;
    const char *force_path = getenv("LLAMA_FORCE_IDS");
    if (force_path) {
        FILE *ff = fopen(force_path, "r");
        if (!ff) die("cannot open LLAMA_FORCE_IDS");
        while (n_forced < 4096 && fscanf(ff, "%d", &forced[n_forced]) == 1) n_forced++;
        fclose(ff);
        if (n_forced < n_total) die("LLAMA_FORCE_IDS has too few ids");
        for (int i = 0; i < n_prompt; i++) {
            if (forced[i] != toks[i]) die("LLAMA_FORCE_IDS prompt does not match the tokenized prompt");
        }
    }

    for (int g = 0; g < n_gen; g++) {
        int pos = n_prompt + g;
        llama_token next = n_forced ? forced[pos] : argmax(logits + (size_t)(pos - 1) * n_vocab, n_vocab);
        toks[pos] = next;
        b.token[0] = next;
        b.pos[0] = pos;
        b.n_seq_id[0] = 1;
        b.seq_id[0][0] = 0;
        b.logits[0] = 1;
        b.n_tokens = 1;
        if (llama_decode(ctx, b)) die("decode failed");
        memcpy(logits + (size_t)pos * n_vocab, llama_get_logits_ith(ctx, 0), (size_t)n_vocab * sizeof(float));
        if (want_hidden) memcpy(hidden + (size_t)pos * n_embd, llama_get_embeddings_ith(ctx, 0), (size_t)n_embd * sizeof(float));
    }

    char path[4096];
    snprintf(path, sizeof(path), "%s.tok", prefix);
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write tok");
    fwrite(toks, sizeof(llama_token), (size_t)n_total, f);
    fclose(f);
    snprintf(path, sizeof(path), "%s.logits", prefix);
    f = fopen(path, "wb");
    if (!f) die("cannot write logits");
    fwrite(logits, sizeof(float), (size_t)n_total * n_vocab, f);
    fclose(f);
    if (want_hidden) {
        snprintf(path, sizeof(path), "%s.hidden", prefix);
        f = fopen(path, "wb");
        if (!f) die("cannot write hidden");
        fwrite(hidden, sizeof(float), (size_t)n_total * n_embd, f);
        fclose(f);
        free(hidden);
    }
    snprintf(path, sizeof(path), "%s.meta", prefix);
    f = fopen(path, "w");
    if (!f) die("cannot write meta");
    fprintf(f, "%d %d %d\n", n_prompt, n_gen, n_vocab);
    fclose(f);

    free(logits);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
