/* Reference tokenizer: llama.cpp's llama_tokenize on test cases.
 *
 *   llama_tokenize <model.gguf> <cases-file> <special 0|1>
 *
 * Every line of the cases file is one case, its bytes in hex. Prints the token ids of
 * each case on one line. special 0 tokenizes plain text (parse_special false, as
 * m_tokenize does); 1 also matches control tokens such as <|im_start|> (as the chat
 * pieces of m_chat_prefix do). Never adds BOS or EOS. */
#include "llama.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int hexval(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void quiet(enum ggml_log_level level, const char *text, void *user) {
    (void)level;
    (void)text;
    (void)user;
}

int main(int argc, char **argv) {
    static char line[(1 << 17) + 2];
    static char text[1 << 16];
    static llama_token toks[1 << 16];
    if (argc != 4) {
        fprintf(stderr, "usage: %s <model.gguf> <cases-file> <special 0|1>\n", argv[0]);
        return 1;
    }
    const int special = atoi(argv[3]);
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.vocab_only = 1;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    FILE *f = fopen(argv[2], "r");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", argv[2]);
        return 1;
    }
    while (fgets(line, sizeof line, f)) {
        int n = 0, i = 0;
        while (hexval(line[i]) >= 0 && hexval(line[i + 1]) >= 0 && n < (int)sizeof text) {
            text[n++] = (char)(hexval(line[i]) * 16 + hexval(line[i + 1]));
            i += 2;
        }
        const int k = llama_tokenize(vocab, text, n, toks, (int)(sizeof toks / sizeof toks[0]), 0, special);
        if (k < 0) {
            printf("error %d\n", k);
            continue;
        }
        for (i = 0; i < k; i++) printf(i ? " %d" : "%d", toks[i]);
        printf("\n");
    }
    fclose(f);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
