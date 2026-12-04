/* Demo and test driver of a generated model. The only file that does I/O.
 *
 *   model -p "<question>" [n_gen]
 *     One chat turn: the template's default system turn (if any), the question as
 *     the user turn, then greedy generation printed as text until the end of the
 *     turn or n_gen tokens (default 256). Timings on stderr.
 *
 *   model -H "<question>" [n_gen]
 *     As -p, then the generated ids and a CRC32 over the logits of every step, in
 *     the format of the kernel image's hash=1 (bit identical check).
 *
 *   model -t <cases-file>
 *     Tokenizer test: every line of the file is one case, its bytes in hex. Prints
 *     the token ids of each case on one line (m_tokenize, plain text).
 *
 *   model -c <cases-file>
 *     Chat template test: every line is "<system> <question>", both in hex, system
 *     "-" for none. Prints the ids of the whole prompt (as -p builds it) per line.
 *
 * Normal build:
 *   model <ids-file> <n_prompt> <n_gen>
 *     Evaluates the first n_prompt ids as one m_eval call, then generates n_gen
 *     tokens greedily. Prints the generated ids, then one JSON line with timings.
 *
 *   model -i [n_gen]   chat: questions from stdin as one conversation, streamed, with a
 *                      prompt on a terminal (-I: plus ids and CRC, for tests)
 * LOGITS_DUMP build:
 *   model <ids-file> <n_prompt> <out.logits>
 *     Evaluates the first n_prompt ids as one m_eval call, then every remaining id
 *     one at a time (teacher forced). Writes float32 logits [n][M_VOCAB].
 *
 * Multicore builds (M_CORES > 1) start M_CORES - 1 worker threads first.
 *
 * M_WEIGHTS_EXTERNAL (weights.bin over the link limit, set in the Makefile): the program
 * maps weights.bin read only, from $GGUFC_WEIGHTS or else next to the directory that
 * holds the program (the generated directory), and checks its size and CRC-32 first.
 */
#define _POSIX_C_SOURCE 200112L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "model.h"

#ifdef M_WEIGHTS_EXTERNAL
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

const unsigned char *m_weights_base;

static void map_weights(const char *argv0) {
    static char path[4096];
    static uint32_t table[256];
    const char *env = getenv("GGUFC_WEIGHTS");
    const char *slash = strrchr(argv0, '/');
    struct stat st;
    uint32_t crc = 0xffffffffu;
    size_t i;
    int fd;
    if (env) {
        snprintf(path, sizeof path, "%s", env);
    } else if (slash) {
        snprintf(path, sizeof path, "%.*s/../weights.bin", (int)(slash - argv0), argv0);
    } else {
        snprintf(path, sizeof path, "../weights.bin");
    }
    fd = open(path, O_RDONLY);
    if (fd < 0 || fstat(fd, &st) != 0) {
        fprintf(stderr, "cannot open %s (set GGUFC_WEIGHTS to the model's weights.bin)\n", path);
        exit(1);
    }
    if ((unsigned long)st.st_size != M_WEIGHTS_BYTES) {
        fprintf(stderr, "%s: %lu bytes, the model needs %lu\n", path, (unsigned long)st.st_size, M_WEIGHTS_BYTES);
        exit(1);
    }
    m_weights_base = (const unsigned char *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if ((void *)m_weights_base == MAP_FAILED) {
        fprintf(stderr, "cannot map %s\n", path);
        exit(1);
    }
    for (i = 0; i < 256; i++) {
        uint32_t c = (uint32_t)i;
        int k;
        for (k = 0; k < 8; k++) c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
        table[i] = c;
    }
    for (i = 0; i < (size_t)st.st_size; i++) crc = (crc >> 8) ^ table[(crc ^ m_weights_base[i]) & 0xffu];
    if (~crc != M_WEIGHTS_CRC32) {
        fprintf(stderr, "%s: CRC-32 %08x, the model needs %08x (another model's weights?)\n", path, (unsigned)~crc, (unsigned)M_WEIGHTS_CRC32);
        exit(1);
    }
}
#endif

static m_ctx ctx;
static int32_t ids[M_CTX];

#if M_CORES > 1
#include <pthread.h>

static void *worker(void *arg) {
    m_worker(&ctx, (int)(long)arg);
    return NULL;
}

static void start_workers(void) {
    for (long i = 1; i < M_CORES; i++) {
        pthread_t t;
        if (pthread_create(&t, NULL, worker, (void *)i)) {
            fprintf(stderr, "cannot start worker thread %ld\n", i);
            exit(1);
        }
    }
}
#else
static void start_workers(void) {}
#endif

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static int read_ids(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(1);
    }
    int n = 0;
    long v;
    while (n < M_CTX && fscanf(f, "%ld", &v) == 1) ids[n++] = (int32_t)v;
    fclose(f);
    return n;
}


static int hexval(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* hex at s into text (NUL terminated, at most cap - 1 bytes); returns chars read */
static int unhex(const char *s, char *text, int cap) {
    int n = 0, i = 0;
    while (hexval(s[i]) >= 0 && hexval(s[i + 1]) >= 0 && n < cap - 1) {
        text[n++] = (char)(hexval(s[i]) * 16 + hexval(s[i + 1]));
        i += 2;
    }
    text[n] = 0;
    return i;
}

/* appends the ids of a chat piece (role >= 0) or of plain text at ids[*n] */
static int add(int role, const char *text, int *n) {
    const int k = role >= 0 ? m_chat_prefix(role, ids + *n, M_CTX - *n) : m_tokenize(text, ids + *n, M_CTX - *n);
    if (k < 0) return k;
    *n += k;
    return 0;
}

#if M_CHAT_TRIM
/* the template trims message content (jinja |trim: leading and trailing whitespace) */
static const char *trim(const char *s, char *buf, int cap) {
    int a = 0, b = (int)strlen(s), i;
    while (a < b && (s[a] == ' ' || (s[a] >= '\t' && s[a] <= '\r'))) a++;
    while (b > a && (s[b - 1] == ' ' || (s[b - 1] >= '\t' && s[b - 1] <= '\r'))) b--;
    if (b - a >= cap) b = a + cap - 1;
    for (i = a; i < b; i++) buf[i - a] = s[i];
    buf[b - a] = 0;
    return buf;
}
#endif

/* the prompt of one chat turn: system turn (given, else the template's default),
 * user turn, assistant header */
static int build_chat(const char *system, const char *question, int *n) {
#if M_CHAT_TRIM
    static char ts[1 << 16], tq[1 << 16];
    if (system) system = trim(system, ts, (int)sizeof ts);
    question = trim(question, tq, (int)sizeof tq);
#endif
    *n = 0;
    if (system) {
        if (add(M_ROLE_SYSTEM, 0, n) || add(-1, system, n) || add(M_ROLE_END, 0, n)) return -1;
    } else if (add(M_ROLE_DEFAULT_SYSTEM, 0, n)) {
        return -1;
    }
    if (add(M_ROLE_USER, 0, n) || add(-1, question, n) || add(M_ROLE_END, 0, n) || add(M_ROLE_ASSISTANT, 0, n)) return -1;
    return 0;
}

static void print_ids(const int32_t *t, int n) {
    int i;
    for (i = 0; i < n; i++) printf(i ? " %d" : "%d", (int)t[i]);
    printf("\n");
}

/* -t, -c: one case per line -> token ids per line */
static int run_cases(const char *path, int chat) {
    static char text[1 << 16], text2[1 << 16];
    static char line[(1 << 18) + 2];
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    while (fgets(line, sizeof line, f)) {
        int n = 0;
        if (chat) {
            const int none = line[0] == '-';
            const int i = none ? 1 : unhex(line, text, (int)sizeof text);
            unhex(line + i + 1, text2, (int)sizeof text2);
            if (build_chat(none ? 0 : text, text2, &n) < 0) {
                printf("error\n");
                continue;
            }
        } else {
            unhex(line, text, (int)sizeof text);
            n = m_tokenize(text, ids, M_CTX);
            if (n < 0) {
                printf("error %d\n", n);
                continue;
            }
        }
        print_ids(ids, n);
    }
    fclose(f);
    return 0;
}

#ifndef LOGITS_DUMP
static uint32_t crc32_update(uint32_t c, const unsigned char *p, size_t n) {
    size_t i;
    int k;
    c = ~c;
    for (i = 0; i < n; i++) {
        c ^= p[i];
        for (k = 0; k < 8; k++) c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
    }
    return ~c;
}

/* -p: one chat turn, streamed as text. -H: the same, then the generated ids and a CRC32
 * chained over the logits of every step, as the kernel image prints them with hash=1
 * (the generated ids include the final end of turn token, if reached). */
static int run_chat(const char *question, int n_gen, int hash) {
    static float logits[M_VOCAB];
    char piece[256];
    const m_sample_cfg greedy = {0.0f, 1, 1.0f};
    uint32_t rng = 1, crc = 0;
    int n = 0, k, i, n_out = 0;
    const double t0 = now_ms();
    if (build_chat(0, question, &n) < 0) {
        fprintf(stderr, "question too long\n");
        return 1;
    }
    m_init(&ctx);
    if (m_eval(&ctx, ids, n, logits) != 0) return 1;
    const double t1 = now_ms();
    for (i = 0; i < n_gen && n + i < M_CTX; i++) {
        int32_t tok = m_sample(logits, &greedy, &rng);
        if (hash) crc = crc32_update(crc, (const unsigned char *)logits, sizeof logits);
        ids[n + i] = tok;
        n_out++;
        if (tok == M_TOK_EOS || tok == M_TOK_EOT) break;
        k = m_detokenize(tok, piece, (int)sizeof piece);
        if (k > 0) fwrite(piece, 1, (size_t)k, stdout);
        fflush(stdout);
        if (m_eval(&ctx, &tok, 1, logits) != 0) return 1;
    }
    const double t2 = now_ms();
    printf("\n");
    if (hash) {
        printf("ids:");
        for (i = 0; i < n_out; i++) printf(" %d", (int)ids[n + i]);
        printf("\nlogits_crc32: %08x\n", (unsigned)crc);
    }
    fflush(stdout);
    fprintf(stderr, "{\"n_prompt\": %d, \"n_gen\": %d, \"first_token_ms\": %.3f, \"decode_tok_s\": %.3f, \"ram_bytes\": %lu}\n",
            n, n_out, t1 - t0, n_out > 1 ? (n_out - 1) / ((t2 - t1) / 1e3) : 0.0, M_RAM_BYTES);
    return 0;
}

/* -i: questions from stdin, one per line, as one conversation: the KV cache keeps the
 * turns, a new turn appends only the user turn and the assistant header, the end of
 * turn piece closes each answer ("/reset" starts over, a full context starts a new
 * conversation). -I: the same, then each turn's generated ids and logits CRC32, as the
 * kernel image prints them for console questions with hash=1. */
static int run_conversation(int n_gen, int hash) {
    static float logits[M_VOCAB];
    static char line[1 << 16];
    static int32_t end_ids[16];
    char piece[256];
    const m_sample_cfg greedy = {0.0f, 1, 1.0f};
    int conv = 0;
    const int tty = isatty(0) && !hash; /* a person typing: prompt and stream */
    const int n_end = m_chat_prefix(M_ROLE_END, end_ids, 16);
    if (n_end < 0) {
        fprintf(stderr, "cannot tokenize the end of turn piece\n");
        return 1;
    }
    if (tty) printf("%d token context; /reset starts a new conversation, Ctrl-D quits\n> ", M_CTX);
    fflush(stdout);
    while (fgets(line, sizeof line, stdin)) {
        uint32_t rng = 1, crc = 0;
        int n = 0, i, n_out = 0;
        size_t len = strlen(line);
        while (len && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        if (!len || !strcmp(line, "/reset")) {
            if (len) {
                conv = 0;
                printf("[new conversation]\n");
            }
            if (tty) printf("> ");
            fflush(stdout);
            continue;
        }
        if (conv) {
#if M_CHAT_TRIM
            static char tq[1 << 16];
            const char *q = trim(line, tq, (int)sizeof tq);
#else
            const char *q = line;
#endif
            if (add(M_ROLE_USER, 0, &n) || add(-1, q, &n) || add(M_ROLE_END, 0, &n) || add(M_ROLE_ASSISTANT, 0, &n) ||
                ctx.pos + n + n_end + 16 > M_CTX) {
                printf("[context full: new conversation]\n");
                conv = 0;
                n = 0;
            }
        }
        if (!conv) {
            if (build_chat(0, line, &n) < 0) {
                fprintf(stderr, "question too long\n");
                continue;
            }
            m_init(&ctx);
        }
        if (m_eval(&ctx, ids, n, logits) != 0) return 1;
        for (i = 0; i < n_gen && n + i < M_CTX; i++) {
            int32_t tok = m_sample(logits, &greedy, &rng);
            int k;
            if (hash) crc = crc32_update(crc, (const unsigned char *)logits, sizeof logits);
            ids[n + i] = tok;
            n_out++;
            if (tok == M_TOK_EOS || tok == M_TOK_EOT) break;
            k = m_detokenize(tok, piece, (int)sizeof piece);
            if (k > 0) fwrite(piece, 1, (size_t)k, stdout);
            if (tty) fflush(stdout);
            if (ctx.pos + 1 + n_end > M_CTX || m_eval(&ctx, &tok, 1, logits) != 0) break;
        }
        printf("\n");
        if (hash) {
            printf("ids:");
            for (i = 0; i < n_out; i++) printf(" %d", (int)ids[n + i]);
            printf("\nlogits_crc32: %08x\n", (unsigned)crc);
        }
        if (tty) printf("> ");
        fflush(stdout);
        conv = ctx.pos + n_end <= M_CTX && m_eval(&ctx, end_ids, n_end, logits) == 0;
    }
    return 0;
}
#endif

#ifdef LOGITS_DUMP
static FILE *dump_file;

void m_logits_hook(int32_t pos, const float *l) {
    (void)pos;
    if (fwrite(l, sizeof(float), M_VOCAB, dump_file) != M_VOCAB) {
        fprintf(stderr, "write failed\n");
        exit(1);
    }
}
#endif

int main(int argc, char **argv) {
#ifdef M_WEIGHTS_EXTERNAL
    map_weights(argv[0]);
#endif
    const double t0 = now_ms();
    start_workers();
    if (argc == 3 && argv[1][0] == '-' && (argv[1][1] == 't' || argv[1][1] == 'c') && !argv[1][2]) return run_cases(argv[2], argv[1][1] == 'c');
#ifndef LOGITS_DUMP
    if (argc >= 3 && argv[1][0] == '-' && (argv[1][1] == 'p' || argv[1][1] == 'H') && !argv[1][2])
        return run_chat(argv[2], argc > 3 ? atoi(argv[3]) : 256, argv[1][1] == 'H');
    if (argc >= 2 && argv[1][0] == '-' && (argv[1][1] == 'i' || argv[1][1] == 'I') && !argv[1][2])
        return run_conversation(argc > 2 ? atoi(argv[2]) : 256, argv[1][1] == 'I');
#endif
    if (argc < 4) {
        fprintf(stderr, "usage: %s -p|-H \"<question>\" [n_gen] | -t|-c <cases-file> | <ids-file> <n_prompt> <n_gen | out.logits>\n", argv[0]);
        return 1;
    }
    const int n_ids = read_ids(argv[1]);
    const int n_prompt = atoi(argv[2]);
    if (n_prompt <= 0 || n_prompt > n_ids) {
        fprintf(stderr, "bad n_prompt %d (file has %d ids)\n", n_prompt, n_ids);
        return 1;
    }
    m_init(&ctx);

#ifdef LOGITS_DUMP
    dump_file = fopen(argv[3], "wb");
    if (!dump_file) {
        fprintf(stderr, "cannot open %s\n", argv[3]);
        return 1;
    }
    int rc = m_eval(&ctx, ids, n_prompt, NULL);
    for (int i = n_prompt; rc == 0 && i < n_ids; i++) rc = m_eval(&ctx, &ids[i], 1, NULL);
    fclose(dump_file);
    if (rc != 0) {
        fprintf(stderr, "m_eval error %d\n", rc);
        return 1;
    }
    fprintf(stderr, "dumped %d positions in %.1f ms\n", n_ids, now_ms() - t0);
#else
    const int n_gen = atoi(argv[3]);
    if (n_gen < 1 || n_prompt + n_gen > M_CTX) {
        fprintf(stderr, "bad n_gen\n");
        return 1;
    }
    static float logits[M_VOCAB];
    const m_sample_cfg greedy = {0.0f, 1, 1.0f};
    uint32_t rng = 1;
    const double t1 = now_ms();
    if (m_eval(&ctx, ids, n_prompt, logits) != 0) return 1;
    int32_t tok = m_sample(logits, &greedy, &rng);
    const double t2 = now_ms();
    printf("%d", tok);
    for (int i = 1; i < n_gen; i++) {
        if (m_eval(&ctx, &tok, 1, logits) != 0) return 1;
        tok = m_sample(logits, &greedy, &rng);
        printf(" %d", tok);
    }
    const double t3 = now_ms();
    printf("\n");
    fprintf(stderr,
            "{\"n_prompt\": %d, \"n_gen\": %d, \"start_to_prefill_ms\": %.3f, \"prefill_ms\": %.3f, "
            "\"first_token_ms_since_main\": %.3f, \"decode_ms\": %.3f, \"prefill_tok_s\": %.3f, "
            "\"decode_tok_s\": %.3f, \"ram_bytes\": %lu}\n",
            n_prompt, n_gen, t1 - t0, t2 - t1, t2 - t0, t3 - t2, n_prompt / ((t2 - t1) / 1e3),
            n_gen > 1 ? (n_gen - 1) / ((t3 - t2) / 1e3) : 0.0, M_RAM_BYTES);
#endif
    return 0;
}
