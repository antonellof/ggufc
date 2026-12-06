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
 *   model -V <feats.f32> <out.pcm>   (with a speech decoder) frames of M_DIM floats
 *                      through m_voice_push one by one, then m_voice_end; writes the
 *                      float32 PCM (M_VOICE_RATE Hz)
 *   model -R [in.f32 out.f32]   (voice agent build) realtime voice chat, see talk.c;
 *                      -T <in.f32>: its voice activity detector alone
 *   model -s "text" <out.wav>   (with a speech decoder) text to speech: the prompt
 *                      [STOP][TEXT]text[START], greedy tokens until [STOP], each hidden
 *                      state that predicted a token streamed through m_voice_push;
 *                      writes 16 bit mono WAV (-S: plus the generated ids)
 * LOGITS_DUMP build:
 *   model <ids-file> <n_prompt> <out.logits> [out.hidden]
 *     Evaluates the first n_prompt ids as one m_eval call, then every remaining id
 *     one at a time (teacher forced). Writes float32 logits [n][M_VOCAB], and with
 *     out.hidden the final normalized hidden states [n][M_DIM]; checks after every
 *     m_eval that m_hidden returns the last of them, bit for bit.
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
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>

#include "model.h"

/* text to speech: this model's own (a TTS model), or the voice/ model of a chat +
 * voice build (M_SAY_SUB) */
#if (defined(M_VOICE) && defined(M_TOK_TTS_TEXT)) || defined(M_SAY_SUB)
#define M_SAY 1
#include "say.h"
#endif

/* speech in: this model's own audio encoder (a speech recognizer), or the hear/ model of
 * a voice agent build (M_LISTEN_SUB) */
#ifdef M_LISTEN_SUB
#include "listen.h"
#define AUD_RATE LISTEN_RATE
#define AUD_MAX LISTEN_MAX_SAMPLES
#elif defined(M_HEAR)
#define AUD_RATE M_HEAR_RATE
#define AUD_MAX M_HEAR_MAX_SAMPLES
#endif
#if defined(AUD_RATE) && !defined(LOGITS_DUMP)
static float hear_pcm[AUD_MAX];
static int read_audio(const char *path);
#endif
#if defined(M_LISTEN_SUB) && !defined(LOGITS_DUMP)
static int record(int s);
#endif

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

#if M_CORES > 1 || (defined(M_LISTEN_SUB) && LISTEN_CORES > 1 && !defined(LOGITS_DUMP))
#include <pthread.h>

static void start(void *(*fn)(void *), long i) {
    pthread_t t;
    if (pthread_create(&t, NULL, fn, (void *)i)) {
        fprintf(stderr, "cannot start worker thread %ld\n", i);
        exit(1);
    }
}
#endif
#if M_CORES > 1
static void *worker(void *arg) {
    m_worker(&ctx, (int)(long)arg);
    return NULL;
}
#endif
#if defined(M_LISTEN_SUB) && LISTEN_CORES > 1 && !defined(LOGITS_DUMP)
/* the voice agent's recognizer runs on its own LISTEN_CORES cores */
static void *listen_thread(void *arg) {
    listen_worker((int)(long)arg);
    return NULL;
}
#endif

static void start_workers(void) {
#if M_CORES > 1
    for (long i = 1; i < M_CORES; i++) start(worker, i);
#endif
#if defined(M_LISTEN_SUB) && LISTEN_CORES > 1 && !defined(LOGITS_DUMP)
    for (long i = 1; i < LISTEN_CORES; i++) start(listen_thread, i);
#endif
}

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
    if (!system) system = getenv("GGUFC_SYSTEM"); /* a system turn for -p, -i and the chat */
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

/* ---- chat TUI: `model` with no arguments on a terminal ----
 * One conversation in the KV cache, as -i, with a line editor (arrows, history, Ctrl-A/E/U/W,
 * Ctrl-L), streamed answers, Esc or Ctrl-C to stop an answer, a status line per answer
 * and /reset, /stats, /help, /quit. ANSI escapes and termios only. */
static struct termios tui_saved;
static int tui_raw;

static void tui_raw_off(void) {
    if (tui_raw) tcsetattr(0, TCSAFLUSH, &tui_saved);
    tui_raw = 0;
}

static int tui_raw_on(void) {
    struct termios t;
    if (tcgetattr(0, &tui_saved) != 0) return -1;
    t = tui_saved;
    t.c_iflag &= ~(tcflag_t)(ICRNL | IXON | BRKINT | INPCK | ISTRIP);
    t.c_lflag &= ~(tcflag_t)(ECHO | ICANON | ISIG | IEXTEN);
    t.c_cc[VMIN] = 1;
    t.c_cc[VTIME] = 0;
    if (tcsetattr(0, TCSAFLUSH, &t) != 0) return -1;
    tui_raw = 1;
    return 0;
}

static int tui_cols(void) {
    struct winsize w;
    return ioctl(1, TIOCGWINSZ, &w) == 0 && w.ws_col > 10 ? w.ws_col : 80;
}

/* keys read while an answer streams (to see Esc) wait here for the line editor */
static unsigned char tui_ahead[4096];
static unsigned tui_ah, tui_at;

static int tui_key(void) {
    unsigned char c;
    if (tui_ah != tui_at) return tui_ahead[tui_ah++ % sizeof tui_ahead];
    return read(0, &c, 1) == 1 ? c : -1;
}

/* columns a byte string takes (UTF-8 continuation bytes take none) */
static int tui_width(const char *s, int n) {
    int i, w = 0;
    for (i = 0; i < n; i++) w += ((unsigned char)s[i] & 0xc0) != 0x80;
    return w;
}

#define TUI_HIST 32
static char tui_hist[TUI_HIST][1024];
static int tui_n_hist;

/* Shows the line scrolled so the cursor is visible: prompt, then the visible part. */
static void tui_redraw(const char *prompt, int pw, const char *buf, int len, int cur) {
    const int room = tui_cols() - pw - 1;
    int start = 0;
    while (tui_width(buf + start, cur - start) > room) {
        start++;
        while (start < cur && ((unsigned char)buf[start] & 0xc0) == 0x80) start++;
    }
    int end = start, w = 0;
    while (end < len && w < room) {
        end++;
        while (end < len && ((unsigned char)buf[end] & 0xc0) == 0x80) end++;
        w = tui_width(buf + start, end - start);
    }
    printf("\r\x1b[K%s%.*s", prompt, end - start, buf + start);
    {
        const int back = tui_width(buf + cur, end - cur);
        if (back > 0) printf("\x1b[%dD", back);
    }
    fflush(stdout);
}

/* 1: a line in buf, 0: end of input (Ctrl-D on an empty line) */
static int tui_read_line(char *buf, int cap) {
    static const char prompt[] = "\x1b[1;36m>\x1b[0m ";
    const int pw = 2;
    int len = 0, cur = 0, h = tui_n_hist, c;
    static char saved[1024];
    buf[0] = 0;
    tui_redraw(prompt, pw, buf, len, cur);
    for (;;) {
        c = tui_key();
        if (c < 0) return 0;
        if (c == '\r' || c == '\n') break;
        if (c == 4 && len == 0) return 0; /* Ctrl-D */
        if (c == 3) { /* Ctrl-C: clear the line */
            len = cur = 0;
        } else if (c == 127 || c == 8) {
            if (cur > 0) {
                int k = cur - 1;
                while (k > 0 && ((unsigned char)buf[k] & 0xc0) == 0x80) k--;
                memmove(buf + k, buf + cur, (size_t)(len - cur));
                len -= cur - k;
                cur = k;
            }
        } else if (c == 1) {
            cur = 0;
        } else if (c == 5) {
            cur = len;
        } else if (c == 21) { /* Ctrl-U: delete to the start */
            memmove(buf, buf + cur, (size_t)(len - cur));
            len -= cur;
            cur = 0;
        } else if (c == 23) { /* Ctrl-W: delete the word before the cursor */
            int k = cur;
            while (k > 0 && buf[k - 1] == ' ') k--;
            while (k > 0 && buf[k - 1] != ' ') k--;
            memmove(buf + k, buf + cur, (size_t)(len - cur));
            len -= cur - k;
            cur = k;
        } else if (c == 12) { /* Ctrl-L */
            printf("\x1b[H\x1b[2J");
        } else if (c == 27) { /* escape sequences: arrows, home, end, delete */
            int a = tui_key(), b = a == '[' || a == 'O' ? tui_key() : -1;
            if (b == 'D' && cur > 0) {
                cur--;
                while (cur > 0 && ((unsigned char)buf[cur] & 0xc0) == 0x80) cur--;
            } else if (b == 'C' && cur < len) {
                cur++;
                while (cur < len && ((unsigned char)buf[cur] & 0xc0) == 0x80) cur++;
            } else if (b == 'H') {
                cur = 0;
            } else if (b == 'F') {
                cur = len;
            } else if (b == '3' && tui_key() == '~' && cur < len) {
                int k = cur + 1;
                while (k < len && ((unsigned char)buf[k] & 0xc0) == 0x80) k++;
                memmove(buf + cur, buf + k, (size_t)(len - k));
                len -= k - cur;
            } else if ((b == 'A' && h > 0) || (b == 'B' && h < tui_n_hist)) {
                buf[len] = 0;
                if (h == tui_n_hist) memcpy(saved, buf, (size_t)len + 1);
                h += b == 'A' ? -1 : 1;
                {
                    const char *src = h == tui_n_hist ? saved : tui_hist[h % TUI_HIST];
                    len = (int)strlen(src);
                    if (len > cap - 1) len = cap - 1;
                    memcpy(buf, src, (size_t)len);
                }
                cur = len;
            } else if (b >= '0' && b <= '9') {
                while ((a = tui_key()) >= 0 && a != '~' && !(a >= 'A' && a <= 'Z')) {
                }
            }
        } else if ((c >= 0x20 && c != 127) && len + 1 < cap) {
            memmove(buf + cur + 1, buf + cur, (size_t)(len - cur));
            buf[cur++] = (char)c;
            len++;
        }
        buf[len] = 0;
        tui_redraw(prompt, pw, buf, len, cur);
    }
    buf[len] = 0;
    printf("\r\n");
    if (len && (tui_n_hist == 0 || strcmp(tui_hist[(tui_n_hist - 1) % TUI_HIST], buf) != 0)) {
        memcpy(tui_hist[tui_n_hist % TUI_HIST], buf, (size_t)len + 1);
        tui_n_hist++;
        if (tui_n_hist > TUI_HIST * 1000) tui_n_hist -= TUI_HIST * 500; /* keep the index small */
    }
    return 1;
}

/* a key waiting while an answer streams: Esc or Ctrl-C stops it */
static int tui_stop_requested(void) {
    struct pollfd p;
    int stop = 0;
    p.fd = 0;
    p.events = POLLIN;
    p.revents = 0;
    while (poll(&p, 1, 0) > 0 && (p.revents & POLLIN)) {
        unsigned char c;
        if (read(0, &c, 1) != 1) break;
        if (c == 27 || c == 3) stop = 1;
        else if (tui_at - tui_ah < sizeof tui_ahead) tui_ahead[tui_at++ % sizeof tui_ahead] = c;
    }
    return stop;
}

#if defined(M_SAY) && !defined(LOGITS_DUMP)
static void put_le(FILE *f, uint32_t v, int n) {
    for (int i = 0; i < n; i++) fputc((int)((v >> (8 * i)) & 0xffu), f);
}

/* Appends n float samples to f as 16 bit PCM (clamped). */
static long put_pcm(FILE *f, const float *pcm, int n) {
    for (int i = 0; i < n; i++) {
        float x = pcm[i] * 32767.0f;
        x = x > 32767.0f ? 32767.0f : (x < -32768.0f ? -32768.0f : x);
        put_le(f, (uint32_t)(int32_t)(x < 0.0f ? x - 0.5f : x + 0.5f), 2);
    }
    return n;
}

static void wav_header(FILE *f, long samples) {
    const uint32_t data = (uint32_t)samples * 2u;
    fwrite("RIFF", 1, 4, f);
    put_le(f, 36u + data, 4);
    fwrite("WAVEfmt ", 1, 8, f);
    put_le(f, 16, 4);
    put_le(f, 1, 2); /* PCM */
    put_le(f, 1, 2); /* mono */
    put_le(f, SAY_RATE, 4);
    put_le(f, SAY_RATE * 2u, 4);
    put_le(f, 2, 2);
    put_le(f, 16, 2);
    fwrite("data", 1, 4, f);
    put_le(f, data, 4);
}

static double say_first_ms;

/* Speaks text into f (16 bit PCM); returns the samples written, or -1. */
static long say_to(FILE *f, const char *text, double t0) {
    static float pcm[SAY_MAX_PCM];
    long total = 0;
    int done = 0, k;
    if (say_begin(text) != 0) return -1;
    while (!done) {
        if ((k = say_step(pcm, SAY_MAX_PCM, &done)) < 0) return -1;
        if (k > 0 && say_first_ms < 0.0) say_first_ms = now_ms() - t0;
        total += put_pcm(f, pcm, k);
    }
    return total;
}

/* -s / -S: text to speech into a WAV file, streamed: audio is written while tokens are
 * still generated. */
static int run_say(const char *text, const char *out_path, int show_ids) {
    const int32_t *gen;
    FILE *out = fopen(out_path, "wb");
    if (!out) {
        fprintf(stderr, "cannot open %s\n", out_path);
        return 1;
    }
    wav_header(out, 0);
    say_first_ms = -1.0;
    const double t0 = now_ms();
    const long total = say_to(out, text, t0);
    const double t1 = now_ms();
    if (total < 0) {
        fprintf(stderr, "text to speech failed (text too long?)\n");
        return 1;
    }
    fseek(out, 0, SEEK_SET);
    wav_header(out, total);
    fclose(out);
    const int n_gen = say_ids(&gen);
    if (show_ids) {
        printf("ids:");
        for (int i = 0; i < n_gen; i++) printf(" %d", (int)gen[i]);
        printf("\n");
    }
    fprintf(stderr, "{\"n_gen\": %d, \"samples\": %ld, \"audio_s\": %.3f, \"first_audio_ms\": %.3f, \"total_ms\": %.3f, \"realtime_factor\": %.2f}\n", n_gen, total,
            (double)total / SAY_RATE, say_first_ms, t1 - t0, ((double)total / SAY_RATE) / ((t1 - t0) / 1e3));
    return 0;
}

/* The chat's speech: text is split into sentences (Soprano speaks one at a time), all
 * spoken into one WAV file, then played with $GGUFC_PLAY (default afplay on macOS,
 * aplay elsewhere). */
static int speak(const char *text) {
    static char wav[512], cmd[1200], sent[1024];
    const char *tmp = getenv("TMPDIR"), *play = getenv("GGUFC_PLAY");
    long total = 0;
    int n = 0;
    snprintf(wav, sizeof wav, "%s/ggufc-say.wav", tmp && *tmp ? tmp : "/tmp");
    FILE *f = fopen(wav, "wb");
    if (!f) return -1;
    wav_header(f, 0);
    say_first_ms = -1.0;
    for (const char *p = text;; p++) {
        const int end = !*p || ((*p == '.' || *p == '!' || *p == '?' || *p == ':' || *p == ';') && (!p[1] || p[1] == ' ' || p[1] == '\n')) ||
                        *p == '\n' || n == (int)sizeof sent - 2;
        if (*p && *p != '\n' && !(n == 0 && *p == ' ')) sent[n++] = *p;
        if (end && n > 0) {
            int letters = 0;
            sent[n] = 0;
            for (int i = 0; i < n; i++) letters += (sent[i] >= 'a' && sent[i] <= 'z') || (sent[i] >= 'A' && sent[i] <= 'Z') || (sent[i] >= '0' && sent[i] <= '9');
            if (letters > 0) {
                const long k = say_to(f, sent, now_ms());
                if (k > 0) total += k;
            }
            n = 0;
        }
        if (!*p) break;
    }
    fseek(f, 0, SEEK_SET);
    wav_header(f, total);
    fclose(f);
    if (total == 0) return 0;
#ifdef __APPLE__
    if (!play) play = "afplay";
#else
    if (!play) play = "aplay -q";
#endif
    snprintf(cmd, sizeof cmd, "%s '%s' >/dev/null 2>&1", play, wav);
    return system(cmd) == 0 ? 0 : -1;
}
#endif

static void tui_put_answer(const char *s, int n) {
    int i;
    for (i = 0; i < n; i++) { /* raw mode: the terminal does not add \r */
        if (s[i] == '\n') putchar('\r');
        putchar(s[i]);
    }
    fflush(stdout);
}

static int run_tui(void) {
    static float logits[M_VOCAB];
    static char line[1024];
    static int32_t end_ids[16];
    char piece[256];
    const m_sample_cfg greedy = {0.0f, 1, 1.0f};
    int conv = 0, turns = 0;
#ifdef M_SAY
    static char answer[8192];
    int voice_on = 0, n_ans;
#endif
    const int n_end = m_chat_prefix(M_ROLE_END, end_ids, 16);
    if (n_end < 0) {
        fprintf(stderr, "cannot tokenize the end of turn piece\n");
        return 1;
    }
    if (tui_raw_on() != 0) return run_conversation(256, 0);
    atexit(tui_raw_off);
    printf("\x1b[1m%s\x1b[0m\r\n\x1b[2m%.1f MB model RAM, context %d tokens, %d core%s, greedy. "
           "/help for commands, Esc stops an answer, Ctrl-D quits.\x1b[0m\r\n\r\n",
           M_SOURCE, (double)M_RAM_BYTES / 1e6, M_CTX, M_CORES, M_CORES == 1 ? "" : "s");
    while (tui_read_line(line, (int)sizeof line)) {
        uint32_t rng = 1;
        int n = 0, i, n_out = 0, stopped = 0;
        double t0, t1, t2;
        if (!line[0]) continue;
        if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) break;
        if (!strcmp(line, "/help")) {
            printf("\x1b[2m/reset  new conversation\r\n/stats  context and memory\r\n/quit   leave (or Ctrl-D)\r\n"
#ifdef M_SAY
                   "/say <text>  speak the text\r\n/voice  speak every answer (on/off)\r\n"
#endif
#ifdef M_LISTEN_SUB
                   "/listen [s]  ask by voice: record s seconds (default 5) with $GGUFC_REC\r\n/hear <file>  ask with a recording (WAV or raw float32, 16 kHz mono)\r\n"
#endif
                   "keys: arrows, Up/Down history, Ctrl-A/E start/end, Ctrl-U/W delete, Ctrl-L clear, Esc stop answer\x1b[0m\r\n");
            continue;
        }
#ifdef M_SAY
        if (!strncmp(line, "/say ", 5)) {
            const double ts = now_ms();
            if (speak(line + 5) != 0) printf("\x1b[31mcould not speak (set GGUFC_PLAY to a WAV player)\x1b[0m\r\n");
            printf("\x1b[2m[spoken, first audio %.0f ms, %.1f s in all]\x1b[0m\r\n", say_first_ms, (now_ms() - ts) / 1e3);
            continue;
        }
        if (!strcmp(line, "/voice")) {
            voice_on = !voice_on;
            printf("\x1b[2m[voice %s: answers are %s]\x1b[0m\r\n", voice_on ? "on" : "off", voice_on ? "spoken" : "not spoken");
            continue;
        }
#endif
#ifdef M_LISTEN_SUB
        if (!strcmp(line, "/listen") || !strncmp(line, "/listen ", 8) || !strncmp(line, "/hear ", 6)) {
            const int file = line[1] == 'h';
            int na;
            double ts;
            if (!file) {
                printf("\x1b[2m[listening %d s]\x1b[0m\r\n", line[7] ? atoi(line + 8) : 5);
                fflush(stdout);
            }
            na = file ? read_audio(line + 6) : record(line[7] ? atoi(line + 8) : 5);
            if (na <= 0) {
                printf("\x1b[31m%s\x1b[0m\r\n", file ? "cannot read the recording" : "recording failed (set GGUFC_REC to a recorder command, see /help)");
                continue;
            }
            ts = now_ms();
            if (listen_text(hear_pcm, na, line, (int)sizeof line) <= 0) {
                printf("\x1b[2m[nothing heard]\x1b[0m\r\n");
                continue;
            }
            /* the transcript is the question */
            printf("\x1b[1;36m>\x1b[0m %s\r\n\x1b[2m[heard %.1f s of audio in %.0f ms]\x1b[0m\r\n", line, (double)na / AUD_RATE, now_ms() - ts);
        }
#endif
        if (!strcmp(line, "/reset")) {
            conv = turns = 0;
            printf("\x1b[2m[new conversation]\x1b[0m\r\n");
            continue;
        }
        if (!strcmp(line, "/stats")) {
            printf("\x1b[2mcontext %d/%d tokens, %d turns, model RAM %lu bytes, weights %lu bytes\x1b[0m\r\n",
                   conv ? (int)ctx.pos : 0, M_CTX, turns, M_RAM_BYTES, (unsigned long)M_WEIGHTS_BYTES);
            continue;
        }
        if (conv) {
#if M_CHAT_TRIM
            static char tq[1024];
            const char *q = trim(line, tq, (int)sizeof tq);
#else
            const char *q = line;
#endif
            if (add(M_ROLE_USER, 0, &n) || add(-1, q, &n) || add(M_ROLE_END, 0, &n) || add(M_ROLE_ASSISTANT, 0, &n) ||
                ctx.pos + n + n_end + 16 > M_CTX) {
                printf("\x1b[2m[context full: new conversation]\x1b[0m\r\n");
                conv = turns = 0;
                n = 0;
            }
        }
        if (!conv) {
            if (build_chat(0, line, &n) < 0) {
                printf("\x1b[31mquestion too long\x1b[0m\r\n");
                continue;
            }
            m_init(&ctx);
        }
        t0 = now_ms();
        if (m_eval(&ctx, ids, n, logits) != 0) return 1;
        t1 = now_ms();
#ifdef M_SAY
        n_ans = 0;
#endif
        for (i = 0; n + i < M_CTX; i++) {
            int32_t tok = m_sample(logits, &greedy, &rng);
            int k;
            ids[n + i] = tok;
            if (tok == M_TOK_EOS || tok == M_TOK_EOT) break;
            n_out++;
            k = m_detokenize(tok, piece, (int)sizeof piece);
            if (k > 0) tui_put_answer(piece, k);
#ifdef M_SAY
            if (k > 0 && n_ans + k < (int)sizeof answer) {
                memcpy(answer + n_ans, piece, (size_t)k);
                n_ans += k;
            }
#endif
            if (tui_stop_requested()) {
                stopped = 1;
                break;
            }
            if (ctx.pos + 1 + n_end > M_CTX || m_eval(&ctx, &tok, 1, logits) != 0) break;
        }
        t2 = now_ms();
        conv = ctx.pos + n_end <= M_CTX && m_eval(&ctx, end_ids, n_end, logits) == 0;
        turns += conv;
        printf("\r\n\x1b[2m%s%d tokens, %.1f tok/s, first token %.0f ms, context %d/%d\x1b[0m\r\n\r\n",
               stopped ? "[stopped] " : "", n_out, n_out > 1 ? (n_out - 1) / ((t2 - t1) / 1e3) : 0.0, t1 - t0,
               (int)ctx.pos, M_CTX);
        fflush(stdout);
#ifdef M_SAY
        if (voice_on && !stopped) {
            answer[n_ans] = 0;
            if (speak(answer) != 0) printf("\x1b[31mcould not speak (set GGUFC_PLAY to a WAV player)\x1b[0m\r\n");
        }
#endif
    }
    tui_raw_off();
    printf("\r\n");
    return 0;
}
#endif

#if defined(M_VOICE) && !defined(LOGITS_DUMP)
static m_voice voice;

/* -V: feature frames -> PCM, streamed through the decoder. */
static int run_voice(const char *in_path, const char *out_path) {
    static float frame[M_DIM], pcm[M_VOICE_MAX_PUSH > M_VOICE_MAX_END ? M_VOICE_MAX_PUSH : M_VOICE_MAX_END];
    FILE *in = fopen(in_path, "rb"), *out = fopen(out_path, "wb");
    long total = 0;
    int n;
    if (!in || !out) {
        fprintf(stderr, "cannot open %s or %s\n", in_path, out_path);
        return 1;
    }
    const double t0 = now_ms();
    m_voice_init(&voice);
    while (fread(frame, sizeof(float), M_DIM, in) == M_DIM) {
        n = m_voice_push(&voice, frame, pcm, (int)(sizeof pcm / sizeof pcm[0]));
        if (n < 0 || fwrite(pcm, sizeof(float), (size_t)n, out) != (size_t)n) return 1;
        total += n;
    }
    n = m_voice_end(&voice, pcm, (int)(sizeof pcm / sizeof pcm[0]));
    if (n < 0 || fwrite(pcm, sizeof(float), (size_t)n, out) != (size_t)n) {
        fprintf(stderr, "voice decode failed (%d)\n", n);
        return 1;
    }
    total += n;
    fclose(in);
    fclose(out);
    fprintf(stderr, "%ld samples (%.2f s of audio) in %.1f ms\n", total, (double)total / M_VOICE_RATE, now_ms() - t0);
    return 0;
}
#endif


#ifdef LOGITS_DUMP
static FILE *dump_file, *hidden_file;
static float last_hidden[M_DIM];

void m_logits_hook(int32_t pos, const float *l) {
    (void)pos;
    if (!dump_file) return;
    if (fwrite(l, sizeof(float), M_VOCAB, dump_file) != M_VOCAB) {
        fprintf(stderr, "write failed\n");
        exit(1);
    }
}

void m_hidden_hook(int32_t pos, const float *h) {
    (void)pos;
    memcpy(last_hidden, h, sizeof last_hidden);
    if (hidden_file && fwrite(h, sizeof(float), M_DIM, hidden_file) != M_DIM) {
        fprintf(stderr, "write failed\n");
        exit(1);
    }
}

/* m_hidden after an m_eval must be the hidden state of its last position */
static int check_hidden(int rc) {
    static float h[M_DIM];
    if (rc != 0) return rc;
    if (m_hidden(&ctx, h) != M_DIM || memcmp(h, last_hidden, sizeof h) != 0) {
        fprintf(stderr, "m_hidden differs from the hidden state of the last position\n");
        exit(1);
    }
    return 0;
}
#endif

#if defined(AUD_RATE) && !defined(LOGITS_DUMP)
static uint32_t get_le(const unsigned char *p, int n) {
    uint32_t v = 0;
    for (int i = n - 1; i >= 0; i--) v = (v << 8) | p[i];
    return v;
}

/* Reads mono 16 kHz audio: a WAV file (16-bit PCM or 32-bit float) or raw float32
 * samples (any other name). Returns the sample count, or -1 with a message. */
static int read_audio(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return -1;
    }
    unsigned char hd[12];
    const size_t l = strlen(path);
    const int wav = l > 4 && strcmp(path + l - 4, ".wav") == 0;
    int n = 0;
    if (!wav) {
        n = (int)fread(hear_pcm, sizeof(float), AUD_MAX, f);
    } else if (fread(hd, 1, 12, f) == 12 && memcmp(hd, "RIFF", 4) == 0 && memcmp(hd + 8, "WAVE", 4) == 0) {
        unsigned fmt = 0, ch = 0, rate = 0, bits = 0;
        unsigned char c[8];
        while (fread(c, 1, 8, f) == 8) {
            const uint32_t len = get_le(c + 4, 4);
            if (memcmp(c, "fmt ", 4) == 0) {
                unsigned char b[16];
                if (len < 16 || fread(b, 1, 16, f) != 16) break;
                fmt = get_le(b, 2), ch = get_le(b + 2, 2), rate = get_le(b + 4, 4), bits = get_le(b + 14, 2);
                fseek(f, (long)(len - 16 + (len & 1)), SEEK_CUR);
            } else if (memcmp(c, "data", 4) == 0) {
                if (ch != 1 || rate != AUD_RATE || !((fmt == 1 && bits == 16) || (fmt == 3 && bits == 32))) {
                    fprintf(stderr, "%s: need mono %d Hz 16-bit PCM or float WAV (e.g. ffmpeg -i in -ar %d -ac 1 out.wav)\n", path, AUD_RATE, AUD_RATE);
                    fclose(f);
                    return -1;
                }
                for (uint32_t i = 0; i < len / (bits / 8) && n < AUD_MAX; i++) {
                    unsigned char b[4];
                    if (fread(b, 1, bits / 8, f) != bits / 8) break;
                    if (bits == 16) {
                        hear_pcm[n++] = (float)(int16_t)get_le(b, 2) / 32768.0f;
                    } else {
                        const uint32_t u = get_le(b, 4);
                        memcpy(&hear_pcm[n++], &u, 4);
                    }
                }
                break;
            } else {
                fseek(f, (long)(len + (len & 1)), SEEK_CUR);
            }
        }
    }
    fclose(f);
    if (n <= 0) {
        fprintf(stderr, "%s: no audio\n", path);
        return -1;
    }
    if (n == AUD_MAX) fprintf(stderr, "%s: only the first %d s are used\n", path, AUD_MAX / AUD_RATE);
    return n;
}
#endif

#if defined(M_LISTEN_SUB) && !defined(LOGITS_DUMP)
/* Records s seconds of the microphone with $GGUFC_REC (a command with one %d for the
 * seconds that writes float32 mono AUD_RATE samples to stdout; default ffmpeg on macOS,
 * arecord elsewhere) into hear_pcm; the sample count, or -1. */
static int record(int s) {
    static char cmd[1024];
    const char *rec = getenv("GGUFC_REC");
#ifdef __APPLE__
    if (!rec) rec = "ffmpeg -loglevel error -f avfoundation -i :0 -t %d -ar 16000 -ac 1 -f f32le -";
#else
    if (!rec) rec = "arecord -q -f FLOAT_LE -r 16000 -c 1 -t raw -d %d";
#endif
    if (s <= 0 || s > AUD_MAX / AUD_RATE) s = AUD_MAX / AUD_RATE;
    snprintf(cmd, sizeof cmd, rec, s);
    FILE *f = popen(cmd, "r");
    if (!f) return -1;
    const int n = (int)fread(hear_pcm, sizeof(float), (size_t)s * AUD_RATE, f);
    return pclose(f) == 0 && n > 0 ? n : -1;
}

/* -L audio: what the voice agent's recognizer hears: its ids, then the text. */
static int run_listen(const char *path) {
    static char text[4096];
    const int32_t *g;
    const int n = read_audio(path);
    if (n < 0) return 1;
    if (listen_text(hear_pcm, n, text, (int)sizeof text) < 0) {
        fprintf(stderr, "speech input failed\n");
        return 1;
    }
    const int ng = listen_ids(&g);
    printf("heard_ids:");
    for (int i = 0; i < ng; i++) printf(" %d", (int)g[i]);
    printf("\nheard: %s\n", text);
    return 0;
}
#endif

#if defined(M_HEAR) && !defined(LOGITS_DUMP)
static float hear_embd[(long)M_HEAR_MAX_ROWS * M_DIM];
static m_hear hear_state;

/* -A audio out.embd: the audio embeddings (float32 rows of M_DIM) */
static int run_hear_dump(const char *in, const char *out) {
    const int n = read_audio(in);
    if (n < 0) return 1;
    const double t0 = now_ms();
    const int rows = m_hear_encode_on(&ctx, &hear_state, hear_pcm, n, hear_embd);
    const double t1 = now_ms();
    FILE *f = fopen(out, "wb");
    if (rows < 0 || !f || fwrite(hear_embd, sizeof(float) * M_DIM, (size_t)rows, f) != (size_t)rows) {
        fprintf(stderr, "m_hear_encode failed (%d)\n", rows);
        return 1;
    }
    fclose(f);
    fprintf(stderr, "%d samples -> %d rows in %.1f ms\n", n, rows, t1 - t0);
    return 0;
}

/* -a audio [n_gen]: speech to text. The prompt is the recognizer's: an empty system
 * turn, a user turn holding only the audio, then the assistant turn, whose text
 * ("language <name><asr_text><transcript>") is printed from the transcript on. */
static int run_transcribe(const char *in, int n_gen, int show) {
    static float logits[M_VOCAB];
    static char text[1 << 16];
    const int n = read_audio(in);
    if (n < 0) return 1;
    const double t0 = now_ms();
    const int rows = m_hear_encode_on(&ctx, &hear_state, hear_pcm, n, hear_embd);
    const double t1 = now_ms();
    int32_t p[64];
    int np = 0;
    np += m_chat_prefix(M_ROLE_SYSTEM, p + np, 64 - np);
    np += m_chat_prefix(M_ROLE_END, p + np, 64 - np);
    np += m_chat_prefix(M_ROLE_USER, p + np, 64 - np);
    p[np++] = M_TOK_AUDIO_START;
    m_init(&ctx);
    if (rows < 0 || m_eval(&ctx, p, np, NULL) != 0 || m_eval_embd(&ctx, hear_embd, rows, NULL) != 0) {
        fprintf(stderr, "speech input failed (%d rows)\n", rows);
        return 1;
    }
    np = 0;
    p[np++] = M_TOK_AUDIO_END;
    np += m_chat_prefix(M_ROLE_END, p + np, 64 - np);
    np += m_chat_prefix(M_ROLE_ASSISTANT, p + np, 64 - np);
    if (m_eval(&ctx, p, np, logits) != 0) return 1;
    const double t2 = now_ms();
    const m_sample_cfg greedy = {0.0f, 1, 1.0f};
    uint32_t rng = 1;
    int len = 0, ng = 0;
    for (; ng < n_gen; ng++) {
        int32_t tok = m_sample(logits, &greedy, &rng);
        if (show) printf(ng ? " %d" : "%d", tok);
        if (tok == M_TOK_EOT || tok == M_TOK_EOS) break;
        const int k = m_detokenize(tok, text + len, (int)sizeof text - 1 - len);
        if (k > 0) len += k;
        if (ctx.pos >= M_CTX || m_eval(&ctx, &tok, 1, logits) != 0) break;
    }
    text[len] = 0;
    const char *t = strstr(text, "<asr_text>");
    if (show) printf("\n");
    printf("%s\n", t ? t + 10 : text);
    fprintf(stderr, "{\"audio_s\": %.2f, \"rows\": %d, \"encode_ms\": %.1f, \"prefill_ms\": %.1f, \"decode_ms\": %.1f, \"n_gen\": %d}\n",
            (double)n / M_HEAR_RATE, rows, t1 - t0, t2 - t1, now_ms() - t2, ng);
    return 0;
}
#endif

#ifndef LOGITS_DUMP
/* -e ids-file embd-file n_gen: the ids file holds prompt token ids, -1 where the next
 * row of the embeddings file (float32, M_DIM per row) goes in; evaluates the prompt
 * with m_eval and m_eval_embd, then prints greedy ids up to the end of turn. */
static int run_embd(const char *ids_path, const char *embd_path, int n_gen) {
    static float e[(long)M_CTX * M_DIM], logits[M_VOCAB];
    const int n = read_ids(ids_path);
    FILE *f = fopen(embd_path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", embd_path);
        return 1;
    }
    const long rows = (long)fread(e, sizeof(float) * M_DIM, M_CTX, f);
    fclose(f);
    m_init(&ctx);
    long used = 0;
    for (int i = 0; i < n;) {
        int j = i;
        while (j < n && (ids[j] < 0) == (ids[i] < 0)) j++;
        int rc;
        if (ids[i] < 0) {
            if (used + (j - i) > rows) {
                fprintf(stderr, "the ids file needs more embedding rows than %ld\n", rows);
                return 1;
            }
            rc = m_eval_embd(&ctx, e + used * M_DIM, j - i, logits);
            used += j - i;
        } else {
            rc = m_eval(&ctx, ids + i, j - i, logits);
        }
        if (rc != 0) {
            fprintf(stderr, "eval error %d\n", rc);
            return 1;
        }
        i = j;
    }
    const m_sample_cfg greedy = {0.0f, 1, 1.0f};
    uint32_t rng = 1;
    for (int i = 0; i < n_gen; i++) {
        int32_t tok = m_sample(logits, &greedy, &rng);
        printf(i ? " %d" : "%d", tok);
        if (tok == M_TOK_EOT || tok == M_TOK_EOS || ctx.pos >= M_CTX || m_eval(&ctx, &tok, 1, logits) != 0) break;
    }
    printf("\n");
    return 0;
}
#endif

#if defined(M_LISTEN_SUB) && defined(M_SAY) && !defined(LOGITS_DUMP)
#include "talk.c"
#endif

#if defined(M_DECIDE) && !defined(LOGITS_DUMP)
/* -J <frame file>: drive the simulator (tests/drive/sim.py) over stdin and stdout with
 * the two-tick runtime (drive.c): this thread is the reflex loop, a second thread the
 * model's core 0 (the decider); the simulator writes each camera frame into the file,
 * mapped here. */
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>

static m_see drv_see;
static pthread_mutex_t drv_mu = PTHREAD_MUTEX_INITIALIZER;

static uint32_t drv_load(const uint32_t *p) {
    uint32_t v;
    pthread_mutex_lock(&drv_mu);
    v = *p;
    pthread_mutex_unlock(&drv_mu);
    return v;
}

static void drv_store(uint32_t *p, uint32_t v) {
    pthread_mutex_lock(&drv_mu);
    *p = v;
    pthread_mutex_unlock(&drv_mu);
}

static void drv_pause(void) {}

static int drv_getc(void) { return getchar(); }

static void drv_write(const char *s, int n) {
    fwrite(s, 1, (size_t)n, stdout);
    fflush(stdout);
}

static uint64_t drv_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u;
}

#include "drive.c"

static void *drv_thread(void *arg) {
    (void)arg;
    drv_decider(&ctx, &drv_see);
    return NULL;
}

static int run_drive(const char *path) {
    const size_t bytes = (size_t)M_SEE_W * M_SEE_H * 3;
    const int fd = open(path, O_RDONLY);
    const uint8_t *frame = fd < 0 ? MAP_FAILED : (const uint8_t *)mmap(NULL, bytes, PROT_READ, MAP_SHARED, fd, 0);
    pthread_t t;
    if (frame == MAP_FAILED) {
        fprintf(stderr, "%s: cannot map %lu bytes of frame\n", path, (unsigned long)bytes);
        return 1;
    }
    if (pthread_create(&t, NULL, drv_thread, NULL)) {
        fprintf(stderr, "cannot start the decider thread\n");
        return 1;
    }
    drv_run(frame);
    pthread_join(t, NULL);
    return 0;
}
#endif

int main(int argc, char **argv) {
#ifdef M_WEIGHTS_EXTERNAL
    map_weights(argv[0]);
#endif
    const double t0 = now_ms();
    start_workers();
    if (argc == 3 && argv[1][0] == '-' && (argv[1][1] == 't' || argv[1][1] == 'c') && !argv[1][2]) return run_cases(argv[2], argv[1][1] == 'c');
#if defined(M_VOICE) && !defined(LOGITS_DUMP)
    if (argc == 4 && strcmp(argv[1], "-V") == 0) return run_voice(argv[2], argv[3]);
#endif
#if defined(M_SAY) && !defined(LOGITS_DUMP)
    if (argc == 4 && (strcmp(argv[1], "-s") == 0 || strcmp(argv[1], "-S") == 0)) return run_say(argv[2], argv[3], argv[1][1] == 'S');
#endif
#ifndef LOGITS_DUMP
    if (argc == 5 && strcmp(argv[1], "-e") == 0) return run_embd(argv[2], argv[3], atoi(argv[4]));
#ifdef M_HEAR
    if (argc == 4 && strcmp(argv[1], "-A") == 0) return run_hear_dump(argv[2], argv[3]);
    if (argc >= 3 && (strcmp(argv[1], "-a") == 0 || strcmp(argv[1], "-ai") == 0)) return run_transcribe(argv[2], argc > 3 ? atoi(argv[3]) : 512, argv[1][2] == 'i');
#endif
#ifdef M_LISTEN_SUB
    if (argc == 3 && strcmp(argv[1], "-L") == 0) return run_listen(argv[2]);
#ifdef M_SAY
    if (argc == 3 && strcmp(argv[1], "-T") == 0) return run_vad(argv[2]);
    if (argc == 2 && strcmp(argv[1], "-R") == 0) return run_talk(NULL, NULL);
    if (argc == 4 && strcmp(argv[1], "-R") == 0) return run_talk(argv[2], argv[3]);
#endif
#endif
#ifdef M_DECIDE
    if (argc == 3 && strcmp(argv[1], "-J") == 0) return run_drive(argv[2]);
#endif
    if (argc >= 3 && argv[1][0] == '-' && (argv[1][1] == 'p' || argv[1][1] == 'H') && !argv[1][2])
        return run_chat(argv[2], argc > 3 ? atoi(argv[3]) : 256, argv[1][1] == 'H');
    if (argc >= 2 && argv[1][0] == '-' && (argv[1][1] == 'i' || argv[1][1] == 'I') && !argv[1][2])
        return run_conversation(argc > 2 ? atoi(argv[2]) : 256, argv[1][1] == 'I');
    if (argc == 1 && isatty(0) && isatty(1)) return run_tui();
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
    hidden_file = argc > 4 ? fopen(argv[4], "wb") : NULL;
    if (argc > 4 && !hidden_file) {
        fprintf(stderr, "cannot open %s\n", argv[4]);
        return 1;
    }
    if (m_hidden(&ctx, last_hidden) != M_ERR_ARG) {
        fprintf(stderr, "m_hidden before any m_eval must fail\n");
        return 1;
    }
    int rc = check_hidden(m_eval(&ctx, ids, n_prompt, NULL));
    for (int i = n_prompt; rc == 0 && i < n_ids; i++) rc = check_hidden(m_eval(&ctx, &ids[i], 1, NULL));
    fclose(dump_file);
    if (hidden_file) fclose(hidden_file);
    if (rc != 0) {
        fprintf(stderr, "m_eval error %d\n", rc);
        return 1;
    }
    fprintf(stderr, "dumped %d positions in %.1f ms\n", n_ids, now_ms() - t0);
    { /* m_eval_embd with the prompt's token embeddings must give m_eval's logits */
        static float l1[M_VOCAB], l2[M_VOCAB], e[(long)M_CTX * M_DIM];
        dump_file = 0;
        hidden_file = 0;
        for (int i = 0; i < n_prompt; i += M_UBATCH) m_embed_dump(ids + i, n_prompt - i < M_UBATCH ? n_prompt - i : M_UBATCH, e + (long)i * M_DIM);
        m_init(&ctx);
        rc = m_eval(&ctx, ids, n_prompt, l1);
        m_init(&ctx);
        if (rc != 0 || m_eval_embd(&ctx, e, n_prompt, l2) != 0 || memcmp(l1, l2, sizeof l1) != 0) {
            fprintf(stderr, "m_eval_embd: logits differ from m_eval\n");
            return 1;
        }
        fprintf(stderr, "m_eval_embd: bit identical to m_eval on %d prompt tokens\n", n_prompt);
    }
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
