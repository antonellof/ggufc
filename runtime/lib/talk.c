/* Realtime voice chat for a voice agent build (speech recognizer + chat model + TTS
 * model): included by main.c, hosted only. Half duplex streaming turns:
 *
 *   microphone -> capture ring -> voice activity detector (20 ms frames)
 *     silence after speech: the segment is transcribed at once, while the detector
 *     still waits to be sure the turn is over (a speculation, dropped if speech resumes)
 *   turn over -> transcript -> chat model, streamed -> clauses -> TTS thread
 *     -> playback ring -> player thread (real time clock) -> speaker
 *
 * The microphone is ignored while the answer plays and for TALK_DEAF_MS after it (no
 * echo cancellation). The microphone and the speaker are commands joined by pipes:
 * $GGUFC_MIC writes 16 kHz mono float32 to stdout, $GGUFC_SPK reads 32 kHz mono
 * float32 from stdin (defaults: ffmpeg on macOS, arecord / aplay elsewhere).
 *
 *   model -R                    talk through the microphone and the speaker
 *   model -R in.f32 out.f32     test: in.f32 (16 kHz float32) is the microphone, paced
 *                               in real time, then silence; out.f32 receives everything
 *                               the speaker would play (32 kHz float32, silence
 *                               included, on the same clock); one JSON line per turn on
 *                               stderr; $GGUFC_TALK_DUMP=<dir>: each turn's segment as
 *                               <dir>/turnNN.f32
 *   model -T in.f32             the detector alone, as fast as possible: one line per
 *                               turn, seconds: first voiced frame, end of the last
 *                               voiced frame, segment start, segment end (deterministic)
 */
#include <math.h>
#include <pthread.h>

#define TALK_RATE LISTEN_RATE         /* microphone */
#define TALK_FRAME (TALK_RATE / 50)   /* 20 ms */
#define TALK_CAP (1L << 19)           /* capture ring, 32.8 s at 16 kHz */
#define TALK_PLAY (1L << 21)          /* playback ring, 65.5 s at 32 kHz */
#define TALK_TICK (SAY_RATE / 100)    /* player step, 10 ms */
#define TALK_DEAF_MS 200              /* microphone ignored after the answer */
#define TALK_MAX_GEN 200              /* answer tokens at most */
#define TALK_SYSTEM "You are a helpful voice assistant. Answer in one to three short spoken sentences. No lists, no markdown, no emojis."

/* ---- voice activity detector: pure, frame by frame ---- */
#define VAD_START 3        /* voiced frames that start a turn (60 ms) */
#define VAD_RESUME 2       /* voiced frames that resume a turn after silence */
#define VAD_TAIL 10        /* silent frames after the last voiced one kept in the segment */
#define VAD_HANG 20        /* silent frames that end a turn (400 ms) */
#define VAD_PRE 15         /* frames kept before the start (300 ms) */
#define VAD_MIN 15         /* shortest turn, first to last voiced frame (300 ms) */
#define VAD_ABOVE 12.0     /* dB over the noise floor that start a turn */
#define VAD_HOLD 6.0       /* dB over the noise floor that keep a turn going (hysteresis) */
#define VAD_FLOOR -50.0    /* dBFS: quieter frames never start a turn */

enum { VAD_NONE, VAD_SPEC, VAD_END };

typedef struct {
    double noise;     /* noise floor, dBFS */
    long frame;       /* frames seen */
    int in_turn, run, silent;
    long start, first, last; /* turn: segment start, first and last voiced frame */
} vad_t;

static void vad_init(vad_t *v) {
    v->noise = 0.0;
    v->frame = 0;
    v->in_turn = v->run = v->silent = 0;
    v->start = v->first = v->last = 0;
}

/* new turn search from the current frame (the noise floor is kept) */
static void vad_reset(vad_t *v) {
    v->in_turn = v->run = v->silent = 0;
}

static double vad_db(const float *x) {
    double s = 0.0;
    for (int i = 0; i < TALK_FRAME; i++) s += (double)x[i] * (double)x[i];
    s /= TALK_FRAME;
    return 10.0 * log10(s + 1e-10);
}

/* One frame: VAD_SPEC when the segment is complete enough to transcribe (VAD_TAIL silent
 * frames after the last voiced one), VAD_END when the turn is over (VAD_HANG silent
 * frames); the segment is frames start .. last + VAD_TAIL. */
static int vad_push(vad_t *v, const float *x) {
    const double e = vad_db(x);
    const long f = v->frame++;
    if (f == 0) v->noise = e;
    const double above = v->in_turn ? VAD_HOLD : VAD_ABOVE, floor = v->in_turn ? VAD_FLOOR - (VAD_ABOVE - VAD_HOLD) : VAD_FLOOR;
    const double thr = v->noise + above > floor ? v->noise + above : floor;
    const int voiced = e > thr;
    if (!v->in_turn) {
        /* the floor follows quiet frames quickly and loud ones slowly */
        if (!voiced) v->noise += (e < v->noise ? 0.3 : 0.02) * (e - v->noise);
        v->run = voiced ? v->run + 1 : 0;
        if (v->run == VAD_START) {
            v->in_turn = 1;
            v->first = f - VAD_START + 1;
            v->start = v->first - VAD_PRE > 0 ? v->first - VAD_PRE : 0;
            v->last = f;
            v->silent = v->run = 0;
        }
        return VAD_NONE;
    }
    if (voiced) {
        v->run++;
        if (v->silent == 0 || v->run >= VAD_RESUME) {
            v->last = f;
            v->silent = 0;
        }
        if ((f - v->start + 1) * TALK_FRAME >= LISTEN_MAX_SAMPLES - VAD_TAIL * TALK_FRAME) {
            v->silent = VAD_HANG; /* longest segment: end the turn here */
            return v->last - v->first + 1 >= VAD_MIN ? VAD_END : (vad_reset(v), VAD_NONE);
        }
        return VAD_NONE;
    }
    v->run = 0;
    v->silent = (int)(f - v->last);
    if (v->silent == VAD_TAIL && v->last - v->first + 1 >= VAD_MIN) return VAD_SPEC;
    if (v->silent >= VAD_HANG) {
        if (v->last - v->first + 1 >= VAD_MIN) return VAD_END;
        vad_reset(v); /* too short: a click or a cough */
    }
    return VAD_NONE;
}

/* -T: the detector over a file, as fast as possible */
static int run_vad(const char *path) {
    static float x[TALK_FRAME];
    FILE *f = fopen(path, "rb");
    vad_t v;
    long n = 0;
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    vad_init(&v);
    for (;;) {
        const size_t k = fread(x, sizeof(float), TALK_FRAME, f);
        if (k == 0) {
            if (n++ > VAD_HANG + 1) break; /* trailing silence ends the last turn */
            memset(x, 0, sizeof x);
        } else if (k < TALK_FRAME) {
            memset(x + k, 0, (TALK_FRAME - k) * sizeof(float));
        }
        if (vad_push(&v, x) == VAD_END) {
            printf("%.3f %.3f %.3f %.3f\n", (double)v.first * TALK_FRAME / TALK_RATE, (double)(v.last + 1) * TALK_FRAME / TALK_RATE,
                   (double)v.start * TALK_FRAME / TALK_RATE, (double)(v.last + 1 + VAD_TAIL) * TALK_FRAME / TALK_RATE);
            vad_reset(&v);
        }
    }
    fclose(f);
    return 0;
}

/* ---- shared state ---- */
static pthread_mutex_t talk_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t talk_cv = PTHREAD_COND_INITIALIZER;
static int talk_stop;
static int talk_busy; /* a turn is being answered: a test file waits, as a person would */
static double talk_t0; /* stream clock origin, ms */

static void talk_sleep_until(double t_ms) {
    const double d = t_ms - now_ms();
    if (d > 0) {
        struct timespec ts;
        ts.tv_sec = (time_t)(d / 1e3);
        ts.tv_nsec = (long)((d - (double)ts.tv_sec * 1e3) * 1e6);
        nanosleep(&ts, NULL);
    }
}

/* capture */
static float cap[TALK_CAP];
static long cap_w; /* samples written */
static FILE *mic;
static int mic_paced, mic_eof;

static void *mic_thread(void *arg) {
    static float buf[TALK_FRAME];
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&talk_mu);
        const int wait = mic_paced && talk_busy;
        pthread_mutex_unlock(&talk_mu);
        size_t k = mic_eof || wait ? 0 : fread(buf, sizeof(float), TALK_FRAME, mic);
        if (wait) {
            memset(buf, 0, sizeof buf);
        } else if (k < TALK_FRAME) {
            if (!mic_paced) { /* the microphone stopped */
                pthread_mutex_lock(&talk_mu);
                talk_stop = 1;
                pthread_cond_broadcast(&talk_cv);
                pthread_mutex_unlock(&talk_mu);
                return NULL;
            }
            mic_eof = 1; /* a test file: silence after it */
            memset(buf + k, 0, (TALK_FRAME - k) * sizeof(float));
        }
        if (mic_paced) talk_sleep_until(talk_t0 + (double)(cap_w + TALK_FRAME) * 1e3 / TALK_RATE);
        pthread_mutex_lock(&talk_mu);
        for (int i = 0; i < TALK_FRAME; i++) cap[(cap_w + i) & (TALK_CAP - 1)] = buf[i];
        cap_w += TALK_FRAME;
        pthread_cond_broadcast(&talk_cv);
        const int stop = talk_stop;
        pthread_mutex_unlock(&talk_mu);
        if (stop) return NULL;
    }
}

/* playback */
static float play[TALK_PLAY];
static long play_w, play_r;   /* samples queued, samples played */
static long play_first;       /* index of the first sample of the answer, -1 before it */
static int play_active;       /* an answer is being spoken (not all of it queued yet) */
static long play_underruns;
static FILE *spk;

static void *spk_thread(void *arg) {
    static float buf[TALK_TICK];
    long t = 0; /* samples sent */
    (void)arg;
    for (;;) {
        talk_sleep_until(talk_t0 + (double)(t + TALK_TICK) * 1e3 / SAY_RATE);
        pthread_mutex_lock(&talk_mu);
        int n = 0;
        while (n < TALK_TICK && play_r < play_w) buf[n++] = play[play_r++ & (TALK_PLAY - 1)];
        if (n < TALK_TICK && play_active && play_first >= 0) play_underruns++;
        if (n > 0 && play_first < 0) play_first = t; /* stream index of the first sample */
        pthread_cond_broadcast(&talk_cv);
        const int stop = talk_stop;
        pthread_mutex_unlock(&talk_mu);
        for (int i = n; i < TALK_TICK; i++) buf[i] = 0.0f;
        if (fwrite(buf, sizeof(float), TALK_TICK, spk) != TALK_TICK) return NULL;
        fflush(spk);
        t += TALK_TICK;
        if (stop) return NULL;
    }
}

/* speech recognition, one job at a time */
static float asr_pcm[LISTEN_MAX_SAMPLES];
static char asr_text[2048];
static int32_t asr_ids[512];
static long asr_job_a, asr_job_b;   /* requested segment, samples [a, b) */
static long asr_done_a, asr_done_b; /* segment of the result */
static int asr_busy, asr_req, asr_len, asr_nids;
static double asr_ms;

static void *asr_thread(void *arg) {
    (void)arg;
    pthread_mutex_lock(&talk_mu);
    for (;;) {
        while (!asr_req && !talk_stop) pthread_cond_wait(&talk_cv, &talk_mu);
        if (talk_stop) break;
        const long a = asr_job_a, b = asr_job_b;
        asr_req = 0;
        asr_busy = 1;
        for (long i = a; i < b; i++) asr_pcm[i - a] = cap[i & (TALK_CAP - 1)];
        pthread_mutex_unlock(&talk_mu);
        static char text[2048];
        const int32_t *g;
        const double t = now_ms();
        const int len = listen_text(asr_pcm, (int)(b - a), text, (int)sizeof text);
        const double ms = now_ms() - t;
        int ng = listen_ids(&g);
        if (ng > (int)(sizeof asr_ids / sizeof asr_ids[0])) ng = (int)(sizeof asr_ids / sizeof asr_ids[0]);
        pthread_mutex_lock(&talk_mu);
        memcpy(asr_text, text, sizeof text);
        memcpy(asr_ids, g, (size_t)ng * sizeof g[0]);
        asr_nids = ng;
        asr_len = len;
        asr_ms = ms;
        asr_done_a = a;
        asr_done_b = b;
        asr_busy = 0;
        pthread_cond_broadcast(&talk_cv);
    }
    pthread_mutex_unlock(&talk_mu);
    return NULL;
}

/* caller holds talk_mu */
static void asr_request(long a, long b) {
    asr_job_a = a;
    asr_job_b = b;
    asr_req = 1;
    pthread_cond_broadcast(&talk_cv);
}

/* text to speech: clauses in a queue, spoken in order into the playback ring */
#define TALK_Q 64
static char tts_q[TALK_Q][512];
static int tts_qh, tts_qt, tts_end; /* head, tail, no more clauses this answer */
static int tts_idle = 1;
static double tts_first_ms; /* first samples of the answer queued, stream clock */

static void *tts_thread(void *arg) {
    static float pcm[SAY_MAX_PCM];
    static char text[512];
    (void)arg;
    pthread_mutex_lock(&talk_mu);
    for (;;) {
        while (tts_qh == tts_qt && !talk_stop) {
            if (tts_end) {
                tts_idle = 1;
                play_active = 0;
                pthread_cond_broadcast(&talk_cv);
            }
            pthread_cond_wait(&talk_cv, &talk_mu);
        }
        if (talk_stop) break;
        tts_idle = 0;
        memcpy(text, tts_q[tts_qh % TALK_Q], sizeof text);
        tts_qh++;
        pthread_mutex_unlock(&talk_mu);
        int done = 0;
        if (say_begin(text) != 0) done = 1;
        while (!done) {
            const int k = say_step(pcm, SAY_MAX_PCM, &done);
            if (k < 0) break;
            pthread_mutex_lock(&talk_mu);
            while (play_w + k - play_r > TALK_PLAY && !talk_stop) pthread_cond_wait(&talk_cv, &talk_mu);
            for (int i = 0; i < k; i++) play[(play_w + i) & (TALK_PLAY - 1)] = pcm[i];
            play_w += k;
            if (done && tts_qh == tts_qt && tts_end) play_active = 0; /* the answer's last samples */
            if (k > 0 && tts_first_ms < 0) tts_first_ms = now_ms() - talk_t0;
            pthread_mutex_unlock(&talk_mu);
        }
        pthread_mutex_lock(&talk_mu);
    }
    pthread_mutex_unlock(&talk_mu);
    return NULL;
}

/* A clause for the TTS: markdown marks dropped, spaces collapsed; spoken only if it has
 * a letter or a digit. Prints it (tests speak each clause alone and compare). */
static void tts_push(const char *s, int n, FILE *log, int first) {
    static char c[512];
    int m = 0, letters = 0;
    for (int i = 0; i < n && m < (int)sizeof c - 1; i++) {
        char ch = s[i];
        if (ch == '*' || ch == '#' || ch == '`' || ch == '_') continue;
        if (ch == '\n' || ch == '\t' || ch == '\r') ch = ' ';
        if (ch == ' ' && (m == 0 || c[m - 1] == ' ')) continue;
        letters += (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9');
        c[m++] = ch;
    }
    while (m > 0 && c[m - 1] == ' ') m--;
    c[m] = 0;
    if (!letters) return;
    if (log) {
        fprintf(log, "%s\"", first ? "" : ", ");
        for (int i = 0; i < m; i++) {
            if (c[i] == '"' || c[i] == '\\') fputc('\\', log);
            fputc(c[i], log);
        }
        fputc('"', log);
    }
    pthread_mutex_lock(&talk_mu);
    while (tts_qt - tts_qh >= TALK_Q && !talk_stop) pthread_cond_wait(&talk_cv, &talk_mu);
    memcpy(tts_q[tts_qt % TALK_Q], c, (size_t)m + 1);
    tts_qt++;
    pthread_cond_broadcast(&talk_cv);
    pthread_mutex_unlock(&talk_mu);
}

/* Clause end in buf[0 .. n): after . ! ? : ; followed by a space, at a newline, or at a
 * comma followed by a space once the clause has 6 words; the length of the clause, else 0. */
static int clause_end(const char *b, int n) {
    int words = 0;
    for (int i = 0; i + 1 < n; i++) {
        if (b[i] == ' ' && i > 0 && b[i - 1] != ' ') words++;
        if (b[i] == '\n') return i + 1;
        if ((b[i] == '.' || b[i] == '!' || b[i] == '?' || b[i] == ':' || b[i] == ';') && b[i + 1] == ' ') return i + 1;
        if (b[i] == ',' && b[i + 1] == ' ' && words >= 6) return i + 1;
    }
    return n >= 400 ? n : 0; /* very long: cut */
}

static void json_str(FILE *f, const char *s) {
    fputc('"', f);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') fputc('\\', f);
        if ((unsigned char)*s < 0x20) fprintf(f, "\\u%04x", *s);
        else fputc(*s, f);
    }
    fputc('"', f);
}

/* ---- the loop ---- */
static int run_talk(const char *in_path, const char *out_path) {
    static float logits[M_VOCAB], x[TALK_FRAME];
    static char buf[4096], piece[256];
    static int32_t end_ids[16];
    static char cmd_mic[512], cmd_spk[512];
    const m_sample_cfg greedy = {0.0f, 1, 1.0f};
    const int test = in_path != NULL;
    const char *sys = getenv("GGUFC_SYSTEM");
    pthread_t tm, ts, ta, tt;
    vad_t v;
    long cap_r = 0, spec_a = -1, spec_b = -1;
    int conv = 0, turn = 0, dropped = 0;
    const int n_end = m_chat_prefix(M_ROLE_END, end_ids, 16);
    if (!sys) sys = TALK_SYSTEM;
    if (n_end < 0) return 1;
    if (test) {
        mic = fopen(in_path, "rb");
        spk = fopen(out_path, "wb");
        mic_paced = 1;
    } else {
        const char *m = getenv("GGUFC_MIC"), *s = getenv("GGUFC_SPK");
#ifdef __APPLE__
        if (!m) m = "ffmpeg -loglevel error -f avfoundation -i :0 -ar 16000 -ac 1 -f f32le -";
        if (!s) s = "ffmpeg -loglevel error -f f32le -ar 32000 -ac 1 -i - -f audiotoolbox -";
#else
        if (!m) m = "arecord -q -f FLOAT_LE -r 16000 -c 1 -t raw";
        if (!s) s = "aplay -q -f FLOAT_LE -r 32000 -c 1 -t raw";
#endif
        snprintf(cmd_mic, sizeof cmd_mic, "%s", m);
        snprintf(cmd_spk, sizeof cmd_spk, "%s", s);
        mic = popen(cmd_mic, "r");
        spk = popen(cmd_spk, "w");
    }
    if (!mic || !spk) {
        fprintf(stderr, "cannot open the microphone or the speaker\n");
        return 1;
    }
    play_first = -1;
    tts_first_ms = -1;
    talk_t0 = now_ms();
    if (pthread_create(&tm, NULL, mic_thread, NULL) || pthread_create(&ts, NULL, spk_thread, NULL) || pthread_create(&ta, NULL, asr_thread, NULL) ||
        pthread_create(&tt, NULL, tts_thread, NULL)) {
        fprintf(stderr, "cannot start the threads\n");
        return 1;
    }
    if (!test) printf("talking: speak, pause to let it answer; Ctrl-C quits\n");
    fflush(stdout);
    vad_init(&v);
    for (;;) {
        /* next frame */
        pthread_mutex_lock(&talk_mu);
        while (cap_w < cap_r + TALK_FRAME && !talk_stop) pthread_cond_wait(&talk_cv, &talk_mu);
        if (talk_stop) {
            pthread_mutex_unlock(&talk_mu);
            break;
        }
        for (int i = 0; i < TALK_FRAME; i++) x[i] = cap[(cap_r + i) & (TALK_CAP - 1)];
        const int eof = mic_eof && cap_r >= cap_w - TALK_FRAME;
        pthread_mutex_unlock(&talk_mu);
        cap_r += TALK_FRAME;
        const long f0 = cap_r / TALK_FRAME - 1 - v.frame; /* frame index offset of v */
        const int ev = vad_push(&v, x);
        const long a = (v.start + f0) * TALK_FRAME, b = (v.last + f0 + 1 + VAD_TAIL) * TALK_FRAME;
        if (ev == VAD_SPEC) { /* transcribe now; if speech resumes, this is dropped */
            pthread_mutex_lock(&talk_mu);
            if (!asr_busy && !asr_req) {
                asr_request(a, b);
                spec_a = a;
                spec_b = b;
            }
            pthread_mutex_unlock(&talk_mu);
        }
        if (ev != VAD_END) {
            if (test && eof && !v.in_turn) break; /* input done and nothing pending */
            continue;
        }
        /* the turn is over: its transcript */
        const double t_end = now_ms() - talk_t0;
        pthread_mutex_lock(&talk_mu);
        talk_busy = 1;
        if (spec_b >= 0 && (spec_a != a || spec_b != b)) dropped++;
        while ((asr_busy || asr_req) && !talk_stop) pthread_cond_wait(&talk_cv, &talk_mu);
        if (asr_done_a != a || asr_done_b != b) {
            asr_request(a, b);
            while ((asr_busy || asr_req) && !talk_stop) pthread_cond_wait(&talk_cv, &talk_mu);
        }
        static char heard[2048];
        static int32_t heard_ids[512];
        const int hl = asr_len, nh = asr_nids;
        const double hms = asr_ms;
        memcpy(heard, asr_text, sizeof heard);
        memcpy(heard_ids, asr_ids, (size_t)nh * sizeof heard_ids[0]);
        if (asr_len <= 0) talk_busy = 0;
        if (test && getenv("GGUFC_TALK_DUMP")) { /* the segment, for the transcript check */
            static char path[1024];
            snprintf(path, sizeof path, "%s/turn%02d.f32", getenv("GGUFC_TALK_DUMP"), turn + 1);
            FILE *d = fopen(path, "wb");
            if (d) {
                fwrite(asr_pcm, sizeof(float), (size_t)(b - a), d);
                fclose(d);
            }
        }
        pthread_mutex_unlock(&talk_mu);
        spec_a = spec_b = -1;
        const double t_heard = now_ms() - talk_t0;
        turn++;
        if (hl <= 0) {
            if (!test) printf("[nothing heard]\n");
            vad_reset(&v);
            continue;
        }
        printf("> %s\n", heard);
        fflush(stdout);
        /* the answer, streamed into clauses */
        int n = 0, nb = 0, n_out = 0, nclause = 0;
        uint32_t rng = 1, crc = 0;
        double t_first_clause = -1;
        if (conv && (add(M_ROLE_USER, 0, &n) || add(-1, heard, &n) || add(M_ROLE_END, 0, &n) || add(M_ROLE_ASSISTANT, 0, &n) ||
                     ctx.pos + n + n_end + 16 > M_CTX)) {
            conv = 0;
            n = 0;
        }
        if (!conv) {
            if (build_chat(sys, heard, &n) < 0) {
                vad_reset(&v);
                continue;
            }
            m_init(&ctx);
        }
        pthread_mutex_lock(&talk_mu);
        tts_end = 0;
        tts_first_ms = -1;
        play_first = -1;
        play_active = 1;
        play_underruns = 0;
        pthread_mutex_unlock(&talk_mu);
        if (test) fprintf(stderr, "{\"turn\": %d, \"clauses\": [", turn);
        if (m_eval(&ctx, ids, n, logits) != 0) return 1;
        for (int i = 0; i < TALK_MAX_GEN && n + i < M_CTX; i++) {
            int32_t tok = m_sample(logits, &greedy, &rng);
            if (test) crc = crc32_update(crc, (const unsigned char *)logits, sizeof logits);
            ids[n + i] = tok;
            n_out++;
            if (tok == M_TOK_EOS || tok == M_TOK_EOT) break;
            const int k = m_detokenize(tok, piece, (int)sizeof piece);
            if (k > 0) {
                fwrite(piece, 1, (size_t)k, stdout);
                fflush(stdout);
                if (nb + k < (int)sizeof buf) {
                    memcpy(buf + nb, piece, (size_t)k);
                    nb += k;
                }
                int c;
                while ((c = clause_end(buf, nb)) > 0) {
                    if (t_first_clause < 0) t_first_clause = now_ms() - talk_t0;
                    tts_push(buf, c, test ? stderr : NULL, nclause++ == 0);
                    memmove(buf, buf + c, (size_t)(nb - c));
                    nb -= c;
                }
            }
            if (ctx.pos + 1 + n_end > M_CTX || m_eval(&ctx, &tok, 1, logits) != 0) break;
        }
        if (nb > 0) {
            if (t_first_clause < 0) t_first_clause = now_ms() - talk_t0;
            tts_push(buf, nb, test ? stderr : NULL, nclause++ == 0);
        }
        printf("\n");
        fflush(stdout);
        conv = ctx.pos + n_end <= M_CTX && m_eval(&ctx, end_ids, n_end, logits) == 0;
        /* wait until it is all spoken, plus the deaf time */
        pthread_mutex_lock(&talk_mu);
        tts_end = 1;
        pthread_cond_broadcast(&talk_cv);
        while (!(tts_idle && tts_qh == tts_qt && play_r >= play_w) && !talk_stop) pthread_cond_wait(&talk_cv, &talk_mu);
        const long first = play_first, under = play_underruns;
        const double ttsf = tts_first_ms;
        pthread_mutex_unlock(&talk_mu);
        talk_sleep_until(now_ms() + TALK_DEAF_MS);
        if (test) {
            const double vad_end_s = (double)(v.last + f0 + 1) * TALK_FRAME / TALK_RATE;
            fprintf(stderr, "], \"start_s\": %.3f, \"end_s\": %.3f, \"vad_end_s\": %.3f, \"heard\": ", (double)a / TALK_RATE, (double)b / TALK_RATE, vad_end_s);
            json_str(stderr, heard);
            fprintf(stderr, ", \"heard_ids\": [");
            for (int i = 0; i < nh; i++) fprintf(stderr, i ? ", %d" : "%d", (int)heard_ids[i]);
            fprintf(stderr, "], \"ids\": [");
            for (int i = 0; i < n_out; i++) fprintf(stderr, i ? ", %d" : "%d", (int)ids[n + i]);
            fprintf(stderr,
                    "], \"logits_crc32\": \"%08x\", \"first_audio_s\": %.3f, \"latency_ms\": %.1f, \"asr_ms\": %.1f, \"turn_end_ms\": %.1f, "
                    "\"heard_ms\": %.1f, \"first_clause_ms\": %.1f, \"first_tts_ms\": %.1f, \"dropped\": %d, \"underruns\": %ld}\n",
                    (unsigned)crc, (double)first / SAY_RATE, ((double)first / SAY_RATE - vad_end_s) * 1e3, hms, t_end, t_heard, t_first_clause, ttsf,
                    dropped, under);
        }
        dropped = 0;
        /* skip what the microphone heard meanwhile */
        pthread_mutex_lock(&talk_mu);
        cap_r = cap_w;
        talk_busy = 0;
        pthread_mutex_unlock(&talk_mu);
        vad_reset(&v);
    }
    pthread_mutex_lock(&talk_mu);
    talk_stop = 1;
    pthread_cond_broadcast(&talk_cv);
    pthread_mutex_unlock(&talk_mu);
    pthread_join(ts, NULL);
    pthread_join(ta, NULL);
    pthread_join(tt, NULL);
    if (test) {
        pthread_join(tm, NULL);
        fclose(mic);
        fclose(spk);
    }
    return 0;
}
