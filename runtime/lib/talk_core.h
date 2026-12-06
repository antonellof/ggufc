/* Realtime voice chat, the parts shared by the hosted demo (talk.c) and the kernel image
 * (platform.c): the voice activity detector, the clause splitter and cleaner, the system
 * turn. Freestanding: no libc, log10f only (libm hosted, rt.c on the image). */
#ifndef TALK_CORE_H
#define TALK_CORE_H

#define TALK_RATE 16000             /* microphone */
#define TALK_FRAME (TALK_RATE / 50) /* 20 ms */
#define TALK_MAX_GEN 200            /* answer tokens at most */
#define TALK_DEAF_MS 200            /* microphone ignored after the answer */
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
    long max_frames;  /* longest segment in frames (the recognizer's input limit) */
    int in_turn, run, silent;
    long start, first, last; /* turn: segment start, first and last voiced frame */
} vad_t;

static void vad_init(vad_t *v, long max_samples) {
    v->noise = 0.0;
    v->frame = 0;
    v->max_frames = max_samples / TALK_FRAME;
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
    return 10.0 * (double)log10f((float)(s + 1e-10));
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
        if (f - v->start + 1 >= v->max_frames - VAD_TAIL) {
            v->silent = VAD_HANG; /* longest segment: end the turn here */
            if (v->last - v->first + 1 >= VAD_MIN) return VAD_END;
            vad_reset(v);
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

/* Clause end in b[0 .. n): after . ! ? : ; followed by a space, at a newline, or at a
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

/* A clause as the TTS gets it: markdown marks dropped, spaces collapsed, into c (cap
 * bytes, NUL terminated); its length, or 0 when it has no letter or digit (not spoken). */
static int clause_clean(const char *s, int n, char *c, int cap) {
    int m = 0, letters = 0;
    for (int i = 0; i < n && m < cap - 1; i++) {
        char ch = s[i];
        if (ch == '*' || ch == '#' || ch == '`' || ch == '_') continue;
        if (ch == '\n' || ch == '\t' || ch == '\r') ch = ' ';
        if (ch == ' ' && (m == 0 || c[m - 1] == ' ')) continue;
        letters += (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9');
        c[m++] = ch;
    }
    while (m > 0 && c[m - 1] == ' ') m--;
    c[m] = 0;
    return letters ? m : 0;
}

#endif
