/* Driving demo: the two-tick runtime driving a simulated car. Included by
 * the hosted demo (main.c -J) and by the kernel image (platform.c, bootarg drive=), which
 * define before the include:
 *   static int drv_getc(void);                  next byte from the simulator, -1 at the end
 *   static void drv_write(const char *s, int n); bytes to the simulator (flushed per line)
 *   static uint64_t drv_now_us(void);           monotonic microseconds
 *   static uint32_t drv_load(const uint32_t *p);  load / store of a counter shared by
 *   static void drv_store(uint32_t *p, uint32_t v); the two cores (acquire / release)
 *   static void drv_pause(void);                 spin wait hint
 * and run drv_decider() on the model's core 0 and drv_run() on another core.
 *
 * Simulator protocol, one ASCII line per message:
 *   sim -> car  L <ticks>              lockstep: a frame posted at tick t is read at tick
 *                                      t + ticks exactly, waiting for it if needed (the
 *                                      recorded drives: replies depend only on the input);
 *                                      0 or absent: real time, read as soon as done
 *               T <tick> <speed mm/s> <lane offset mm> <heading error mrad> <stop line mm> [F]
 *                                      the 20 Hz sensor tick: odometry, the lane sensor,
 *                                      the map's distance to the next stop line (-1: none
 *                                      within 100 m); F: a new camera frame is in the frame
 *                                      buffer (only after a request)
 *               Q                      end of the drive
 *   car -> sim  READY <w> <h> <questions>
 *               V <tick> <verb> <steer mrad> <R|-> <reflex us>
 *                                      the reply to every T: GO, SLOW or STOP, the steering
 *                                      angle, R to ask for a frame, and the time from the
 *                                      end of the T line to this reply
 *               D <n> <frame tick> <decision us> <verb> <q>=<p> ... bits=<hex,...> why=<rule>
 *                                      a decision read by the reflex loop (n from 1), its
 *                                      answers (rounded and as float bits) and the verb the
 *                                      rule table picks then
 *               END <ticks> <decisions>
 * The reflex never waits for the model in real time: without a fresh decision it keeps
 * applying the last one, and after DRV_STALE ticks without one it stops (the safe
 * default verb). The verb is chosen again on every tick: the perception flags change
 * with decisions, the stop line distance with every tick. */

#define DRV_NQ 6
#define DRV_STALE 40 /* ticks (2 s at 20 Hz) */

static const char *const drv_name[DRV_NQ] = {"car", "person", "red", "green", "left", "right"};
static const char *const drv_question[DRV_NQ] = {
    "Is there a car on the road directly ahead?", "Is there a person standing on the road ahead?",
    "Is the traffic light red?", "Is the traffic light green?",
    "Does the road curve to the left ahead?", "Does the road curve to the right ahead?",
};

enum { DRV_GO, DRV_SLOW, DRV_STOP };
static const char *const drv_verb[3] = {"GO", "SLOW", "STOP"};

/* Perception flags: question q's flag turns on at p >= on[q] and off at p < off[q]
 * (hysteresis against answers that flicker between frames). */
static const float drv_on[DRV_NQ] = {0.60f, 0.55f, 0.60f, 0.60f, 0.65f, 0.65f};
static const float drv_off[DRV_NQ] = {0.40f, 0.35f, 0.40f, 0.40f, 0.45f, 0.45f};

/* The rule table: a rule applies when its question's flag is on, its answer beats the
 * answer to `unless` (if >= 0), and the map's next stop line is within stop_mm (if > 0);
 * the strongest verb of the rules that apply wins (the first one on a tie). The
 * vision model says what the light shows, the map says where to stop. */
typedef struct {
    int q, unless;
    int32_t stop_mm;
    int verb;
    const char *why;
} drv_rule;

static const drv_rule drv_rules[] = {
    {1, -1, 0, DRV_STOP, "person"},
    {0, -1, 0, DRV_STOP, "car_ahead"},
    {2, 3, 11000, DRV_STOP, "red_light"},
    {2, 3, 40000, DRV_SLOW, "red_light_ahead"},
    {4, -1, 0, DRV_SLOW, "curve"},
    {5, -1, 0, DRV_SLOW, "curve"},
};
#define DRV_NRULES ((int)(sizeof drv_rules / sizeof drv_rules[0]))

static int drv_policy(const int *on, const float *p, int64_t stop_mm, const char **why) {
    int verb = DRV_GO, i;
    *why = "clear";
    for (i = 0; i < DRV_NRULES; i++) {
        const drv_rule *r = &drv_rules[i];
        if (!on[r->q] || (r->unless >= 0 && p[r->q] <= p[r->unless]) || (r->stop_mm > 0 && (stop_mm < 0 || stop_mm > r->stop_mm))) continue;
        if (r->verb > verb) {
            verb = r->verb;
            *why = r->why;
        }
    }
    return verb;
}

static m_tick drv_tick;
static uint32_t drv_quit;         /* reflex -> decider: stop */
static uint32_t drv_timed;        /* decider -> reflex: decisions with their time below */
static uint64_t drv_dec_us[256];  /* decision n's duration at [n & 255] */

/* The model's core 0: run posted decisions until the drive ends. */
static void drv_decider(m_ctx *c, m_see *s) {
    uint32_t n = 0;
    for (;;) {
        const uint64_t t0 = drv_now_us();
        if (m_tick_step(c, s, &drv_tick)) {
            drv_dec_us[n & 255u] = drv_now_us() - t0;
            drv_store(&drv_timed, ++n);
        } else if (drv_load(&drv_quit)) {
            return;
        } else {
            drv_pause();
        }
    }
}

/* ---- output ---- */
static char drv_out[512];
static int drv_len;

static void drv_s(const char *s) {
    while (*s && drv_len < (int)sizeof drv_out - 1) drv_out[drv_len++] = *s++;
}

static void drv_u(uint64_t v) {
    char b[21];
    int i = 20;
    b[i] = 0;
    do {
        b[--i] = (char)('0' + v % 10u);
        v /= 10u;
    } while (v);
    drv_s(b + i);
}

static void drv_i(int64_t v) {
    if (v < 0) {
        drv_s("-");
        drv_u((uint64_t)(-v));
    } else {
        drv_u((uint64_t)v);
    }
}

static void drv_p(float p) { /* 0.000 .. 1.000 */
    int m = (int)(p * 1000.0f + 0.5f);
    char b[6];
    if (m < 0) m = 0;
    if (m > 1000) m = 1000;
    b[0] = (char)('0' + m / 1000);
    b[1] = '.';
    b[2] = (char)('0' + m / 100 % 10);
    b[3] = (char)('0' + m / 10 % 10);
    b[4] = (char)('0' + m % 10);
    b[5] = 0;
    drv_s(b);
}

static void drv_hex(float f) {
    union {
        float f;
        uint32_t u;
    } x;
    char b[9];
    x.f = f;
    for (int i = 0; i < 8; i++) b[i] = "0123456789abcdef"[(x.u >> (28 - 4 * i)) & 15u];
    b[8] = 0;
    drv_s(b);
}

static void drv_line(void) {
    drv_out[drv_len++] = '\n';
    drv_write(drv_out, drv_len);
    drv_len = 0;
}

/* ---- input ---- */
static const char *drv_num(const char *s, int64_t *v) {
    int neg = 0;
    *v = 0;
    while (*s == ' ') s++;
    if (*s == '-') {
        neg = 1;
        s++;
    }
    while (*s >= '0' && *s <= '9') *v = *v * 10 + (*s++ - '0');
    if (neg) *v = -*v;
    return s;
}

/* One line into buf (without the newline); its length, or -1 at the end of input. */
static int drv_read(char *buf, int max) {
    int n = 0, ch;
    while ((ch = drv_getc()) != '\n') {
        if (ch < 0) return -1;
        if (ch != '\r' && n + 1 < max) buf[n++] = (char)ch;
    }
    buf[n] = 0;
    return n;
}

/* The reflex loop: answers every sensor tick at once. rgb: the frame buffer the
 * simulator writes before a T line with F. */
static void drv_run(const uint8_t *rgb) {
    static char line[128];
    float p[M_TICK_Q] = {0};
    int on[DRV_NQ] = {0};
    int verb = DRV_STOP, have = 0, i;
    const char *why = "no_decision";
    int64_t lock = 0, tick = 0;
    int64_t post_tick = -1, last_tick = -1000000; /* frame in flight, last decision's frame */
    uint32_t seen = 0, posted = 0, ticks = 0;
    drv_tick.nq = DRV_NQ;
    for (i = 0; i < DRV_NQ; i++) drv_tick.q[i] = drv_question[i];
    drv_s("READY ");
    drv_u(M_SEE_W);
    drv_s(" ");
    drv_u(M_SEE_H);
    drv_s(" ");
    drv_u(DRV_NQ);
    drv_line();
    for (;;) {
        int64_t speed, offset, heading, stop_mm, steer;
        uint64_t t_in;
        const char *s;
        int want, frame;
        if (drv_read(line, (int)sizeof line) < 0 || line[0] == 'Q') break;
        if (line[0] == 'L') {
            drv_num(line + 1, &lock);
            continue;
        }
        if (line[0] != 'T') continue;
        t_in = drv_now_us();
        s = drv_num(line + 1, &tick);
        s = drv_num(s, &speed);
        s = drv_num(s, &offset);
        s = drv_num(s, &heading);
        s = drv_num(s, &stop_mm);
        while (*s == ' ') s++;
        frame = *s == 'F';
        ticks++;
        (void)speed;
        if (frame && m_tick_post(&drv_tick, rgb, (uint32_t)tick)) {
            posted++;
            post_tick = tick;
        }
        /* a finished decision: in lockstep only at its fixed tick (waiting for it) */
        if (post_tick >= 0 && lock > 0 && tick == post_tick + lock)
            while (drv_load(&drv_timed) != posted) drv_pause();
        if (post_tick >= 0 && (lock == 0 || tick >= post_tick + lock) && drv_load(&drv_timed) == posted && seen != posted) {
            uint32_t ft;
            int err;
            seen = m_tick_read(&drv_tick, p, &ft, &err);
            post_tick = -1;
            if (err == 0) {
                have = 1;
                last_tick = (int64_t)ft;
                for (i = 0; i < DRV_NQ; i++) on[i] = on[i] ? p[i] >= drv_off[i] : p[i] >= drv_on[i];
                verb = drv_policy(on, p, stop_mm, &why);
            } else {
                verb = DRV_STOP;
                why = "model_error";
            }
            drv_s("D ");
            drv_u(seen);
            drv_s(" ");
            drv_u(ft);
            drv_s(" ");
            drv_u(drv_dec_us[(seen - 1u) & 255u]);
            drv_s(" ");
            drv_s(drv_verb[verb]);
            for (i = 0; i < DRV_NQ; i++) {
                drv_s(" ");
                drv_s(drv_name[i]);
                drv_s("=");
                drv_p(p[i]);
            }
            drv_s(" bits=");
            for (i = 0; i < DRV_NQ; i++) {
                if (i) drv_s(",");
                drv_hex(p[i]);
            }
            drv_s(" why=");
            drv_s(why);
            drv_line();
        }
        if (!have || tick - last_tick > DRV_STALE) {
            verb = DRV_STOP;
            why = have ? "stale" : "no_decision";
        } else {
            verb = drv_policy(on, p, stop_mm, &why);
        }
        /* lane keeping on the lane sensor: proportional on offset and heading */
        steer = -(offset * 300 / 1000 + heading * 1000 / 1000);
        if (steer > 500) steer = 500;
        if (steer < -500) steer = -500;
        want = post_tick < 0 && drv_load(&drv_timed) == posted && (lock == 0 || tick >= last_tick + lock);
        drv_s("V ");
        drv_i(tick);
        drv_s(" ");
        drv_s(drv_verb[verb]);
        drv_s(" ");
        drv_i(steer);
        drv_s(want ? " R " : " - ");
        drv_u(drv_now_us() - t_in);
        drv_line();
    }
    drv_store(&drv_quit, 1u);
    drv_s("END ");
    drv_u(ticks);
    drv_s(" ");
    drv_u(seen);
    drv_line();
}
