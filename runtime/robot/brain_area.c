/* The brain as an area of the blackboard: when the ears post what they heard
 * (BB_HEARD), describe the scene in words (BB_SCENE, BB_POSE), let the cortex
 * (cortex.h) choose an action and a reply, and post them: the action to BB_INTENT (the
 * legs act on it), the reply to BB_SAY (the voice speaks it). Returns when the body says
 * "body down". Included by the program that runs it, after model.h, which defines:
 *   BRAIN_PUTS(text)  print (the console), no newline added
 *   BRAIN_IDLE()      wait a little between polls; returns nonzero to give up
 *   BRAIN_NOW_US()    a clock in microseconds */
#include "cortex.h"

typedef struct {
    char *p;
    int n, cap;
} brain_buf;

static void brain_cat(brain_buf *b, const char *s) {
    while (*s && b->n + 1 < b->cap) b->p[b->n++] = *s++;
    b->p[b->n] = 0;
}

static void brain_num(brain_buf *b, unsigned long v) {
    char t[24];
    int k = 0;
    do t[k++] = (char)('0' + v % 10), v /= 10;
    while (v && k < 23);
    while (k && b->n + 1 < b->cap) b->p[b->n++] = t[--k];
    b->p[b->n] = 0;
}

/* "the red ball, 2.1 m ahead; the blue box, 3.4 m to the right; ..." */
static void brain_scene(const bb_scene *sc, const bb_pose *p, brain_buf *out) {
    const float w = p->quat[0], x = p->quat[1], y = p->quat[2], z = p->quat[3];
    const float yaw = atan2f(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
    for (uint32_t i = 0; i < sc->n && i < BB_OBJECTS; i++) {
        const char *nm = sc->obj[i].name;
        const float dx = sc->obj[i].x - p->pos[0], dy = sc->obj[i].y - p->pos[1];
        const float d = sqrtf(dx * dx + dy * dy);
        float a = atan2f(dy, dx) - yaw;
        while (a > 3.14159265f) a -= 6.2831853f;
        while (a < -3.14159265f) a += 6.2831853f;
        if (i) brain_cat(out, "; ");
        brain_cat(out, nm[0] == 'b' && nm[1] == 'a' ? "the red ball" : nm[0] == 'b' ? "the blue box" : nm[0] == 'p' ? "a person in a yellow shirt" : nm);
        brain_cat(out, ", ");
        brain_num(out, (unsigned long)d);
        brain_cat(out, ".");
        brain_num(out, (unsigned long)(d * 10.0f) % 10);
        brain_cat(out, a > 2.6f || a < -2.6f ? " m behind you" : a > 0.5f ? " m to your left" : a < -0.5f ? " m to your right" : " m ahead");
    }
    if (sc->n) brain_cat(out, ".");
}

static void brain_area(bb *b, m_ctx *c) {
    static char heard[BB_TEXT + 1], say[256], scene_line[512], line[BB_TEXT];
    static bb_scene scene;
    static bb_pose pose;
    static bb_event ev;
    uint64_t seen = 0, cnt, body_cursor = 0, lost = 0;
    BRAIN_PUTS("ready: waiting for the ears\n");
    for (;;) {
        while (bb_next(b, BB_BODY, &body_cursor, &ev, &lost))
            if (ev.len == 9 && ev.text[0] == 'b' && ev.text[5] == 'd') {
                BRAIN_PUTS("the body is down, stopping\n");
                return;
            }
        const int n = bb_get(b, BB_HEARD, heard, BB_TEXT, &cnt, 0, 0);
        if (n <= 0 || cnt == seen) {
            if (BRAIN_IDLE()) return;
            continue;
        }
        seen = cnt;
        heard[n] = 0;
        brain_buf sl = {scene_line, 0, (int)sizeof scene_line};
        scene_line[0] = 0;
        if (bb_get(b, BB_SCENE, &scene, sizeof scene, 0, 0, 0) == (int)sizeof scene &&
            bb_get(b, BB_POSE, &pose, sizeof pose, 0, 0, 0) == (int)sizeof pose)
            brain_scene(&scene, &pose, &sl);
        BRAIN_PUTS("heard \"");
        BRAIN_PUTS(heard);
        BRAIN_PUTS("\"\n");
        if (scene_line[0]) {
            BRAIN_PUTS("sees  ");
            BRAIN_PUTS(scene_line);
            BRAIN_PUTS("\n");
        }
        const uint64_t t0 = BRAIN_NOW_US();
        const int act = cx_decide(c, heard, scene_line, say, (int)sizeof say, 0);
        const uint64_t t1 = BRAIN_NOW_US();
        if (act < 0) {
            BRAIN_PUTS("cortex error\n");
            continue;
        }
        const char *name = cx_action_name[act];
        bb_put(b, BB_INTENT, name, (uint32_t)strlen(name), t1);
        bb_put(b, BB_SAY, say, (uint32_t)strlen(say), t1);
        brain_buf lb = {line, 0, (int)sizeof line};
        brain_cat(&lb, name);
        brain_cat(&lb, " | ");
        brain_cat(&lb, say);
        bb_emit(b, BB_CORTEX, BB_EV_NOTE, line, (uint32_t)(lb.n < BB_EVENT_TEXT ? lb.n : BB_EVENT_TEXT), t1);
        BRAIN_PUTS("does  \x1b[1;33m");
        BRAIN_PUTS(name);
        BRAIN_PUTS("\x1b[0m, says \"");
        BRAIN_PUTS(say);
        BRAIN_PUTS("\" (");
        lb.n = 0;
        brain_num(&lb, (unsigned long)((t1 - t0) / 1000));
        BRAIN_PUTS(line);
        BRAIN_PUTS(" ms)\n");
    }
}
