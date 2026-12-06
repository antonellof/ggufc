/* The legs: turn an intent ("FETCH BALL", "STOP", ...) into walking commands for the
 * trot (gait.h), from the body's pose and the scene (where the ball, the box and the
 * person are). Fixed C: no model, no allocation; the same code runs hosted and as an
 * image area. Needs sinf, sqrtf, acosf, atan2f (rt.c on the image). */
#ifndef M_LEGS_H
#define M_LEGS_H

#include "gait.h"

enum { LG_STAND, LG_GOTO, LG_TURN, LG_SIT };

typedef struct {
    gait_t g;
    int mode;
    char target[16];  /* scene object name, or "home" */
    float stop;       /* arrive within this distance, m */
    float yaw_goal;   /* LG_TURN */
    float home_x, home_y;
    int have_home;
} legs_t;

static void legs_init(legs_t *l) {
    gait_init(&l->g);
    l->mode = LG_STAND;
    l->target[0] = 0;
    l->stop = 0.0f;
    l->yaw_goal = 0.0f;
    l->home_x = l->home_y = 0.0f;
    l->have_home = 0;
}

static int legs_streq(const char *a, const char *b) {
    while (*a && *a == *b) a++, b++;
    return *a == *b;
}

static int legs_starts(const char *s, const char *p) {
    while (*p && *s == *p) s++, p++;
    return !*p;
}

static float legs_yaw(const bb_pose *p) {
    const float w = p->quat[0], x = p->quat[1], y = p->quat[2], z = p->quat[3];
    return atan2f(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
}

static float legs_wrap(float a) {
    while (a > 3.14159265f) a -= 6.2831853f;
    while (a < -3.14159265f) a += 6.2831853f;
    return a;
}

static float legs_clamp(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

static void legs_copy(char *d, const char *s, int cap) {
    int i = 0;
    while (s[i] && i + 1 < cap) d[i] = s[i], i++;
    d[i] = 0;
}

/* a new intent; *said gets what the legs do, for the console and the event ring */
static void legs_intent(legs_t *l, const char *intent, const bb_pose *p, const char **said) {
    if (legs_starts(intent, "FETCH BALL")) {
        legs_copy(l->target, "ball", 16), l->stop = 0.45f, l->mode = LG_GOTO, *said = "walking to the ball";
    } else if (legs_starts(intent, "GO BOX")) {
        legs_copy(l->target, "box", 16), l->stop = 0.60f, l->mode = LG_GOTO, *said = "walking to the box";
    } else if (legs_starts(intent, "GO PERSON")) {
        legs_copy(l->target, "person", 16), l->stop = 0.90f, l->mode = LG_GOTO, *said = "walking to the person";
    } else if (legs_starts(intent, "COME BACK")) {
        legs_copy(l->target, "home", 16), l->stop = 0.20f, l->mode = LG_GOTO, *said = "walking back to the start";
    } else if (legs_starts(intent, "STOP")) {
        l->mode = LG_STAND, *said = "stopped";
    } else if (legs_starts(intent, "TURN LEFT")) {
        l->yaw_goal = legs_wrap(legs_yaw(p) + 1.5707963f), l->mode = LG_TURN, *said = "turning left";
    } else if (legs_starts(intent, "TURN RIGHT")) {
        l->yaw_goal = legs_wrap(legs_yaw(p) - 1.5707963f), l->mode = LG_TURN, *said = "turning right";
    } else if (legs_starts(intent, "SIT")) {
        l->mode = LG_SIT, *said = "sitting";
    } else {
        *said = 0; /* NONE: keep doing what they do */
    }
}

/* one control step: joint targets into q[12]; *said gets a message when a goal is
 * reached (else 0) */
static void legs_step(legs_t *l, const bb_pose *p, const bb_scene *sc, float dt, float q[12], const char **said) {
    float vx = 0.0f, yaw = 0.0f, drop = 0.0f;
    *said = 0;
    if (!l->have_home) {
        l->home_x = p->pos[0], l->home_y = p->pos[1];
        l->have_home = 1;
    }
    if (l->mode == LG_GOTO) {
        float tx = 0.0f, ty = 0.0f;
        int found = 0;
        if (legs_streq(l->target, "home")) {
            tx = l->home_x, ty = l->home_y, found = 1;
        } else if (sc) {
            for (uint32_t i = 0; i < sc->n && i < BB_OBJECTS; i++)
                if (legs_streq(sc->obj[i].name, l->target)) tx = sc->obj[i].x, ty = sc->obj[i].y, found = 1;
        }
        if (!found) {
            l->mode = LG_STAND, *said = "cannot see it";
        } else {
            const float dx = tx - p->pos[0], dy = ty - p->pos[1];
            const float dist = sqrtf(dx * dx + dy * dy);
            const float err = legs_wrap(atan2f(dy, dx) - legs_yaw(p));
            if (dist < l->stop) {
                l->mode = LG_STAND;
                *said = legs_streq(l->target, "ball") ? "reached the ball" : legs_streq(l->target, "box") ? "reached the box"
                        : legs_streq(l->target, "person") ? "reached the person" : "back at the start";
            } else {
                const float e = err < 0 ? -err : err;
                yaw = legs_clamp(1.6f * err, -0.8f, 0.8f);
                vx = e < 0.6f ? legs_clamp(0.8f * (dist - l->stop) + 0.25f, 0.25f, 0.7f) * (1.0f - e) : 0.0f;
            }
        }
    } else if (l->mode == LG_TURN) {
        const float err = legs_wrap(l->yaw_goal - legs_yaw(p));
        if ((err < 0 ? -err : err) < 0.08f) {
            l->mode = LG_STAND, *said = "turned";
        } else {
            yaw = legs_clamp(2.0f * err, -0.8f, 0.8f);
        }
    } else if (l->mode == LG_SIT) {
        drop = 0.12f;
    }
    gait_step_sit(&l->g, dt, vx, yaw, drop, q);
}

#endif
