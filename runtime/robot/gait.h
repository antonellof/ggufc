/* A trot for a 12-joint quadruped with two equal leg links (Unitree Go2 geometry), as
 * fixed C: diagonal legs move together, each foot follows a stance line and a swing arc
 * and a sideways line (turning), and inverse kinematics turns the foot position into
 * hip, thigh and calf angles. To turn, each foot moves along the circle around the base
 * centre: left and right feet with different forward strides, front and rear feet
 * sideways in opposite directions. Walking speed and turning rate come in as commands and are
 * ramped; with both zero the robot stands. No model, no allocation, no state but the
 * struct. Needs sinf, sqrtf, acosf and atan2f. */
#ifndef M_GAIT_H
#define M_GAIT_H

#define GAIT_LINK 0.213f   /* thigh and calf length, m */
#define GAIT_HEIGHT 0.27f  /* hip above the foot while walking, m */
#define GAIT_PERIOD 0.30f  /* one step cycle, s */
#define GAIT_LIFT 0.08f    /* foot lift in swing, m */
#ifndef GAIT_HALF_W
#define GAIT_HALF_W 0.30f  /* turning: stride difference per rad/s, m (half the track width, tuned) */
#endif
#define GAIT_HIP_X 0.1934f /* hips ahead of (front) or behind (rear) the base centre, m */
#define GAIT_ACCEL 0.8f    /* command ramp, (m/s)/s and (rad/s)/s */
#define GAIT_KP 150.0f     /* joint stiffness, N m / rad */
#define GAIT_KD 3.0f       /* joint damping, N m s / rad */

typedef struct {
    float vx, yaw;   /* ramped commands */
    float phase;     /* 0 .. 1 */
    float drop;      /* rear hips lowered by this much (sitting), m */
} gait_t;

static void gait_init(gait_t *g) {
    g->vx = g->yaw = 0.0f;
    g->phase = 0.0f;
    g->drop = 0.0f;
}

static float gait_ramp(float v, float target, float step) {
    return target > v + step ? v + step : (target < v - step ? v - step : target);
}

/* foot at (x forward, y left, z down negative) from the hip -> hip, thigh and calf
 * angles; the hip's positive rotation swings the leg outward to the left, the thigh's
 * swings it backward, the knee bends backward (calf < 0) */
static void gait_ik3(float x, float y, float z, float *hip, float *thigh, float *calf);
static void gait_ik(float x, float z, float *thigh, float *calf) {
    const float l = GAIT_LINK;
    float d = sqrtf(x * x + z * z);
    if (d > 2.0f * l - 1e-4f) d = 2.0f * l - 1e-4f;
    float c = (2.0f * l * l - d * d) / (2.0f * l * l);
    c = c > 1.0f ? 1.0f : (c < -1.0f ? -1.0f : c);
    *calf = -(3.14159265f - acosf(c));
    *thigh = atan2f(-x, -z) - *calf * 0.5f; /* equal links: the foot bisects the knee angle */
}

static void gait_ik3(float x, float y, float z, float *hip, float *thigh, float *calf) {
    *hip = atan2f(y, -z);                       /* roll the leg plane toward the foot */
    gait_ik(x, -sqrtf(y * y + z * z), thigh, calf);
}

/* one control step of dt seconds with commands vx (m/s) and yaw (rad/s, positive = left),
 * the rear hips lowered by drop metres (ramped; 0.12 sits):
 * joint targets into q[12] (legs FL, FR, RL, RR; hip, thigh, calf) */
static void gait_step_sit(gait_t *g, float dt, float vx, float yaw, float drop, float q[12]) {
    static const float phase0[4] = {0.0f, 0.5f, 0.5f, 0.0f}; /* diagonal pairs */
    g->drop = gait_ramp(g->drop, drop, 0.25f * dt);
    static const float side[4] = {1.0f, -1.0f, 1.0f, -1.0f};  /* left +1 */
    static const float front[4] = {1.0f, 1.0f, -1.0f, -1.0f}; /* front +1 */
    g->vx = gait_ramp(g->vx, vx, GAIT_ACCEL * dt);
    g->yaw = gait_ramp(g->yaw, yaw, GAIT_ACCEL * dt);
    g->phase += dt / GAIT_PERIOD;
    g->phase -= (float)(int)g->phase;
    float amount = (g->vx < 0 ? -g->vx : g->vx) + (g->yaw < 0 ? -g->yaw : g->yaw) * GAIT_HALF_W;
    amount = amount / 0.1f > 1.0f ? 1.0f : amount / 0.1f; /* stand still at zero command */
    for (int k = 0; k < 4; k++) {
        float p = g->phase + phase0[k];
        p -= (float)(int)p;
        /* body motion over one stance: forward vx, and for the turn the velocity of
         * this foot's point on the circle (-yaw * hip_y, +yaw * hip_x) */
        const float stride = (g->vx - side[k] * g->yaw * GAIT_HALF_W) * GAIT_PERIOD * 0.5f;
        const float lateral = front[k] * g->yaw * GAIT_HIP_X * GAIT_PERIOD * 0.5f;
        float x, y, z;
        if (p < 0.5f) { /* stance: the foot moves against the body's motion */
            const float u = p / 0.5f;
            x = stride * 0.5f - stride * u;
            y = lateral * 0.5f - lateral * u;
            z = -GAIT_HEIGHT + (k >= 2 ? g->drop : 0.0f);
        } else { /* swing: back to the start through an arc */
            const float u = (p - 0.5f) / 0.5f;
            x = -stride * 0.5f + stride * u;
            y = -lateral * 0.5f + lateral * u;
            z = -GAIT_HEIGHT + (k >= 2 ? g->drop : 0.0f) + amount * GAIT_LIFT * sinf(3.14159265f * u);
        }
        gait_ik3(x, y, z, &q[3 * k], &q[3 * k + 1], &q[3 * k + 2]);
    }
}

#endif
