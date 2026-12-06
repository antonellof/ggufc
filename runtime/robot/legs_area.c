/* The legs as an area of the blackboard: for each new pose of the body, read the latest
 * intent and scene, run legs.h and answer with the joint targets (for_step = the pose's
 * step: a lockstep body waits for it). Returns when the body says "body down".
 * Included by the program that runs it, which defines:
 *   LEGS_SAY(text)  print one line (the console)
 *   LEGS_IDLE()     wait a little between polls; returns nonzero to give up */
#include "legs.h"

static void legs_area(bb *b) {
    static legs_t l;
    static bb_pose pose;
    static bb_scene scene;
    static bb_motion mo;
    static char intent[BB_TEXT + 1];
    static bb_event ev;
    uint64_t seen = 0, seen_intent = 0, body_cursor = 0, lost = 0, cnt;
    int have_scene = 0;
    const char *said;
    legs_init(&l);
    LEGS_SAY("standing by, waiting for the body");
    for (;;) {
        while (bb_next(b, BB_BODY, &body_cursor, &ev, &lost))
            if (ev.len == 9 && legs_starts((const char *)ev.text, "body down")) {
                LEGS_SAY("the body is down, stopping");
                return;
            }
        if (bb_get(b, BB_POSE, &pose, sizeof pose, &cnt, 0, 0) != (int)sizeof pose || cnt == seen) {
            if (LEGS_IDLE()) return;
            continue;
        }
        seen = cnt;
        int n = bb_get(b, BB_INTENT, intent, BB_TEXT, &cnt, 0, 0);
        if (n > 0 && cnt != seen_intent) {
            seen_intent = cnt;
            intent[n] = 0;
            legs_intent(&l, intent, &pose, &said);
            if (said) {
                bb_emit(b, BB_MOTOR, BB_EV_DID, said, (uint32_t)strlen(said), (uint64_t)(pose.t * 1e6));
                LEGS_SAY(said);
            }
        }
        if (bb_get(b, BB_SCENE, &scene, sizeof scene, &cnt, 0, 0) == (int)sizeof scene) have_scene = 1;
        memset(&mo, 0, sizeof mo);
        mo.for_step = pose.step;
        legs_step(&l, &pose, have_scene ? &scene : 0, 0.02f, mo.q, &said);
        for (int j = 0; j < BB_JOINTS; j++) {
            mo.kp[j] = GAIT_KP;
            mo.kd[j] = GAIT_KD;
        }
        bb_put(b, BB_MOTION, &mo, sizeof mo, (uint64_t)(pose.t * 1e6));
        if (said) {
            bb_emit(b, BB_MOTOR, BB_EV_DID, said, (uint32_t)strlen(said), (uint64_t)(pose.t * 1e6));
            LEGS_SAY(said);
        }
    }
}
