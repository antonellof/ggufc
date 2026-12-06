/* A stand-in for the motor area, on the host: reads the body's pose from the
 * blackboard, runs the trot (runtime/robot/gait.h) and writes joint targets, one answer
 * per pose step (a lockstep body waits for it). The walking commands follow a script:
 *   motor_host FILE "T:VX:YAW,T:VX:YAW,..." END
 * from time T (s) walk at VX (m/s) turning at YAW (rad/s); stop after END seconds. */
#define _DEFAULT_SOURCE
#define _DARWIN_C_SOURCE
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "../../runtime/platform/bb.h"
#include "../../runtime/robot/gait.h"

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: motor_host FILE SCRIPT END\n");
        return 2;
    }
    const int fd = open(argv[1], O_RDWR);
    const off_t n = fd < 0 ? 0 : lseek(fd, 0, SEEK_END);
    bb *b = n > 0 ? mmap(0, (size_t)n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
    if (b == MAP_FAILED || bb_check(b, (uint64_t)n) != 0) {
        fprintf(stderr, "motor_host: no blackboard in %s\n", argv[1]);
        return 1;
    }
    float st[64][3];
    int ns = 0;
    for (char *s = argv[2]; *s && ns < 64;) {
        if (sscanf(s, "%f:%f:%f", &st[ns][0], &st[ns][1], &st[ns][2]) == 3) ns++;
        s = strchr(s, ',');
        if (!s) break;
        s++;
    }
    const double end = atof(argv[3]);
    gait_t g;
    gait_init(&g);
    uint64_t seen = 0, last_step = 0;
    int seg = -1;
    bb_pose pose;
    bb_motion mo;
    double prev_t = 0;
    long idle = 0;
    for (;;) {
        uint64_t cnt;
        if (bb_get(b, BB_POSE, &pose, sizeof pose, &cnt, 0, 0) != (int)sizeof pose || cnt == seen) {
            usleep(50);
            if (++idle > 200000) { /* 10 s without a pose: the body is gone */
                fprintf(stderr, "motor_host: no pose for 10 s\n");
                return 1;
            }
            continue;
        }
        idle = 0;
        seen = cnt;
        if (pose.t >= end - 1e-6) break; /* the last pose (simulated time adds up in 2 ms steps) */
        int k = -1;
        for (int i = 0; i < ns; i++)
            if (pose.t >= st[i][0]) k = i;
        if (k != seg) {
            char t[96];
            const int len = snprintf(t, sizeof t, "walk %.2f m/s, turn %.2f rad/s", k >= 0 ? st[k][1] : 0.0, k >= 0 ? st[k][2] : 0.0);
            bb_emit(b, BB_MOTOR, BB_EV_DID, t, (uint32_t)len, (uint64_t)(pose.t * 1e6));
            seg = k;
        }
        const float dt = pose.step > last_step && pose.step > 0 ? (float)(pose.t - prev_t) : 0.02f;
        prev_t = pose.t;
        last_step = pose.step;
        memset(&mo, 0, sizeof mo);
        mo.for_step = pose.step;
        gait_step_sit(&g, dt > 0 ? dt : 0.02f, k >= 0 ? st[k][1] : 0.0f, k >= 0 ? st[k][2] : 0.0f, 0.0f, mo.q);
        for (int j = 0; j < BB_JOINTS; j++) {
            mo.kp[j] = GAIT_KP;
            mo.kd[j] = GAIT_KD;
        }
        bb_put(b, BB_MOTION, &mo, sizeof mo, (uint64_t)(pose.t * 1e6));
    }
    return 0;
}
