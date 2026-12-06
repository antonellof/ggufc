/* The blackboard: the memory several GGUFC programs share (one per brain area of a
 * robot: speech, cortex, vision, motor, plus the body). One fixed layout, no
 * allocation, no locks: kernel images in separate VMs and host processes map the same
 * bytes (a file shared by QEMU as guest RAM, or mmap on the host).
 *
 * Two kinds of storage:
 * - slots: the latest value of something (what was heard, the camera frame, the body
 *   pose). One writer each, any number of readers; a sequence counter makes a reader
 *   retry instead of seeing a half written value.
 * - rings: events in order (one ring per writer). The writer never waits; a reader keeps
 *   its own cursor and learns how many events it missed if it fell too far behind.
 *
 * Every field is little endian and naturally aligned, so arm64 guests and the host
 * agree on the bytes. Times are microseconds of the writer's own clock.
 * Header only; needs the GCC/clang __atomic builtins (platform layer). */
#ifndef M_BB_H
#define M_BB_H

#include <stddef.h>
#include <stdint.h>

#define BB_MAGIC 0x42424747u /* "GGBB" */
#define BB_VERSION 1u

/* writers: each slot and each ring has exactly one */
enum { BB_SPEECH, BB_CORTEX, BB_VISION, BB_MOTOR, BB_BODY, BB_AREAS };

/* slots */
enum {
    BB_HEARD,      /* speech: the last transcript */
    BB_SPEAKING,   /* speech: what is being said now ("" when quiet) */
    BB_SAY,        /* cortex: text to say (speech says each new value once) */
    BB_INTENT,     /* cortex: what the body should do, as text ("go to the ball") */
    BB_SCENE,      /* vision: facts about the last frame, one per line */
    BB_GAZE,       /* vision: where to look */
    BB_MOTION,     /* motor: joint targets the body executes (bb_motion) */
    BB_POSE,       /* body: its state (bb_pose) */
    BB_TEXT_SLOTS, /* slots above hold up to BB_TEXT bytes: text, or the structs below */
    BB_FRAME = BB_TEXT_SLOTS, /* body: the camera frame, RGB */
    BB_SLOTS
};

#define BB_TEXT 1024                  /* text slot payload bytes */
#define BB_FRAME_W 512
#define BB_FRAME_H 512
#define BB_FRAME_BYTES (BB_FRAME_W * BB_FRAME_H * 3)
#define BB_RING 256                   /* events per ring (power of two) */
#define BB_EVENT_TEXT 240             /* event payload bytes */

/* event kinds */
enum { BB_EV_NOTE, BB_EV_HEARD, BB_EV_SAID, BB_EV_SAW, BB_EV_DID, BB_EV_MEMORY, BB_EV_KINDS };

/* Binary values of two slots, between the motor area and the body. A quadruped with 12
 * joints, leg order front left, front right, rear left, rear right, and in each leg hip
 * (abduction), thigh, calf; angles in radians, as the robot's own low-level interface. */
#define BB_JOINTS 12

typedef struct { /* BB_POSE, written by the body every control step */
    uint64_t step;           /* control steps since the body started */
    double t;                /* simulated or measured seconds */
    float pos[3];            /* base position, m (world frame) */
    float quat[4];           /* base orientation w, x, y, z */
    float vel[3];            /* base linear velocity, m/s (world frame) */
    float gyro[3];           /* base angular velocity, rad/s (body frame) */
    float q[BB_JOINTS];      /* joint angles */
    float dq[BB_JOINTS];     /* joint velocities */
    float contact[4];        /* foot contact force, N */
    uint32_t fallen;         /* the base is on the ground */
    uint32_t pad;
} bb_pose;

typedef struct { /* BB_MOTION, written by the motor area */
    uint64_t for_step;       /* the pose step it answers (a lockstep body waits for it) */
    float q[BB_JOINTS];      /* joint targets */
    float kp[BB_JOINTS];     /* stiffness, N m / rad */
    float kd[BB_JOINTS];     /* damping, N m s / rad */
    float tau[BB_JOINTS];    /* feed-forward torque, N m */
} bb_motion;

typedef struct {
    uint32_t seq;  /* odd while being written */
    uint32_t len;  /* payload bytes */
    uint64_t t_us; /* when written */
    uint64_t n;    /* values written so far (a reader sees a new value when n changes) */
} bb_slot_hdr;

typedef struct {
    uint32_t seq;  /* odd while being written */
    uint32_t kind; /* BB_EV_* */
    uint64_t id;   /* the event's number in its ring, from 1 */
    uint64_t t_us;
    uint32_t len;
    uint32_t pad;
    char text[BB_EVENT_TEXT];
} bb_event;

typedef struct {
    uint64_t head; /* events written; event i is at i % BB_RING */
    uint64_t pad[7];
    bb_event ev[BB_RING];
} bb_ring;

typedef struct {
    uint32_t magic, version;
    uint64_t bytes;   /* sizeof (bb): both sides compiled with the same layout */
    uint64_t boot;    /* incremented by whoever initializes it */
    uint64_t pad[5];
    bb_slot_hdr hdr[BB_SLOTS];
    char text[BB_TEXT_SLOTS][BB_TEXT];
    bb_ring ring[BB_AREAS];
    unsigned char frame[BB_FRAME_BYTES];
} bb;

typedef char bb_event_is_8_byte_sized[sizeof(bb_event) % 8 == 0 ? 1 : -1];
typedef char bb_motion_fits[sizeof(bb_motion) <= BB_TEXT && sizeof(bb_pose) <= BB_TEXT ? 1 : -1];
#define BB_OBJECTS 8
typedef struct { /* BB_SCENE: what is where, world frame (x forward from the start, y left) */
    uint64_t step;   /* the pose step it was seen at */
    uint32_t n;      /* objects */
    uint32_t source; /* BB_SCENE_EYES or BB_SCENE_SIM (the simulator's truth, a stand-in) */
    struct {
        char name[16]; /* "ball", "box", "person" */
        float x, y, z;
        float pad;
    } obj[BB_OBJECTS];
} bb_scene;
enum { BB_SCENE_EYES, BB_SCENE_SIM };
typedef char bb_scene_fits[sizeof(bb_scene) <= BB_TEXT ? 1 : -1];
typedef char bb_ring_is_power_of_two[(BB_RING & (BB_RING - 1)) == 0 ? 1 : -1];

static inline void bb_copy(volatile unsigned char *d, const volatile unsigned char *s, size_t n) {
    for (size_t i = 0; i < n; i++) d[i] = s[i];
}

/* Initialize a zeroed region of at least sizeof (bb) bytes (the program that creates the
 * shared memory, before the others start). */
static inline void bb_init(bb *b) {
    b->bytes = sizeof(bb);
    b->version = BB_VERSION;
    __atomic_add_fetch(&b->boot, 1, __ATOMIC_RELAXED);
    __atomic_store_n(&b->magic, BB_MAGIC, __ATOMIC_RELEASE);
}

/* 0 if the region holds a blackboard of this layout, else -1 */
static inline int bb_check(const bb *b, uint64_t region_bytes) {
    if (region_bytes < sizeof(bb)) return -1;
    if (__atomic_load_n(&b->magic, __ATOMIC_ACQUIRE) != BB_MAGIC) return -1;
    return b->version == BB_VERSION && b->bytes == sizeof(bb) ? 0 : -1;
}

static inline unsigned char *bb_slot_data(bb *b, int slot) {
    return slot == BB_FRAME ? b->frame : (unsigned char *)b->text[slot];
}

static inline uint32_t bb_slot_cap(int slot) {
    return slot == BB_FRAME ? BB_FRAME_BYTES : BB_TEXT;
}

/* Write a slot (only its writer calls this). n bytes are cut to the slot's capacity. */
static inline void bb_put(bb *b, int slot, const void *data, uint32_t n, uint64_t t_us) {
    bb_slot_hdr *h = &b->hdr[slot];
    const uint32_t s = __atomic_load_n(&h->seq, __ATOMIC_RELAXED);
    if (n > bb_slot_cap(slot)) n = bb_slot_cap(slot);
    __atomic_store_n(&h->seq, s + 1, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE); /* the odd count is seen before the data */
    bb_copy(bb_slot_data(b, slot), (const unsigned char *)data, n);
    __atomic_store_n(&h->len, n, __ATOMIC_RELAXED);
    __atomic_store_n(&h->t_us, t_us, __ATOMIC_RELAXED);
    __atomic_store_n(&h->n, __atomic_load_n(&h->n, __ATOMIC_RELAXED) + 1, __ATOMIC_RELAXED);
    __atomic_store_n(&h->seq, s + 2, __ATOMIC_RELEASE);
}

/* Read a slot into out (cap bytes): its length (cut to cap), and its write count and
 * time in *n and *t_us if not null. Retries while the writer is busy; gives up with -1
 * after `tries` attempts (0: never). */
static inline int bb_get(const bb *b, int slot, void *out, uint32_t cap, uint64_t *n, uint64_t *t_us, uint32_t tries) {
    const bb_slot_hdr *h = &b->hdr[slot];
    for (uint32_t k = 0; tries == 0 || k < tries; k++) {
        const uint32_t s = __atomic_load_n(&h->seq, __ATOMIC_ACQUIRE);
        if (s & 1) continue;
        uint32_t len = __atomic_load_n(&h->len, __ATOMIC_RELAXED);
        const uint64_t nn = __atomic_load_n(&h->n, __ATOMIC_RELAXED), t = __atomic_load_n(&h->t_us, __ATOMIC_RELAXED);
        if (len > cap) len = cap;
        bb_copy((unsigned char *)out, bb_slot_data((bb *)(uintptr_t)b, slot), len);
        __atomic_thread_fence(__ATOMIC_ACQUIRE); /* the data is read before the count again */
        if (__atomic_load_n(&h->seq, __ATOMIC_RELAXED) != s) continue;
        if (n) *n = nn;
        if (t_us) *t_us = t;
        return (int)len;
    }
    return -1;
}

/* Append an event to the writer's ring (only that writer calls this). */
static inline void bb_emit(bb *b, int area, uint32_t kind, const void *text, uint32_t n, uint64_t t_us) {
    bb_ring *r = &b->ring[area];
    const uint64_t i = __atomic_load_n(&r->head, __ATOMIC_RELAXED);
    bb_event *e = &r->ev[i % BB_RING];
    const uint32_t s = __atomic_load_n(&e->seq, __ATOMIC_RELAXED);
    if (n > BB_EVENT_TEXT) n = BB_EVENT_TEXT;
    __atomic_store_n(&e->seq, s + 1, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    e->kind = kind;
    e->id = i + 1;
    e->t_us = t_us;
    e->len = n;
    bb_copy((unsigned char *)e->text, (const unsigned char *)text, n);
    __atomic_store_n(&e->seq, s + 2, __ATOMIC_RELEASE);
    __atomic_store_n(&r->head, i + 1, __ATOMIC_RELEASE);
}

/* Next event of a ring after *cursor (events read so far): 1 with the event in *out and
 * the cursor advanced, 0 when there is none yet. Events overwritten before they were read
 * (or being overwritten while read) are skipped and counted in *lost; a reader never
 * waits for a writer, which may be a stopped VM. */
static inline int bb_next(const bb *b, int area, uint64_t *cursor, bb_event *out, uint64_t *lost) {
    const bb_ring *r = &b->ring[area];
    for (;;) {
        const uint64_t head = __atomic_load_n(&r->head, __ATOMIC_ACQUIRE);
        if (*cursor >= head) return 0;
        if (head - *cursor > BB_RING) { /* fell behind: jump to the oldest kept */
            if (lost) *lost += head - BB_RING - *cursor;
            *cursor = head - BB_RING;
        }
        const bb_event *e = &r->ev[*cursor % BB_RING];
        const uint32_t s = __atomic_load_n(&e->seq, __ATOMIC_ACQUIRE);
        int ok = !(s & 1);
        if (ok) {
            bb_copy((unsigned char *)out, (const unsigned char *)e, sizeof *out);
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            ok = __atomic_load_n(&e->seq, __ATOMIC_RELAXED) == s && out->id == *cursor + 1;
        }
        ++*cursor;
        if (ok) return 1;
        if (lost) ++*lost; /* overwritten under us */
    }
}

#endif
