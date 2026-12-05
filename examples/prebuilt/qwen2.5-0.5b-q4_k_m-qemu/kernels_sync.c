/* Multicore synchronization for M_CORES > 1: a spin barrier and the job counter that
 * m_eval uses to hand each chunk to the worker cores; and the counters of the two-tick
 * mailbox (decision builds, any core count). Compiler builtins (__atomic_*), gcc and
 * clang; no OS. The model's state lives in m_ctx.sync. */

static inline void k_spin(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield");
#elif defined(__x86_64__)
    __asm__ __volatile__("pause");
#endif
}

/* sequence counters shared between two cores (the two-tick mailbox) */
static inline uint32_t k_load_acquire(const uint32_t *p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

static inline void k_store_release(uint32_t *p, uint32_t v) {
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}

#if M_CORES > 1
/* All M_CORES cores wait here; memory written before the barrier by any core is
 * visible after it to every core. */
static inline void k_barrier(m_sync *s) {
    const uint32_t g = __atomic_load_n(&s->gen, __ATOMIC_ACQUIRE);
    if (__atomic_add_fetch(&s->count, 1u, __ATOMIC_ACQ_REL) == (uint32_t)M_CORES) {
        __atomic_store_n(&s->count, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&s->gen, g + 1u, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&s->gen, __ATOMIC_ACQUIRE) == g) k_spin();
    }
}

/* A worker core has started. */
static inline void k_mark_ready(m_sync *s) {
    __atomic_add_fetch(&s->ready, 1u, __ATOMIC_RELEASE);
}

/* Core 0: the job fields are written; release them to the workers. */
static inline void k_publish(m_sync *s) {
    __atomic_store_n(&s->job, __atomic_load_n(&s->job, __ATOMIC_RELAXED) + 1u, __ATOMIC_RELEASE);
}

/* Workers: wait until the job counter moves past seen; returns the new value. */
static inline uint32_t k_wait_job(m_sync *s, uint32_t seen) {
    uint32_t j;
    while ((j = __atomic_load_n(&s->job, __ATOMIC_ACQUIRE)) == seen) k_spin();
    return j;
}
#endif
