/* Two-tick runtime: the mailbox between the application's fixed rate reflex loop
 * and the decider, the model's core 0. Fixed part of every generated model.c built
 * with --decide (after decide.c).
 *
 * One decision in flight: the reflex side posts a frame only when the previous decision
 * is done (posted == done), the decider runs it and publishes the answers in the half
 * of p[] that the reflex side is not reading, then moves done. Single producer, single
 * consumer per counter; the counters are the only shared words written by both. */

int m_tick_post(m_tick *t, const uint8_t *rgb, uint32_t tick) {
    const uint32_t posted = t->posted;
    if (!rgb || k_load_acquire(&t->done) != posted) return 0;
    t->rgb = rgb;
    t->frame_tick = tick;
    k_store_release(&t->posted, posted + 1u);
    return 1;
}

int m_tick_step(m_ctx *c, m_see *s, m_tick *t) {
    const uint32_t done = t->done, posted = k_load_acquire(&t->posted);
    const int half = (int)((done + 1u) & 1u);
    int e, i;
    if (posted == done) return 0;
    e = (t->nq < 1 || t->nq > M_TICK_Q) ? M_ERR_ARG : m_decide_frame(c, s, t->rgb);
    for (i = 0; i < M_TICK_Q; i++) t->p[half][i] = 0.0f;
    for (i = 0; e == 0 && i < t->nq; i++) e = m_decide_noul(c, t->state[i], t->q[i], &t->p[half][i]);
    t->p_tick[half] = t->frame_tick;
    t->err[half] = e;
    k_store_release(&t->done, done + 1u);
    return 1;
}

uint32_t m_tick_read(const m_tick *t, float *p, uint32_t *tick, int *err) {
    const uint32_t done = k_load_acquire(&t->done);
    const int half = (int)(done & 1u);
    if (done == 0) return 0;
    for (int i = 0; i < M_TICK_Q; i++) p[i] = t->p[half][i];
    *tick = t->p_tick[half];
    *err = t->err[half];
    return done;
}
